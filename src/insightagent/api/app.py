"""
FastAPI service exposing the InsightAgent assistant over HTTP.

Wraps orchestrator.handle_query() behind a POST /chat endpoint. Conversation
memory is kept per-session in an in-memory dict -- a deliberate simplification
given this project's explicit scope (single instance, no horizontal scaling;
see REQUIREMENTS.md section 5). A real multi-instance deployment would need
this in something shared like Redis instead, since an in-memory dict only
exists inside one running process.
"""

import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel
from dotenv import load_dotenv

import anthropic
from insightagent.router.classifier import load_model as load_router_model, MODEL_PATH as ROUTER_MODEL_PATH
from insightagent.rag.store import get_collection, PERSIST_DIR, COLLECTION_NAME
from insightagent.agent.orchestrator import handle_query


# Per-session conversation memory: maps session_id (a string the CLIENT
# generates and reuses, e.g. a UUID created once per browser tab) to that
# session's `messages` list -- the exact same kind of list handle_query()
# already builds up in orchestrator.py's __main__ loop, just keyed by
# session now instead of living in one script-level variable.

SESSIONS: dict[str, list] = {}

# These get set ONCE by the lifespan function below, when the server
# process starts -- not on every request. Declared here at module level
# (currently None) so route handlers further down can read them; `global`
# inside lifespan() is what allows that startup code to actually assign
# into these same names rather than creating new local variables.
router_pipeline = None
collection = None
client = None
API_KEY = None
# The shared secret required to call /chat at all. This is what stops a
# stranger who stumbles on the deployed URL from spending your Anthropic
# API credits -- set once from the API_SECRET_KEY environment variable
# during lifespan(), never hardcoded here and never committed to git.

# --- Rate limiting state ---
RATE_LIMIT_WINDOW_SECONDS = 300
RATE_LIMIT_MAX_REQUESTS = 20
# A second, independent line of defense: even a caller WITH the correct
# API key is capped at 20 requests per 5-minute window, per session_id.
# This protects against the key accidentally leaking (e.g. a screenshot,
# a copy-paste) or a bug causing a client to hammer the endpoint in a
# loop -- either way, cost is bounded rather than unlimited.

request_log: dict[str, list[float]] = defaultdict(list)
# Maps session_id -> a list of timestamps (from time.time()) of that
# session's recent requests. defaultdict(list) means looking up a
# session_id that's never been seen before returns a fresh empty list
# automatically, instead of raising a KeyError -- one less case to
# special-case in the check_rate_limit() function below.


class ChatRequest(BaseModel):
    """
    Shape of the JSON body a client must send to POST /chat.
    """
    session_id: str
    message: str


class ChatResponse(BaseModel):
    """
    Shape of the JSON FastAPI sends back from POST /chat.
    """
    session_id: str
    answer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when the server starts, before it accepts its first request
    (and again, after the `yield`, on shutdown -- we don't need any
    shutdown cleanup for this project, so nothing needs to go there).

    Anything expensive that should happen exactly once and then be reused
    across every single request belongs here -- NOT inside the /chat
    route handler, which runs fresh on every request.

    On shutdown there's nothing to clean up for this project, so the
    function simply ends after the yield -- no code needs to follow it.
    """
    global router_pipeline, collection, client, API_KEY
    # Without this line, the assignments below would create new LOCAL
    # variables scoped to this function only, which would vanish the
    # moment lifespan() finishes -- the route handlers further down
    # would still see the module-level None values from before. `global`
    # tells Python these names refer to the module-level variables
    # declared near the top of the file, so assigning to them here is
    # what actually makes them visible everywhere else in this file.

    load_dotenv()
    # Every other runnable file in this project (answer.py, store.py,
    # orchestrator.py) calls this inside its own __main__ block, before
    # creating an Anthropic client -- but app.py is never run as a script
    # directly, it's started by uvicorn, so that __main__ pattern never
    # executes here. Without calling load_dotenv() somewhere, the
    # ANTHROPIC_API_KEY in your .env file never gets copied into this
    # process's environment variables, and anthropic.Anthropic() below
    # has no key to authenticate with -- which is exactly the error you
    # just saw. lifespan() is the right place for it: it runs once, at
    # startup, before anything that needs the key.

    router_pipeline = load_router_model(ROUTER_MODEL_PATH)
    # Deserializes the already-trained classifier from models/ -- same
    # load_model() call used in orchestrator.py's __main__. No retraining
    # happens here, this just reads the joblib file off disk once.

    collection = get_collection(PERSIST_DIR, COLLECTION_NAME)
    # Opens the already-populated Chroma collection. Like the router, this
    # doesn't re-embed anything -- it connects to what's already on disk.

    client = anthropic.Anthropic()
    # Reads ANTHROPIC_API_KEY from the environment and creates the client
    # used for every LLM call this server makes, for the lifetime of the
    # process.

    API_KEY = os.environ.get("API_SECRET_KEY")
    # Reads the shared secret from the environment, same way the Anthropic
    # key is read -- set locally in .env for testing, and set as a secret
    # environment variable in Render's dashboard once deployed. If this is
    # ever None (nobody set it), every request to /chat will correctly
    # fail closed (rejected) rather than silently allowing unauthenticated
    # access -- see verify_api_key() below.

    yield
    # Everything above this line ran exactly once, before the server
    # started accepting any HTTP requests. Yielding hands control back to
    # FastAPI, which then serves requests using the client/collection/
    # router_pipeline set above -- for as long as the server process is
    # alive.


app = FastAPI(lifespan=lifespan)
# Nothing to fill in here -- this just wires the lifespan function above
# into the app, and gives every @app.get / @app.post decorator below
# something to register itself onto.


def verify_api_key(x_api_key: str = Header(None)) -> None:
    """
    FastAPI dependency: checks the X-Api-Key request header against the
    server's configured secret before the route handler is allowed to run
    at all. Raises an HTTP error instead of returning a value -- FastAPI
    dependencies that only need to validate/reject (rather than supply
    data to the route function) commonly work this way.
    """
    if not API_KEY or x_api_key != API_KEY:
        # Covers two failure cases in one check: API_KEY being falsy
        # (None or empty string -- meaning the server itself was never
        # given a secret to check against, so nothing should be allowed
        # through) OR the caller's header simply not matching. Either way
        # the caller is rejected the same way, without revealing WHICH
        # case it was -- that distinction is useful to you in server
        # logs, not to a stranger probing the endpoint.
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
        # 401 Unauthorized is the standard HTTP status for "you didn't
        # prove who you are." Raising HTTPException here stops execution
        # immediately -- FastAPI catches it and sends this as the actual
        # response, without ever calling the route handler function.


def check_rate_limit(chat_request: "ChatRequest") -> None:
    """
    FastAPI dependency: enforces RATE_LIMIT_MAX_REQUESTS per
    RATE_LIMIT_WINDOW_SECONDS, per session_id. Runs AFTER verify_api_key,
    so only already-authenticated callers reach this check -- but even a
    valid key doesn't grant unlimited requests.
    """
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW_SECONDS

    timestamps = request_log[chat_request.session_id]
    # defaultdict(list) means this is a fresh empty list the first time
    # any given session_id shows up here -- no separate "have we seen
    # this session before?" check needed.

    timestamps[:] = [t for t in timestamps if t > window_start]
    # Prunes out any timestamps older than the current rolling window,
    # IN PLACE (the [:] = ... form reassigns the list's actual contents
    # rather than creating a new list object) -- this keeps the list from
    # growing forever across a long-running server process, since old
    # requests naturally age out and get dropped on every subsequent
    # call for that session.

    if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: max {RATE_LIMIT_MAX_REQUESTS} requests per {RATE_LIMIT_WINDOW_SECONDS} seconds.",
        )
        # 429 Too Many Requests is the standard status for rate limiting
        # specifically (distinct from 401's "who are you" and 500's
        # "something broke on our end").

    timestamps.append(now)
    # Only reached if the request was allowed through -- records THIS
    # request's timestamp so it counts toward the next check.


@app.get("/health")
def health() -> dict:
    """
    Trivial liveness check. Doesn't touch the router, the collection, or
    the LLM at all -- it only needs to prove the server process itself is
    up and able to respond. Hosting platforms and uptime monitors will
    poll this in task 9 (deployment); for now it's also just a fast way
    to sanity-check the server started correctly before testing /chat.

    """
    return {"status": "ok"}


@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
)
# Listing these in `dependencies=[...]` (rather than as parameters of
# chat() itself) means FastAPI runs them BEFORE chat() is ever called,
# purely for their side effects (raising an HTTPException to reject the
# request) -- neither one returns a value that chat() actually needs.
# verify_api_key runs first, check_rate_limit second: a caller without a
# valid key gets rejected before ever consuming a slot in the rate
# limiter, so an attacker spamming wrong keys can't exhaust a real user's
# rate-limit budget for the same session_id.
def chat(chat_request: ChatRequest) -> ChatResponse:
    """
    Main chat endpoint: routes one message through the existing
    router -> RAG-fast-path / agent-loop logic, exactly as
    orchestrator.py's __main__ block already does -- the only new
    behavior this function adds is looking up and persisting each
    session's conversation history by session_id, instead of relying on
    one shared script-level `messages` list.

    """
    messages = SESSIONS.get(chat_request.session_id, [])
    # .get() with a default handles a session_id we've never seen before --
    # returns a fresh empty list instead of raising a KeyError, so a
    # brand-new conversation and an ongoing one are handled by the exact
    # same line of code.

    updated_messages, answer = handle_query(
        client, collection, router_pipeline, messages, chat_request.message
    )
    # The exact same function orchestrator.py's __main__ loop calls --
    # this endpoint doesn't reimplement routing, RAG, or the agent loop,
    # it just supplies this one request's session-specific messages list
    # instead of a single script-wide one.

    SESSIONS[chat_request.session_id] = updated_messages
    # Persist the growing conversation back into the session store, keyed
    # by this same session_id -- this is what makes the NEXT request that
    # arrives with this session_id see everything that happened in this
    # one as prior context, rather than starting over from an empty list.

    return ChatResponse(session_id=chat_request.session_id, answer=answer)


if __name__ == "__main__":
    import uvicorn
    # uvicorn is the actual ASGI server that runs a FastAPI app -- FastAPI
    # itself just defines routes and validation, it doesn't listen on a
    # socket or handle raw HTTP; uvicorn is what does that part.

    uvicorn.run(app, host="0.0.0.0", port=8000)
    # host="0.0.0.0" means "listen on all network interfaces," not just
    # localhost -- relevant later for deployment (task 9), where the
    # server needs to be reachable from outside its own container/machine.
    # port=8000 is an arbitrary but conventional choice for local dev.
    #
    # The more common way to run this in development is actually the
    # command line invocation `uvicorn insightagent.api.app:app --reload`
    # instead of `python src/insightagent/api/app.py` -- the --reload flag
    # restarts the server automatically on every code change, which this
    # __main__ block doesn't give you. Both ultimately do the same thing;
    # this block is here mainly for consistency with every other file in
    # this project being runnable directly.
