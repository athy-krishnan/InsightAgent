"""
Streamlit chat UI for InsightAgent.

A thin client: this file has no imports from the insightagent package. It
only talks to the FastAPI backend (src/insightagent/api/app.py) over plain
HTTP, exactly the way curl or Swagger's "Try it out" panel already have been.

To run:
    1. Start the API server in one terminal:
         uvicorn insightagent.api.app:app --reload
    2. Start this UI in a second terminal:
         streamlit run streamlit_app.py
"""

import uuid

import requests
import streamlit as st

API_URL = st.secrets["API_URL"]
API_SECRET_KEY = st.secrets["API_SECRET_KEY"]
# st.secrets reads from .streamlit/secrets.toml locally (a gitignored
# file -- never committed) and from Streamlit Cloud's own secrets manager
# once deployed there. Neither value is hardcoded in this file, so
# nothing sensitive ends up in git even though this file itself is
# public. API_URL also switches from "http://localhost:8000/chat" in
# local dev to your deployed backend's real URL once hosted, without any
# code change here -- only the secrets file/dashboard entry changes.


def check_password() -> bool:
    """
    Simple gate: nothing else in this app renders until the correct
    password is entered. This exists specifically so a random visitor who
    finds the deployed Streamlit URL can't start chatting (and burning
    your Anthropic API credits) without knowing the password first --
    it's a convenience/cost-control gate, not real security (the password
    lives in st.secrets in plain text), but it's proportionate to what
    this app actually needs to protect against.
    """
    if st.session_state.get("password_correct", False):
        # Already entered correctly on an earlier rerun of this session --
        # skip re-prompting. Without this check, the password box would
        # reappear on every single rerun (which happens on every chat
        # message), since Streamlit reruns the whole script each time.
        return True

    entered = st.text_input("Password", type="password")
    # type="password" makes Streamlit render this as a masked input
    # (dots instead of visible characters) -- purely a display choice,
    # doesn't add any actual encryption.

    if entered == APP_PASSWORD:
        st.session_state.password_correct = True
        # Persist the "correct" result into session_state so the check
        # above short-circuits on every future rerun in this browser
        # session -- otherwise the user would have to retype the password
        # before every single message, since a plain local variable here
        # would reset on each rerun just like anything else not stored in
        # session_state.
        return True
    elif entered:
        # entered is a non-empty string, but didn't match -- only show an
        # error after the user has actually typed and submitted something,
        # not on the very first render before they've typed anything.
        st.error("Incorrect password.")

    return False


APP_PASSWORD = st.secrets["APP_PASSWORD"]

if not check_password():
    st.stop()
    # st.stop() halts execution of the rest of this script immediately --
    # nothing below this line (the title, the chat history, the input
    # box) ever runs or renders until check_password() returns True on
    # some later rerun.


st.title("InsightAgent")
st.caption("Ask a question about company policy, or ask it to research or save something.")


# Session state setup. This block runs on every single rerun of this
# script (Streamlit reruns the whole file top-to-bottom on every user
# interaction), but the `if ... not in st.session_state` guards mean each
# value is only ever CREATED on the very first rerun for this browser tab.
# Every rerun after that finds the key already present and skips straight
# past -- that's what makes state survive across reruns instead of
# resetting on every interaction the way a plain local variable would.

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    # A fresh, random session_id generated exactly once per browser tab.
    # This is the same session_id that becomes the key in the FastAPI
    # server's in-memory SESSIONS dict -- reusing it on every request from
    # this tab is what lets the server correctly build up THIS specific
    # conversation's memory across separate HTTP calls, rather than every
    # message looking like a brand-new, unrelated conversation.

if "history" not in st.session_state:
    st.session_state.history = []
    # Purely for RE-DRAWING the conversation on screen. Deliberately
    # separate from the server's own `messages` list -- the server's list
    # is the full Anthropic API message format (tool_use blocks, tool
    # results, content blocks); this one is just simple {"role",
    # "content"} pairs, since that's all st.chat_message needs to render
    # a chat bubble.


# Redraw every past message in this session's history, in order, on every
# single rerun. Nothing drawn on a Streamlit page persists automatically
# between reruns -- this loop is what makes the conversation look
# continuous to the user, even though the entire script just executed
# again from scratch.
for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# st.chat_input renders the text box fixed at the bottom of the page.
# It returns None on every rerun EXCEPT the one immediately after the user
# actually submits something -- that one rerun, it returns the submitted
# string instead. That's what makes the block below only execute once per
# actual user submission, not on every rerun of the script.
user_message = st.chat_input("Ask a question...")

if user_message:
    # Show the user's own message immediately, before waiting on the API
    # call -- otherwise the user would submit a message and see nothing
    # change on screen until the (potentially slow, multi-tool-call) agent
    # response comes back.
    st.session_state.history.append({"role": "user", "content": user_message})
    with st.chat_message("user"):
        st.markdown(user_message)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = requests.post(
                API_URL,
                json={
                    "session_id": st.session_state.session_id,
                    "message": user_message,
                },
                headers={"X-Api-Key": API_SECRET_KEY},
                # The backend's verify_api_key() dependency rejects any
                # request missing this header or sending the wrong value
                # with a 401, before it ever reaches the router or spends
                # any Anthropic API tokens. The person using this UI never
                # sees or types this key themselves -- it comes straight
                # from st.secrets and gets attached automatically.
            )
            # Sends exactly the same JSON shape you've been typing by hand
            # into Swagger's "Try it out" panel -- this file just automates
            # that same HTTP request instead of a person doing it manually
            # through a browser.

            if response.status_code == 200:
                answer = response.json()["answer"]
                # The response body matches ChatResponse's shape from
                # app.py: {"session_id": ..., "answer": ...}. Pulling out
                # just "answer" is all this UI needs in order to display
                # the assistant's reply.
            else:
                answer = (
                    f"Something went wrong (status {response.status_code}). "
                    "Check the API server's terminal for the actual error."
                )
                # Same lesson as debugging app.py directly, earlier: the
                # HTTP response body won't contain the real Python
                # traceback, so this message points back to where that
                # traceback actually lives instead of pretending this
                # generic message is informative on its own.

            st.markdown(answer)

    st.session_state.history.append({"role": "assistant", "content": answer})
    # Recorded AFTER displaying it, for the same reason as the user
    # message above: this is what makes the answer still visible the NEXT
    # time the script reruns (e.g. once the user sends their next
    # message) -- without this, the answer would only ever have been
    # drawn once, during this one pass, and would vanish on every
    # subsequent rerun since the redraw loop at the top only shows what's
    # actually stored in st.session_state.history.
