"""
Agent orchestration: ties the router, RAG retrieval, custom tools, and
Anthropic's built-in web search into one ReAct-style loop.

Flow:
    query -> router classifier
        simple_lookup   -> fast path: RAG answer_question() directly
        research_task / -> full agent loop: search_documents, calculator,
        action_request     save_note, and web_search all available,
                            possibly across multiple tool-call rounds
"""

import anthropic
# Same client class used throughout the project for talking to Claude.

from insightagent.router.classifier import load_model as load_router_model, MODEL_PATH as ROUTER_MODEL_PATH
# Renaming on import with "as" -- both router/classifier.py and
# rag/store.py define their own MODEL_PATH constant for their own
# purposes (one for the trained classifier file, one doesn't actually
# exist there, but router's does). Importing router's as ROUTER_MODEL_PATH
# avoids any naming collision or confusion with other paths used in this
# file. Same idea for renaming load_model to load_router_model -- makes
# it unambiguous at the call site that this loads the ROUTER specifically,
# not some other model.

from insightagent.rag.store import get_collection, query_collection, PERSIST_DIR, COLLECTION_NAME
# Reusing the exact vector store functions from task 4 -- this file
# doesn't reimplement retrieval, it just calls into what already exists
# and is tested.

from insightagent.rag.answer import answer_question, format_context
# answer_question is the full fast-path RAG flow (retrieve + generate) used
# for simple_lookup queries. format_context is reused separately here too --
# search_documents (the TOOL, used inside the agent loop) needs to turn
# raw retrieved chunks into the same readable labeled text format, without
# needing its own second implementation of that formatting logic.

from insightagent.tools.definitions import TOOL_SCHEMAS, execute_tool as execute_custom_tool
# TOOL_SCHEMAS is your calculator + save_note tool definitions from task 5.
# execute_tool is renamed to execute_custom_tool here specifically because
# this file ALSO defines its own execute_client_tool() function (which
# handles search_documents plus delegates to this one) -- keeping the
# names distinct avoids confusing "the tool dispatcher from task 5" with
# "the tool dispatcher for this whole agent," which do different things.

MODEL = "claude-sonnet-5"
# A stronger (and more expensive) model than the Haiku used for the RAG
# fast path -- deliberately so. Only research_task/action_request queries
# reach this loop, and those need genuine multi-step reasoning about which
# tool to use, in what order, and when it has enough information to stop.
# The router's entire purpose is making sure simple questions never pay
# for this.

AGENT_SYSTEM_PROMPT = """You are a research and task assistant with access to tools.

Guidelines:
- For questions that might be answered by internal company documents, use
  search_documents FIRST before considering web search.
- Only use web_search if search_documents doesn't turn up a relevant answer,
  or the question clearly requires current/live information.
- When answering from search_documents or web_search results, use ONLY the
  information actually returned by the tool. Do not add outside knowledge,
  even if it seems plausible or typical -- if a detail isn't in the
  retrieved results, do not include it.
- Do not describe "typical" or "common" industry practices, blockers, or
  processes unless that exact detail is literally present in a tool
  result. Answers built from general knowledge of how onboarding, pricing,
  or support processes usually work at other companies are NOT acceptable,
  even if they sound plausible for this company.
- If you are not certain a specific detail came from a tool result you
  actually received in this conversation, leave it out rather than
  including it anyway.
- Use calculator for any precise arithmetic.
- Use save_note only when the user explicitly asks you to save or export something.
- Cite every factual claim using its [Source N] tag (for search_documents
  results) or a clear reference to the web result it came from. A short
  answer with fewer claims, all correctly cited, is better than a longer
  one with uncited or invented details.
- If your tools don't return enough information to answer, say so honestly
  rather than filling gaps with assumptions.
"""

SEARCH_DOCUMENTS_SCHEMA = {
    "name": "search_documents",
    "description": (
        "Searches the internal company document knowledge base (refund policy, "
        "pricing, onboarding process, etc.) and returns the most relevant "
        "passages. Use this FIRST for any question that might be covered by "
        "internal company documentation, before falling back to web search."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query to run against the internal document store.",
            }
        },
        "required": ["query"],
    },
}

WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}
# This is an Anthropic SERVER TOOL, not one of ours -- there's no
# corresponding Python function to execute. Anthropic runs the actual
# search on their infrastructure and returns results directly inside the
# API response. It's included in the tools list the same way as our
# custom tools, but handled completely differently when a response comes
# back (more on that in run_agent_loop).


def build_tools() -> list[dict]:
    """
    Assemble the full list of tools available to the agent loop.

    Returns:
        A list combining the custom tools from tools/definitions.py,
        the search_documents tool, and the web_search server tool.
    """
    return TOOL_SCHEMAS + [SEARCH_DOCUMENTS_SCHEMA] + [WEB_SEARCH_TOOL]
    # TOOL_SCHEMAS is already a list (containing calculator and save_note),
    # so wrapping SEARCH_DOCUMENTS_SCHEMA and WEB_SEARCH_TOOL each in their
    # own single-item list and using "+" concatenates all three into one
    # flat list of four tool definitions total. This is the exact list
    # that gets passed as the `tools=` argument to every messages.create()
    # call in the agent loop -- it's what tells Claude everything it's
    # allowed to reach for, all in one place, built once rather than
    # reconstructed by hand everywhere it's needed.


def execute_client_tool(tool_name: str, tool_input: dict, collection) -> str:
    """
    Execute one of OUR tools (not Anthropic's server-side web_search,
    which never reaches this function).

    Args:
        tool_name: name of the tool Claude wants to call.
        tool_input: arguments dict Claude provided.
        collection: the Chroma collection, needed for search_documents.

    Returns:
        The tool's result as a string.
    """
    if tool_name == "search_documents":
        matches = query_collection(collection, tool_input["query"], n_results=3)
        # Runs the exact same retrieval you built and tested in task 4 --
        # embeds tool_input["query"] (whatever search text Claude decided
        # to use, which might be a refined or reworded version of the
        # user's original question, not necessarily identical to it) and
        # returns the top 3 closest chunks.

        return format_context(matches)
        # Reuses the exact labeled formatting function from rag/answer.py
        # ("[Source 1: pricing.txt, chunk 0] ...") -- no need for a second
        # implementation of the same formatting logic. The agent's system
        # prompt already tells Claude to cite sources, and this labeled
        # format is what gives it something concrete to cite.

    else:
        return execute_custom_tool(tool_name, tool_input)
        # For anything that isn't search_documents, delegate entirely to
        # task 5's dispatcher, unchanged. This function's real job is
        # just adding ONE new case (search_documents) on top of the
        # existing tool set -- it deliberately doesn't reimplement
        # calculator/save_note dispatch logic that already works.
        # Note: this file's own dispatcher doesn't need a final "unknown
        # tool" fallback of its own, since execute_custom_tool already
        # has that fallback built in from task 5.




def run_agent_loop(client, collection, messages: list[dict]) -> list[dict]:
    """
    Run the ReAct tool-calling loop until Claude produces a final answer
    with no more tool calls.
    """
    tools = build_tools()
    # Built once, outside the loop -- the available tool set doesn't
    # change between rounds, so there's no reason to reconstruct this
    # list on every iteration.

    while True:
        # Unlike task 5's demo (which only ever made ONE follow-up call
        # after a single tool use), this needs to keep going for as many
        # rounds as the model actually needs -- it might call
        # search_documents, read the result, decide it needs
        # web_search too, read THAT result, and only then answer. A
        # `while True` with an explicit `break` inside is the natural way
        # to express "keep going until a specific condition is met,"
        # where that condition can only be checked partway through each
        # iteration (after getting a response back).

        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            # Note: temperature is deliberately NOT set here. claude-sonnet-5
            # rejects an explicit temperature parameter outright (confirmed
            # via a live 400 error: "temperature is deprecated for this
            # model") -- unlike claude-haiku-4-5, used in answer.py, which
            # does accept temperature=0 for deterministic grounded answers.
            # This means groundedness for the agent loop has to be enforced
            # entirely through AGENT_SYSTEM_PROMPT's instructions, since the
            # sampling-level lever available to the RAG fast path isn't
            # available here.
            system=AGENT_SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )
        # Every call sends the FULL messages list so far -- including
        # whatever tool calls and results happened in earlier rounds of
        # this very loop. Claude has no memory between API calls; the
        # entire "memory" of this multi-step process is just this list
        # growing longer each round.

        messages.append({"role": "assistant", "content": response.content})
        # Record Claude's turn -- whatever it was, a final text answer OR
        # a tool request -- before deciding what to do next. This has to
        # happen unconditionally, every round, regardless of which case
        # it turns out to be.

        if response.stop_reason != "tool_use":
            break
            # If Claude did NOT ask to use a tool this round, it means
            # it's given its final answer (stop_reason would typically be
            # "end_turn"). There's nothing left to execute, so the loop
            # ends here -- this is the ONLY way out of the `while True`.

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"\n[TOOL CALL] {block.name}({block.input})")
                result = execute_client_tool(block.name, block.input, collection)
                print(f"[TOOL RESULT] {result[:300]}{'...' if len(result) > 300 else ''}\n")
                # Temporary debug prints -- not permanent code. Purpose: see,
                # in the terminal, exactly which tool got called, with what
                # arguments, and what it actually returned, so we can compare
                # that against what ends up in the final answer text. This is
                # how we check whether the model is actually grounding its
                # answer in real retrieved content, or fabricating plausible-
                # sounding specifics that were never in any tool result.
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })
                # Only blocks with type "tool_use" (OUR client tools) get
                # executed here. If this round's response also contains a
                # "server_tool_use" / "web_search_tool_result" pair (from
                # web_search), those blocks are simply left alone -- they
                # were already fully executed by Anthropic's
                # infrastructure and their results are already sitting in
                # response.content, which was already appended to
                # messages above. There's nothing for THIS code to do
                # with them.

        messages.append({"role": "user", "content": tool_results})
        # Hand back results for every client tool called this round, in
        # one message. Then the `while True` loops back to the top,
        # sending everything so far back to Claude again -- which is what
        # lets it read the result(s) and decide its next move.

    return messages
    # By the time the loop breaks, `messages` contains the entire
    # multi-round exchange: the original question, every tool call Claude
    # made, every result it got back, and its final answer as the very
    # last entry.


def handle_query(client, collection, router_pipeline, messages: list[dict], user_query: str) -> tuple[list[dict], str]:
    """
    Route a single user query through the router, then either the fast
    RAG path or the full agent loop, keeping conversation memory
    consistent either way.
    """
    label = router_pipeline.predict([user_query])[0]
    # Same pattern as predict() in the router itself: sklearn pipelines
    # expect a LIST of inputs even for a single query, and return a list
    # of predictions -- [0] pulls out the one label we actually want,
    # e.g. "simple_lookup".

    if label == "simple_lookup":
        answer = answer_question(client, collection, user_query)
        # The ENTIRE fast path from task 4 -- retrieve chunks, generate a
        # grounded answer -- run as one call, with no agent loop, no tool
        # definitions sent, none of that overhead. This is the whole
        # payoff of having a router: the cheapest possible path for
        # questions that don't need multi-step reasoning.

        messages.append({"role": "user", "content": user_query})
        messages.append({"role": "assistant", "content": answer})
        # Even though this path never touched run_agent_loop or the
        # Messages API's tool machinery, the conversation history still
        # needs these two entries added manually -- otherwise, if the
        # VERY NEXT query in this session needs the full agent loop, it
        # would have no idea this simple_lookup exchange ever happened.
        # Memory has to stay consistent regardless of which path a given
        # query took.

        return messages, answer

    else:
        messages.append({"role": "user", "content": user_query})
        # For the complex paths, the user message gets added FIRST,
        # before entering the loop -- run_agent_loop expects messages to
        # already end with the current user turn when it's called
        # (compare to the simple_lookup branch, where user_query never
        # goes through the Messages API directly at all, so it has to be
        # recorded separately, after the fact).

        messages = run_agent_loop(client, collection, messages)
        # Runs the full ReAct loop from the previous function -- however
        # many rounds of tool calls it takes, ending with a final answer
        # as the last message.

        last_message = messages[-1]
        text_blocks = [block.text for block in last_message["content"] if block.type == "text"]
        final_answer = "".join(text_blocks)
        # The last message is Claude's final turn -- its "content" is a
        # list of blocks, same structure you've seen throughout. Most of
        # the time this will be a single text block, but the model can
        # occasionally include more than one (e.g. a short lead-in before
        # a longer explanation) -- filtering for block.type == "text" and
        # joining them together handles both cases uniformly, rather than
        # assuming there's always exactly one block at a fixed position.

        return messages, final_answer


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    client = anthropic.Anthropic()
    # Same setup pattern as every other __main__ block in this project --
    # load the real API key from .env, create the client.

    router_pipeline = load_router_model(ROUTER_MODEL_PATH)
    # Loads your ALREADY-TRAINED classifier from task 3 off disk -- this
    # does NOT retrain anything, it just deserializes the joblib file you
    # saved back then. This is the first time that trained model actually
    # gets used for something real, rather than just being evaluated.

    collection = get_collection(PERSIST_DIR, COLLECTION_NAME)
    # Opens your already-populated Chroma collection from task 4 -- again,
    # no re-embedding happens here, this just connects to what already
    # exists on disk.

    messages = []
    # This list is the entire conversation's memory, and it's created
    # ONCE, outside of any per-query logic. Every call to handle_query()
    # below passes this same list in and gets back a longer version of
    # it -- that's what makes this a genuine multi-turn conversation
    # rather than three unrelated one-off questions.

    queries = [
        "What is our refund policy?",
        # A simple_lookup query -- should route straight to the fast RAG
        # path, no agent loop, no tools involved at all.

        "How has our onboarding process changed, and what was the impact on time-to-production?",
        # A research_task query -- requires synthesizing information
        # across the onboarding document, which should push the agent
        # loop to reach for search_documents (likely more than once, or
        # with a well-chosen query) rather than the fast path.

        "Save a note called refund_summary.txt summarizing what we just discussed about the refund policy",
        # An action_request query -- and notice it also depends on
        # earlier conversation context ("what we just discussed") --
        # this is deliberately testing whether memory is actually
        # working, not just whether save_note gets called.
    ]

    for query in queries:
        messages, answer = handle_query(client, collection, router_pipeline, messages, query)
        # Passing the SAME messages list through each iteration, and
        # reassigning it to the (longer) list returned each time -- this
        # is what accumulates conversation history across all three
        # queries in this loop, rather than each query starting fresh
        # with no memory of the previous ones.

        print(f"\n=== Query: {query!r} ===")
        print(answer)
        # Only printing the final answer text here -- if you want to see
        # WHICH path was taken (fast RAG vs. full agent loop) or which
        # tools got called along the way, you could also print
        # router_pipeline.predict([query])[0] before calling handle_query,
        # or inspect messages for tool_use blocks after the fact.
