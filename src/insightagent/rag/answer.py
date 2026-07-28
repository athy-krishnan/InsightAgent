"""
Grounded answer generation for the RAG pipeline.

Takes retrieved chunks and a user question, and asks Claude to answer
using ONLY that context, citing which retrieved source it used.
"""


import anthropic
# Anthropic's official Python SDK -- gives you the Anthropic client class
# used to send messages to Claude and get responses back.

from dotenv import load_dotenv
# python-dotenv's loader function. Calling load_dotenv() (in the __main__
# block below) reads your .env file and copies its key=value pairs into
# the environment variables for this running process -- specifically, it's
# what makes ANTHROPIC_API_KEY (which you put in .env, not in any actual
# .py file) available to read at runtime. This is the whole point of
# having a .env file in the first place: your real API key never appears
# anywhere in code that might get committed to git.

from insightagent.rag.ingest import load_documents, chunk_documents, RAW_DOCS_PATH
from insightagent.rag.store import get_collection, add_chunks, query_collection, PERSIST_DIR, COLLECTION_NAME
# Reusing the entire pipeline you've already built and tested -- this file
# doesn't reimplement ingestion, chunking, embedding, or retrieval, it
# just adds the final generation step on top. This only works because of
# the pip install -e . you already did, same as in store.py.

MODEL = "claude-haiku-4-5-20251001"

SYSTEM_PROMPT = """You are a support assistant answering questions using ONLY the provided context.

Rules:
- Only use information from the provided context to answer. Do not use outside knowledge.
- If the context does not contain enough information to answer, say so clearly instead of guessing.
- When you use information from a source, cite it using its [Source N] tag.
"""


def format_context(matches: list[dict]) -> str:
    """
    Turn retrieved chunk matches into a labeled context block for the prompt.

    Args:
        matches: output of query_collection() -- a list of
            {"text": ..., "source": ..., "chunk_id": ..., "distance": ...} dicts.

    Returns:
        A single string with each chunk labeled.
    """
    blocks = []
    # Will hold one formatted string per retrieved chunk, before we glue
    # them all together into one final block at the end.

    for n, match in enumerate(matches, start=1):
        # start=1 makes the first match n=1 instead of n=0, so the labels
        # read naturally as "Source 1," "Source 2," etc. -- matching the
        # citation style described in the docstring and instructed in
        # SYSTEM_PROMPT. This is purely a labeling choice for humans (and
        # the model) to read; it doesn't affect anything about the actual
        # search results themselves.

        header = f"[Source {n}: {match['source']}, chunk {match['chunk_id']}]"
        # A single line identifying which numbered source this is, and
        # exactly where it came from. This is the label the model is
        # instructed (in SYSTEM_PROMPT) to reference back to when it uses
        # this chunk in its answer -- e.g. it might write "...as stated in
        # [Source 1]." Because we're building this header ourselves from
        # match['source'] and match['chunk_id'], we always know exactly
        # what "[Source 1]" maps back to afterward, even though the model
        # never sees your internal chunk_id/source terminology as anything
        # more than a label in a string.

        block = f"{header}\n{match['text']}"
        # Combines the header line with the actual chunk text on the next
        # line -- \n inserts a literal newline character, so this reads
        # as two separate lines when printed, e.g.:
        #   [Source 1: pricing.txt, chunk 0]
        #   Pricing and Plans...

        blocks.append(block)

    return "\n\n".join(blocks)
    # "\n\n" (two newlines = one blank line) joins all the labeled blocks
    # together, with a blank line separating each source from the next --
    # this makes the whole context block visually easy for the model (and
    # you, if you print it) to tell where one source ends and the next
    # begins, rather than everything running together.

def generate_answer(client, question: str, matches: list[dict]) -> str:
    """
    Ask Claude to answer a question using only the given retrieved chunks.

    Args:
        client: an anthropic.Anthropic client instance.
        question: the user's question.
        matches: output of query_collection().

    Returns:
        The model's answer as a plain string.
    """
    context = format_context(matches)
    # Builds the "[Source 1: ...] ... [Source 2: ...] ..." labeled block
    # you just wrote, out of the raw retrieved chunks.

    user_content = f"Context:\n{context}\n\nQuestion: {question}"
    # This is the single string that becomes the actual user message sent
    # to Claude. It's structured deliberately: the context comes FIRST,
    # then the question -- this ordering matters because it means the
    # model reads all the available evidence before it even sees what
    # it's being asked, which tends to produce more grounded answers than
    # putting the question first and the context as an afterthought.

    response = client.messages.create(
        model=MODEL,
        # Which Claude model handles this request -- claude-haiku-4-5,
        # chosen earlier for speed/cost since this is meant to be the
        # cheap, fast path in the router's routing scheme.

        max_tokens=512,
        # The maximum length (in tokens, roughly word-pieces) the model's
        # response is allowed to be. This is a hard ceiling, not a target --
        # the model can answer in far fewer tokens if that's all it needs.
        # This caps runaway cost/latency on a single request; 512 is
        # generous for a short grounded Q&A answer.

        temperature=0,
        # Controls randomness in the model's output. At temperature=0, the
        # model is as deterministic as it gets -- given the same input
        # twice, you should get the same (or nearly the same) answer both
        # times. Higher temperatures introduce more variation/creativity,
        # which is desirable for things like brainstorming or creative
        # writing, but actively unwanted here: for factual grounded
        # answers, you want the most literal, consistent reading of the
        # context, not creative variation.

        system=SYSTEM_PROMPT,
        # The standing instructions defined at the top of this file --
        # "only use the provided context," "cite sources," "say you don't
        # know if the context doesn't cover it." This applies to every
        # request using this client call, regardless of what specific
        # question or context is in the user message.

        messages=[{"role": "user", "content": user_content}],
        # The actual conversation being sent. Anthropic's API expects a
        # LIST of message dicts (supporting multi-turn conversations with
        # alternating "user"/"assistant" roles) -- here we're only sending
        # a single user turn, so it's a list containing exactly one dict.
    )

    return response.content[0].text
    # The response object's content is itself a LIST of content blocks
    # (this supports models that can return things like multiple blocks
    # mixing text and tool calls -- more on that when we build the
    # tool-calling layer next). For a plain text answer like this one,
    # there's exactly one block in that list, at index 0, and .text is
    # the actual string of the model's answer.


def answer_question(client, collection, question: str, n_results: int = 3) -> str:
    """
    Full RAG flow: retrieve relevant chunks for a question, then generate
    a grounded answer from them.

    Args:
        client: an anthropic.Anthropic client instance.
        collection: a Chroma collection (from get_collection()).
        question: the user's question.
        n_results: how many chunks to retrieve.

    Returns:
        The generated answer as a plain string.
    """
    matches = query_collection(collection, question, n_results)
    # Retrieval step: embeds `question`, searches the vector store, and
    # returns the n_results closest chunks -- exactly what you already
    # built and tested in store.py. This function doesn't know or care
    # HOW retrieval works internally; it just calls the function that
    # already handles it.

    answer = generate_answer(client, question, matches)
    # Generation step: hands those retrieved chunks and the original
    # question to Claude, with the grounding instructions from
    # SYSTEM_PROMPT, and gets back the model's answer text.

    return answer
    # This function's entire purpose is being the ONE thing a caller needs
    # to know about: "give me a question, get back a grounded answer."
    # Everything about retrieval existing as a separate step, or exactly
    # how the prompt is constructed, is an internal detail this function
    # hides. This matters a lot once the agent (task 6) exists -- the
    # agent will call answer_question() without needing to know or care
    # that RAG is actually a two-step retrieve-then-generate process
    # underneath.


if __name__ == "__main__":
    load_dotenv()
    # Reads your .env file and loads ANTHROPIC_API_KEY into this process's
    # environment variables. Without this call, os.environ wouldn't know
    # about anything in .env -- .env files aren't read automatically by
    # Python, load_dotenv() is what makes that happen.

    client = anthropic.Anthropic()
    # Creates the API client. Note there's no api_key=... argument here --
    # the Anthropic client automatically looks for an environment variable
    # named exactly ANTHROPIC_API_KEY and uses it if you don't pass one
    # explicitly. That's why the variable in your .env file has to be
    # named exactly that, matching what the SDK expects.

    documents = load_documents(RAW_DOCS_PATH)
    chunks = chunk_documents(documents)
    collection = get_collection(PERSIST_DIR, COLLECTION_NAME)
    if collection.count() == 0:
        add_chunks(collection, chunks)
    # Identical setup to store.py's __main__ -- load and chunk the docs,
    # open the persistent collection, and only embed if it's empty. Since
    # you already ran store.py once, this collection should already have
    # your 6 chunks in it, so this whole block will just open the existing
    # collection and skip re-adding -- this file doesn't need to know or
    # care whether the embedding already happened, it just makes sure it
    # HAS happened before continuing.

    test_questions = [
        "What is the refund policy for monthly plans?",
        "What's our office WiFi password?",
    ]
    # The first question the documents genuinely answer (refund_policy.txt
    # covers monthly plan refunds directly). The second is deliberately
    # something NONE of your three documents mention at all -- this is
    # the real test of whether SYSTEM_PROMPT's groundedness instruction is
    # actually working: does the model correctly say it doesn't know,
    # or does it hallucinate a plausible-sounding but made-up answer?

    for question in test_questions:
        print(f"\n=== Question: {question!r} ===")
        answer = answer_question(client, collection, question)
        print(answer)
        # This is the moment everything built across ingest.py, store.py,
        # and this file comes together into one real behavior: a question
        # goes in, and a grounded (or honestly-uncertain) answer comes out.