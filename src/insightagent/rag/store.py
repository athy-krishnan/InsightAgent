"""
Vector store for the RAG pipeline, backed by Chroma.

Embeds document chunks and stores them persistently on disk, so they can
be searched later without re-embedding every time this runs.
"""

from pathlib import Path

import chromadb
# The vector database client library. This single import gives you access
# to everything: creating a persistent client, creating/opening
# collections, adding documents, and querying them.

from insightagent.rag.ingest import load_documents, chunk_documents, RAW_DOCS_PATH
# Reusing the exact functions you already wrote and tested in ingest.py,
# rather than duplicating ingestion/chunking logic in this file. This only
# works now because of the pip install -e . step above -- Python can
# resolve "insightagent.rag.ingest" as a real importable module path,
# tracing through src/insightagent/rag/ingest.py.

PERSIST_DIR = Path(__file__).resolve().parents[3] / "data" / "processed" / "chroma"
COLLECTION_NAME = "insightagent_docs"


def get_collection(persist_dir: Path, collection_name: str):
    """
    Create (or open, if it already exists) a persistent Chroma collection.

    Args:
        persist_dir: folder on disk where Chroma stores its data.
        collection_name: name of the collection to create/open.

    Returns:
        A Chroma Collection object, ready to .add() to or .query().
    """
    client = chromadb.PersistentClient(path=str(persist_dir))
    # A "client" is your entry point into Chroma as a whole -- it's what
    # manages reading/writing to disk and keeping track of collections.
    # PersistentClient specifically means "save everything to disk at this
    # path so it survives between runs," as opposed to chromadb.Client()
    # (no "Persistent"), which keeps everything in memory only and loses
    # it all the moment the Python process exits -- fine for a quick
    # throwaway experiment, wrong for anything you want to reuse.
    #
    # str(persist_dir) converts the Path object into a plain string,
    # because Chroma's API expects a string path, not a pathlib.Path --
    # this is a small but real inconsistency between libraries you'll run
    # into a lot: not every library accepts Path objects directly the way
    # Python's own open() does.

    collection = client.get_or_create_collection(name=collection_name)
    # This single method call handles BOTH cases you care about:
    #   - First time ever running this: no collection named
    #     "insightagent_docs" exists yet on disk, so Chroma creates a
    #     brand new, empty one.
    #   - Every subsequent run: the collection already exists from last
    #     time (with your chunks already embedded and stored inside it),
    #     so Chroma just opens and returns the existing one, untouched.
    # This is deliberately different from client.create_collection(),
    # which would raise an error the second time you ran this script,
    # since that method assumes the collection must NOT already exist.
    # It's also different from client.get_collection() alone, which would
    # raise an error the FIRST time, since that method assumes the
    # collection already DOES exist. get_or_create is the one that
    # correctly handles "I don't know or care which case this is."

    return collection
    # Hand back the collection object -- this is what add_chunks() and
    # query_collection() will both operate on.


def add_chunks(collection, chunks: list[dict]) -> None:
    """
    Embed and store a list of chunks in the collection.

    Args:
        collection: a Chroma collection from get_collection().
        chunks: output of chunk_documents() -- a list of
            {"source": ..., "chunk_id": ..., "text": ...} dicts.
    """
    documents = [chunk["text"] for chunk in chunks]
    # A "list comprehension" -- shorthand for looping over `chunks` and
    # pulling out just the "text" value from each dict, building a new
    # plain list of strings. This is equivalent to writing:
    #   documents = []
    #   for chunk in chunks:
    #       documents.append(chunk["text"])
    # but more concise. This list is what Chroma will actually run through
    # the embedding model.

    ids = [f'{chunk["source"]}::{chunk["chunk_id"]}' for chunk in chunks]
    # Chroma requires every entry to have a unique string ID -- think of
    # it like a primary key in a normal database. Using ONLY chunk_id
    # wouldn't be unique, since chunk_id resets to 0 for every new
    # document (pricing.txt's chunk 0 and refund_policy.txt's chunk 0
    # would collide). Combining source and chunk_id with "::" as a
    # separator produces IDs like "pricing.txt::0", "pricing.txt::1",
    # "refund_policy.txt::0" -- each one globally unique across your
    # entire document set. The "::" is an arbitrary but readable choice of
    # separator; it just needs to be something unlikely to appear inside
    # an actual filename.

    metadatas = [
        {"source": chunk["source"], "chunk_id": chunk["chunk_id"]}
        for chunk in chunks
    ]
    # Metadata is extra structured information Chroma stores ALONGSIDE
    # each embedded chunk, without it being part of the text that gets
    # embedded. We're storing source and chunk_id here specifically so
    # that later, when query_collection() gets a search result back, we
    # can say exactly where that chunk came from (e.g. "pricing.txt,
    # chunk 1") for citations -- without this, you'd get back matched
    # text with no way to trace where it originated.

    collection.add(
        documents=documents,
        ids=ids,
        metadatas=metadatas,
    )
    # This is the one call that actually does the embedding + storage
    # work. Chroma takes the `documents` list, runs each string through
    # the collection's embedding function (the local model we discussed)
    # to produce a vector, and stores each vector on disk alongside its
    # matching id and metadata entry -- matched up by LIST POSITION. That
    # means documents[3], ids[3], and metadatas[3] all describe the exact
    # same chunk; this is why it's critical that all three lists were
    # built by looping over `chunks` in the same order, with nothing
    # skipped or reordered in between.


def query_collection(collection, query_text: str, n_results: int = 3) -> list[dict]:
    """
    Search the collection for the chunks most relevant to a query.

    Args:
        collection: a Chroma collection from get_collection().
        query_text: the user's question, as plain text.
        n_results: how many top matches to return.

    Returns:
        A list of dicts, one per matching chunk, each shaped like:
            {"text": ..., "source": ..., "chunk_id": ..., "distance": ...}
        ordered from most to least relevant.
    """
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results,
    )
    # query_texts wants a LIST, even though we're only searching with one
    # query string -- Chroma's API is designed to support BATCHING
    # multiple different queries into a single call (e.g. searching for
    # 5 different questions at once, more efficient than 5 separate
    # calls). We're just using a batch of size 1 here. Internally, Chroma
    # embeds query_text the exact same way it embedded your stored chunks
    # (using the same embedding function), then finds the n_results
    # closest stored vectors to that query vector.
    #
    # The `results` this returns is a dict, but every value inside it is
    # a LIST OF LISTS -- the outer list corresponds to "which query in the
    # batch," and the inner list is "the matches for that one query." So
    # even with only one query, you still need one level of indexing to
    # get to the actual results -- that's what the [0] below is for.

    documents = results["documents"][0]
    # results["documents"] is a list containing one entry per query we
    # sent in (just one, here) -- so results["documents"][0] is "the
    # matched chunk texts for OUR one query," as a plain list of strings,
    # already ordered from closest match to furthest.

    metadatas = results["metadatas"][0]
    # Same shape, but the metadata dict ({"source": ..., "chunk_id": ...})
    # we attached back in add_chunks(), for each corresponding match.

    distances = results["distances"][0]
    # Same shape again -- a numeric distance score for each match,
    # smaller meaning more similar (closer in the embedding space) to the
    # query. This is what "ordered from most to least relevant" actually
    # means under the hood: sorted by ascending distance.

    matches = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        # zip() walks through multiple lists IN PARALLEL, producing one
        # tuple per position across all of them at once: first (documents[0],
        # metadatas[0], distances[0]), then (documents[1], metadatas[1],
        # distances[1]), and so on. This only works correctly because all
        # three lists came out of the SAME query call, in the SAME order --
        # position i in each list always describes the same single match.

        matches.append({
            "text": text,
            "source": metadata["source"],
            "chunk_id": metadata["chunk_id"],
            "distance": distance,
        })
        # Reassembling the three separate parallel values back into one
        # single, self-contained dict per match -- easier to work with
        # than three separate parallel lists once we get to actually using
        # these results (e.g. printing them, or later handing them to the
        # LLM for grounded generation).

    return matches
    # A flat list of match dicts, already in relevance order (closest
    # first), each one fully describing where it came from and how
    # confident the match is.


if __name__ == "__main__":
    # Same pattern as before -- only runs when you execute this file
    # directly (`python src/insightagent/rag/store.py`), not when other
    # code imports functions from this module.

    documents = load_documents(RAW_DOCS_PATH)
    chunks = chunk_documents(documents)
    # Reusing the exact pipeline you already built and verified in
    # ingest.py -- load the 3 .txt files, then split them into the same
    # 6 overlapping chunks you saw printed earlier.

    collection = get_collection(PERSIST_DIR, COLLECTION_NAME)
    # Opens the persistent Chroma collection on disk -- creating it fresh
    # if this is the very first run, or reopening the existing one
    # (already containing embedded chunks from a previous run) otherwise.

    if collection.count() == 0:
        # collection.count() returns how many items are currently stored
        # in the collection. On a brand new collection, this is 0.
        #
        # This check is the fix for the idempotency problem flagged
        # earlier: without it, running this script a SECOND time would
        # call add_chunks() again with the exact same 6 chunk IDs
        # (e.g. "pricing.txt::0") that already exist from the first run --
        # and Chroma raises an error on duplicate IDs rather than silently
        # overwriting them. By only adding when the collection is
        # currently empty, reruns become "safe no-ops" for this step:
        # they skip straight to querying the already-populated collection
        # instead of crashing.
        #
        # This isn't a fully general solution (it doesn't handle "I added
        # 2 new documents to data/raw/ and want just those embedded" --
        # that would need per-chunk existence checks, or deleting and
        # rebuilding the whole collection), but it correctly solves the
        # specific case you'll actually hit while developing: running this
        # same script repeatedly without changing your source documents.

        print(f"Embedding and storing {len(chunks)} chunks...")
        add_chunks(collection, chunks)
        print("Done.")
    else:
        print(f"Collection already has {collection.count()} chunks -- skipping re-embedding.")

    test_queries = [
        "What is the refund policy for annual plans?",
        "How has the onboarding process changed recently?",
        "How much does the Professional plan cost?",
    ]
    # Deliberately phrased differently from the exact wording in the
    # source documents -- e.g. the doc says "prorated refund within the
    # first 30 days," not this exact question. This is the real test of
    # whether embeddings are doing their job: semantic matching despite
    # different wording, not exact keyword overlap (which is what the
    # router's TF-IDF approach relied on instead).

    for query in test_queries:
        print(f"\n=== Query: {query!r} ===")
        results = query_collection(collection, query, n_results=2)
        for rank, match in enumerate(results, start=1):
            # enumerate(results, start=1) numbers matches starting from 1
            # instead of the default 0, purely so the printed output reads
            # naturally as "1st match, 2nd match" instead of "0th, 1st."

            print(f"{rank}. [{match['source']}, chunk {match['chunk_id']}] (distance={match['distance']:.4f})")
            print(f"   {match['text'][:150]}...")
            # match['text'][:150] prints only the first 150 characters of
            # the chunk instead of the whole thing, followed by "..." --
            # just to keep the output scannable rather than dumping full
            # chunk text three times over for three queries.

 