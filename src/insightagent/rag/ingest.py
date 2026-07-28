"""
Document ingestion and chunking for the RAG pipeline.

Loads raw text documents and splits them into overlapping chunks small
enough to embed and retrieve individually, while preserving enough context
to be useful on their own.
"""

from pathlib import Path

RAW_DOCS_PATH = Path(__file__).resolve().parents[3] / "data" / "raw"


def load_documents(raw_dir: Path) -> list[dict]:
    """
    Load every .txt file in raw_dir into memory.

    Args:
        raw_dir: directory containing raw .txt documents.

    Returns:
        A list of dicts, one per file, each shaped like:
            {"source": "refund_policy.txt", "text": "<full file contents>"}
    """
    documents = []
    # This will end up holding one dictionary per file we successfully load.
    # We build it up incrementally inside the loop below, then return it
    # at the end -- a very common pattern: start with an empty container,
    # fill it in a loop, return it.

    for file_path in raw_dir.glob("*.txt"):
        # raw_dir is a pathlib.Path object (not a plain string) -- that's
        # what gives it the .glob() method. Path objects represent a
        # filesystem location and come with built-in methods for exploring
        # and manipulating paths, which is why the whole project uses
        # pathlib instead of raw strings for file paths.
        #
        # .glob("*.txt") searches inside raw_dir (non-recursively -- it
        # will NOT look inside subfolders) and returns every entry whose
        # name matches the pattern "*.txt". The asterisk is a wildcard
        # meaning "any characters" -- so it matches "pricing.txt",
        # "refund_policy.txt", "anything_at_all.txt", but would skip a
        # file named "notes.md" or a subfolder called "archive".
        #
        # This is a generator, not a list -- meaning it produces file
        # paths one at a time as the for-loop asks for them, rather than
        # finding all of them upfront. For 3 small files this distinction
        # doesn't matter in practice, but it's why you can't do something
        # like len(raw_dir.glob("*.txt")) directly -- you'd need to wrap
        # it in list() first if you needed a count.
        #
        # Each individual file_path this loop produces is itself a Path
        # object pointing at one specific file, e.g. a Path representing
        # ".../data/raw/pricing.txt".

        with open(file_path, encoding="utf-8") as f:
            # open() is Python's built-in function for accessing a file on
            # disk. Passing it a Path object (file_path) works directly --
            # you don't need to convert it to a string first.
            #
            # encoding="utf-8" tells Python explicitly how to interpret the
            # raw bytes in the file as text characters. We're being
            # explicit here for the same reason as in the router's
            # load_dataset: without specifying it, Python falls back to a
            # platform-dependent default encoding, which can differ between
            # your machine and someone else's (or between your machine and
            # a server), occasionally causing files to be misread or
            # causing errors on certain characters. Being explicit makes
            # behavior identical everywhere this code runs.
            #
            # The `with` statement opens the file and guarantees it gets
            # closed automatically afterward, even if an error happens
            # while reading it -- this is the standard, safe way to work
            # with files in Python rather than calling open()/close()
            # manually and risking forgetting the close() call.
            #
            # `as f` gives us a name, f, to refer to the open file object
            # for the duration of the indented block underneath.

            text = f.read()
            # .read() consumes the entire file and returns its full
            # contents as one single string, with no processing or
            # splitting applied. For files this small (a few hundred
            # words), reading the whole thing into memory at once is
            # completely fine -- this would become a bad idea for
            # multi-gigabyte files, but that's not a concern here.

        documents.append({
            "source": file_path.name,
            # file_path is the FULL path (e.g. everything from your
            # project root down to the file). .name is a Path attribute
            # that strips all of that away and gives you just the final
            # filename component, e.g. "pricing.txt". We store just the
            # filename, not the full path, because that's the clean,
            # readable citation we'll eventually show the user (e.g.
            # "according to pricing.txt") -- nobody needs to see your
            # local machine's full folder structure in an answer.

            "text": text,
            # The full raw file contents we just read above, stored
            # unmodified. Chunking happens as a separate step later
            # (chunk_text) -- this function's only job is loading, not
            # processing.
        })
        # dict.append() isn't a real thing -- to be precise, this is
        # documents.append(...), adding one new dictionary to the
        # `documents` list we created before the loop. After the loop
        # finishes, `documents` will contain one dict per .txt file found.

    return documents
    # Hand back the complete list of {"source": ..., "text": ...} dicts,
    # one per file that existed in raw_dir. If raw_dir had zero .txt files
    # in it, this would correctly return an empty list rather than error --
    # worth knowing, since a silent empty list can be a confusing bug if
    # you ever point this at the wrong folder by mistake.


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 30) -> list[str]:
    """
    Split a single document's text into overlapping word-count-based chunks.

    Args:
        text: the full text of one document.
        chunk_size: target number of words per chunk.
        overlap: number of words repeated at the start of each chunk from
            the end of the previous one.

    Returns:
        A list of chunk strings.
    """
    words = text.split()
    # str.split() with no arguments splits on any whitespace (spaces,
    # tabs, newlines) and automatically collapses consecutive whitespace,
    # so you don't get empty "words" from things like double spaces or
    # blank lines between paragraphs. The result is a plain list of word
    # strings, e.g. "Refund and Cancellation Policy" becomes
    # ["Refund", "and", "Cancellation", "Policy"]. We're deliberately
    # working at the word level rather than the character level, because
    # "chunk_size=200" meaning 200 words is a far more intuitive, humanly
    # meaningful unit than 200 raw characters would be.

    step = chunk_size - overlap
    # This is the actual number of NEW words we advance by for each
    # successive chunk. Here's the reasoning spelled out: if chunk_size is
    # 200 and overlap is 30, we want each new chunk to repeat the last 30
    # words of the previous chunk before introducing new content -- so we
    # only move our starting point forward by 200 - 30 = 170 words each
    # time, not the full 200. If we advanced by the full chunk_size
    # instead, consecutive chunks would share zero words -- there'd be no
    # overlap at all, defeating the purpose of having an overlap parameter.
    #
    # Worth noticing why this variable has to be strictly positive:
    # if overlap were ever >= chunk_size, step would be zero or negative,
    # meaning `start` (below) would never move forward -- the loop would
    # run forever, repeatedly producing the exact same chunk. This
    # function doesn't defend against that case, which is a reasonable
    # thing to flag as a known limitation for now rather than over-engineer
    # before you've even seen it cause a problem.

    chunks = []
    # Will hold the final list of chunk strings we build up in the loop
    # below, one chunk per iteration.

    start = 0
    # The index into `words` where the CURRENT chunk begins. This is what
    # actually changes on each loop iteration -- everything else
    # (chunk_size, step) stays fixed for the whole function call.

    while start < len(words):
        # Keep producing chunks as long as our starting point hasn't
        # walked past the end of the document yet. Once `start` reaches or
        # exceeds len(words), there's no more text left to form a new
        # chunk from, so the loop stops.

        end = start + chunk_size
        # The index where this particular chunk should stop. Note this
        # can legitimately go past len(words) on the final chunk -- that's
        # fine and handled automatically by the next line.

        chunk_words = words[start:end]
        # Python list slicing (words[start:end]) never raises an error
        # even if `end` is larger than the list's actual length -- it just
        # returns everything available up to the end of the list. That
        # means the very last chunk of a document will naturally come out
        # shorter than chunk_size words, which is expected and fine; we
        # don't need special-case handling for "the last chunk."

        chunks.append(" ".join(chunk_words))
        # " ".join(list_of_words) is the reverse of .split() -- it glues
        # the words back together into one string, with a single space
        # between each word. This reconstructs a readable text chunk from
        # our slice of the word list.

        start += step
        # Advance the starting point for the NEXT chunk by `step` words
        # (chunk_size - overlap), which is what creates the overlapping
        # window effect: the next chunk will start `overlap` words before
        # where this chunk ended, re-including that tail portion of text.

    return chunks
    # A list of overlapping text chunks, each roughly chunk_size words
    # long (except possibly the last one, which may be shorter), ready to
    # be embedded individually in the next stage of the pipeline.

def chunk_documents(documents: list[dict], chunk_size: int = 200, overlap: int = 30) -> list[dict]:
    """
    Chunk every document in a list, tracking which source file and chunk
    index each chunk came from.

    Args:
        documents: output of load_documents().
        chunk_size: passed through to chunk_text().
        overlap: passed through to chunk_text().

    Returns:
        A list of dicts, one per chunk, each shaped like:
            {"source": "refund_policy.txt", "chunk_id": 0, "text": "<chunk text>"}
    """
    all_chunks = []
    # This is the FLAT final result -- a single list containing every
    # chunk from every document, all mixed together. We're deliberately
    # not keeping a nested structure like "chunks grouped by document,"
    # because the next stage (embedding + storing in the vector database)
    # wants one flat list of independent chunks to work through -- it
    # doesn't care which document a chunk came from at that stage, it just
    # embeds each chunk individually. The "source" and "chunk_id" fields
    # we attach below are what let us trace a chunk back to its origin
    # LATER, when we need to cite it in an answer.

    for document in documents:
        # documents is the list of {"source": ..., "text": ...} dicts that
        # load_documents() produced -- one dict per file. We process them
        # one at a time.

        chunks = chunk_text(document["text"], chunk_size, overlap)
        # Call the function you just wrote, passing in ONLY this
        # document's raw text (not the whole dict). This returns a plain
        # list of chunk strings for this one document -- no source
        # information attached yet, since chunk_text() doesn't know or
        # care which file the text came from; that's this function's job
        # to attach afterward.

        for chunk_id, chunk in enumerate(chunks):
            # enumerate() walks through a list while also giving you a
            # running count alongside each item, starting at 0 by default.
            # So the first iteration gives you (0, chunks[0]), the second
            # gives you (1, chunks[1]), and so on. We want this index
            # specifically because it becomes the chunk_id -- "this was
            # the 3rd chunk extracted from this particular document" --
            # which is exactly the citation format described in the
            # docstring ("refund_policy.txt, chunk 2").

            all_chunks.append({
                "source": document["source"],
                # Carried straight over from the parent document dict --
                # every chunk that came from, say, "pricing.txt" gets that
                # same source value, so you can always trace a chunk back
                # to which file it originated from.

                "chunk_id": chunk_id,
                # The position of this chunk within ITS OWN document only
                # (not a global count across all documents combined) --
                # chunk_id resets back to 0 at the start of every new
                # document, since enumerate() restarts fresh each time the
                # outer loop moves to a new document's chunk list.

                "text": chunk,
                # The actual chunk text itself, exactly as chunk_text()
                # produced it.
            })

    return all_chunks
    # One flat list combining every chunk from every document, each
    # tagged with enough metadata (source + chunk_id) to trace it back to
    # exactly where it came from -- ready to be embedded in the next step.


if __name__ == "__main__":
    # Same pattern as the router's classifier.py -- this block only runs
    # when you execute this file directly with
    # `python src/insightagent/rag/ingest.py`, not when this module gets
    # imported elsewhere later (e.g. when the vector-store step imports
    # load_documents and chunk_documents from this file).

    documents = load_documents(RAW_DOCS_PATH)
    # Reads all 3 .txt files from data/raw/ into memory as
    # {"source": ..., "text": ...} dicts.

    print(f"Loaded {len(documents)} documents.")
    # Quick sanity check -- this should print 3. If it prints 0, the most
    # likely cause is RAW_DOCS_PATH not pointing where you expect; you
    # could temporarily add `print(RAW_DOCS_PATH)` above this line to
    # confirm the actual path being used.

    chunks = chunk_documents(documents)
    # Runs every document through chunk_text() and tags each resulting
    # chunk with its source filename and chunk_id, using the default
    # chunk_size=200 and overlap=30 from the function signature.

    print(f"Produced {len(chunks)} chunks total.")
    # With 3 short documents (a few hundred words each) and chunk_size=200,
    # expect somewhere around 4-8 chunks total -- if you see something
    # wildly different (like 1 or 100), that's worth investigating before
    # moving on to embeddings.

    print("\n--- First chunk ---")
    print(chunks[0])
    # Prints the whole dict, e.g.
    # {'source': 'pricing.txt', 'chunk_id': 0, 'text': 'Pricing and Plans...'}
    # Look at the "text" value specifically: does it read as a coherent
    # chunk of reasonable length, or does something look off (cut off
    # mid-sentence in a weird spot, way too short, etc.)?

    print("\n--- Second chunk ---")
    print(chunks[1])
    # Comparing chunk 0 and chunk 1 from the SAME source document is the
    # most useful check here -- you should be able to see the overlap
    # with your own eyes: the last ~30 words of chunk 0's text should
    # reappear at the start of chunk 1's text (assuming they came from the
    # same source file and chunk_id 0/1 are consecutive).
