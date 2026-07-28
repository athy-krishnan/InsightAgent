"""
Query router classifier.

Predicts whether a query is a simple_lookup, research_task, or action_request,
so the agent can pick the cheapest adequate path instead of always running
the full agent loop.

Run directly from the project root:
    python src/insightagent/router/classifier.py
"""

import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer  # converts raw text into TF-IDF numeric vectors
from sklearn.linear_model import LogisticRegression           # the classification model itself
from sklearn.pipeline import Pipeline                          # chains vectorizer + model into one callable object
from sklearn.model_selection import StratifiedKFold, cross_val_predict
# StratifiedKFold: splits data into k folds while preserving class proportions in each fold
# cross_val_predict: trains/tests across all folds automatically, returns out-of-fold predictions

from sklearn.metrics import classification_report, confusion_matrix
# classification_report: precision/recall/f1 per class
# confusion_matrix: grid showing what got predicted vs. what was actually true

import joblib  # saves and loads the trained pipeline to/from a file on disk


# Path to the labeled data, relative to the project root.
DATA_PATH = Path(__file__).resolve().parents[3] / "data" / "raw" / "router_training_data.csv"
MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "router_classifier.joblib"


def load_dataset(csv_path: Path) -> tuple[list[str], list[str]]:
    """
    ... (keep the existing docstring above this)
    """
    texts = []          # will hold every query string, in order
    labels = []         # will hold the matching label for each query, same order as texts

    with open(csv_path, newline="", encoding="utf-8") as f:  # open the CSV file for reading
        reader = csv.DictReader(f)      # reads each row as a dict, using the header row ("query", "label") as keys
        for row in reader:              # loop over every data row in the file
            texts.append(row["query"])  # pull the "query" column value for this row
            labels.append(row["label"]) # pull the "label" column value for this row

    return texts, labels  # hand back both lists as a tuple, same length, same order




def build_pipeline():
    """
    ...
    """
    # STEP 1 — Configure the text vectorizer
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        # Controls what counts as one "token" before counting words.
        # (1, 2) means: extract every single word (unigram) AND every pair
        # of consecutive words (bigram). E.g. "save this conversation" becomes:
        #   unigrams: "save", "this", "conversation"
        #   bigrams:  "save this", "this conversation"
        # Bigrams capture phrase-level signal single words miss -- "save this"
        # is a much stronger action_request signal than "save" alone.
        # We stop at 2 (not 3+) because with only 62 training rows, longer
        # phrases tend to appear in just one example each, which the model
        # can't generalize from -- it just adds noise.

        min_df=1,
        # "Document frequency" = how many rows (documents) a word appears in
        # at least once. min_df sets the minimum required for a word to be
        # kept in the vocabulary at all -- words appearing in fewer rows than
        # this get dropped before any weighting happens.
        # min_df=1 means "keep a word even if it appears in only 1 row" --
        # this is the least restrictive setting. With a dataset this small,
        # even a word that shows up once might be a genuine, useful signal,
        # so we don't want to risk throwing it away.

        lowercase=True,
        # Converts all text to lowercase before tokenizing, so "Save",
        # "SAVE", and "save" are all treated as the exact same word.
        # Capitalization is almost always incidental (where in a sentence a
        # word falls, whether it starts a sentence) rather than meaningful
        # signal for this task, so normalizing it away reduces the
        # vocabulary size without losing anything useful.
    )
    # NOTE: deliberately NOT passing stop_words="english".
    # "Stop words" are common filler words (the, is, what, how, can) that
    # a lot of NLP pipelines strip out because they're usually noise.
    # Here they're not noise -- "what"/"how" are the actual pattern behind
    # simple_lookup queries, and "compare"/"summarize" behind research_task.
    # Filtering them out would erase the exact signal the model needs.

    # STEP 2 — Configure the classifier
    classifier = LogisticRegression(
        max_iter=1000,
        # Logistic Regression is trained by an iterative optimizer: it makes
        # a guess at the weights, measures the error, adjusts the weights
        # slightly, and repeats -- each repeat is one "iteration." If it
        # runs out of iterations before the weights stop meaningfully
        # changing (before it "converges"), sklearn raises a
        # ConvergenceWarning and the resulting weights may be unreliable.
        # TF-IDF output is high-dimensional and sparse (thousands of
        # mostly-zero columns), which typically needs more than the
        # default 100 iterations to fully converge -- 1000 is a safe margin.

        class_weight="balanced",
        # By default, every training row contributes equally to the loss
        # the model is trying to minimize. If one class has noticeably
        # fewer examples, the model can get away with mostly ignoring it
        # and still score well overall. "balanced" automatically reweights
        # each class's contribution inversely to how many examples it has,
        # so the smaller class (19 action_request rows, vs. 21-22 for the
        # other two) still gets proportional influence during training.
    )

    # STEP 3 — Chain them into a single pipeline
    pipeline = Pipeline([
        ("tfidf", vectorizer),   # step A: raw text string -> TF-IDF numeric vector
        ("clf", classifier),     # step B: numeric vector -> predicted class label
    ])
    # Wrapping both steps in one Pipeline means calling .fit(texts, labels)
    # or .predict(texts) on the pipeline runs both steps in sequence
    # automatically -- you never have to manually vectorize text yourself
    # before predicting.

    # STEP 4 — Return the (still untrained) pipeline
    return pipeline


def evaluate_with_cross_validation(pipeline, texts: list[str], labels: list[str], n_splits: int = 5) -> None:
    """
      Evaluate the pipeline using stratified k-fold cross-validation and print
    a classification report + confusion matrix.

    They exist only to generate honest predictions and then get discarded. The report is answering the question 
    "if I train this exact pipeline configuration (TF-IDF settings + LogisticRegression settings) on data like this, how well should I expect it to generalize?" 
    — it's evaluating the recipe, not producing a usable model.
    """
    # STEP 1 — Build the fold splitter
    splitter = StratifiedKFold(
        n_splits=n_splits,
        # How many folds to divide the data into. 5 is the standard default --
        # each fold holds out ~20% of the data as a test set in its turn,
        # while training on the other 80%.

        shuffle=True,
        # Randomizes the row order before splitting into folds. Without this,
        # the data gets split in whatever order it happens to sit in the CSV --
        # if your file happened to have all the action_request rows grouped
        # together at the bottom (it doesn't here, but in general), some folds
        # could end up wildly unrepresentative. Shuffling avoids that risk.

        random_state=42,
        # Fixes the "randomness" so shuffle=True produces the exact same folds
        # every time you rerun this function. Without a fixed random_state,
        # you'd get a slightly different result on every run, making it hard
        # to tell if a change you made actually improved anything or if you
        # just got a luckier/unluckier shuffle.
    )
    # NOTE: "Stratified" (as opposed to a plain KFold) means each fold is
    # built to preserve the same class proportions as the full dataset --
    # if your data is roughly 34% simple_lookup / 35% research_task /
    # 31% action_request overall, each individual fold will be too. A plain
    # random split could accidentally put very few examples of one class
    # into a fold, making that fold's score noisy for reasons unrelated to
    # the model itself.

    # STEP 2 — Get out-of-fold predictions
    predictions = cross_val_predict(
        pipeline,
        texts,
        labels,
        cv=splitter,
    )
    # What happens internally: for each of the 5 folds, sklearn trains a
    # completely FRESH copy of your pipeline on the other 4 folds (80% of
    # the data), then predicts on the held-out fold (the 20% it never saw).
    # It repeats this 5 times, rotating which fold is held out, then
    # stitches all the predictions back together in the ORIGINAL row order.
    # End result: every single row gets exactly one prediction, made by a
    # model version that never trained on that row -- which is exactly what
    # you want to honestly estimate real-world performance.

    # STEP 3 — Report per-class performance
    print("Classification Report:")
    print(classification_report(labels, predictions))
    # For each class, this prints:
    #   precision -- of everything the model LABELED as this class, what
    #                fraction was actually correct?
    #   recall    -- of everything that TRULY IS this class, what fraction
    #                did the model correctly catch?
    #   f1-score  -- a single number combining precision and recall (their
    #                harmonic mean), useful for comparing classes at a glance
    #   support   -- how many true examples of this class existed in the data

    # STEP 4 — Report the confusion matrix
    print("Label order:", sorted(set(labels)))
    # confusion_matrix's output below is just a grid of raw numbers with no
    # labels attached -- it orders classes alphabetically by default, so
    # printing this line first tells you which row/column index corresponds
    # to which actual class name.

    print("Confusion Matrix:")
    print(confusion_matrix(labels, predictions))
    # Reading this grid: row i = the TRUE class, column j = the PREDICTED
    # class. A perfect classifier would have all its numbers on the
    # diagonal (true label == predicted label every time). Off-diagonal
    # numbers show you exactly which classes get confused with which --
    # e.g. a number in the "true=research_task, predicted=action_request"
    # cell tells you the model is mixing those two up, which is far more
    # useful to know than just an overall accuracy percentage.

def train_final_model(pipeline, texts: list[str], labels: list[str]):
    """
    ...    Fit the pipeline on the full dataset (no held-out data) for actual use.
    """
    pipeline.fit(texts, labels)
    # .fit() runs both pipeline steps in sequence, using ALL of texts/labels --
    # no held-out data this time, unlike cross-validation.
    #   1. The "tfidf" step learns the vocabulary from these texts (which
    #      words/phrases exist, how rare each one is) and converts every
    #      query into its TF-IDF numeric vector.
    #   2. The "clf" step (LogisticRegression) then learns the actual
    #      weights -- how much each word/phrase pushes toward each class --
    #      by looking at those vectors alongside the true labels.
    # After this call, `pipeline` is no longer an empty shell -- it's a
    # real, usable model that remembers everything it learned.

    return pipeline
    # Returning it explicitly (even though .fit() modifies the pipeline
    # object in place) makes the function's intent clear at the call site:
    # `model = train_final_model(pipeline, texts, labels)` reads as "give me
    # back a trained model," rather than relying on the caller knowing that
    # the input object was silently mutated.


def save_model(pipeline, path: Path) -> None:
    """
    Persist a trained pipeline to disk.

    Args:
        pipeline: a trained sklearn Pipeline (already fit on data).
        path: file path to save it to, e.g. MODEL_PATH.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # path.parent is the "models" folder that MODEL_PATH points into.
    # mkdir creates it if it doesn't exist yet -- parents=True means it'll
    # also create any missing folders above it (not needed here since
    # "models" already exists, but it's a safe habit for any path you
    # haven't verified exists). exist_ok=True means "don't raise an error
    # if the folder is already there" -- without it, rerunning this
    # function a second time would crash.

    joblib.dump(pipeline, path)
    # Serializes the ENTIRE trained pipeline object -- both the fitted
    # TfidfVectorizer (which remembers its learned vocabulary) and the
    # fitted LogisticRegression (which remembers its learned weights) --
    # into a single file on disk at `path`. joblib is preferred over
    # Python's built-in pickle for objects like this because sklearn
    # models often contain large numpy arrays internally, which joblib
    # stores more efficiently.


def load_model(path: Path):
    """
    Load a previously trained pipeline from disk.

    Args:
        path: file path to load from, e.g. MODEL_PATH.

    Returns:
        The trained sklearn Pipeline, ready to call .predict() on.
    """
    return joblib.load(path)
    # Reconstructs the exact same trained pipeline object that was saved --
    # vocabulary, weights, everything -- with no retraining needed. This is
    # what the actual production code (the router, later, when it's
    # deciding where to send a live query) will call, instead of
    # retraining a model from scratch on every request.

def predict(pipeline, query: str) -> str:
    """
    Predict the route for a single query string.

    Args:
        pipeline: a trained sklearn Pipeline.
        query: a single query string (not a list).

    Returns:
        The predicted label as a string, e.g. "simple_lookup".
    """
    prediction = pipeline.predict([query])
    # sklearn pipelines/models are built to work on BATCHES of documents at
    # once (that's why every function so far has passed in a *list* of
    # texts, not one string) -- it's both an API convention and a
    # performance thing, since vectorized batch operations are much faster
    # than looping one at a time. So even though you only have one query
    # here, it has to go in wrapped in a list: `[query]`, not `query`.
    # .predict() then returns a list/array of predictions, matching the
    # length of what you passed in -- here, a list of exactly one label.

    return prediction[0]
    # Pull out that single prediction from the one-element array/list.
    # Without this, the function would return something like
    # numpy.array(['simple_lookup']) instead of the plain string
    # 'simple_lookup' the docstring promises.

if __name__ == "__main__":
    # This block only runs when you execute this file directly
    # (`python src/insightagent/router/classifier.py`) -- it does NOT run
    # if this file gets imported elsewhere later (e.g. from the agent
    # code), which is exactly what you want: training shouldn't happen
    # every time the module is imported, only when you deliberately ask
    # for it.

    texts, labels = load_dataset(DATA_PATH)
    # Read all 62 (query, label) pairs from the CSV into two parallel lists.

    print(f"Loaded {len(texts)} examples.")
    # A quick sanity print -- if this doesn't say 62, something's off with
    # the CSV or the path before you even get to the modeling part.

    print("\n--- Cross-validation results ---")
    cv_pipeline = build_pipeline()
    # A fresh, untrained pipeline, used ONLY for evaluation.
    evaluate_with_cross_validation(cv_pipeline, texts, labels)
    # Prints the classification report + confusion matrix, so you can see
    # how well this pipeline configuration is likely to generalize BEFORE
    # committing to it as your real model.

    print("\n--- Training final model on all data ---")
    final_pipeline = build_pipeline()
    # A SECOND fresh, untrained pipeline -- deliberately not reusing
    # cv_pipeline. cross_val_predict only trains temporary internal copies,
    # so cv_pipeline itself was never actually fit; starting from a brand
    # new one here just makes that explicit and avoids any doubt.
    final_pipeline = train_final_model(final_pipeline, texts, labels)
    # NOW it's trained on all 62 examples, no held-out data.

    save_model(final_pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    print("\n--- Sanity check on new, unseen queries ---")
    sample_queries = [
        "How do I update my billing address?",
        "Can you dig into why our support tickets spiked last month?",
        "Save today's meeting notes as a file",
    ]
    # These are queries you're making up yourself, NOT copied from the
    # training CSV -- the whole point is to check whether the model
    # generalizes to phrasing it has never seen, which is the only kind of
    # check that tells you anything about real-world behavior.

    for query in sample_queries:
        predicted_label = predict(final_pipeline, query)
        print(f"{query!r} -> {predicted_label}")
        # !r in the f-string prints the query with quotes around it
        # (using repr()), which just makes the output easier to scan.
