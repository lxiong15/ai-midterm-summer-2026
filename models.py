"""The two sentiment classifiers — one from each "era" of NLP.

Both models answer the same question ("is this movie review positive or
negative?"), but they get there in completely different ways:

  - Classical (pre-Deep-Learning, ch. 1): the text is turned into
    *hand-crafted* features — a bag of word/bigram counts, re-weighted by
    TF-IDF — and a shallow probabilistic or linear classifier is fitted on
    top. The engineer decides what a "feature" is; the model only learns
    weights over those fixed features. Word order beyond bigrams is discarded.

  - Neural (ch. 3): DistilBERT is a pretrained Transformer that has already
    read a very large amount of English text. Instead of hand-crafted counts
    it *learns* its own contextual representation of each token via
    self-attention, so the same word can mean different things in different
    sentences. We fine-tune the whole network end-to-end on our labelled
    reviews.

That contrast — feature engineering vs. learned representations — is the whole
point of the comparison in `midterm.md`.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def build_classical(kind: str = "nb") -> Pipeline:
    """Build the pre-Deep-Learning baseline as a two-step sklearn Pipeline.

    Step 1 — TfidfVectorizer: turns raw review strings into a sparse matrix of
    TF-IDF weights. `ngram_range=(1, 2)` keeps single words *and* adjacent word
    pairs, which is how a bag-of-words model recovers a little bit of word
    order ("not good" is its own feature). `min_df=2` drops terms seen in only
    one document (mostly typos and names), `max_features=50000` caps the
    vocabulary, and `stop_words="english"` removes uninformative filler words.

    Step 2 — the classifier:
      - "nb"     -> MultinomialNB, the classic text-classification workhorse.
                    It assumes features are conditionally independent given the
                    label ("naive"), which is plainly false for language, yet
                    works remarkably well and fits in a fraction of a second.
      - "logreg" -> LogisticRegression, an optional second baseline. It learns
                    one weight per feature by gradient-based optimisation, so
                    it can down-weight correlated terms that fool Naive Bayes.
    """
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
        stop_words="english",
    )

    kind = kind.lower()
    if kind == "nb":
        classifier = MultinomialNB()
    elif kind == "logreg":
        classifier = LogisticRegression(max_iter=1000)
    else:
        raise ValueError(f"Unknown classical model '{kind}'. Choose from: nb, logreg.")

    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def build_neural(model_name: str = "distilbert-base-uncased"):
    """Load pretrained DistilBERT plus its tokenizer, ready for fine-tuning.

    DistilBERT is a 6-layer "distilled" version of BERT: it was trained to
    reproduce BERT's outputs at roughly 40% fewer parameters and ~60% faster
    inference, which is what makes fine-tuning feasible on a laptop GPU.

    `AutoModelForSequenceClassification` takes the pretrained encoder and bolts
    a fresh, randomly-initialised 2-way classification head onto the [CLS]
    token. Fine-tuning then updates *all* the weights — encoder and head — so
    the general-purpose language representation gets specialised for sentiment.

    The warning HuggingFace prints about "newly initialized" classifier weights
    is expected: that head is exactly the part we are about to train.

    Returns (model, tokenizer) — the tokenizer must match the checkpoint, since
    the model only understands that checkpoint's sub-word vocabulary.
    """
    # Imported lazily so the fast classical runs don't pay the (slow)
    # transformers/torch import cost.
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    return model, tokenizer
