"""TF-IDF pipelines: Passive Aggressive Classifier plus three reference models."""

from __future__ import annotations

from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 7


def passive_aggressive(C: float = 0.5, max_iter: int = 50):
    """Passive Aggressive Classifier (PA-I, hinge loss).

    scikit-learn 1.8 deprecated `PassiveAggressiveClassifier` in favour of the identical
    SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=C). Use whichever exists.
    """
    try:
        from sklearn.linear_model import PassiveAggressiveClassifier

        return PassiveAggressiveClassifier(C=C, max_iter=max_iter, random_state=SEED)
    except ImportError:
        return SGDClassifier(
            loss="hinge", penalty=None, learning_rate="pa1", eta0=C, max_iter=max_iter, random_state=SEED
        )


def tfidf() -> TfidfVectorizer:
    # max_df drops words that appear in most articles; they carry no class signal.
    return TfidfVectorizer(stop_words="english", max_df=0.7, min_df=2, ngram_range=(1, 2), sublinear_tf=True)


CLASSIFIERS = {
    "Passive Aggressive": lambda: passive_aggressive(),
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, C=10),
    "Linear SVM": lambda: LinearSVC(C=1.0),
    "Multinomial NB": lambda: MultinomialNB(alpha=0.05),
}


def build_pipeline(name: str = "Passive Aggressive") -> Pipeline:
    return Pipeline([("tfidf", tfidf()), ("clf", CLASSIFIERS[name]())])


def streaming_vectorizer() -> HashingVectorizer:
    """Stateless vectoriser for online learning: no vocabulary to refit as new articles arrive."""
    return HashingVectorizer(stop_words="english", n_features=2**20, ngram_range=(1, 2), alternate_sign=False, norm="l2")
