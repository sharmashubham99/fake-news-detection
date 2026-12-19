import pandas as pd

from fake_news.data import build_document, load_news
from fake_news.models import CLASSIFIERS, build_pipeline, passive_aggressive, streaming_vectorizer


def test_build_document_joins_and_normalises():
    assert build_document("Big  NEWS", "Body\ntext") == "big news . body text"


def test_dataset_is_balanced_and_clean():
    df = load_news()
    assert set(df["label"]) == {"REAL", "FAKE"}
    assert len(df) > 6000
    assert df["document"].str.len().min() > 0
    share = df["label"].value_counts(normalize=True)
    assert abs(share["REAL"] - share["FAKE"]) < 0.05


def _toy():
    fake = ["shocking secret they dont want you to know", "miracle cure doctors hate this trick",
            "you wont believe what happened share now", "secret plot exposed share before deleted"] * 8
    real = ["senate passed the budget bill on tuesday", "the central bank kept interest rates unchanged",
            "officials said the vote will be held next week", "the minister said talks would continue"] * 8
    return pd.Series(fake + real), ["FAKE"] * len(fake) + ["REAL"] * len(real)


def test_every_pipeline_learns_toy_data():
    X, y = _toy()
    for name in CLASSIFIERS:
        pipe = build_pipeline(name).fit(X, y)
        assert pipe.predict(["secret miracle trick share now"])[0] == "FAKE", name
        assert pipe.predict(["the senate said the bill will be held"])[0] == "REAL", name


def test_online_learning_with_partial_fit():
    X, y = _toy()
    vec, clf = streaming_vectorizer(), passive_aggressive()
    for i in range(0, len(X), 8):
        clf.partial_fit(vec.transform(X[i : i + 8]), y[i : i + 8], classes=["FAKE", "REAL"])
    assert clf.predict(vec.transform(["shocking secret share now"]))[0] == "FAKE"
