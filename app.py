"""Streamlit demo: paste an article, get REAL or FAKE plus the words that drove the decision.

    streamlit run app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from fake_news.data import build_document  # noqa: E402
from fake_news.predict import load_model  # noqa: E402

st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("Fake News Detector")
st.caption("TF-IDF + Passive Aggressive Classifier, trained on 6,335 labelled political news articles (2015–2016).")


@st.cache_resource
def model():
    return load_model()


try:
    pipe = model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

title = st.text_input("Headline", "Pope Francis endorses Donald Trump for president, shocking the world")
text = st.text_area("Article text", "In a statement released by the Vatican, Pope Francis broke with tradition ...", height=200)

if st.button("Check", type="primary"):
    doc = build_document(title, text)
    label = pipe.predict([doc])[0]
    margin = float(pipe.decision_function([doc])[0])
    (st.error if label == "FAKE" else st.success)(f"Prediction: **{label}**  (margin {margin:+.2f})")

    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([doc])
    contrib = x.multiply(clf.coef_[0]).tocsr()
    idx = contrib.indices
    if len(idx):
        vocab = vec.get_feature_names_out()
        df = pd.DataFrame({"term": vocab[idx], "weight": contrib.data})
        df["pushes towards"] = np.where(df["weight"] > 0, clf.classes_[1], clf.classes_[0])
        df = df.reindex(df["weight"].abs().sort_values(ascending=False).index).head(12)
        st.subheader("Terms that mattered most")
        st.dataframe(df, hide_index=True, width="stretch")

    st.info("This is a text-pattern classifier, not a fact checker. It learned the style of 2016 US political news.")

results = Path(__file__).parent / "reports" / "results.csv"
if results.exists():
    st.divider()
    st.subheader("Model comparison")
    st.dataframe(pd.read_csv(results), hide_index=True, width="stretch")
