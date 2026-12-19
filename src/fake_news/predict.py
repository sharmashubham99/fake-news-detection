"""Classify an article from the command line.

    python -m fake_news.predict --title "Headline" --text "Body..."
    python -m fake_news.predict --file article.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from .data import build_document

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "pac_tfidf.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run `python -m fake_news.train` first.")
    return joblib.load(MODEL_PATH)


def classify(title: str, text: str, model=None) -> tuple[str, float]:
    """Return (label, margin). The margin is the signed distance from the decision boundary."""
    model = model or load_model()
    doc = build_document(title, text)
    label = model.predict([doc])[0]
    margin = float(model.decision_function([doc])[0])
    return label, margin


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--title", default="")
    p.add_argument("--text")
    p.add_argument("--file", type=Path)
    a = p.parse_args()
    text = a.file.read_text(encoding="utf-8") if a.file else (a.text or "")
    if not text and not a.title:
        p.error("give --text, --file or --title")
    label, margin = classify(a.title, text)
    print(f"{label}  (margin {margin:+.3f}; further from 0 means more confident)")


if __name__ == "__main__":
    main()
