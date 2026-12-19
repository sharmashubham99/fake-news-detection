"""Load and lightly clean the news dataset."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "news.csv.gz"

_WS = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Collapse whitespace and lowercase. Stop-word removal happens in the vectoriser."""
    return _WS.sub(" ", str(text)).strip().lower()


def build_document(title: str, text: str) -> str:
    """Title + body. The headline carries a lot of signal, so it is prepended."""
    return normalise(f"{title} . {text}")


def load_news(path: str | Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["title", "text", "label"])
    df = df.dropna(subset=["text", "label"])
    df["title"] = df["title"].fillna("")
    df = df[df["text"].str.strip().str.len() > 0]
    df = df.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)
    df["document"] = [build_document(t, x) for t, x in zip(df["title"], df["text"])]
    df["label"] = df["label"].str.upper()
    return df
