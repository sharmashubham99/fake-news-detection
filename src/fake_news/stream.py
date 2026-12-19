"""Online learning demo: the Passive Aggressive Classifier learns from articles in mini-batches.

This is why PAC suits news streams. It updates on each batch with `partial_fit`, keeps
no training data in memory, and the hashing vectoriser needs no vocabulary refit.

    python -m fake_news.stream --batch 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from .data import DATA_PATH, load_news
from .models import SEED, passive_aggressive, streaming_vectorizer

ROOT = Path(__file__).resolve().parents[2]


def simulate(batch: int, data: Path = DATA_PATH) -> list[tuple[int, float]]:
    df = load_news(data).sample(frac=1.0, random_state=SEED)
    stream, holdout = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    vec = streaming_vectorizer()
    X_hold = vec.transform(holdout["document"])
    clf = passive_aggressive()
    classes = sorted(df["label"].unique())

    curve, seen = [], 0
    for start in range(0, len(stream), batch):
        chunk = stream.iloc[start : start + batch]
        clf.partial_fit(vec.transform(chunk["document"]), chunk["label"], classes=classes)
        seen += len(chunk)
        acc = accuracy_score(holdout["label"], clf.predict(X_hold))
        curve.append((seen, acc))
        print(f"  seen {seen:>5} articles  holdout accuracy {acc:.4f}")
    return curve


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=200)
    a = p.parse_args()
    curve = simulate(a.batch)
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    xs, ys = zip(*curve)
    plt.figure(figsize=(8, 4))
    plt.plot(xs, ys, marker="o", ms=3)
    plt.xlabel("articles seen")
    plt.ylabel("holdout accuracy")
    plt.title("Passive Aggressive Classifier learning online")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "online_learning.png", dpi=120)
    print(f"Final accuracy {ys[-1]:.4f}. Curve saved to reports/figures/online_learning.png")


if __name__ == "__main__":
    main()
