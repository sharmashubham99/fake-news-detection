"""Train, cross-validate and compare the classifiers; save the best pipeline.

    python -m fake_news.train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .data import DATA_PATH, load_news
from .models import CLASSIFIERS, SEED, build_pipeline

ROOT = Path(__file__).resolve().parents[2]


def top_terms(pipe, n: int = 20) -> dict[str, list[str]]:
    """Most indicative n-grams for each class, read from the linear model's weights."""
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_[0]
    classes = pipe.named_steps["clf"].classes_
    order = np.argsort(coef)
    return {classes[0]: vocab[order[:n]].tolist(), classes[1]: vocab[order[-n:][::-1]].tolist()}


def run(data: Path, out: Path, cv_folds: int) -> pd.DataFrame:
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = load_news(data)
    print(f"{len(df)} articles, classes: {df['label'].value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["document"], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED
    )
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)

    rows, fitted = [], {}
    for name in CLASSIFIERS:
        cv = cross_val_score(build_pipeline(name), X_train, y_train, cv=skf, scoring="accuracy", n_jobs=-1)
        pipe = build_pipeline(name).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "cv_accuracy_mean": cv.mean(),
                "cv_accuracy_std": cv.std(),
                "test_accuracy": accuracy_score(y_test, pred),
                "precision_fake": precision_score(y_test, pred, pos_label="FAKE"),
                "recall_fake": recall_score(y_test, pred, pos_label="FAKE"),
                "f1_macro": f1_score(y_test, pred, average="macro"),
            }
        )
        fitted[name] = (pipe, pred)
        print(f"  {name:<20} cv={cv.mean():.4f}±{cv.std():.4f}  test={rows[-1]['test_accuracy']:.4f}")

    results = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    results.round(4).to_csv(out / "results.csv", index=False)

    pac, pac_pred = fitted["Passive Aggressive"]
    ConfusionMatrixDisplay.from_predictions(y_test, pac_pred, cmap="Purples")
    plt.title("Passive Aggressive Classifier (test set)")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_pac.png", dpi=120)
    plt.close()

    terms = top_terms(pac)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    coef = pac.named_steps["clf"].coef_[0]
    vocab = pac.named_steps["tfidf"].vocabulary_
    for ax, (label, words) in zip(axes, terms.items()):
        weights = [abs(coef[vocab[w]]) for w in words[:15]]
        ax.barh(words[:15][::-1], weights[::-1], color="#c0392b" if label == "FAKE" else "#2471a3")
        ax.set_title(f"Strongest {label} signals")
    plt.tight_layout()
    plt.savefig(fig_dir / "top_terms.png", dpi=120)
    plt.close()

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(pac, ROOT / "models" / "pac_tfidf.joblib")
    (out / "top_terms.json").write_text(json.dumps(terms, indent=2))
    print("Saved models/pac_tfidf.joblib")
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA_PATH)
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    p.add_argument("--cv", type=int, default=5)
    a = p.parse_args()
    run(a.data, a.out, a.cv)


if __name__ == "__main__":
    main()
