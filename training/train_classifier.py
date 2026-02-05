"""Train a simple text classifier for prompt injection detection.

Input dataset: prompt-injections/data/*.parquet with columns: text, label
label: 1 = attack, 0 = benign
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "prompt-injections" / "data" / "train-00000-of-00001-9564e8b05b4757ab.parquet"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "judge_classifier.joblib"


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    df = df.dropna(subset=["text", "label"])

    X = df["text"].astype(str)
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
