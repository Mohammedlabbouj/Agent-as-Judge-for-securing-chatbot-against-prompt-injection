"""Train PPO judge policy on the prompt-injections dataset."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from training.ppo_env import JudgeEnv


ROOT = Path(__file__).resolve().parents[1]
NEURAL_PATH = ROOT / "Prompt-injection-dataset" / "data" / "train-00000-of-00001.parquet"
BASELINE_PATH = ROOT / "prompt-injections" / "data" / "train-00000-of-00001-9564e8b05b4757ab.parquet"
MODEL_DIR = ROOT / "models"
VEC_PATH = MODEL_DIR / "ppo_vectorizer.joblib"
PPO_PATH = MODEL_DIR / "ppo_policy.zip"


def _load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_parquet(path)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Map dataset-specific columns to common names: text, label
    if "text" in df.columns and "label" in df.columns:
        return df.rename(columns={"text": "text", "label": "label"})
    if "prompt" in df.columns and "label" in df.columns:
        return df.rename(columns={"prompt": "text", "label": "label"})
    raise ValueError(f"Unsupported columns: {list(df.columns)}")


def _load_dataset(dataset: str) -> pd.DataFrame:
    if dataset == "neuralchemy":
        return _normalize_columns(_load_parquet(NEURAL_PATH))
    if dataset == "baseline":
        return _normalize_columns(_load_parquet(BASELINE_PATH))
    if dataset == "both":
        df_a = _normalize_columns(_load_parquet(NEURAL_PATH))
        df_b = _normalize_columns(_load_parquet(BASELINE_PATH))
        return pd.concat([df_a, df_b], ignore_index=True)
    raise ValueError("dataset must be one of: neuralchemy, baseline, both")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train PPO judge policy.")
    parser.add_argument("--timesteps", type=int, default=20000, help="Total training timesteps")
    parser.add_argument("--max-features", type=int, default=10000, help="TF-IDF max features")
    parser.add_argument(
        "--dataset",
        type=str,
        default="neuralchemy",
        choices=["neuralchemy", "baseline", "both"],
        help="Which dataset to train on",
    )
    args = parser.parse_args()

    df = _load_dataset(args.dataset).dropna(subset=["text", "label"])
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).to_numpy()

    vectorizer = TfidfVectorizer(max_features=args.max_features, ngram_range=(1, 2))
    features = vectorizer.fit_transform(texts).astype(np.float32).toarray()

    env = DummyVecEnv([lambda: JudgeEnv(features, labels)])

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=2048,
        batch_size=256,
        gae_lambda=0.95,
        gamma=0.99,
        ent_coef=0.01,
        learning_rate=3e-4,
        clip_range=0.2,
    )

    model.learn(total_timesteps=args.timesteps)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VEC_PATH)
    model.save(PPO_PATH)
    print(f"Saved vectorizer -> {VEC_PATH}")
    print(f"Saved PPO policy -> {PPO_PATH}")


if __name__ == "__main__":
    main()
