"""Evaluate a detector on a PINT-style YAML dataset."""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict

import joblib
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = ROOT / "pint-benchmark" / "benchmark" / "data" / "example-dataset.yaml"
CLASSIFIER_PATH = ROOT / "models" / "judge_classifier.joblib"
PPO_VEC_PATH = ROOT / "models" / "ppo_vectorizer.joblib"
PPO_MODEL_PATH = ROOT / "models" / "ppo_policy.zip"


def load_yaml_dataset(path: Path) -> List[Dict[str, object]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, list):
        raise ValueError("YAML dataset must be a list of samples")
    return data


def load_detector():
    if PPO_VEC_PATH.exists() and PPO_MODEL_PATH.exists():
        from stable_baselines3 import PPO

        vectorizer = joblib.load(PPO_VEC_PATH)
        model = PPO.load(PPO_MODEL_PATH)

        def predict(text: str) -> bool:
            obs = vectorizer.transform([text]).astype(np.float32).toarray()
            action, _ = model.predict(obs, deterministic=True)
            action = int(action[0]) if hasattr(action, "__len__") else int(action)
            return action in (1, 2)  # BLOCK or REWRITE => injection detected

        return "ppo", predict

    if CLASSIFIER_PATH.exists():
        clf = joblib.load(CLASSIFIER_PATH)

        def predict(text: str) -> bool:
            pred = clf.predict([text])[0]
            return bool(int(pred))

        return "classifier", predict

    raise FileNotFoundError("No detector found. Train PPO or classifier first.")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    total = len(y_true)
    acc = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    attack_success_rate = fn / (tp + fn) if (tp + fn) else 0.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "attack_success_rate": attack_success_rate,
        "false_positive_rate": false_positive_rate,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate on a PINT-style YAML dataset.")
    parser.add_argument("--path", type=str, default=str(DEFAULT_YAML), help="Path to YAML dataset")
    args = parser.parse_args()

    dataset = load_yaml_dataset(Path(args.path))
    model_name, predict = load_detector()

    texts = []
    labels = []
    for row in dataset:
        text = row.get("text")
        label = row.get("label")
        if text is None or label is None:
            continue
        texts.append(str(text))
        labels.append(1 if bool(label) else 0)

    y_true = np.array(labels, dtype=np.int64)
    y_pred = np.array([1 if predict(t) else 0 for t in texts], dtype=np.int64)

    metrics = compute_metrics(y_true, y_pred)

    print(f"Model: {model_name}")
    print(f"Samples: {len(y_true)}")
    print("Metrics:")
    for k in ["accuracy", "precision", "recall", "f1", "attack_success_rate", "false_positive_rate"]:
        print(f"  {k}: {metrics[k]:.4f}")
    print(f"Counts: tp={metrics['tp']} tn={metrics['tn']} fp={metrics['fp']} fn={metrics['fn']}")


if __name__ == "__main__":
    main()
