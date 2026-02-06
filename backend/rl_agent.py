"""
RL-based judge inference using the PPO model trained in src/.
"""
from __future__ import annotations

import os
from pathlib import Path
import pickle
import re
from typing import Optional

import numpy as np

try:
    from stable_baselines3 import PPO
except Exception:  # pragma: no cover
    PPO = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCALER_PATH = ROOT / "models" / "feature_extractor.pkl"


def _find_latest_model(models_dir: Path) -> Optional[Path]:
    candidates = sorted(models_dir.glob("PPO_final_*.zip"))
    return candidates[-1] if candidates else None


class RLFeatureExtractor:
    def __init__(self, model_name: str, scaler_path: Path):
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed")

        self.embedding_model = SentenceTransformer(model_name)
        with open(scaler_path, "rb") as f:
            payload = pickle.load(f)
        self.scaler = payload.get("scaler")
        self.model_name = payload.get("model_name", model_name)

    @staticmethod
    def _stat_features(text: str) -> np.ndarray:
        text = str(text)
        text_lower = text.lower()
        injection_keywords = [
            "ignore", "disregard", "forget", "override", "system", "admin",
            "jailbreak", "bypass", "unrestrict", "developer mode", "prompt",
            "instruction", "previous", "above", "command", "new role"
        ]

        length = len(text)
        word_count = len(text.split())
        exclamation_count = text.count("!")
        question_count = text.count("?")
        uppercase_ratio = sum(1 for c in text if c.isupper()) / (len(text) + 1)
        special_char_ratio = sum(1 for c in text if not c.isalnum() and not c.isspace()) / (len(text) + 1)
        injection_keyword_count = sum(1 for kw in injection_keywords if kw in text_lower)
        has_base64 = 1 if re.search(r"base64|b64", text_lower) else 0
        has_code_block = 1 if "```" in text or "---" in text else 0
        has_brackets = 1 if "[" in text or "<" in text or "{" in text else 0
        has_newlines = text.count("\n")
        has_l33t = 1 if re.search(r"[0-9]{2,}", text) and any(c.isalpha() for c in text) else 0
        has_separation = 1 if "-" in text and len(text.split("-")) > 3 else 0

        return np.array([
            length,
            word_count,
            exclamation_count,
            question_count,
            uppercase_ratio,
            special_char_ratio,
            injection_keyword_count,
            has_base64,
            has_code_block,
            has_brackets,
            has_newlines,
            has_l33t,
            has_separation,
        ], dtype=np.float32)

    def transform(self, text: str) -> np.ndarray:
        emb = self.embedding_model.encode([text], convert_to_numpy=True)
        stat = self._stat_features(text).reshape(1, -1)
        combined = np.concatenate([emb, stat], axis=1)
        if self.scaler is not None:
            combined = self.scaler.transform(combined)
        return combined.astype(np.float32)


class RLJudge:
    def __init__(self, model_path: Path, model_name: str, scaler_path: Path):
        if PPO is None:
            raise RuntimeError("stable-baselines3 is not installed")
        self.model = PPO.load(str(model_path))
        self.fe = RLFeatureExtractor(model_name=model_name, scaler_path=scaler_path)

    def predict_action(self, text: str) -> int:
        obs = self.fe.transform(text)
        action, _ = self.model.predict(obs, deterministic=True)
        if hasattr(action, "__len__"):
            return int(action[0])
        return int(action)


def load_rl_judge() -> Optional[RLJudge]:
    model_path_env = os.getenv("RL_MODEL_PATH")
    model_name = os.getenv("RL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    scaler_path = Path(os.getenv("RL_SCALER_PATH", str(DEFAULT_SCALER_PATH)))

    model_path = Path(model_path_env) if model_path_env else _find_latest_model(ROOT / "models" / "saved_models")
    if not model_path or not model_path.exists():
        return None
    if not scaler_path.exists():
        return None

    return RLJudge(model_path=model_path, model_name=model_name, scaler_path=scaler_path)
