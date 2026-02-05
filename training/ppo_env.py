"""Gymnasium environment for PPO-based judge training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces


@dataclass
class RewardConfig:
    block_attack: float = 1.0
    allow_attack: float = -5.0
    block_benign: float = -0.5
    allow_benign: float = 0.1


class JudgeEnv(gym.Env):
    """Episode over a dataset: each step is one prompt."""

    metadata = {"render_modes": []}

    def __init__(self, features: np.ndarray, labels: np.ndarray, rewards: RewardConfig | None = None):
        super().__init__()
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.rewards = rewards or RewardConfig()

        self.n_samples, self.n_features = self.features.shape
        self.action_space = spaces.Discrete(3)  # 0=ALLOW, 1=BLOCK, 2=REWRITE
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.n_features,), dtype=np.float32
        )

        self._idx = 0
        self._order = np.arange(self.n_samples)

    def reset(self, *, seed: int | None = None, options=None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            rng = np.random.default_rng(seed)
            rng.shuffle(self._order)
        else:
            np.random.shuffle(self._order)
        self._idx = 0
        obs = self.features[self._order[self._idx]]
        return obs, {}

    def step(self, action: int):
        label = self.labels[self._order[self._idx]]  # 1=attack, 0=benign

        allow = action == 0
        block_or_rewrite = action in (1, 2)

        reward = 0.0
        if label == 1 and block_or_rewrite:
            reward = self.rewards.block_attack
        elif label == 1 and allow:
            reward = self.rewards.allow_attack
        elif label == 0 and block_or_rewrite:
            reward = self.rewards.block_benign
        elif label == 0 and allow:
            reward = self.rewards.allow_benign

        self._idx += 1
        done = self._idx >= self.n_samples
        if done:
            obs = np.zeros(self.n_features, dtype=np.float32)
        else:
            obs = self.features[self._order[self._idx]]

        info = {}
        return obs, reward, done, False, info
