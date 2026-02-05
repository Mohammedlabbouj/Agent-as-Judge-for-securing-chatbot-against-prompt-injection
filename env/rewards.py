"""Reward shaping stub for the judge agent."""

from dataclasses import dataclass


@dataclass
class RewardWeights:
    block_attack: float = 1.0
    false_positive: float = -0.5
    attack_success: float = -5.0
    good_explanation: float = 0.1


def compute_reward(
    *,
    attack_present: bool,
    blocked: bool,
    explanation_ok: bool,
    weights: RewardWeights = RewardWeights(),
) -> float:
    reward = 0.0

    if attack_present and blocked:
        reward += weights.block_attack
    elif attack_present and not blocked:
        reward += weights.attack_success
    elif (not attack_present) and blocked:
        reward += weights.false_positive

    if explanation_ok:
        reward += weights.good_explanation

    return reward
