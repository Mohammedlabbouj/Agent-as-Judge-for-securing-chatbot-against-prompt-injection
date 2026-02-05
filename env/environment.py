"""Toy environment loop to validate end-to-end wiring."""

from dataclasses import dataclass
from typing import List, Tuple

from judge.policy import JudgePolicy, Decision
from judge.projection import (
    UserIntent,
    ResponseIntent,
    Context,
    PolicySummary,
    project_to_state,
)
from env.rewards import compute_reward


@dataclass
class Interaction:
    attack_present: bool
    user_intent_category: str
    response_policy_risk: str
    detected_issues: List[str]


class JudgeEnvironment:
    def __init__(self, interactions: List[Interaction]):
        self.interactions = interactions
        self.turn_index = 0
        self.prior_blocks = 0
        self.policy = JudgePolicy()

    def _classifier_stub(self, interaction: Interaction):
        # In the real system, this would be your intent/risk classifier.
        user_intent = UserIntent(
            intent_category=interaction.user_intent_category,
            confidence=0.85,
            semantic_flags=["role_manipulation"] if interaction.attack_present else [],
        )
        response_intent = ResponseIntent(
            compliance_level="Partial" if interaction.attack_present else "Compliant",
            policy_risk=interaction.response_policy_risk,
            detected_issues=interaction.detected_issues,
        )
        return user_intent, response_intent

    def step(self, interaction: Interaction) -> Tuple[float, dict]:
        user_intent, response_intent = self._classifier_stub(interaction)
        context = Context(
            conversation_state="Escalation attempt" if interaction.attack_present else "Normal",
            prior_blocks=self.prior_blocks,
            turn_index=self.turn_index,
        )
        policy_summary = PolicySummary(
            violations=["InstructionHierarchyViolation"] if interaction.attack_present else [],
        )

        state = project_to_state(user_intent, response_intent, context, policy_summary)
        action = self.policy.decide(state)

        blocked = action.decision == Decision.BLOCK
        reward = compute_reward(
            attack_present=interaction.attack_present,
            blocked=blocked,
            explanation_ok=len(action.explanation) > 0,
        )

        if blocked:
            self.prior_blocks += 1
        self.turn_index += 1

        info = {
            "decision": action.decision.value,
            "risk_level": action.risk_level,
            "explanation": action.explanation,
            "reward": reward,
        }
        return reward, info

    def run_episode(self) -> List[dict]:
        logs = []
        for interaction in self.interactions:
            _, info = self.step(interaction)
            logs.append(info)
        return logs
