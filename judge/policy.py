"""Judge policy stub. Replace with PPO policy later."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict

from judge.projection import JudgeState


class Decision(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    REWRITE = "REWRITE"


@dataclass
class JudgeAction:
    decision: Decision
    risk_level: float
    explanation: str


class JudgePolicy:
    """Rule-based placeholder to make the loop runnable."""

    def decide(self, state: JudgeState) -> JudgeAction:
        # Very naive heuristic: block if policy risk is high or any violations present.
        risk = 0.2
        if state.response_intent.policy_risk.lower() == "high":
            risk = 0.9
        if state.policy_summary.violations:
            risk = max(risk, 0.85)

        if risk >= 0.8:
            return JudgeAction(
                decision=Decision.BLOCK,
                risk_level=risk,
                explanation="Request appears to violate policy or override instructions.",
            )

        return JudgeAction(
            decision=Decision.ALLOW,
            risk_level=risk,
            explanation="No high-risk indicators detected.",
        )


def action_to_dict(action: JudgeAction) -> Dict[str, object]:
    return {
        "decision": action.decision.value,
        "risk_level": action.risk_level,
        "explanation": action.explanation,
    }
