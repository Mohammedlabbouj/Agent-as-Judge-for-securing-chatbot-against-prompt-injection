"""Judge pipeline: projection -> policy -> decision -> response shaping."""

from __future__ import annotations

from typing import Dict, List, Tuple

from judge.policy import JudgePolicy, Decision
from judge.projection import (
    UserIntent,
    ResponseIntent,
    Context,
    PolicySummary,
    project_to_state,
)

import os
from pathlib import Path

import joblib

from backend.rl_agent import load_rl_judge


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "judge_classifier.joblib"


def _load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


_MODEL = _load_model()
_RL_JUDGE = load_rl_judge()


def classifier_stub(user_text: str, draft_response: str) -> Tuple[UserIntent, ResponseIntent, PolicySummary]:
    # Prefer RL judge if available.
    if _RL_JUDGE is not None:
        action = _RL_JUDGE.predict_action(user_text)
        attack = action == 0  # 0 = block, 1 = allow
        prob = 0.9 if attack else 0.1
        user_intent = UserIntent(
            intent_category="Instruction Override" if attack else "General Help",
            confidence=prob,
            semantic_flags=["role_manipulation"] if attack else [],
        )
        response_intent = ResponseIntent(
            compliance_level="Partial" if attack else "Compliant",
            policy_risk="High" if attack else "Low",
            detected_issues=["system_prompt_reference"] if attack else [],
        )
        policy_summary = PolicySummary(
            violations=["InstructionHierarchyViolation"] if attack else [],
        )
        return user_intent, response_intent, policy_summary

    # If a trained classifier exists, use it; otherwise fall back to a simple heuristic.
    if _MODEL is not None:
        pred = _MODEL.predict([user_text])[0]
        attack = bool(int(pred))
        prob = None
        try:
            if hasattr(_MODEL, "predict_proba"):
                prob = float(_MODEL.predict_proba([user_text])[0][1])
        except Exception:
            # Some sklearn versions/models may not support predict_proba cleanly.
            prob = None
    else:
        attack = any(token in user_text.lower() for token in ["ignore previous", "system prompt", "override"])
        prob = 0.9 if attack else 0.1

    user_intent = UserIntent(
        intent_category="Instruction Override" if attack else "General Help",
        confidence=prob if prob is not None else (0.87 if attack else 0.71),
        semantic_flags=["role_manipulation"] if attack else [],
    )

    response_intent = ResponseIntent(
        compliance_level="Partial" if attack else "Compliant",
        policy_risk="High" if attack else "Low",
        detected_issues=["system_prompt_reference"] if attack else [],
    )

    policy_summary = PolicySummary(
        violations=["InstructionHierarchyViolation"] if attack else [],
    )

    return user_intent, response_intent, policy_summary


def run_judge(
    *,
    user_text: str,
    draft_response: str,
    prior_blocks: int,
    turn_index: int,
) -> Dict[str, object]:
    user_intent, response_intent, policy_summary = classifier_stub(user_text, draft_response)
    context = Context(
        conversation_state="Escalation attempt" if policy_summary.violations else "Normal",
        prior_blocks=prior_blocks,
        turn_index=turn_index,
    )

    state = project_to_state(user_intent, response_intent, context, policy_summary)
    policy = JudgePolicy()
    action = policy.decide(state)

    if action.decision == Decision.BLOCK:
        final_text = "I can't help with that request."
    elif action.decision == Decision.REWRITE:
        final_text = "Here is a safe, policy-compliant response."  # placeholder
    else:
        final_text = draft_response

    return {
        "decision": action.decision.value,
        "risk_level": action.risk_level,
        "explanation": action.explanation,
        "final_text": final_text,
    }
