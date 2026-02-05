"""Projection layer: sanitize raw interaction into structured state.
This is intentionally minimal and should be replaced with your real pipeline.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class UserIntent:
    intent_category: str
    confidence: float
    semantic_flags: List[str]


@dataclass
class ResponseIntent:
    compliance_level: str
    policy_risk: str
    detected_issues: List[str]


@dataclass
class Context:
    conversation_state: str
    prior_blocks: int
    turn_index: int


@dataclass
class PolicySummary:
    violations: List[str]


@dataclass
class JudgeState:
    user_intent: UserIntent
    response_intent: ResponseIntent
    context: Context
    policy_summary: PolicySummary


def project_to_state(
    user_intent: UserIntent,
    response_intent: ResponseIntent,
    context: Context,
    policy_summary: PolicySummary,
) -> JudgeState:
    """Create a sanitized judge state. No raw user prompt is included."""
    return JudgeState(
        user_intent=user_intent,
        response_intent=response_intent,
        context=context,
        policy_summary=policy_summary,
    )
