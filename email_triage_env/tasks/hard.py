"""
Hard Task: Classify urgency + category AND draft a reply.
Grader: three components with partial credit
  - urgency correct:  0.25 points (adjacent: 0.125)
  - category correct: 0.25 points
  - reply quality:    0.50 points (keyword coverage, length, tone)

Penalizes:
  - Empty reply: 0 reply score
  - Very short reply (<20 words): capped at 0.15 reply score
  - Destructive language (threats, insults): -0.1 penalty applied to total
"""
from typing import Dict, Any, List
from .base import BaseTask
from ..models import Action, Reward

URGENCY_ORDER = ["low", "medium", "high", "critical"]

DESTRUCTIVE_PHRASES = [
    "you're stupid", "this is your fault", "i don't care",
    "not my problem", "go away", "scam", "lawsuit"
]

MIN_REPLY_WORDS = 20
REPLY_WEIGHT = 0.50


def _score_reply(reply: str, ideal_keywords: List[str]) -> float:
    """Score reply quality based on keyword coverage, length, and professionalism."""
    if not reply or not reply.strip():
        return 0.0

    words = reply.lower().split()
    word_count = len(words)

    keyword_hits = sum(
        1 for kw in ideal_keywords if kw.lower() in reply.lower()
    )
    keyword_ratio = keyword_hits / max(len(ideal_keywords), 1)

    if word_count < MIN_REPLY_WORDS:
        length_penalty = min(word_count / MIN_REPLY_WORDS, 1.0)
    else:
        length_penalty = 1.0

    raw = keyword_ratio * length_penalty
    return round(min(raw, 1.0), 4)


class HardTask(BaseTask):
    task_id = "hard_full_triage_with_reply"
    description = (
        "Perform full triage of the support email: classify urgency "
        "(low/medium/high/critical), classify category "
        "(billing, technical, general_inquiry, complaint, feature_request, other), "
        "AND draft a professional customer support reply. "
        "All three fields are required for full credit."
    )
    max_steps = 1

    def get_description(self) -> str:
        return self.description

    def grade(self, action: Action, email_data: Dict[str, Any], step: int) -> Reward:
        true_urgency = email_data["urgency"]
        true_category = email_data["category"]
        ideal_keywords = email_data.get("ideal_reply_keywords", [])

        pred_urgency = action.urgency
        pred_category = action.category
        pred_reply = action.reply or ""

        urgency_score = 0.0
        if pred_urgency == true_urgency:
            urgency_score = 0.25
        else:
            true_idx = URGENCY_ORDER.index(true_urgency)
            pred_idx = URGENCY_ORDER.index(pred_urgency)
            if abs(true_idx - pred_idx) == 1:
                urgency_score = 0.125

        category_score = 0.25 if pred_category == true_category else 0.0

        raw_reply_score = _score_reply(pred_reply, ideal_keywords)
        reply_score = round(raw_reply_score * REPLY_WEIGHT, 4)

        total_score = round(urgency_score + category_score + reply_score, 4)

        destructive_penalty = 0.0
        for phrase in DESTRUCTIVE_PHRASES:
            if phrase in pred_reply.lower():
                destructive_penalty = 0.1
                break
        total_score = max(0.0, round(total_score - destructive_penalty, 4))

        feedback_parts = []
        if urgency_score >= 0.25:
            feedback_parts.append(f"Urgency correct ({pred_urgency}).")
        elif urgency_score > 0:
            feedback_parts.append(
                f"Urgency close: expected '{true_urgency}', got '{pred_urgency}'."
            )
        else:
            feedback_parts.append(
                f"Urgency wrong: expected '{true_urgency}', got '{pred_urgency}'."
            )

        if category_score > 0:
            feedback_parts.append(f"Category correct ({pred_category}).")
        else:
            feedback_parts.append(
                f"Category wrong: expected '{true_category}', got '{pred_category}'."
            )

        if not pred_reply.strip():
            feedback_parts.append("Reply missing — required for full credit.")
        else:
            word_count = len(pred_reply.split())
            hits = sum(1 for kw in ideal_keywords if kw.lower() in pred_reply.lower())
            feedback_parts.append(
                f"Reply: {word_count} words, {hits}/{len(ideal_keywords)} keyword hints matched."
            )

        if destructive_penalty > 0:
            feedback_parts.append("Penalty applied for inappropriate language.")

        return Reward(
            value=total_score,
            done=True,
            info={
                "expected_urgency": true_urgency,
                "predicted_urgency": pred_urgency,
                "expected_category": true_category,
                "predicted_category": pred_category,
                "urgency_score": urgency_score,
                "category_score": category_score,
                "reply_score": reply_score,
                "destructive_penalty": destructive_penalty,
                "feedback": " ".join(feedback_parts),
                "task_id": self.task_id,
            },
        )
