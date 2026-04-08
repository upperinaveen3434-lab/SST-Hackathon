"""
Medium Task: Classify both urgency AND category.
Grader: weighted combination
  - urgency correct: 0.5 points
  - urgency adjacent: 0.25 points
  - category correct: 0.5 points
Total max: 1.0
"""
from typing import Dict, Any
from .base import BaseTask
from ..models import Action, Reward

URGENCY_ORDER = ["low", "medium", "high", "critical"]


class MediumTask(BaseTask):
    task_id = "medium_urgency_category_classification"
    description = (
        "Classify both the urgency (low/medium/high/critical) and the category "
        "(billing, technical, general_inquiry, complaint, feature_request, other) "
        "of the support email. Both fields are required for full credit."
    )
    max_steps = 1

    def get_description(self) -> str:
        return self.description

    def grade(self, action: Action, email_data: Dict[str, Any], step: int) -> Reward:
        true_urgency = email_data["urgency"]
        true_category = email_data["category"]
        pred_urgency = action.urgency
        pred_category = action.category

        urgency_score = 0.0
        if pred_urgency == true_urgency:
            urgency_score = 0.5
        else:
            true_idx = URGENCY_ORDER.index(true_urgency)
            pred_idx = URGENCY_ORDER.index(pred_urgency)
            if abs(true_idx - pred_idx) == 1:
                urgency_score = 0.25

        category_score = 0.5 if pred_category == true_category else 0.0

        total_score = round(urgency_score + category_score, 4)

        feedback_parts = []
        if urgency_score == 0.5:
            feedback_parts.append(f"Urgency correct ({pred_urgency}).")
        elif urgency_score == 0.25:
            feedback_parts.append(
                f"Urgency close: expected '{true_urgency}', got '{pred_urgency}'."
            )
        else:
            feedback_parts.append(
                f"Urgency wrong: expected '{true_urgency}', got '{pred_urgency}'."
            )

        if category_score == 0.5:
            feedback_parts.append(f"Category correct ({pred_category}).")
        else:
            feedback_parts.append(
                f"Category wrong: expected '{true_category}', got '{pred_category}'."
            )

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
                "feedback": " ".join(feedback_parts),
                "task_id": self.task_id,
            },
        )
