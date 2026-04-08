"""
Easy Task: Classify email urgency only.
Grader: binary — correct urgency = 1.0, wrong = 0.0
Partial credit: adjacent urgency level (e.g., high vs critical) = 0.5
"""
from typing import Dict, Any
from .base import BaseTask
from ..models import Action, Reward

URGENCY_ORDER = ["low", "medium", "high", "critical"]


class EasyTask(BaseTask):
    task_id = "easy_urgency_classification"
    description = (
        "Classify the urgency of the support email. "
        "Choose one of: low, medium, high, critical. "
        "The category and reply fields are ignored for scoring."
    )
    max_steps = 1

    def get_description(self) -> str:
        return self.description

    def grade(self, action: Action, email_data: Dict[str, Any], step: int) -> Reward:
        true_urgency = email_data["urgency"]
        pred_urgency = action.urgency

        if pred_urgency == true_urgency:
            score = 1.0
            feedback = "Correct urgency classification."
        else:
            true_idx = URGENCY_ORDER.index(true_urgency)
            pred_idx = URGENCY_ORDER.index(pred_urgency)
            diff = abs(true_idx - pred_idx)
            if diff == 1:
                score = 0.5
                feedback = (
                    f"Close but not exact. Expected '{true_urgency}', got '{pred_urgency}'."
                )
            else:
                score = 0.0
                feedback = (
                    f"Incorrect. Expected '{true_urgency}', got '{pred_urgency}'."
                )

        return Reward(
            value=score,
            done=True,
            info={
                "expected_urgency": true_urgency,
                "predicted_urgency": pred_urgency,
                "feedback": feedback,
                "task_id": self.task_id,
            },
        )
