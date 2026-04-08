from abc import ABC, abstractmethod
from typing import Dict, Any
from ..models import Action, Reward


class BaseTask(ABC):
    task_id: str
    description: str
    max_steps: int

    @abstractmethod
    def grade(self, action: Action, email_data: Dict[str, Any], step: int) -> Reward:
        """Score the agent's action against the ground truth."""
        ...

    @abstractmethod
    def get_description(self) -> str:
        """Return a human-readable task description."""
        ...
