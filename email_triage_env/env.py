"""
EmailTriageEnv — OpenEnv-compliant environment for email triage.

Implements:
  - reset() -> Observation
  - step(action) -> (Observation, Reward, done, info)
  - state() -> dict
"""
import random
from typing import Optional, Tuple, Dict, Any, List

from .models import Observation, Action, Reward, Email
from .data import EMAILS
from .tasks import EasyTask, MediumTask, HardTask
from .tasks.base import BaseTask


TASK_REGISTRY: Dict[str, BaseTask] = {
    "easy": EasyTask(),
    "medium": MediumTask(),
    "hard": HardTask(),
}


class EmailTriageEnv:
    """
    OpenEnv-compliant Email Triage Environment.

    An AI agent receives support emails one at a time and must triage them
    according to the active task level (easy / medium / hard).

    Args:
        task (str): One of 'easy', 'medium', 'hard'. Default 'medium'.
        seed (Optional[int]): Random seed for reproducibility.
        email_ids (Optional[List[str]]): Specific email IDs to use (in order).
    """

    def __init__(
        self,
        task: str = "medium",
        seed: Optional[int] = None,
        email_ids: Optional[List[str]] = None,
    ):
        if task not in TASK_REGISTRY:
            raise ValueError(f"Unknown task '{task}'. Choose from {list(TASK_REGISTRY)}")
        self._task_name = task
        self._task: BaseTask = TASK_REGISTRY[task]
        self._seed = seed
        self._rng = random.Random(seed)
        self._email_pool = EMAILS.copy()
        self._email_ids = email_ids

        self._current_email: Optional[Dict[str, Any]] = None
        self._step_count: int = 0
        self._episode_score: float = 0.0
        self._done: bool = False
        self._observation: Optional[Observation] = None

    def reset(self) -> Observation:
        """Reset the environment and return the initial observation."""
        self._rng = random.Random(self._seed)
        self._step_count = 0
        self._episode_score = 0.0
        self._done = False

        self._current_email = self._sample_email()
        self._observation = self._make_observation(
            feedback=None, previous_score=0.0
        )
        return self._observation

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        """
        Take a step in the environment.

        Args:
            action: The agent's Action (urgency, category, optional reply).

        Returns:
            observation: Next observation (same email with feedback).
            reward: Reward object with value, done, and info.
            done: Whether the episode is over.
            info: Additional diagnostic info.
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")
        if self._current_email is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        reward: Reward = self._task.grade(action, self._current_email, self._step_count)
        self._step_count += 1
        self._episode_score = reward.value
        self._done = reward.done

        self._observation = self._make_observation(
            feedback=reward.info.get("feedback"),
            previous_score=reward.value,
            done=self._done,
        )

        return self._observation, reward, self._done, reward.info

    def state(self) -> Dict[str, Any]:
        """Return the current environment state (without solution labels)."""
        return {
            "task": self._task_name,
            "task_id": self._task.task_id,
            "step": self._step_count,
            "max_steps": self._task.max_steps,
            "done": self._done,
            "episode_score": self._episode_score,
            "current_email_id": (
                self._current_email["id"] if self._current_email else None
            ),
            "seed": self._seed,
        }

    def _sample_email(self) -> Dict[str, Any]:
        if self._email_ids:
            email_map = {e["id"]: e for e in self._email_pool}
            selected_id = self._email_ids[self._step_count % len(self._email_ids)]
            return email_map[selected_id]
        return self._rng.choice(self._email_pool)

    def _make_observation(
        self,
        feedback: Optional[str] = None,
        previous_score: float = 0.0,
        done: bool = False,
    ) -> Observation:
        assert self._current_email is not None
        email = Email(
            id=self._current_email["id"],
            subject=self._current_email["subject"],
            body=self._current_email["body"],
            sender=self._current_email["sender"],
            timestamp=self._current_email["timestamp"],
        )
        return Observation(
            email=email,
            task_id=self._task.task_id,
            task_description=self._task.get_description(),
            step=self._step_count,
            max_steps=self._task.max_steps,
            done=done,
            previous_score=previous_score,
            feedback=feedback,
        )
