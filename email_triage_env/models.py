from pydantic import BaseModel, Field
from typing import Optional, Literal, List


UrgencyLabel = Literal["low", "medium", "high", "critical"]
CategoryLabel = Literal[
    "billing", "technical", "general_inquiry", "complaint", "feature_request", "other"
]


class Email(BaseModel):
    id: str
    subject: str
    body: str
    sender: str
    timestamp: str


class Observation(BaseModel):
    email: Email
    task_id: str
    task_description: str
    step: int
    max_steps: int
    done: bool = False
    previous_score: float = 0.0
    feedback: Optional[str] = None


class Action(BaseModel):
    urgency: UrgencyLabel = Field(
        ..., description="Urgency level: low, medium, high, or critical"
    )
    category: CategoryLabel = Field(
        ..., description="Email category label"
    )
    reply: Optional[str] = Field(
        None, description="Draft reply text (required for hard task)"
    )


class Reward(BaseModel):
    value: float = Field(..., ge=0.0, le=1.0, description="Reward signal [0, 1]")
    done: bool
    info: dict = Field(default_factory=dict)
