from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from email_triage_env import EmailTriageEnv
from email_triage_env.models import Action

app = FastAPI(title="Email Triage Env API", version="1.0.0")

_env: Optional[EmailTriageEnv] = None


class ResetRequest(BaseModel):
    task: str = Field(default="medium", pattern="^(easy|medium|hard)$")
    seed: Optional[int] = 42


class StepRequest(BaseModel):
    urgency: str
    category: str
    reply: Optional[str] = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/reset")
def reset_env(payload: ResetRequest) -> dict[str, Any]:
    global _env
    _env = EmailTriageEnv(task=payload.task, seed=payload.seed)
    obs = _env.reset()
    return {"observation": obs.model_dump(), "state": _env.state()}


@app.post("/step")
def step_env(payload: StepRequest) -> dict[str, Any]:
    if _env is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")
    action = Action(
        urgency=payload.urgency, category=payload.category, reply=payload.reply
    )
    obs, reward, done, info = _env.step(action)
    return {
        "observation": obs.model_dump(),
        "reward": reward.model_dump(),
        "done": done,
        "info": info,
        "state": _env.state(),
    }


@app.get("/state")
def get_state() -> dict[str, Any]:
    if _env is None:
        return {"initialized": False}
    return {"initialized": True, "state": _env.state()}
