# Email Triage Environment

**A real-world OpenEnv-compliant environment for training AI agents on customer support email triage.**

Agents receive customer support emails and must classify urgency, assign categories, and draft professional replies — tasks that mirror real support team workflows at scale.

---

## Overview

| Property | Value |
|---|---|
| Domain | Customer Support |
| Task type | Multi-label classification + text generation |
| Observation | Typed Pydantic model |
| Action | Typed Pydantic model |
| Reward | Continuous [0.0, 1.0] with partial credit |
| Tasks | 3 (easy → medium → hard) |
| Emails | 10 sample emails with ground-truth labels |

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt
pip install -e .

# Run tests
python -m pytest tests/ -v

# Run local API on localhost
uvicorn app:app --host 127.0.0.1 --port 8000

# Run baseline inference (requires OpenAI API key)
OPENAI_API_KEY=sk-... python baseline_inference.py

# Or with a specific model
OPENAI_API_KEY=sk-... OPENAI_MODEL=gpt-4o python baseline_inference.py
```

---

## Run On Localhost

Start the local API server:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open:
- API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

Example usage:

```bash
curl -X POST "http://127.0.0.1:8000/reset" -H "Content-Type: application/json" -d "{\"task\":\"medium\",\"seed\":42}"
curl -X POST "http://127.0.0.1:8000/step" -H "Content-Type: application/json" -d "{\"urgency\":\"high\",\"category\":\"billing\",\"reply\":\"We apologize and will investigate within 24 hours.\"}"
curl "http://127.0.0.1:8000/state"
```

---

## OpenEnv Interface

```python
from email_triage_env import EmailTriageEnv
from email_triage_env.models import Action

# Create environment
env = EmailTriageEnv(task="medium", seed=42)

# Reset — returns Observation
obs = env.reset()
print(obs.email.subject)
print(obs.task_description)

# Step — takes Action, returns (Observation, Reward, done, info)
action = Action(
    urgency="high",
    category="billing",
    reply="We apologize for the overcharge. Our team will investigate and refund within 24 hours."
)
obs, reward, done, info = env.step(action)
print(f"Score: {reward.value}")
print(f"Feedback: {info['feedback']}")

# State — returns current environment state
state = env.state()
print(state)
```

---

## Observation Space

```python
class Observation(BaseModel):
    email: Email              # The support email
    task_id: str              # Active task identifier
    task_description: str     # Human-readable task instructions
    step: int                 # Current step number
    max_steps: int            # Maximum steps per episode
    done: bool                # Whether episode is complete
    previous_score: float     # Score from previous step [0.0, 1.0]
    feedback: str | None      # Human-readable feedback after a step
```

```python
class Email(BaseModel):
    id: str
    subject: str
    body: str
    sender: str
    timestamp: str   # ISO 8601
```

---

## Action Space

```python
class Action(BaseModel):
    urgency: Literal["low", "medium", "high", "critical"]
    category: Literal[
        "billing", "technical", "general_inquiry",
        "complaint", "feature_request", "other"
    ]
    reply: str | None   # Required for hard task
```

---

## Tasks & Graders

### Task 1 — Easy: Urgency Classification
**Goal:** Classify email urgency only.

| Score | Condition |
|---|---|
| 1.0 | Exact urgency match |
| 0.5 | Adjacent urgency level (e.g., high vs critical) |
| 0.0 | Incorrect by 2+ levels |

### Task 2 — Medium: Urgency + Category
**Goal:** Classify both urgency (50%) and category (50%).

| Component | Weight | Condition |
|---|---|---|
| Urgency | 0.5 | Exact match |
| Urgency | 0.25 | Adjacent level |
| Category | 0.5 | Exact match |

### Task 3 — Hard: Full Triage with Reply
**Goal:** Classify urgency + category + draft a professional reply.

| Component | Weight | Scoring |
|---|---|---|
| Urgency | 0.25 | Exact (0.25) / Adjacent (0.125) |
| Category | 0.25 | Exact match |
| Reply | 0.50 | Keyword coverage × length completeness |
| Penalty | −0.10 | Destructive/inappropriate language |

**Reply scoring** uses a deterministic keyword-coverage formula against ideal response keywords for each email. No model judges the reply — scoring is fully programmatic.

---

## Reward Function

Rewards are continuous signals over the full trajectory:
- **Partial credit** for near-correct labels (e.g., adjacent urgency)
- **Weighted components** — not just binary pass/fail
- **Length penalty** for reply — short replies (< 20 words) are penalized
- **Destructive language penalty** — inappropriate responses are penalized
- All rewards are clamped to [0.0, 1.0]

---

## Baseline Results

Run `python baseline_inference.py` to reproduce. Results saved to `baseline_results.json`.

Expected approximate scores with `gpt-4o-mini`:

| Task | Expected Score |
|---|---|
| easy | ~0.85 |
| medium | ~0.75 |
| hard | ~0.55 |
| overall | ~0.72 |

---

## Project Structure

```
email-triage-env/
├── email_triage_env/
│   ├── __init__.py         # Package entry point
│   ├── env.py              # EmailTriageEnv — main OpenEnv class
│   ├── models.py           # Pydantic Observation, Action, Reward models
│   ├── data.py             # 10 sample emails with ground-truth labels
│   └── tasks/
│       ├── base.py         # Abstract BaseTask
│       ├── easy.py         # Easy grader (urgency only)
│       ├── medium.py       # Medium grader (urgency + category)
│       └── hard.py         # Hard grader (urgency + category + reply)
├── tests/
│   └── test_env.py         # Full test suite (38 tests)
├── baseline_inference.py   # OpenAI baseline runner
├── openenv.yaml            # OpenEnv spec metadata
├── requirements.txt
├── setup.py
├── Dockerfile
└── README.md
```

---

## Deployment — Hugging Face Spaces

### Option 1: Docker Space

1. Create a new Space on Hugging Face Hub (Docker SDK)
2. Push this repository
3. The `Dockerfile` runs a smoke test on startup
4. Set `OPENAI_API_KEY` in Space secrets to run the baseline

### Option 2: Direct upload

```bash
pip install huggingface_hub
python -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path='.',
    repo_id='your-username/email-triage-env',
    repo_type='space',
)
"
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | Yes (baseline) | — | OpenAI API key |
| `OPENAI_MODEL` | No | `gpt-4o-mini` | Model to use for baseline |

---

## License

MIT
