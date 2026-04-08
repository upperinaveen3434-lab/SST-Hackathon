"""
Baseline Inference Script for EmailTriageEnv

Uses the OpenAI API to run a language model against all three task levels.
Reads credentials from environment variables:
  - OPENAI_API_KEY  (required)
  - OPENAI_MODEL    (optional, defaults to gpt-4o-mini)

Usage:
  OPENAI_API_KEY=sk-... python baseline_inference.py
  OPENAI_API_KEY=sk-... OPENAI_MODEL=gpt-4o python baseline_inference.py
"""
import os
import json
from typing import Optional

from openai import OpenAI
from pydantic import ValidationError

from email_triage_env import EmailTriageEnv
from email_triage_env.models import Action
from email_triage_env.data import EMAILS

def _resolve_openai_api_key() -> Optional[str]:
    """
    Resolve API key from known environment variable names.
    Includes common typo variants to make local setup more forgiving.
    """
    return (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("OPEN_AIO_KEY")
        or os.environ.get("OPEN_AI_KEY")
    )


OPENAI_API_KEY: Optional[str] = _resolve_openai_api_key()
OPENAI_MODEL: str = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
client: Optional[OpenAI] = None

SYSTEM_PROMPT = """You are an expert customer support triage agent. 
You will be given a customer support email and must analyze it carefully.

Respond ONLY with valid JSON in the following format:
{
  "urgency": "<low|medium|high|critical>",
  "category": "<billing|technical|general_inquiry|complaint|feature_request|other>",
  "reply": "<your draft reply (write a professional, empathetic reply)>"
}

Urgency levels:
- low: no immediate action needed, informational
- medium: needs attention within a few days
- high: needs attention within 24 hours
- critical: needs immediate action, blocking issue

Categories:
- billing: payment, invoice, refund, charges
- technical: bugs, crashes, login issues, errors
- general_inquiry: how-to questions, feature questions
- complaint: unhappy customer, service quality
- feature_request: new feature suggestions
- other: anything that doesn't fit above
"""


def build_user_prompt(observation) -> str:
    email = observation.email
    return (
        f"Task: {observation.task_description}\n\n"
        f"Email Subject: {email.subject}\n"
        f"From: {email.sender}\n"
        f"Received: {email.timestamp}\n\n"
        f"Email Body:\n{email.body}"
    )


def call_model(observation) -> Optional[Action]:
    if client is None:
        return None
    user_prompt = build_user_prompt(observation)
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        data = json.loads(content)
        action = Action(**data)
        return action
    except (ValidationError, json.JSONDecodeError, Exception) as e:
        print(f"  [WARN] Model response parse error: {e}")
        return None


def run_task(task_name: str, email_ids: list) -> float:
    print(f"\n{'='*60}")
    print(f"Task: {task_name.upper()}")
    print(f"Model: {OPENAI_MODEL}")
    print(f"{'='*60}")

    env = EmailTriageEnv(task=task_name, seed=42, email_ids=email_ids)
    scores = []

    for email_id in email_ids:
        obs = env.reset()
        env._current_email = next(e for e in EMAILS if e["id"] == email_id)
        obs = env._make_observation()

        print(f"\n  Email: [{email_id}] {obs.email.subject}")

        action = call_model(obs)
        if action is None:
            print("  [SKIP] Could not parse model response.")
            scores.append(0.0)
            continue

        _, reward, done, info = env.step(action)

        print(f"  Predicted urgency:  {action.urgency}")
        print(f"  Predicted category: {action.category}")
        if action.reply:
            preview = action.reply[:80].replace("\n", " ")
            print(f"  Reply preview:      {preview}...")
        print(f"  Score: {reward.value:.3f} | {info.get('feedback', '')}")
        scores.append(reward.value)

    avg = sum(scores) / len(scores) if scores else 0.0
    print(f"\n  Average score ({task_name}): {avg:.4f}")
    return avg


def main():
    global client
    if not OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        print("Accepted variable names: OPENAI_API_KEY (preferred), OPEN_AIO_KEY, OPEN_AI_KEY")
        print("PowerShell (current session):  $env:OPENAI_API_KEY='sk-...'; python baseline_inference.py")
        print("PowerShell (persist):          setx OPENAI_API_KEY \"sk-...\"")
        print("CMD:                           set OPENAI_API_KEY=sk-... && python baseline_inference.py")
        return

    client = OpenAI(api_key=OPENAI_API_KEY)
    email_ids = [e["id"] for e in EMAILS[:5]]

    results = {}
    for task in ["easy", "medium", "hard"]:
        score = run_task(task, email_ids)
        results[task] = score

    print(f"\n{'='*60}")
    print("BASELINE RESULTS SUMMARY")
    print(f"{'='*60}")
    for task, score in results.items():
        print(f"  {task:10s}: {score:.4f}")
    overall = sum(results.values()) / len(results)
    print(f"  {'overall':10s}: {overall:.4f}")
    print(f"{'='*60}")

    output_path = "baseline_results.json"
    with open(output_path, "w") as f:
        json.dump(
            {
                "model": OPENAI_MODEL,
                "email_ids": email_ids,
                "scores": results,
                "overall": overall,
            },
            f,
            indent=2,
        )
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
