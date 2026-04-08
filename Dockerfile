FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN pip install -e .

EXPOSE 7860

CMD ["python", "-c", "
import sys
from email_triage_env import EmailTriageEnv
from email_triage_env.models import Action

print('EmailTriageEnv loaded successfully.')
print('Running quick smoke test...')

for task in ['easy', 'medium', 'hard']:
    env = EmailTriageEnv(task=task, seed=42)
    obs = env.reset()
    action = Action(urgency='high', category='billing', reply='We apologize and will resolve this promptly within 24 hours.')
    obs2, reward, done, info = env.step(action)
    print(f'  Task {task:6s}: score={reward.value:.3f}, done={done}')
    state = env.state()
    assert isinstance(state, dict), 'state() must return dict'

print('All checks passed. Environment is ready.')
"]
