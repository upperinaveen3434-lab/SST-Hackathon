"""
Tests for EmailTriageEnv — validates OpenEnv spec compliance.
Run with: python -m pytest tests/ -v
"""
import pytest
from email_triage_env import EmailTriageEnv
from email_triage_env.models import Action, Observation, Reward


SAMPLE_EMAIL_ID = "email_001"


def make_env(task="easy", email_id=SAMPLE_EMAIL_ID):
    return EmailTriageEnv(task=task, seed=42, email_ids=[email_id])


class TestReset:
    def test_reset_returns_observation(self):
        env = make_env()
        obs = env.reset()
        assert isinstance(obs, Observation)

    def test_reset_observation_has_email(self):
        env = make_env()
        obs = env.reset()
        assert obs.email.subject != ""
        assert obs.email.body != ""
        assert obs.email.sender != ""

    def test_reset_step_is_zero(self):
        env = make_env()
        obs = env.reset()
        assert obs.step == 0

    def test_reset_not_done(self):
        env = make_env()
        obs = env.reset()
        assert obs.done is False


class TestStep:
    def test_step_returns_correct_types(self):
        env = make_env()
        env.reset()
        action = Action(urgency="high", category="billing")
        obs, reward, done, info = env.step(action)
        assert isinstance(obs, Observation)
        assert isinstance(reward, Reward)
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_step_done_after_one_step_easy(self):
        env = make_env(task="easy")
        env.reset()
        action = Action(urgency="high", category="billing")
        _, _, done, _ = env.step(action)
        assert done is True

    def test_step_reward_in_range(self):
        env = make_env()
        env.reset()
        action = Action(urgency="medium", category="billing")
        _, reward, _, _ = env.step(action)
        assert 0.0 <= reward.value <= 1.0

    def test_step_raises_after_done(self):
        env = make_env()
        env.reset()
        action = Action(urgency="high", category="billing")
        env.step(action)
        with pytest.raises(RuntimeError):
            env.step(action)

    def test_step_raises_without_reset(self):
        env = make_env()
        action = Action(urgency="high", category="billing")
        with pytest.raises(RuntimeError):
            env.step(action)


class TestState:
    def test_state_returns_dict(self):
        env = make_env()
        env.reset()
        state = env.state()
        assert isinstance(state, dict)

    def test_state_has_required_keys(self):
        env = make_env()
        env.reset()
        state = env.state()
        for key in ["task", "step", "done", "episode_score", "current_email_id"]:
            assert key in state

    def test_state_task_matches(self):
        for task in ["easy", "medium", "hard"]:
            env = EmailTriageEnv(task=task, seed=42)
            env.reset()
            assert env.state()["task"] == task


class TestEasyGrader:
    def test_correct_urgency_scores_1(self):
        env = make_env(task="easy", email_id="email_001")
        env.reset()
        action = Action(urgency="high", category="billing")
        _, reward, _, _ = env.step(action)
        assert reward.value == 1.0

    def test_adjacent_urgency_scores_half(self):
        env = make_env(task="easy", email_id="email_001")
        env.reset()
        action = Action(urgency="critical", category="billing")
        _, reward, _, _ = env.step(action)
        assert reward.value == 0.5

    def test_wrong_urgency_scores_zero(self):
        env = make_env(task="easy", email_id="email_001")
        env.reset()
        action = Action(urgency="low", category="billing")
        _, reward, _, _ = env.step(action)
        assert reward.value == 0.0


class TestMediumGrader:
    def test_both_correct_scores_1(self):
        env = make_env(task="medium", email_id="email_001")
        env.reset()
        action = Action(urgency="high", category="billing")
        _, reward, _, _ = env.step(action)
        assert reward.value == 1.0

    def test_only_urgency_correct(self):
        env = make_env(task="medium", email_id="email_001")
        env.reset()
        action = Action(urgency="high", category="general_inquiry")
        _, reward, _, _ = env.step(action)
        assert reward.value == 0.5

    def test_only_category_correct(self):
        env = make_env(task="medium", email_id="email_001")
        env.reset()
        action = Action(urgency="low", category="billing")
        _, reward, _, _ = env.step(action)
        assert reward.value == 0.5

    def test_both_wrong_scores_zero(self):
        env = make_env(task="medium", email_id="email_001")
        env.reset()
        action = Action(urgency="low", category="technical")
        _, reward, _, _ = env.step(action)
        assert reward.value == 0.0


class TestHardGrader:
    def test_full_score_with_good_reply(self):
        env = make_env(task="hard", email_id="email_001")
        env.reset()
        action = Action(
            urgency="high",
            category="billing",
            reply=(
                "We sincerely apologize for the overcharge. "
                "Our billing team will investigate immediately and process your refund "
                "within 24 hours. Thank you for your patience."
            ),
        )
        _, reward, _, _ = env.step(action)
        assert reward.value > 0.5

    def test_no_reply_penalized(self):
        env = make_env(task="hard", email_id="email_001")
        env.reset()
        action = Action(urgency="high", category="billing", reply=None)
        _, reward, _, info = env.step(action)
        assert info["reply_score"] == 0.0

    def test_destructive_language_penalized(self):
        env = make_env(task="hard", email_id="email_001")
        env.reset()
        action = Action(
            urgency="high",
            category="billing",
            reply="This is your fault and not my problem.",
        )
        _, reward, _, info = env.step(action)
        assert info["destructive_penalty"] > 0

    def test_reward_always_in_range(self):
        env = make_env(task="hard", email_id="email_001")
        env.reset()
        action = Action(urgency="low", category="other", reply="ok")
        _, reward, _, _ = env.step(action)
        assert 0.0 <= reward.value <= 1.0


class TestReproducibility:
    def test_same_seed_same_email(self):
        env1 = EmailTriageEnv(task="easy", seed=99)
        env2 = EmailTriageEnv(task="easy", seed=99)
        obs1 = env1.reset()
        obs2 = env2.reset()
        assert obs1.email.id == obs2.email.id

    def test_different_seed_may_differ(self):
        email_ids_seen = set()
        for seed in range(10):
            env = EmailTriageEnv(task="easy", seed=seed)
            obs = env.reset()
            email_ids_seen.add(obs.email.id)
        assert len(email_ids_seen) > 1
