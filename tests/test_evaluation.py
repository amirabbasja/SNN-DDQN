"""Check evaluation isolation, deterministic actions and episode boundaries."""

import copy
import random
import unittest

import numpy as np
import torch

from evaluation import evaluate_controller
from models import qNetwork_ANN, qNetwork_SNN


class InferencePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.tensor([0.0, 2.0]))
        self.register_buffer("calls", torch.tensor(0))

    def forward(self, observation):
        assert not self.training
        assert not torch.is_grad_enabled()
        self.calls.add_(1)
        torch.rand(1)
        return self.scores.unsqueeze(0), None


class FrozenNormalizer:
    def __init__(self):
        self.count = 10

    def normalize(self, observation, update=True):
        assert update is False
        self.count += 1  # Even incidental mutations must stay in the copy.
        return observation


class EvaluationEnv:
    def __init__(self, end="terminated", fail=False):
        self.end = end
        self.fail = fail
        self.closed = False
        self.starts = []
        self.actions = []
        self.rewards = []

    def reset(self, initState, seed):
        self.starts.append((copy.deepcopy(initState), seed))
        self.steps = 0
        self.observation = np.array(initState, dtype=np.float32)
        return self.observation, {}

    def step(self, action):
        if self.fail:
            raise RuntimeError("simulation failed")
        self.actions.append(action)
        self.steps += 1
        reward = random.random() + np.random.random() + torch.rand(1).item()
        self.rewards.append(reward)
        self.observation[0] += 0.01
        return (self.observation, reward,
                self.end == "terminated" and self.steps == 2,
                self.end == "truncated" and self.steps == 2,
                {"isWon": self.end == "terminated", "state": self.observation})

    def close(self):
        self.closed = True
        # Cleanup is also inside the isolated RNG scope.
        random.random()
        np.random.random()
        torch.rand(1)


class EvaluationTest(unittest.TestCase):
    def test_fixed_cases_greedy_actions_and_training_state_unchanged(self):
        policy = InferencePolicy().train()
        policy.scores.grad = torch.ones_like(policy.scores)
        optimizer = torch.optim.Adam(policy.parameters())
        optimizer.step()
        before_parameters = copy.deepcopy(policy.state_dict())
        before_optimizer = copy.deepcopy(optimizer.state_dict())
        before_grad = policy.scores.grad.clone()
        normalizer = FrozenNormalizer()
        env = EvaluationEnv()
        cases = [{"initState": [0.2, 0.0]}, {"initState": [1.2, 0.0], "seed": 42}]
        original_cases = copy.deepcopy(cases)

        results = evaluate_controller(policy, lambda: env, cases, 5, normalizer=normalizer)

        self.assertEqual(env.starts, [([0.2, 0.0], 0), ([1.2, 0.0], 42)])
        self.assertEqual(env.actions, [1, 1, 1, 1])
        self.assertEqual(cases, original_cases)
        self.assertEqual(normalizer.count, 10)
        self.assertTrue(policy.training)
        self.assertTrue(env.closed)
        for name, value in policy.state_dict().items():
            torch.testing.assert_close(value, before_parameters[name], rtol=0, atol=0)
        torch.testing.assert_close(policy.scores.grad, before_grad, rtol=0, atol=0)
        for key, value in optimizer.state_dict()["state"][0].items():
            torch.testing.assert_close(value, before_optimizer["state"][0][key], rtol=0, atol=0)
        self.assertEqual([row["timesteps"] for row in results], [2, 2])
        self.assertAlmostEqual(results[0]["return"], sum(env.rewards[:2]))
        self.assertAlmostEqual(results[1]["return"], sum(env.rewards[2:]))
        np.testing.assert_allclose(results[0]["finalObservation"], [0.22, 0.0])
        np.testing.assert_allclose(results[0]["info"]["state"], [0.22, 0.0])

    def test_rng_restored_on_success_and_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                random.seed(123)
                np.random.seed(123)
                torch.manual_seed(123)
                expected = (random.random(), np.random.random(), torch.rand(3))
                random.seed(123)
                np.random.seed(123)
                torch.manual_seed(123)
                policy = InferencePolicy().eval()
                env = EvaluationEnv(fail=fail)

                def make_env():
                    random.random()
                    np.random.random()
                    torch.rand(1)
                    return env

                if fail:
                    with self.assertRaisesRegex(RuntimeError, "simulation failed"):
                        evaluate_controller(policy, make_env, [{"initState": [0.2, 0]}], 5)
                else:
                    evaluate_controller(policy, make_env, [{"initState": [0.2, 0]}], 5)
                self.assertEqual(random.random(), expected[0])
                self.assertEqual(np.random.random(), expected[1])
                torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)
                self.assertFalse(policy.training)
                self.assertTrue(env.closed)

    def test_episode_limits(self):
        for end, steps, capped in (("terminated", 2, False), ("truncated", 2, False), (None, 3, True)):
            with self.subTest(end=end):
                env = EvaluationEnv(end=end)
                result, = evaluate_controller(
                    InferencePolicy(), lambda: env, [{"initState": [0.2, 0]}], 3
                )
                self.assertEqual(result["timesteps"], steps)
                self.assertEqual(result["terminated"], end == "terminated")
                self.assertEqual(result["truncated"], end != "terminated")
                self.assertEqual(result["stepLimitReached"], capped)

    def test_ann_and_snn_with_existing_training_graph(self):
        for policy in (qNetwork_ANN([2, 4, 2]),
                       qNetwork_SNN([2, 4, 2], beta=0.95, tSteps=3, DEBUG=True)):
            with self.subTest(policy=type(policy).__name__):
                output, _ = policy(torch.ones(1, 2))
                before = {name: value.clone() for name, value in policy.named_buffers()}
                before_info = copy.deepcopy(getattr(policy, "info", None))
                env = EvaluationEnv()
                evaluate_controller(policy, lambda: env, [{"initState": [0.2, 0]}], 3)
                for name, value in policy.named_buffers():
                    torch.testing.assert_close(value, before[name], rtol=0, atol=0)
                self.assertEqual(getattr(policy, "info", None), before_info)
                output.sum().backward()  # Evaluation must not invalidate pending training.

    def test_repeated_evaluation_is_reproducible(self):
        policy = InferencePolicy()
        results = []
        for _ in range(2):
            env = EvaluationEnv()
            results.append(evaluate_controller(policy, lambda: env, [{"initState": [0.2, 0]}], 3))
        self.assertEqual(results[0][0]["return"], results[1][0]["return"])

    def test_100_predefined_cases(self):
        cases = [{"initState": [float(angle), 0.0]} for angle in np.linspace(0.1, 2.2, 100)]
        env = EvaluationEnv()
        results = evaluate_controller(InferencePolicy(), lambda: env, cases, 3)
        self.assertEqual(len(results), 100)
        self.assertEqual([state for state, _ in env.starts], [case["initState"] for case in cases])


if __name__ == "__main__":
    unittest.main()
