"""Exercise evaluation milestones through the actual PPO and DDQN training loops."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from DDQN import DDQN
from PPO import PPO
from evaluation import PeriodicEvaluation, evaluate_controller
from models import qNetwork_ANN
from utils import ObservationNormalizer_RMS, saveModel

ROOT = Path(__file__).resolve().parents[1]


class TinyElbow(gym.Env):
    instances = []

    def __init__(self, episode_steps=2, **kwargs):
        self.episode_steps = episode_steps
        self.observation_space = gym.spaces.Box(-10, 10, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.total_steps = 0
        self.starts = []
        self.closed = False
        self.instances.append(self)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.array((options or {}).get("initState", [0.2, 0.0]), dtype=np.float32)
        self.starts.append(self.state.copy())
        self.steps = 0
        return self.state.copy(), {}

    def step(self, action):
        self.steps += 1
        self.total_steps += 1
        self.state[0] += 0.01
        done = self.steps >= self.episode_steps
        return self.state.copy(), float(self.steps), done, False, {"isWon": done}

    def close(self):
        self.closed = True


def evaluation_options():
    return {
        "intervalEpisodes": 10000,
        "numEpisodes": 100,
        "maxNumTimeSteps": 5,
        "initialAnglesRad": np.linspace(0.1, 2.2, 100).tolist(),
        "initialVelocityRadPerSec": 0.0,
        "initialMuscleActivation": 0.0,
    }


class EvaluationScheduleTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        old_cwd = os.getcwd()
        self.addCleanup(os.chdir, old_cwd)
        os.chdir(temporary.name)
        Path("run").mkdir()
        for name in ("conf.json", "run/conf.json"):
            Path(name).write_text('{"finished": false}')
        TinyElbow.instances.clear()
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch("DDQN.plotEpisodeReward"))
        self.enterContext(patch("DDQN.plotTrainingProcess"))
        self.enterContext(patch("DDQN.plotGradientNorms"))
        self.enterContext(patch.object(PPO, "plotProgress"))
        self.enterContext(patch.object(DDQN, "saveActionsToPickle"))

    def agent(self, algorithm, start, end, stop_condition=None, enabled=True,
              resume=False, backup=False, normalizer=None):
        args = json.loads((ROOT / "confExamples" / f"{algorithm}_conf.json").read_text())
        args.update({
            "env": TinyElbow(), "envName": "TinyElbow", "env_options": {},
            "stateSize": (2,), "action_space": [0, 1], "customEnvironment": True,
            "run_save_path": "run", "continue_run": resume, "debug": True,
            "local_backup": backup, "upload_to_cloud": False,
            "stop_condition": stop_condition or {},
        })
        if normalizer is not None:
            args["customEnvironment"] = False
            args["env_options"].update(observationNormalization=True, obsNormalizer=normalizer)
        if enabled:
            args["algorithm_options"]["evaluation"] = evaluation_options()
        actor = qNetwork_ANN([2, 4, 2])
        if algorithm == "PPO":
            critic = qNetwork_ANN([2, 4, 1])
            args["algorithm_options"].update({
                "maxEpisodesCount": end, "timeStepsPerBatch": 20, "nUpdatesPerIteration": 1,
            })
            agent = PPO("test", args, {
                "actorNetwork": actor, "criticNetwork": critic,
                "optimActor": torch.optim.Adam(actor.parameters()),
                "optimCritic": torch.optim.Adam(critic.parameters()),
            })
        else:
            target = qNetwork_ANN([2, 4, 2])
            target.load_state_dict(actor.state_dict())
            args["network"] = "ann"
            args["algorithm_options"].update({"nEpisodes": end, "batch": 2, "numUpdateTS": 1})
            agent = DDQN("test", args, {
                "qNetwork_model": actor, "targetNetwork_model": target,
                "optimizer_main": torch.optim.Adam(actor.parameters()),
                "optimizer_target": torch.optim.Adam(target.parameters()),
            })
        if not resume:
            agent.startEpisode = start
        agent._printProgress = lambda *args, **kwargs: 0
        return agent

    def run_agent(self, agent):
        if isinstance(agent, PPO):
            return agent.learn()
        return agent.train()

    def test_exact_boundary_then_training_resumes(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                agent = self.agent(algorithm, 9998, 10002)
                observations = []

                def observe_evaluation(*args, **kwargs):
                    optimizer = agent.optimActor if algorithm == "PPO" else agent.optimizer_main
                    observations.append((len(agent.lstHistory), agent.overallTimestep, bool(optimizer.state)))
                    return evaluate_controller(*args, **kwargs)

                with patch("evaluation.evaluate_controller", side_effect=observe_evaluation):
                    self.run_agent(agent)
                self.assertEqual(observations, [(2, 4, True)])
                self.assertEqual(agent.evaluation.latest_result["trainingEpisode"], 10000)
                self.assertEqual(len(agent.evaluation.latest_result["episodes"]), 100)
                self.assertEqual(len(agent.lstHistory), 4)
                self.assertEqual(agent.overallTimestep, 8)
                self.assertEqual(agent.env.total_steps, 8)
                self.assertFalse(agent.env.closed)
                if algorithm == "DDQN":
                    self.assertEqual(agent.mem.len, 8)

    def test_final_milestone_for_episode_and_step_limits(self):
        for algorithm in ("PPO", "DDQN"):
            for stop in ({}, {"maxEpisodes": 20000}, {"maxTimesteps": 2}):
                with self.subTest(algorithm=algorithm, stop=stop):
                    # The empty stop condition exercises the algorithm's own episode cap.
                    agent = self.agent(algorithm, 19999, 20000 if not stop else 20005, stop)
                    self.run_agent(agent)
                    self.assertEqual(agent.evaluation.last_episode, 20000)
                    self.assertEqual(len(agent.evaluation.latest_result["episodes"]), 100)
                    self.assertEqual(len(agent.lstHistory), 1)
                    self.assertEqual(agent.overallTimestep, 2)

    def test_evaluation_optional_and_no_duplicate_milestones(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                agent = self.agent(algorithm, 9999, 10000, enabled=False)
                with patch("evaluation.evaluate_controller") as evaluator:
                    self.run_agent(agent)
                    evaluator.assert_not_called()
                self.assertIsNone(agent.evaluation.latest_result)
        evaluation = PeriodicEvaluation(evaluation_options(), TinyElbow(), {})
        with patch("evaluation.evaluate_controller", return_value=[]) as evaluator:
            for episode in (0, 9999, 10000, 10000, 10001, 19999, 20000):
                evaluation.run_if_due(episode, None)
            self.assertEqual(evaluator.call_count, 2)

    def test_ppo_single_step_batch_at_milestone_stays_finite(self):
        agent = self.agent("PPO", 9999, 10000)
        agent.env.episode_steps = 1
        agent.learn()
        self.assertEqual(agent.evaluation.last_episode, 10000)
        self.assertEqual(agent.overallTimestep, 1)
        for network in (agent.actorNetwork, agent.criticNetwork):
            self.assertTrue(all(torch.isfinite(parameter).all() for parameter in network.parameters()))
        self.assertTrue(np.isfinite(agent.actorLossMem).all())
        self.assertTrue(np.isfinite(agent.criticLossMem).all())

    def test_registered_environment_preserves_wrappers_and_starting_states(self):
        env_id = "EvaluationScheduleTest-v0"
        gym.register(env_id, entry_point=TinyElbow, max_episode_steps=1)
        self.addCleanup(gym.envs.registry.pop, env_id)
        training_env = gym.make(env_id, episode_steps=5)
        self.addCleanup(training_env.close)
        evaluator = PeriodicEvaluation(evaluation_options(), training_env, {})
        result = evaluator.run_if_due(10000, qNetwork_ANN([2, 4, 2]))
        self.assertTrue(all(row["timesteps"] == 1 and row["truncated"] for row in result["episodes"]))
        self.assertEqual(training_env.unwrapped.total_steps, 0)
        evaluation_env = TinyElbow.instances[-1]
        np.testing.assert_allclose(
            np.array(evaluation_env.starts)[:, 0], evaluation_options()["initialAnglesRad"]
        )
        self.assertTrue(evaluation_env.closed)

    def test_checkpoint_matches_evaluated_policy_and_resume_does_not_repeat(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                normalizer = ObservationNormalizer_RMS((2,), clipRange=2)
                agent = self.agent(algorithm, 9998, 10000, backup=True, normalizer=normalizer)
                evaluated_weights = []

                def observe(network, *args, **kwargs):
                    evaluated_weights.append(copy.deepcopy(network.state_dict()))
                    before = copy.deepcopy(normalizer.state_dict())
                    counters = (agent.overallTimestep, len(agent.lstHistory))
                    result = evaluate_controller(network, *args, **kwargs)
                    for key in ("mean", "var", "count", "clipRange"):
                        np.testing.assert_array_equal(normalizer.state_dict()[key], before[key])
                    self.assertEqual(counters, (agent.overallTimestep, len(agent.lstHistory)))
                    return result

                with patch("evaluation.evaluate_controller", side_effect=observe):
                    self.run_agent(agent)
                path = Path("run") / agent.saveFileName
                checkpoint = torch.load(path, weights_only=False)
                self.assertEqual(checkpoint["evaluation_state"], {"lastEpisode": 10000})
                network_key = "actor_network_state_dict" if algorithm == "PPO" else "qNetwork_state_dict"
                for key, value in evaluated_weights[0].items():
                    torch.testing.assert_close(checkpoint[network_key][key], value, rtol=0, atol=0)
                result_path = Path("run/evaluation/episode_00010000.json")
                saved = json.loads(result_path.read_text())
                self.assertEqual(saved["trainingEpisode"], 10000)
                self.assertEqual(saved["summary"]["numSuccesses"], 100)
                self.assertEqual(saved["summary"]["stdReturn"], 0)
                self.assertEqual(len(saved["episodes"]), 100)
                self.assertEqual(saved["episodes"][0]["initialState"], [0.1, 0])
                self.assertEqual(saved["episodes"][-1]["seed"], 99)
                original_json = result_path.read_bytes()

                resumed = self.agent(algorithm, 0, 10002, resume=True, backup=True,
                                     normalizer=ObservationNormalizer_RMS((2,)))
                self.assertEqual(resumed.startEpisode, 10000)
                self.assertEqual(resumed.overallTimestep, 4)
                self.assertEqual(resumed.evaluation.last_episode, 10000)
                for key in ("mean", "var", "count", "clipRange"):
                    np.testing.assert_array_equal(resumed.normalizer.state_dict()[key], normalizer.state_dict()[key])
                with patch("evaluation.evaluate_controller") as evaluator:
                    self.run_agent(resumed)
                    evaluator.assert_not_called()
                self.assertEqual(resumed.overallTimestep, 8)
                self.assertEqual(resumed.env.total_steps, 4)
                self.assertEqual(result_path.read_bytes(), original_json)

    def test_legacy_boundary_checkpoint_evaluates_before_final_stop(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                agent = self.agent(algorithm, 9999, 10000, backup=True)
                self.run_agent(agent)
                path = Path("run") / agent.saveFileName
                checkpoint = torch.load(path, weights_only=False)
                for key in ("evaluation_state", "normalizer_state", "completedEpisodes"):
                    checkpoint.pop(key, None)
                saveModel(checkpoint, path)
                resumed = self.agent(algorithm, 0, 10000, {"maxEpisodes": 10000}, resume=True, backup=True)
                self.assertEqual(resumed.startEpisode, 10000)
                with patch("evaluation.evaluate_controller", wraps=evaluate_controller) as evaluator:
                    self.run_agent(resumed)
                    self.assertEqual(evaluator.call_count, 1)
                self.assertEqual(resumed.env.total_steps, 0)
                self.assertEqual(len(list(Path("run/evaluation").glob("episode_*.json"))), 1)
                saved = torch.load(path, weights_only=False)
                self.assertEqual(saved["evaluation_state"], {"lastEpisode": 10000})

    def test_failed_result_and_checkpoint_writes_preserve_previous_files(self):
        evaluator = PeriodicEvaluation(evaluation_options(), TinyElbow(), {}, "run/evaluation")
        policy = qNetwork_ANN([2, 4, 2])
        evaluator.run_if_due(10000, policy)
        path = Path("run/evaluation/episode_00010000.json")
        original = path.read_bytes()
        evaluator.load_state_dict({"lastEpisode": 0})

        def interrupted_json(data, stream, **kwargs):
            stream.write('{"partial":')
            raise OSError("disk write failed")

        with patch("evaluation.json.dump", side_effect=interrupted_json):
            with self.assertRaises(OSError):
                evaluator.run_if_due(10000, policy)
        self.assertEqual(evaluator.last_episode, 0)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(path.with_suffix(".json.tmp").exists())

        checkpoint_path = Path("run/checkpoint.pth")
        saveModel({"marker": 1}, checkpoint_path)

        def interrupted_checkpoint(data, location):
            Path(location).write_bytes(b"partial")
            raise OSError("disk write failed")

        with patch("utils.torch.save", side_effect=interrupted_checkpoint):
            with self.assertRaises(OSError):
                saveModel({"marker": 2}, checkpoint_path)
        self.assertEqual(torch.load(checkpoint_path, weights_only=False), {"marker": 1})
        self.assertFalse(Path(str(checkpoint_path) + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()
