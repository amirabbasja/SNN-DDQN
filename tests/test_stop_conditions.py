"""Exercise trainer stopping methods without importing GPU/environment dependencies."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def trainer_class(name):
    tree = ast.parse((ROOT / f"{name}.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef)
                and (node.name.startswith('_stopTraining_') or node.name == '_finishIfLimitReached')]
    namespace = {'os': os, 'json': json}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(ROOT / f'{name}.py'), 'exec'), namespace)
    return namespace[name]


class StopConditionsTest(unittest.TestCase):
    def agents(self, config, steps=0):
        for name in ('PPO', 'DDQN'):
            agent = trainer_class(name)()
            agent.stop_condition = config
            agent.overallTimestep = steps
            agent.avgReward = 12
            agent.sessionName = 'test'
            yield agent

    def test_omitted_and_null_limits(self):
        for config in ({}, dict.fromkeys(('maxEpisodes', 'maxAvgPoint', 'maxTimesteps'))):
            for agent in self.agents(config, 2_000_000):
                self.assertFalse(agent._finishIfLimitReached(10000))

    def test_episode_only(self):
        for agent in self.agents({'maxEpisodes': 3}):
            self.assertFalse(agent._stopTraining_maxEpisodes(2))
            self.assertTrue(agent._stopTraining_maxEpisodes(3))
            self.assertFalse(agent._stopTraining_maxAvgPoint(100))
            self.assertFalse(agent._stopTraining_maxTimesteps())

    def test_reward_only(self):
        for agent in self.agents({'maxAvgPoint': -10}):
            self.assertFalse(agent._stopTraining_maxAvgPoint(-11))
            self.assertTrue(agent._stopTraining_maxAvgPoint(-10))
            self.assertFalse(agent._stopTraining_maxEpisodes(100))

    def test_exact_step_boundary_and_resume(self):
        for agent in self.agents({'maxTimesteps': 1_000_000}, 999_998):
            self.assertFalse(agent._stopTraining_maxTimesteps(1))
            self.assertTrue(agent._stopTraining_maxTimesteps(2))
            agent.overallTimestep = 1_000_000
            self.assertTrue(agent._stopTraining_maxTimesteps())
            agent.overallTimestep += 1
            self.assertTrue(agent._stopTraining_maxTimesteps())

    def test_finish_metadata_and_restart_prevention(self):
        old_cwd = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as directory:
                os.chdir(directory)
                Path('run').mkdir()
                for config, expected in (
                    ({'maxTimesteps': 10}, 'maxTimesteps'),
                    ({'maxAvgPoint': 12}, 'maxAvgPoint'),
                    ({'maxEpisodes': 3}, 'maxEpisodes'),
                    ({'maxEpisodes': 3, 'maxAvgPoint': 12, 'maxTimesteps': 10},
                     'maxAvgPoint and maxEpisodes and maxTimesteps'),
                ):
                    for agent in self.agents(config, 8):
                        agent.runSavePath = 'run'
                        for path in ('conf.json', 'run/conf.json'):
                            Path(path).write_text(json.dumps({'finished': False, 'stop_condition': config}))
                        self.assertTrue(agent._finishIfLimitReached(3, 2))
                        details = json.loads(Path('run/training_details.json').read_text())
                        self.assertEqual(details['stopReason'], expected)
                        self.assertEqual(details['overallTimestep'], 10)
                        for path in ('conf.json', 'run/conf.json'):
                            self.assertTrue(json.loads(Path(path).read_text())['finished'])
        finally:
            os.chdir(old_cwd)


if __name__ == '__main__':
    unittest.main()
