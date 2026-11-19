"""Environment construction must not depend on the policy RNG seed."""
import hashlib
import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import torch

from analysis.run_task_input_oracle import make_workloads
from analysis.task_relevance import ARMS, EligibilityAgent
from main import run_simulation
from tests.helpers import small_config
from utils.reproducibility import set_seed


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


class RecordingAgent(EligibilityAgent):
    def __init__(self, cfg):
        super().__init__(cfg)
        digest = hashlib.sha256()
        for parameter in self.actors.parameters():
            digest.update(parameter.detach().cpu().numpy().tobytes())
        self.initial_parameter_hash = digest.hexdigest()


class EnvironmentPolicySeedTests(unittest.TestCase):
    def test_environment_pools_and_channels_ignore_policy_seed(self):
        torch.set_num_threads(1)
        records = []
        for environment in (30001, 30002):
            for policy in (42, 123):
                for arm in ARMS:
                    cfg = small_config()
                    cfg.I, cfg.J, cfg.hidden_dim = 1, 3, 16
                    cfg.sim_frames = 8
                    cfg.batch_size, cfg.memory_capacity = 1, 4
                    cfg.relevance_arm = arm
                    cfg._update_bandwidth_params()
                    workloads = make_workloads(cfg, cfg.sim_frames, environment)
                    set_seed(policy, use_cuda=False)
                    with redirect_stdout(io.StringIO()):
                        env, agent = run_simulation(
                            cfg, RecordingAgent, preset_L=workloads, seed=environment)
                    self.assertGreater(len(agent.loss_history), 0)
                    records.append({
                        'environment': environment, 'policy': policy,
                        'channel': agent.channel_hash.hexdigest(),
                        'sat_pool': array_hash(env.sat_channel._sample_pool),
                        'uav_pool': array_hash(env.uavr_channel._sample_pool),
                        'initial': agent.initial_parameter_hash,
                    })
        for environment in (30001, 30002):
            matched = [r for r in records if r['environment'] == environment]
            for key in ('channel', 'sat_pool', 'uav_pool'):
                self.assertEqual(len({r[key] for r in matched}), 1, key)
        for key in ('channel', 'sat_pool', 'uav_pool'):
            self.assertNotEqual(records[0][key], records[4][key], key)
        for policy in (42, 123):
            matched = [r for r in records if r['policy'] == policy]
            self.assertEqual(len({r['initial'] for r in matched}), 1)
        self.assertNotEqual(records[0]['initial'], records[2]['initial'])


if __name__ == '__main__':
    unittest.main()
