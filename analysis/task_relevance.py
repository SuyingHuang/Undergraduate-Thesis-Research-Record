"""Matched actors with explicit, sample-specific offloading eligibility."""
import hashlib

import numpy as np
import torch
from torch import nn

from core.agents.lda_agent import LDAAgent
from core.models.dnn_model import OffloadingActor
from core.models.tcopq import check_local_feasibility


ARMS = ('full_with_mask', 'gated_with_mask')


def append_eligibility(states, active):
    if states.shape[:-1] != active.shape[:-2]:
        raise ValueError('state and eligibility batch dimensions differ')
    return np.concatenate((states, active.reshape(*states.shape[:-1], -1)),
                          axis=-1).astype(np.float32)


class EligibilityActor(OffloadingActor):
    def __init__(self, cfg, arm):
        if arm not in ARMS:
            raise ValueError(f'unknown arm: {arm}')
        super().__init__(cfg.J, num_bs=cfg.I, hidden_dim=cfg.hidden_dim)
        self.arm = arm
        self.task_count = cfg.I * cfg.J
        self.raw_width = self.input_dim
        self.bs_count = cfg.I
        self.input_dim += self.task_count
        self.input_proj = nn.Linear(self.input_dim, cfg.hidden_dim)
        nn.init.orthogonal_(self.input_proj.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.zeros_(self.input_proj.bias)

    def prepare_input(self, state):
        if state.shape[-1] != self.input_dim:
            raise ValueError('actor requires sample-specific eligibility')
        if self.arm == 'full_with_mask':
            return state
        masked = state.clone()
        active = state[..., self.raw_width:]
        starts = (0, 3 * self.task_count + 2 * self.bs_count,
                  4 * self.task_count + 2 * self.bs_count,
                  5 * self.task_count + 2 * self.bs_count)
        for start in starts:
            masked[..., start:start + self.task_count] *= active
        return masked

    def forward(self, state):
        return super().forward(self.prepare_input(state))


class EligibilityAgent(LDAAgent):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.raw_width = 6 * cfg.I * cfg.J + 2 * cfg.I
        self.current_active = None
        self.channel_hash = hashlib.sha256()
        self.actors = nn.ModuleList([
            EligibilityActor(cfg, cfg.relevance_arm) for _ in range(cfg.I)
        ]).to(self.device)
        self.optimizers = [torch.optim.Adam(actor.parameters(), lr=cfg.lr)
                           for actor in self.actors]
        for actor in self.actors:
            actor.register_forward_pre_hook(self._augment_inference)

    def _augment_inference(self, _module, inputs):
        states = inputs[0]
        if states.shape[-1] == self.raw_width:
            if self.current_active is None:
                raise RuntimeError('no eligibility supplied for this frame')
            active = torch.as_tensor(self.current_active.reshape(-1),
                                     dtype=states.dtype, device=states.device)
            active = active.expand(*states.shape[:-1], -1)
            states = torch.cat((states, active), dim=-1)
        return (states,)

    def select_action(self, env, workload, r_bs, r_sat, t_prop, t=0):
        self.current_active = check_local_feasibility(
            workload, np.full_like(workload, self.cfg.f_max_UE), self.cfg) == 0
        for array in (r_bs, r_sat, t_prop):
            self.channel_hash.update(np.ascontiguousarray(array).view(np.uint8))
        return super().select_action(env, workload, r_bs, r_sat, t_prop, t=t)

    def store_experience(self, state_tensor, best_action_b, offload_mask=None):
        if not np.array_equal(offload_mask, self.current_active):
            raise ValueError('inference and replay eligibility differ')
        augmented = self._augment_inference(None, (state_tensor,))[0]
        super().store_experience(augmented, best_action_b, offload_mask)
