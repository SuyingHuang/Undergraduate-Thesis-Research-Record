"""Shared actor for the feature-major state produced by get_input_vector."""

import torch
from torch import nn


def unpack_offloading_state(state, num_bs, num_users):
    """Return normalized user and station features in [batch, BS, user] order."""
    if state.ndim == 1:
        state = state.unsqueeze(0)
    user_count = num_bs * num_users
    block_sizes = (user_count,) * 3 + (num_bs,) * 2 + (user_count,) * 3
    if state.ndim != 2 or state.shape[-1] != sum(block_sizes):
        raise ValueError(f"expected [batch, {sum(block_sizes)}] offloading state")

    load, q_bs, q_sat, energy, time_left, r_bs, r_sat, sat_time = state.split(
        block_sizes, dim=-1
    )
    users = torch.stack((load, q_bs, q_sat, r_bs, r_sat, sat_time), dim=-1)
    stations = torch.stack((energy, time_left), dim=-1)
    return users.reshape(state.shape[0], num_bs, num_users, 6), stations


class SetContext(nn.Module):
    """Share a residual update across members of a set using mean and max."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, members):
        mean = members.mean(dim=-2, keepdim=True)
        maximum = members.amax(dim=-2, keepdim=True)
        context = torch.cat((members, mean.expand_as(members), maximum.expand_as(members)), dim=-1)
        return self.norm(members + self.fusion(context))


class EquivariantOffloadingActor(nn.Module):
    """Score BS (b=1) versus LEO (b=0) for every user with one set of weights."""

    def __init__(self, num_bs=3, num_users=10, hidden_dim=64):
        super().__init__()
        if min(num_bs, num_users, hidden_dim) < 1:
            raise ValueError("actor dimensions must be positive")
        self.num_bs = num_bs
        self.num_users = num_users
        self.input_dim = num_bs * (6 * num_users + 2)
        self.encoder = nn.Sequential(nn.Linear(12, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.intra_bs = SetContext(hidden_dim)
        self.global_satellite = SetContext(hidden_dim)
        head_dim = max(1, hidden_dim // 2)
        self.head = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(), nn.Linear(head_dim, 1))

    def forward(self, state):
        users, stations = unpack_offloading_state(state, self.num_bs, self.num_users)
        load, _, _, r_bs, r_sat, sat_time = users.unbind(dim=-1)
        # L is in Mbit, while the rates are normalized by 20 and 10 Mbit/s.
        # A finite capped transfer estimate also covers absent RF links.
        bs_transfer_s = (load / r_bs.clamp_min(1e-6) / 20).clamp(0, 10)
        sat_transfer_s = (load / r_sat.clamp_min(1e-6) / 10).clamp(0, 10)
        satellite_available = ((r_sat > 0) & (sat_time > 0)).to(users.dtype)
        load_share = load / load.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        derived = torch.stack(
            (bs_transfer_s, sat_transfer_s, satellite_available, load_share), dim=-1
        )
        station_features = stations.unsqueeze(2).expand(-1, -1, self.num_users, -1)
        inputs = torch.cat((users, station_features), dim=-1).clamp_min(0).log1p()
        encoded = self.encoder(torch.cat((inputs, derived), dim=-1))
        station_context = self.intra_bs(encoded)
        global_context = self.global_satellite(station_context.flatten(1, 2)).reshape_as(encoded)
        return self.head(global_context).squeeze(-1)
