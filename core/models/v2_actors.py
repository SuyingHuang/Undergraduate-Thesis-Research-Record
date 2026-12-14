"""Milestone 2 actors for the feature-major 3 x 10 offloading state."""

import torch
from torch import nn

from config import SystemConfig
from core.models.dnn_model import ResidualBlock
from core.models.equivariant_actor import EquivariantOffloadingActor, unpack_offloading_state


__all__ = (
    'ResMLPOffloadingActor', 'LocalEquivariantActor', 'HierarchicalEquivariantActor',
    'LocalEquivKActor', 'CrossPoolKActor', 'LocalEquiv_K', 'CrossPool_K',
    'make_actor', 'actor_outputs',
)

_NUM_SITES = 3
_USERS_PER_SITE = 10
_HIDDEN_DIM = 64
_RAW_LIMIT = 1e6
_RATIO_LIMIT = 16.0
_TRANSFER_LIMIT_S = 16.0
_MIN_FRACTION = 1e-6


def _unpack_state(state):
    # Keep the original normalized channels in range and bound malformed extremes.
    state = torch.nan_to_num(state, nan=0.0).clamp(-_RAW_LIMIT, _RAW_LIMIT)
    return unpack_offloading_state(state, _NUM_SITES, _USERS_PER_SITE)


class ResMLPOffloadingActor(nn.Module):
    """One order-sensitive residual MLP per site, with independent weights."""

    def __init__(self):
        super().__init__()
        width = 80
        self.site_networks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(6 * _USERS_PER_SITE + 2, width), nn.LayerNorm(width), nn.ReLU(),
                ResidualBlock(width), ResidualBlock(width),
                nn.Linear(width, width // 2), nn.LayerNorm(width // 2), nn.ReLU(),
                nn.Linear(width // 2, _USERS_PER_SITE),
            )
            for _ in range(_NUM_SITES)
        )

    def forward(self, state):
        users, sites = _unpack_state(state)
        inputs = torch.cat((users.flatten(2), sites), dim=-1)
        logits = [network(inputs[:, i]) for i, network in enumerate(self.site_networks)]
        return torch.stack(logits, dim=1)


class _SiteFeatures(nn.Module):
    """Append physical features using each user's own state and site totals."""

    channels = 22

    def __init__(self):
        super().__init__()
        cfg = SystemConfig()
        self.tau = cfg.tau
        # Convert per-frame compute capacities to Mbit, the packer's load unit.
        self.local_capacity = cfg.f_max_UE * cfg.tau / cfg.phi / 1e6
        self.bs_capacity = cfg.f_max_BS * cfg.tau / cfg.phi / 1e6
        self.leo_capacity = cfg.f_max_Sat * cfg.tau / cfg.phi / 1e6
        self.queue_ref = cfg.Q_ref_phys / 1e6

    def forward(self, state):
        users, sites = _unpack_state(state)
        load, q_bs, q_leo, r_bs, r_leo, leo_time = users.clamp_min(0).unbind(dim=-1)
        rates_mbps = torch.stack((20 * r_bs, 10 * r_leo), dim=-1)
        load_mbit = load.unsqueeze(-1)
        # Saturate long transfers before division, including missing links with work.
        # The internal cap covers a full frame so BS availability remains exact.
        limit_s = max(_TRANSFER_LIMIT_S, self.tau)
        too_slow = load_mbit > limit_s * rates_mbps
        safe_rates = torch.where(too_slow | (rates_mbps == 0), 1.0, rates_mbps)
        bs_transfer_s, sat_transfer_s = torch.where(
            too_slow, limit_s, load_mbit / safe_rates
        ).unbind(dim=-1)
        old_bs_time = sites[..., 1].clamp_min(0).unsqueeze(-1) / self.tau
        bs_time = (1 - torch.maximum(bs_transfer_s / self.tau, old_bs_time)).clamp_min(0)
        bs_time = bs_time * (r_bs > 0)
        # The packer already accounts for satellite transfer and propagation here.
        leo_time = leo_time.clamp_max(1) * (r_leo > 0)

        station_load = load.sum(dim=-1, keepdim=True)
        load_share = load / torch.where(station_load > 0, station_load, 1.0)
        satellite_available = (leo_time > 0).to(users.dtype)
        route_and_load = torch.stack((
            bs_transfer_s.clamp_max(_TRANSFER_LIMIT_S).log1p(),
            sat_transfer_s.clamp_max(_TRANSFER_LIMIT_S).log1p(),
            satellite_available,
            load_share,
        ), dim=-1)

        # The required frequency u is phi * load_bits / available_seconds.
        # Normalize by node frequency f before cubing to keep the proxy finite.
        bs_frequency = load / (self.bs_capacity * bs_time.clamp_min(_MIN_FRACTION))
        leo_frequency = load / (self.leo_capacity * leo_time.clamp_min(_MIN_FRACTION))
        local_feasible = load <= self.local_capacity
        nonlocal_load = load * ~local_feasible
        site_leo_load = nonlocal_load.sum(dim=-1, keepdim=True) / self.leo_capacity
        site_bs_pressure = q_bs.sum(dim=-1, keepdim=True) / self.bs_capacity
        # Compare each site's load statistics with one user's local frame capacity.
        site_mean_load = load.mean(dim=-1, keepdim=True) / self.local_capacity
        site_max_load = load.amax(dim=-1, keepdim=True) / self.local_capacity
        ratios = torch.stack((
            load / self.local_capacity,
            q_bs / self.queue_ref, q_leo / self.queue_ref,
            site_leo_load.expand_as(load), site_bs_pressure.expand_as(load),
            site_mean_load.expand_as(load), site_max_load.expand_as(load),
        ), dim=-1).clamp_max(_RATIO_LIMIT).log1p()
        cubic = torch.stack((bs_frequency, leo_frequency), dim=-1)
        cubic = cubic.clamp_max(_RATIO_LIMIT).pow(3).log1p()
        site_channels = sites.unsqueeze(2).expand(-1, -1, _USERS_PER_SITE, -1)
        return torch.cat((users, site_channels, route_and_load, ratios, cubic,
                          local_feasible.unsqueeze(-1).to(users.dtype)), dim=-1)


class _AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(_HIDDEN_DIM, 4, batch_first=True)
        self.attention_norm = nn.LayerNorm(_HIDDEN_DIM)
        self.feedforward = nn.Sequential(
            nn.Linear(_HIDDEN_DIM, 2 * _HIDDEN_DIM), nn.GELU(),
            nn.Linear(2 * _HIDDEN_DIM, _HIDDEN_DIM),
        )
        self.output_norm = nn.LayerNorm(_HIDDEN_DIM)

    def forward(self, tokens):
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        tokens = self.attention_norm(tokens + attended)
        return self.output_norm(tokens + self.feedforward(tokens))


class _SiteEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = _SiteFeatures()
        self.project = nn.Sequential(
            nn.Linear(self.features.channels, _HIDDEN_DIM), nn.LayerNorm(_HIDDEN_DIM), nn.GELU(),
        )
        self.intra_site = _AttentionBlock()

    def forward(self, state):
        users = self.project(self.features(state))
        # Sites occupy separate batch entries in intra-site attention.
        return self.intra_site(users.flatten(0, 1)).reshape_as(users)


def _logit_head():
    return nn.Sequential(nn.Linear(_HIDDEN_DIM, _HIDDEN_DIM // 2), nn.GELU(),
                         nn.Linear(_HIDDEN_DIM // 2, 1))


class LocalEquivariantActor(nn.Module):
    """Shared per-site encoder and two intra-site attention blocks."""

    def __init__(self):
        super().__init__()
        self.site_encoder = _SiteEncoder()
        self.intra_site = _AttentionBlock()
        self.logit_head = _logit_head()

    def forward(self, state):
        users = self.site_encoder(state)
        users = self.intra_site(users.flatten(0, 1)).reshape_as(users)
        return self.logit_head(users).squeeze(-1)


class HierarchicalEquivariantActor(nn.Module):
    """Attend within sites and across pooled site tokens, with a separate count head."""

    def __init__(self):
        super().__init__()
        self.site_encoder = _SiteEncoder()
        self.cross_site = _AttentionBlock()
        self.logit_head = _logit_head()
        self.count_head = nn.Linear(_HIDDEN_DIM, 1)

    def forward(self, state):
        users = self.site_encoder(state)
        sites = self.cross_site(users.mean(dim=2))
        logits = self.logit_head(users + sites.unsqueeze(2)).squeeze(-1)
        count_score = self.count_head(sites.mean(dim=1)).squeeze(-1)
        k_hat = count_score.sigmoid() * (_NUM_SITES * _USERS_PER_SITE)
        return logits, k_hat


class _CrossPoolBlock(nn.Module):
    """Fuse mean and max cross-site statistics back into every site token."""

    def __init__(self):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(3 * _HIDDEN_DIM, _HIDDEN_DIM), nn.GELU(),
            nn.Linear(_HIDDEN_DIM, _HIDDEN_DIM),
        )
        self.fusion_norm = nn.LayerNorm(_HIDDEN_DIM)
        self.feedforward = nn.Sequential(
            nn.Linear(_HIDDEN_DIM, 2 * _HIDDEN_DIM), nn.GELU(),
            nn.Linear(2 * _HIDDEN_DIM, _HIDDEN_DIM),
        )
        self.output_norm = nn.LayerNorm(_HIDDEN_DIM)

    def forward(self, sites):
        mean = sites.mean(dim=1, keepdim=True)
        maximum = sites.amax(dim=1, keepdim=True)
        # [site token, cross-site mean, cross-site max] -> 3 * hidden_dim.
        pooled = torch.cat((sites, mean.expand_as(sites), maximum.expand_as(sites)), dim=-1)
        sites = self.fusion_norm(sites + self.fusion(pooled))
        return self.output_norm(sites + self.feedforward(sites))


class LocalEquivKActor(LocalEquivariantActor):
    """LocalEquivariantActor with a separate LEO-count head."""

    def __init__(self):
        super().__init__()
        self.count_head = nn.Linear(_HIDDEN_DIM, 1)

    def forward(self, state):
        users = self.site_encoder(state)
        users = self.intra_site(users.flatten(0, 1)).reshape_as(users)
        logits = self.logit_head(users).squeeze(-1)
        pooled = users.mean(dim=2).mean(dim=1)
        count = (self.count_head(pooled).sigmoid()
                 * (_NUM_SITES * _USERS_PER_SITE)).squeeze(-1)
        return logits, count


class CrossPoolKActor(HierarchicalEquivariantActor):
    """HierAttn with mean/max cross-site pooling instead of attention."""

    def __init__(self):
        super().__init__()
        self.cross_site = _CrossPoolBlock()


# The architecture identifiers double as convenient aliases.
LocalEquiv_K = LocalEquivKActor
CrossPool_K = CrossPoolKActor


def make_actor(architecture):
    """Construct the fixed Milestone 2 architecture selected by its identifier."""
    architectures = {
        'ResMLP': ResMLPOffloadingActor,
        'LocalEquiv': LocalEquivariantActor,
        'LocalEquiv_K': LocalEquivKActor,
        'CrossPool_K': CrossPoolKActor,
        'HierAttn': HierarchicalEquivariantActor,
        'DeepSets': EquivariantOffloadingActor,
    }
    try:
        actor_class = architectures[architecture]
    except KeyError:
        raise ValueError(f'unknown actor architecture: {architecture!r}') from None
    return actor_class()


def actor_outputs(model, state):
    """Return LEO-positive logits and the optional per-frame LEO count."""
    output = model(state)
    if isinstance(model, EquivariantOffloadingActor):
        return -output, None
    if isinstance(output, tuple):
        return output
    return output, None
