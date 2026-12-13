"""Station quota head and candidate construction for the Phase 3B S1 study."""

from hashlib import sha256
from operator import index

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core.models.v2_actors import _NUM_SITES, _USERS_PER_SITE


class QuotaHead(nn.Module):
    """Predict an optional count for each station using shared weights."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 11))

    def forward(self, sites):
        return self.layers(sites)


def backbone_outputs(actor, state):
    """Return the original HierAttn outputs plus its cross-site tokens."""
    users = actor.site_encoder(state)
    sites = actor.cross_site(users.mean(dim=2))
    logits = actor.logit_head(users + sites.unsqueeze(2)).squeeze(-1)
    count_score = actor.count_head(sites.mean(dim=1)).squeeze(-1)
    k_hat = count_score.sigmoid() * (_NUM_SITES * _USERS_PER_SITE)
    return logits, k_hat, sites


def masked_logits(raw, n):
    """Keep classes from zero through each station's optional capacity."""
    classes = torch.arange(raw.shape[-1], device=raw.device)
    n = torch.as_tensor(n, device=raw.device)
    return raw.masked_fill(classes > n.unsqueeze(-1), -torch.inf)


def probabilities(raw, n):
    return masked_logits(raw, n).softmax(dim=-1)


def expectations(probs):
    classes = torch.arange(probs.shape[-1], device=probs.device, dtype=probs.dtype)
    return (probs * classes).sum(dim=-1)


def quota_loss(raw, n, y):
    """Average quota cross-entropy over all stations, including zero capacity."""
    scores = masked_logits(raw, n).reshape(-1, raw.shape[-1])
    targets = torch.as_tensor(y, device=raw.device, dtype=torch.long).reshape(-1)
    return F.cross_entropy(scores, targets)


def optional_totals(forecast, mandatory, n, mu):
    """Round the original count forecast and the learned optional total."""
    available = int(np.sum(n))
    k0 = round(float(forecast)) - int(mandatory)
    kq = round(float(np.sum(mu, dtype=np.float64)))
    return int(np.clip(k0, 0, available)), int(np.clip(kq, 0, available))


def _station_rankings(topk):
    stations, users = topk.optional.shape
    rankings = [[] for _ in range(stations)]
    for user in topk.ranking:
        rankings[user // users].append(user)
    return rankings


def allocate(k, mu, topk, logits):
    """Allocate exactly k optional users by smallest marginal squared error."""
    rankings = _station_rankings(topk)
    k = index(k)
    if not 0 <= k <= len(topk.ranking):
        raise ValueError('optional total exceeds decoder capacity or is negative')
    mu = np.asarray(mu, dtype=float)
    scores = np.asarray(logits, dtype=float).ravel()
    stations = len(rankings)
    if stations > _NUM_SITES or mu.shape not in ((stations,), (_NUM_SITES,)):
        raise ValueError('expect quota means for the decoder stations')
    if scores.size != topk.optional.size:
        raise ValueError('one original logit is required per decoder user')

    q = np.zeros(_NUM_SITES, dtype=int)
    for _ in range(k):
        _, _, station = min(
            (2 * q[i] + 1 - 2 * mu[i], -scores[users[q[i]]], i)
            for i, users in enumerate(rankings) if q[i] < len(users)
        )
        q[station] += 1
    return q


def station_mask(topk, q):
    """Apply the station quotas to the decoder's legal zero-optional mask."""
    rankings = _station_rankings(topk)
    quotas = tuple(map(index, q))
    stations = len(rankings)
    if len(quotas) not in (stations, _NUM_SITES) or any(quotas[stations:]):
        raise ValueError('expect one quota per decoder station')

    mask = topk.prefix(0)
    flat = mask.ravel()
    for users, count in zip(rankings, quotas):
        if not 0 <= count <= len(users):
            raise ValueError('station quota exceeds decoder capacity or is negative')
        flat[users[:count]] = 0
    return mask


def candidate_batch(topk, k, q=None):
    """Build MultiScale prefixes, optionally replacing the target-count mask."""
    k = index(k)
    available = len(topk.ranking)
    sizes = (0, 2, 4, 6, k) if k >= 7 else (0, k - 1, k, k + 1, k + 2)
    counts = dict.fromkeys(np.clip(sizes, 0, available))
    target = np.clip(k, 0, available)

    masks = {}
    for count in counts:
        mask = station_mask(topk, q) if q is not None and count == target else topk.prefix(count)
        masks.setdefault(mask.tobytes(), mask)
    return list(masks.values())


def head_hash(head):
    """Hash the head's named tensors independently of device and storage layout."""
    digest = sha256()
    for name, tensor in sorted(head.state_dict().items()):
        values = tensor.detach().cpu().contiguous()
        digest.update(f'{name}:{values.dtype}:{tuple(values.shape)}\n'.encode('utf-8'))
        digest.update(values.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
