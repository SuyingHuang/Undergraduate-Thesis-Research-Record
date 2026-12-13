"""Site features and station quota training on the main learner's replay batch."""

from copy import deepcopy
from hashlib import sha256
from operator import index
from time import perf_counter

import numpy as np
import torch
from torch import nn

from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3b_model import head_hash, quota_loss


def sites_of(actor, state):
    """Compute cross-site tokens without running the actor's output heads."""
    users = actor.site_encoder(state)
    return actor.cross_site(users.mean(dim=2))


class Anchor(nn.Module):
    """Freeze the two feature modules at their current weights."""

    def __init__(self, actor):
        super().__init__()
        self.site_encoder = deepcopy(actor.site_encoder)
        self.cross_site = deepcopy(actor.cross_site)
        self.eval().requires_grad_(False)

    def forward(self, state):
        return sites_of(self, state)


def _counts(optional, b):
    m3.require(optional.shape == b.shape == (3, 10), 'expected 3x10 quota labels')
    m3.require(np.all((b == 0) | (b == 1)), 'expected a binary committed action')
    return optional.sum(axis=1, dtype=np.int64), (optional & (b == 0)).sum(axis=1, dtype=np.int64)


def label(work, local, b, bs_ok, sat_ok):
    """Return the optional mask, station capacities and selected optional counts."""
    optional = ((np.asarray(work) > 0) & (np.asarray(local) == 0)
                & np.asarray(bs_ok, dtype=bool) & np.asarray(sat_ok, dtype=bool))
    n, y = _counts(optional, np.asarray(b))
    return optional, n, y


def _tensor_hash(tensor):
    values = tensor.detach().cpu().contiguous()
    return sha256(values.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _clock(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return perf_counter()


class QuotaSD:
    """Train an independent head once per main learner update supplied by the caller."""

    def __init__(self, head, source, device, profile=False):
        # Both timings are always collected, including in non-profiled runs.
        self.head, self.source, self.device = head, source, torch.device(device)
        self.optimizer = torch.optim.Adam(head.parameters(), lr=3e-4, weight_decay=0)
        self.records = {}

    def record(self, frame, state, optional, b, corrected):
        """Snapshot a verified commit after the main learner has recorded it."""
        frame = index(frame)
        m3.require(frame >= 0 and frame not in self.records, 'expected a new committed frame')
        m3.require(state.shape == (1, 186) and state.dtype == torch.float32,
                   'expected a float32 actor state of shape [1, 186]')
        optional = np.array(optional, dtype=bool, copy=True)
        b = np.array(b, copy=True)
        n, y = _counts(optional, b)
        state = state[0].detach().to('cpu', copy=True).contiguous()
        self.records[frame] = dict(state=state, n=n, y=y, optional=optional, b=b,
                                   corrected=bool(corrected))

    @torch.inference_mode(False)
    def update(self, batch_frames):
        """Recompute all features in the supplied frame order and take one Adam step."""
        frames = list(map(index, batch_frames))
        m3.require(len(frames) == len(set(frames)) == 64
                   and all(frame in self.records for frame in frames),
                   'expected 64 distinct recorded frames from the main update')
        m3.require(not self.source.training, 'expected the feature source in eval mode')
        records = [self.records[frame] for frame in frames]
        labels = [dict(frame=frame, state_sha256=_tensor_hash(row['state']),
                       optional=row['optional'].tolist(), n=row['n'].tolist(), y=row['y'].tolist(),
                       b=row['b'].tolist(), corrected=row['corrected'])
                  for frame, row in zip(frames, records, strict=True)]
        label_sha256 = m3.checksum(labels)

        start = _clock(self.device)
        with torch.no_grad():
            state = torch.stack([row['state'] for row in records]).to(self.device)
            sites = sites_of(self.source, state).detach()
        feature_ms = (_clock(self.device) - start) * 1000.
        sites_sha256 = _tensor_hash(sites)

        n, y = (np.stack([row[key] for row in records]) for key in ('n', 'y'))
        head_before = head_hash(self.head)
        params = tuple(self.head.parameters())
        before = [p.detach().clone() for p in params]
        start = _clock(self.device)
        self.head.train()
        try:
            with torch.enable_grad():
                self.optimizer.zero_grad(set_to_none=True)
                loss = quota_loss(self.head(sites), n, y)
                if not torch.isfinite(loss).item():
                    raise RuntimeError('quota self-distillation loss is nonfinite')
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                self.optimizer.step()
        finally:
            self.head.eval()
        head_train_ms = (_clock(self.device) - start) * 1000.
        deltas = [(p.detach() - old).reshape(-1) for p, old in zip(params, before, strict=True)]
        return dict(batch_frames=frames, corrected_batch_count=sum(row['corrected'] for row in records),
                    head_before=head_before, head_after=head_hash(self.head), loss=loss.item(),
                    grad_norm=grad_norm.item(), delta_norm=torch.cat(deltas).norm().item(),
                    feature_ms=feature_ms, head_train_ms=head_train_ms,
                    sites_sha256=sites_sha256, label_sha256=label_sha256)
