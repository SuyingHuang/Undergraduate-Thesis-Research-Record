"""Deterministic cardinality candidates with RF route constraints."""

from operator import index

import numpy as np


class TopKDecoder:
    """Build each frame's candidates from the ranking of users with two legal routes."""

    def __init__(self, scores, local, workload, *, sat_ok=None, bs_ok=None):
        scores = np.asarray(scores, dtype=float)
        workload = np.asarray(workload, dtype=float)
        local = np.asarray(local)
        if scores.ndim != 2 or not scores.size:
            raise ValueError("scores must have a nonempty (stations, users) shape")
        if local.shape != scores.shape or workload.shape != scores.shape:
            raise ValueError("local decisions and workload must match scores")
        if not np.all((local == 0) | (local == 1)):
            raise ValueError("local decisions must be binary")
        if not np.all(np.isfinite(workload)) or np.any(workload < 0):
            raise ValueError("workload must be finite and nonnegative")
        sat_ok = np.ones_like(local, dtype=bool) if sat_ok is None else np.asarray(sat_ok, dtype=bool)
        bs_ok = np.ones_like(local, dtype=bool) if bs_ok is None else np.asarray(bs_ok, dtype=bool)
        if sat_ok.shape != scores.shape or bs_ok.shape != scores.shape:
            raise ValueError("RF route masks must match scores")

        offload = (local == 0) & (workload > 0)
        if np.any(offload & ~bs_ok & ~sat_ok):
            raise ValueError("nonlocal task has no available offload link within frame")
        self.eligible = offload & sat_ok
        self.optional = self.eligible & bs_ok
        self.forced_leo = self.eligible & ~bs_ok
        self._base = ((local == 0) & ~self.forced_leo).astype(np.uint8)

        optional = np.flatnonzero(self.optional.ravel())
        ranked_scores = scores.ravel()[optional]
        if not np.all(np.isfinite(ranked_scores)):
            raise ValueError("scores for optional users must be finite")
        positions = np.argsort(-ranked_scores, kind="stable")
        self.ranking = tuple(map(int, optional[positions]))
        self._users_per_station = scores.shape[1]

    def is_legal(self, mask):
        """Return whether the mask is binary and satisfies fixed route and local bits."""
        mask = np.asarray(mask)
        return (mask.shape == self._base.shape
                and bool(np.all((mask == 0) | (mask == 1)))
                and bool(np.all(mask[~self.optional] == self._base[~self.optional])))

    def optional_count(self, mask):
        """Count the selected optional users, excluding mandatory satellite routes."""
        mask = np.asarray(mask)
        if not self.is_legal(mask):
            raise ValueError("mask is not a physically legal canonical action")
        return int(np.count_nonzero(self.optional & (mask == 0)))

    def prefix(self, k):
        """Choose up to k optional users in addition to all mandatory satellite routes."""
        k = index(k)
        if k < 0:
            raise ValueError("prefix cardinality must be nonnegative")
        mask = self._base.copy()
        mask.ravel()[list(self.ranking[:k])] = 0
        return mask

    def first_batch(self, budget, k_fixed=5):
        """Build the direct action or the unique size-zero-through-seven prefixes."""
        if budget == 1:
            return [self.prefix(k_fixed)]
        if budget not in (8, 16):
            raise ValueError("expected Top-k budget 1, 8 or 16")
        return [self.prefix(k) for k in range(min(len(self.ranking), 7) + 1)]

    def second_batch(self, first_batch, first_winner):
        """Expand the best prefix with legal swaps, more prefixes, then boundary flips."""
        k = self.optional_count(first_winner)
        first_winner = np.asarray(first_winner, dtype=np.uint8)
        if not np.array_equal(first_winner, self.prefix(k)):
            raise ValueError("the first-batch winner must be a ranked prefix")
        if not 1 <= len(first_batch) <= 8 or any(not self.is_legal(mask) for mask in first_batch):
            raise ValueError("expected one to eight legal first-batch candidates")
        seen = {np.asarray(mask, dtype=np.uint8).tobytes() for mask in first_batch}
        if len(seen) != len(first_batch) or first_winner.tobytes() not in seen:
            raise ValueError("expected unique first-batch candidates including the winner")
        remaining = 16 - len(first_batch)
        incoming = self.ranking[max(0, k - 2):k]
        outgoing = self.ranking[k:k + 4]
        candidates = []

        def add(mask):
            key = mask.tobytes()
            if key not in seen:
                seen.add(key)
                candidates.append(mask)

        for inside in reversed(incoming):
            inside_bs = inside // self._users_per_station
            for outside in outgoing:
                if outside // self._users_per_station == inside_bs:
                    continue
                mask = first_winner.copy()
                mask.ravel()[inside] = 1
                mask.ravel()[outside] = 0
                add(mask)
                if len(candidates) == remaining:
                    return candidates
        for card in (8, 9):
            add(self.prefix(card))
            if len(candidates) == remaining:
                return candidates
        for user in (*reversed(incoming), *outgoing):
            mask = first_winner.copy()
            mask.ravel()[user] = 1 - mask.ravel()[user]
            add(mask)
            if len(candidates) == remaining:
                break
        return candidates
