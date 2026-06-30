"""
Scorer interface and concrete implementations.

All scorers take a CandidatePair (or list thereof) and return a float score
in [0, 1] where higher = more likely to be a true merge.

Scorer.score_batch() is the primary API — prefer it over calling score()
in a loop so implementations can vectorise.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Sequence
import numpy as np

from segclr_trace.candidates import CandidatePair


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class Scorer(abc.ABC):
    """Abstract scorer.  Subclass and implement score_batch()."""

    name: str = "base"

    def score(self, pair: CandidatePair) -> float:
        return float(self.score_batch([pair])[0])

    @abc.abstractmethod
    def score_batch(self, pairs: Sequence[CandidatePair]) -> np.ndarray:
        """Return (N,) float32 array of scores in [0, 1]."""


# ---------------------------------------------------------------------------
# Geometry scorer
# ---------------------------------------------------------------------------

class GeometryScorer(Scorer):
    """Score based on endpoint distance and tangent alignment only.

    Three sub-signals:
      dist_score      exp(-dist / dist_scale)
      tang_score      (cos_tangent + 1) / 2         → antiparallel → 1
      offset_score    (cos_offset_q + cos_offset_t + 2) / 4
                      both tangents should point toward each other

    Final score = dist_score^w_d * tang_score^w_t * offset_score^w_o
    (geometric mean with tunable exponents).
    """

    name = "geometry"

    def __init__(
        self,
        dist_scale_nm: float = 20_000.0,
        w_dist: float = 1.0,
        w_tang: float = 1.0,
        w_offset: float = 0.5,
    ):
        self.dist_scale = dist_scale_nm
        self.w_dist = w_dist
        self.w_tang = w_tang
        self.w_offset = w_offset
        self._w_total = w_dist + w_tang + w_offset

    def score_batch(self, pairs: Sequence[CandidatePair]) -> np.ndarray:
        if not pairs:
            return np.array([], dtype=np.float32)

        dists   = np.array([p.dist_nm for p in pairs], dtype=np.float64)
        tangs   = np.array([p.cos_tangent for p in pairs], dtype=np.float64)
        off_q   = np.array([p.cos_offset_q for p in pairs], dtype=np.float64)
        off_t   = np.array([p.cos_offset_t for p in pairs], dtype=np.float64)

        dist_score   = np.exp(-dists / self.dist_scale)
        tang_score   = np.clip((tangs + 1.0) / 2.0, 0, 1)
        offset_score = np.clip((off_q + off_t + 2.0) / 4.0, 0, 1)

        # Weighted geometric mean
        scores = (
            dist_score ** self.w_dist
            * tang_score ** self.w_tang
            * offset_score ** self.w_offset
        ) ** (1.0 / self._w_total)

        return scores.astype(np.float32)


# ---------------------------------------------------------------------------
# SegCLR cosine scorer
# ---------------------------------------------------------------------------

class SegCLRScorer(Scorer):
    """Score by cosine similarity of L2-normalised SegCLR embeddings.

    Cosine similarity is in [-1, 1]; we map to [0, 1] via (sim + 1) / 2.
    Pairs where one or both embeddings are None get score 0.5 (neutral).
    """

    name = "segclr"

    def score_batch(self, pairs: Sequence[CandidatePair]) -> np.ndarray:
        if not pairs:
            return np.array([], dtype=np.float32)

        out = np.full(len(pairs), 0.5, dtype=np.float32)
        for i, p in enumerate(pairs):
            eq = p.query.embedding
            et = p.target.embedding
            if eq is None or et is None:
                continue
            cos = float(np.dot(eq, et))
            out[i] = float(np.clip((cos + 1.0) / 2.0, 0.0, 1.0))
        return out


# ---------------------------------------------------------------------------
# FFN resegmentation scorer (stub)
# ---------------------------------------------------------------------------

class FFNScorer(Scorer):
    """Stub for FFN (Flood-Filling Network) agglomeration score.

    The FFN score for a candidate merge is the probability that the FFN
    assigns to the two fragments belonging to the same object.  For H01
    this is the c3 agglomeration score; for MICrONS it is the PCG merge
    score.

    Neither is publicly accessible without auth.  This stub:
      - Returns NaN for all pairs (distinguishable from 0 = definitely not merge)
      - Documents the interface for when real access is wired in
      - Can be replaced by a lookup table if scores are exported offline

    To wire in real scores, subclass and override score_batch(), or pass a
    precomputed {(seg_id_a, seg_id_b): score} dict to FFNScorerFromDict.
    """

    name = "ffn"

    def score_batch(self, pairs: Sequence[CandidatePair]) -> np.ndarray:
        return np.full(len(pairs), np.nan, dtype=np.float32)


class FFNScorerFromDict(Scorer):
    """FFN scorer backed by a precomputed lookup table.

    scores_dict maps (seg_id_a, seg_id_b) → float, with seg_id_a < seg_id_b.
    Missing pairs get `default_score` (NaN by default → treated as abstain).
    """

    name = "ffn_dict"

    def __init__(
        self,
        scores_dict: dict[tuple[int, int], float],
        default_score: float = float("nan"),
    ):
        self._scores = scores_dict
        self._default = default_score

    def score_batch(self, pairs: Sequence[CandidatePair]) -> np.ndarray:
        out = np.empty(len(pairs), dtype=np.float32)
        for i, p in enumerate(pairs):
            key = (min(p.query.seg_id, p.target.seg_id),
                   max(p.query.seg_id, p.target.seg_id))
            out[i] = self._scores.get(key, self._default)
        return out


# ---------------------------------------------------------------------------
# Ensemble scorer
# ---------------------------------------------------------------------------

@dataclass
class ScorerWeight:
    scorer: Scorer
    weight: float


class EnsembleScorer(Scorer):
    """Weighted average of multiple scorers, ignoring NaN contributions.

    If all contributing scorers return NaN for a pair, the ensemble also
    returns NaN (rather than 0), so the abstention rule can detect it.
    """

    name = "ensemble"

    def __init__(self, members: list[ScorerWeight]):
        self._members = members

    def score_batch(self, pairs: Sequence[CandidatePair]) -> np.ndarray:
        if not pairs:
            return np.array([], dtype=np.float32)

        n = len(pairs)
        weighted_sum = np.zeros(n, dtype=np.float64)
        weight_sum   = np.zeros(n, dtype=np.float64)

        for sw in self._members:
            s = sw.scorer.score_batch(pairs).astype(np.float64)
            valid = ~np.isnan(s)
            weighted_sum[valid] += sw.weight * s[valid]
            weight_sum[valid]   += sw.weight

        out = np.where(weight_sum > 0, weighted_sum / weight_sum, np.nan)
        return out.astype(np.float32)
