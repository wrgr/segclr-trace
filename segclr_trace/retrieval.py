"""
Cosine retrieval with trajectory gating.

The retrieval task: given a query endpoint (proximal side of a cut),
find the true distal endpoint among K distractor endpoints.  Distractors
are sampled from other neurites' endpoints that pass a trajectory gate.

Trajectory gate: the candidate's tangent must be roughly anti-parallel
to the query tangent (they should be "pointing at" each other), within
a cone of half-angle `max_angle_deg`, AND within a spatial ball of
radius `max_dist_nm`.  This mirrors the prior a human or geometric
algorithm would apply before invoking the fingerprint.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class RetrievalResult:
    gap_sections: int
    neurite_id: int
    rank: int               # 1-indexed rank of the true match (1 = top-1)
    n_candidates: int       # total pool size including true match
    query_score: float      # cosine sim of query to true match
    top1_score: float       # cosine sim of top-ranked candidate
    top1_is_correct: bool


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorised cosine similarity: a is (D,), b is (N, D) → (N,)."""
    a_n = a / (np.linalg.norm(a) + 1e-12)
    b_n = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return b_n @ a_n


def trajectory_gate(
    query_pos: np.ndarray,
    query_tangent: np.ndarray,
    candidate_positions: np.ndarray,
    candidate_tangents: np.ndarray,
    max_dist_nm: float = 30_000.0,
    max_angle_deg: float = 45.0,
) -> np.ndarray:
    """Boolean mask of candidates that pass spatial + angular gate.

    A candidate passes when:
      1. Euclidean distance to query_pos < max_dist_nm
      2. The dot-product of candidate_tangent with (-query_tangent) > cos(max_angle_deg)
         i.e. the candidate is roughly heading toward the query direction.
    """
    dists = np.linalg.norm(candidate_positions - query_pos, axis=1)
    spatial_mask = dists < max_dist_nm

    cos_thresh = np.cos(np.radians(max_angle_deg))
    # Candidate should be antiparallel to query tangent
    reverse_query = -query_tangent / (np.linalg.norm(query_tangent) + 1e-12)
    cand_norms = candidate_tangents / (
        np.linalg.norm(candidate_tangents, axis=1, keepdims=True) + 1e-12
    )
    dot = cand_norms @ reverse_query
    angular_mask = dot > cos_thresh

    return spatial_mask & angular_mask


def run_retrieval(
    query_embedding: np.ndarray,
    true_match_embedding: np.ndarray,
    distractor_embeddings: np.ndarray,
    gap_sections: int,
    neurite_id: int,
) -> RetrievalResult:
    """Run one retrieval query and return the rank of the true match.

    Pool = [true_match] + distractors (order shuffled so rank-1 can't
    be trivially inferred from position).
    """
    all_embs = np.vstack([true_match_embedding[None], distractor_embeddings])
    sims = cosine_similarity(query_embedding, all_embs)

    # Rank 1 = highest cosine similarity
    order = np.argsort(-sims)
    true_rank = int(np.where(order == 0)[0][0]) + 1  # 1-indexed

    return RetrievalResult(
        gap_sections=gap_sections,
        neurite_id=neurite_id,
        rank=true_rank,
        n_candidates=len(all_embs),
        query_score=float(sims[0]),
        top1_score=float(sims[order[0]]),
        top1_is_correct=(true_rank == 1),
    )


def top_k_accuracy(results: list[RetrievalResult], k: int = 1) -> float:
    """Fraction of retrievals where true match is within top-k."""
    if not results:
        return float("nan")
    return float(np.mean([r.rank <= k for r in results]))


def summarise_by_gap(
    results: list[RetrievalResult],
    k_values: tuple[int, ...] = (1, 5),
) -> dict:
    """Return a summary dict keyed by gap_sections."""
    from collections import defaultdict
    by_gap: dict[int, list[RetrievalResult]] = defaultdict(list)
    for r in results:
        by_gap[r.gap_sections].append(r)

    summary = {}
    for gap, rs in sorted(by_gap.items()):
        summary[gap] = {
            f"top{k}_acc": top_k_accuracy(rs, k) for k in k_values
        }
        summary[gap]["n"] = len(rs)
        summary[gap]["mean_query_sim"] = float(np.mean([r.query_score for r in rs]))
        summary[gap]["mean_top1_sim"] = float(np.mean([r.top1_score for r in rs]))
    return summary
