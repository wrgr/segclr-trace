"""
Fragment-pair candidate graph.

A candidate is a pair of endpoints (one from each fragment / neuron) that
passes the trajectory gate: spatially close AND roughly antiparallel in
tangent direction.  The same gate used in Phase 0 retrieval is here made
explicit as the "candidate generation" step — it is both the search space
and the abstention substrate (if no candidate passes the gate, we abstain
trivially; if only one does, the decision is trivially committed).

CandidatePair also carries geometry features used by the scorers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import numpy as np
from scipy.spatial import KDTree


@dataclass
class EndpointRecord:
    """One queryable endpoint."""
    seg_id: int
    node_idx: int
    pos_nm: np.ndarray          # (3,) float64
    tangent: np.ndarray         # (3,) unit float64
    embedding: np.ndarray       # (D,) float32, L2-normalised; None if unavailable


@dataclass
class CandidatePair:
    """A candidate merge between two fragment endpoints.

    query    — the endpoint we're trying to extend
    target   — the proposed continuation endpoint
    """
    query: EndpointRecord
    target: EndpointRecord

    # Geometry features (computed once, reused by all scorers)
    dist_nm: float = 0.0           # Euclidean distance between endpoints
    cos_tangent: float = 0.0       # dot(query.tangent, -target.tangent)  → 1 = perfect antiparallel
    cos_offset_q: float = 0.0      # dot(query.tangent, unit(target.pos - query.pos))
    cos_offset_t: float = 0.0      # dot(-target.tangent, unit(target.pos - query.pos))

    def is_true_match(self) -> bool | None:
        """Return True if both endpoints come from the same original neurite.

        Only meaningful when using severed ground-truth data; returns None
        when the seg_ids are different by construction (normal candidate graph).
        """
        return self.query.seg_id == self.target.seg_id


def _geometry_features(q: EndpointRecord, t: EndpointRecord) -> dict:
    """Compute geometry features between two endpoints."""
    diff = t.pos_nm - q.pos_nm
    dist = float(np.linalg.norm(diff))
    unit_diff = diff / (dist + 1e-9)

    cos_tang = float(np.dot(q.tangent, -t.tangent))
    cos_off_q = float(np.dot(q.tangent, unit_diff))
    cos_off_t = float(np.dot(-t.tangent, unit_diff))

    return dict(dist_nm=dist, cos_tangent=cos_tang,
                cos_offset_q=cos_off_q, cos_offset_t=cos_off_t)


def build_candidate_graph(
    endpoints: list[EndpointRecord],
    max_dist_nm: float = 50_000.0,
    min_cos_tangent: float = 0.0,   # cos(90°) — must be at least somewhat antiparallel
    max_same_seg: bool = False,      # if True, include same-seg pairs (for GT severing eval)
) -> list[CandidatePair]:
    """Return all endpoint pairs passing the spatial + angular gate.

    Complexity: O(N · k) where k = mean neighbours within max_dist_nm.
    Uses a KDTree for spatial lookup.

    Parameters
    ----------
    endpoints : list of EndpointRecord
    max_dist_nm : spatial gate radius
    min_cos_tangent : minimum antiparallel alignment (0 = any direction passes)
    max_same_seg : include same-segment pairs (useful for ablation / GT evaluation)
    """
    positions = np.array([e.pos_nm for e in endpoints])
    tree = KDTree(positions)

    pairs: list[CandidatePair] = []

    idxs_within = tree.query_ball_point(positions, r=max_dist_nm, workers=-1)

    for i, neighbours in enumerate(idxs_within):
        q = endpoints[i]
        for j in neighbours:
            if j <= i:
                continue  # enforce i < j to avoid duplicates — no set needed
            t = endpoints[j]
            if not max_same_seg and q.seg_id == t.seg_id:
                continue

            feats = _geometry_features(q, t)
            if feats["cos_tangent"] < min_cos_tangent:
                continue

            pairs.append(CandidatePair(query=q, target=t, **feats))

    return pairs


def endpoint_candidates(
    query: EndpointRecord,
    all_endpoints: list[EndpointRecord],
    positions: np.ndarray,          # (N, 3) precomputed for speed
    tree: KDTree,
    max_dist_nm: float = 50_000.0,
    min_cos_tangent: float = 0.0,
) -> list[CandidatePair]:
    """Return candidates for a single query endpoint.  O(k) with pre-built tree."""
    neighbour_idxs = tree.query_ball_point(query.pos_nm, r=max_dist_nm)
    cands = []
    for j in neighbour_idxs:
        t = all_endpoints[j]
        if t.seg_id == query.seg_id:
            continue
        feats = _geometry_features(query, t)
        if feats["cos_tangent"] < min_cos_tangent:
            continue
        cands.append(CandidatePair(query=query, target=t, **feats))
    return cands
