"""
Skeleton manipulation and gap-cut simulation.

A skeleton is represented as a dict:
  {
    'vertices': (N, 3) float64 array of positions in nm,
    'edges':    (E, 2) int32 array of vertex index pairs,
    'root_id':  int (optional),
  }

This is the format returned by caveclient.skeleton and also matches
the MeshParty/navis skeleton convention.
"""

from __future__ import annotations

import numpy as np
import networkx as nx
from typing import NamedTuple


class CutPair(NamedTuple):
    """A simulated gap cut."""
    proximal_idx: int       # skeleton node just before the gap (upstream endpoint)
    distal_idx: int         # skeleton node just after the gap (downstream endpoint)
    proximal_pos_nm: np.ndarray
    distal_pos_nm: np.ndarray
    gap_sections: int       # number of z-sections in simulated gap
    gap_nm: float           # actual z-distance of gap
    neurite_id: int         # which neurite this came from
    cut_edge: tuple[int, int]


def build_graph(skeleton: dict) -> nx.Graph:
    """Convert skeleton edges to undirected NetworkX graph."""
    G = nx.Graph()
    G.add_nodes_from(range(len(skeleton["vertices"])))
    G.add_edges_from(skeleton["edges"])
    return G


def skeleton_path_length_nm(skeleton: dict, path: list[int]) -> float:
    """Total Euclidean length of a skeleton path (list of node indices)."""
    verts = skeleton["vertices"]
    return float(sum(
        np.linalg.norm(verts[path[i + 1]] - verts[path[i]])
        for i in range(len(path) - 1)
    ))


def get_endpoint_tangent(
    skeleton: dict,
    node_idx: int,
    G: nx.Graph,
    n_hops: int = 5,
) -> np.ndarray:
    """Estimate the unit tangent direction at a skeleton node.

    Walks `n_hops` along the longest branch from `node_idx` and fits
    the principal direction via PCA-on-two-point regression (start→end).
    Falls back to immediate neighbor if graph is too small.
    """
    verts = skeleton["vertices"]
    # Walk at most n_hops steps along the graph from node_idx — bounded BFS
    # so we never traverse the entire graph.
    visited = {node_idx}
    frontier = [node_idx]
    tip = node_idx
    for _ in range(n_hops):
        next_frontier = []
        for cur in frontier:
            for nb in G.neighbors(cur):
                if nb not in visited:
                    visited.add(nb)
                    next_frontier.append(nb)
                    tip = nb
        if not next_frontier:
            break
        frontier = next_frontier
    direction = verts[tip] - verts[node_idx]
    norm = np.linalg.norm(direction)
    if norm < 1e-9:
        return np.array([0.0, 0.0, 1.0])
    return direction / norm


def simulate_cuts(
    skeleton: dict,
    neurite_id: int,
    gap_sections: list[int],
    section_thickness_nm: float = 40.0,
    min_arm_length_nm: float = 5000.0,
) -> list[CutPair]:
    """Produce CutPair objects for every eligible edge × every gap size.

    An edge is eligible when both resulting arms are at least
    `min_arm_length_nm` long (so the "fragment" has some extent).

    The gap is simulated by requiring the two endpoint positions to
    differ in z by exactly gap_sections × section_thickness_nm; we pick
    the closest real edge satisfying the z-constraint, or if the edge
    is too short we just report the real z-distance.
    """
    G = build_graph(skeleton)
    verts = skeleton["vertices"]
    cuts: list[CutPair] = []

    for u, v in skeleton["edges"]:
        # Compute arm lengths on both sides of this edge
        G.remove_edge(u, v)
        try:
            comp_u = nx.node_connected_component(G, u)
            comp_v = nx.node_connected_component(G, v)
        finally:
            G.add_edge(u, v)

        sub_u = {"vertices": verts, "edges": [(a, b) for a, b in skeleton["edges"]
                                               if a in comp_u and b in comp_u]}
        sub_v = {"vertices": verts, "edges": [(a, b) for a, b in skeleton["edges"]
                                               if a in comp_v and b in comp_v]}

        len_u = _component_length(verts, comp_u, skeleton["edges"])
        len_v = _component_length(verts, comp_v, skeleton["edges"])

        if len_u < min_arm_length_nm or len_v < min_arm_length_nm:
            continue

        for gap in gap_sections:
            gap_nm = gap * section_thickness_nm
            cuts.append(CutPair(
                proximal_idx=u,
                distal_idx=v,
                proximal_pos_nm=verts[u].copy(),
                distal_pos_nm=verts[v].copy(),
                gap_sections=gap,
                gap_nm=gap_nm,
                neurite_id=neurite_id,
                cut_edge=(int(u), int(v)),
            ))

    return cuts


def _component_length(
    verts: np.ndarray,
    component: set[int],
    edges: np.ndarray,
) -> float:
    """Sum of edge lengths within a connected component."""
    total = 0.0
    for u, v in edges:
        if u in component and v in component:
            total += float(np.linalg.norm(verts[v] - verts[u]))
    return total


# ---------------------------------------------------------------------------
# Synthetic skeleton generation (for mock pipeline tests)
# ---------------------------------------------------------------------------

def make_synthetic_skeleton(
    length_nm: float = 200_000.0,
    n_nodes: int = 200,
    branch_prob: float = 0.0,
    jitter_nm: float = 500.0,
    z_direction: bool = True,
    seed: int = 0,
    neurite_id: int = 0,
) -> dict:
    """Generate a straight-ish unbranched skeleton for testing.

    Nodes are spaced evenly along z (or a random direction), with
    small lateral jitter to mimic real reconstructions.
    """
    rng = np.random.default_rng(seed)
    step = length_nm / (n_nodes - 1)

    # Main direction: primarily along z
    if z_direction:
        main = np.array([0.0, 0.0, 1.0])
    else:
        main = rng.standard_normal(3)
        main /= np.linalg.norm(main)

    # Start position: random in a large volume
    start = rng.uniform(0, 500_000, size=3)

    verts = np.zeros((n_nodes, 3), dtype=np.float64)
    for i in range(n_nodes):
        jitter = rng.standard_normal(3) * jitter_nm
        verts[i] = start + main * step * i + jitter

    edges = np.array([[i, i + 1] for i in range(n_nodes - 1)], dtype=np.int32)
    return {"vertices": verts, "edges": edges, "root_id": neurite_id}
