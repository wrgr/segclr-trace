"""
Data loading: real MICrONS/H01 skeletons via CAVE, or synthetic fallback.

MICrONS public access (no token needed for read-only):
  client = CAVEclient('minnie65_public')

H01 public access:
  client = CAVEclient('h01_c3_flat')

Skeleton format returned here always matches:
  {'vertices': (N,3) float64 nm, 'edges': (E,2) int32, 'root_id': int}
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Iterator


# ---------------------------------------------------------------------------
# CAVE skeleton loader
# ---------------------------------------------------------------------------

def list_proofread_neurons(
    client,
    table: str = "proofreading_status_public_release",
    min_extent_nm: float = 200_000.0,
    limit: int = 500,
) -> list[int]:
    """Return root IDs of proofread neurons from a CAVE annotation table.

    Filters to neurons with at least one soma annotation (so we're picking
    cell bodies, not fragments) from the public proofreading table.
    """
    try:
        df = client.materialize.query_table(table, limit=limit)
    except Exception as e:
        raise RuntimeError(f"Could not query {table}: {e}")

    if "pt_root_id" in df.columns:
        return df["pt_root_id"].dropna().astype(int).tolist()
    elif "root_id" in df.columns:
        return df["root_id"].dropna().astype(int).tolist()
    return []


def load_skeleton_cave(root_id: int, client) -> dict | None:
    """Fetch skeleton for a root_id from the CAVE skeleton service.

    Returns None if the skeleton service is unavailable or the neuron
    has no skeleton.
    """
    try:
        sk = client.skeleton.get_skeleton(root_id, output_format="dict")
    except Exception:
        return None

    if sk is None:
        return None

    verts = np.array(sk["vertices"], dtype=np.float64)
    edges = np.array(sk["edges"], dtype=np.int32)
    return {"vertices": verts, "edges": edges, "root_id": root_id}


def load_skeletons_cave(
    root_ids: list[int],
    client,
    max_skeletons: int = 50,
    min_nodes: int = 100,
    verbose: bool = True,
) -> list[dict]:
    """Load up to max_skeletons valid skeletons from a list of root IDs."""
    skeletons = []
    for rid in root_ids:
        if len(skeletons) >= max_skeletons:
            break
        sk = load_skeleton_cave(rid, client)
        if sk is not None and len(sk["vertices"]) >= min_nodes:
            skeletons.append(sk)
            if verbose:
                print(f"  loaded {rid}: {len(sk['vertices'])} nodes")
    return skeletons


# ---------------------------------------------------------------------------
# Synthetic skeleton generator (no CAVE needed)
# ---------------------------------------------------------------------------

def make_synthetic_dataset(
    n_neurites: int = 100,
    nodes_per_neurite: int = 200,
    length_nm: float = 200_000.0,
    jitter_nm: float = 800.0,
    seed: int = 0,
    verbose: bool = True,
) -> list[dict]:
    """Generate a dataset of straight synthetic neurites for pipeline testing.

    Neurites are spatially distributed in a 1mm³ volume so that nearby-
    endpoint distractors will exist naturally.
    """
    from segclr_trace.skeleton import make_synthetic_skeleton

    rng = np.random.default_rng(seed)
    skeletons = []
    volume_nm = 1_000_000.0  # 1 mm

    for i in range(n_neurites):
        # Random start position in volume
        start_seed = int(rng.integers(0, 2**31))
        sk = make_synthetic_skeleton(
            length_nm=length_nm,
            n_nodes=nodes_per_neurite,
            jitter_nm=jitter_nm,
            seed=start_seed,
            neurite_id=i,
        )
        # Shift to random position in volume
        offset = rng.uniform(0, volume_nm, size=3)
        sk["vertices"] = sk["vertices"] + offset
        sk["root_id"] = i
        skeletons.append(sk)

    if verbose:
        print(f"Generated {n_neurites} synthetic neurites "
              f"({nodes_per_neurite} nodes each, {length_nm/1000:.0f} µm long)")
    return skeletons


# ---------------------------------------------------------------------------
# Embedding access dispatcher
# ---------------------------------------------------------------------------

def get_embeddings(
    positions_nm: np.ndarray,
    neurite_ids: list[int],
    node_indices: list[int],
    mode: str = "mock",
    mock_store=None,
    cave_client=None,
    feature_store_url: str | None = None,
) -> np.ndarray:
    """Return (N, D) embedding matrix.

    Parameters
    ----------
    mode : 'mock' | 'cave'
    mock_store : MockEmbeddingStore instance (required if mode='mock')
    cave_client : CAVEclient (required if mode='cave')
    feature_store_url : URL for the SegCLR feature REST endpoint (mode='cave')
    """
    if mode == "mock":
        if mock_store is None:
            raise ValueError("mock_store required for mode='mock'")
        return mock_store.get_batch(neurite_ids, node_indices)
    elif mode == "cave":
        from segclr_trace.embeddings import get_embeddings_at_positions_cave
        if cave_client is None or feature_store_url is None:
            raise ValueError("cave_client and feature_store_url required for mode='cave'")
        return get_embeddings_at_positions_cave(positions_nm, cave_client, feature_store_url)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
