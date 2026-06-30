"""
SegCLR embedding access.

Two backends:
  'cave'  – real embeddings from a CAVE feature store (MICrONS or H01)
  'mock'  – structured synthetic embeddings for pipeline testing

Mock embeddings are deliberately not random: each neurite gets a base
vector, and embeddings along the same neurite are nearby plus Gaussian
noise scaled by distance-from-base.  This lets you test whether the
retrieval pipeline works before real data is connected.
"""

from __future__ import annotations

import numpy as np
from typing import Sequence


# ---------------------------------------------------------------------------
# CAVE / real backend
# ---------------------------------------------------------------------------

def get_cave_client(datastack: str = "minnie65_public", token: str | None = None):
    """Return an authenticated CAVEclient.

    For the public MICrONS release no token is required for read-only access.
    Set token=None and it will fall back to ~/.cloudvolume/secrets/.
    """
    try:
        from caveclient import CAVEclient
        client = CAVEclient(datastack, auth_token=token)
        return client
    except ImportError:
        raise RuntimeError("caveclient not installed; run: pip install caveclient")


def get_l2_ids_near_position(position_nm: np.ndarray, client, radius_nm: float = 8000.0) -> np.ndarray:
    """Return L2 chunk IDs within radius of a point (MICrONS).

    MICrONS L2 chunks are ~8 µm cubes; querying the l2cache by spatial
    bounds is the practical way to find nearby L2 nodes.
    """
    lo = position_nm - radius_nm
    hi = position_nm + radius_nm
    try:
        l2_ids = client.chunkedgraph.get_leaves(
            client.chunkedgraph.get_root_id(int(position_nm[0]), int(position_nm[1]), int(position_nm[2])),
            stop_layer=2,
        )
    except Exception:
        l2_ids = np.array([], dtype=np.uint64)
    return l2_ids


def query_feature_store(
    l2_ids: np.ndarray,
    feature_store_url: str,
    embedding_dim: int = 256,
) -> dict[int, np.ndarray]:
    """Fetch SegCLR embeddings from a REST feature store.

    The MICrONS and H01 SegCLR embeddings are stored per L2 chunk and
    served via a feature store endpoint.  The URL format is dataset-specific;
    ask the dataset maintainers for the current endpoint.

    Returns a dict mapping l2_id → embedding vector.
    """
    import requests

    payload = {"l2_ids": l2_ids.tolist()}
    resp = requests.post(f"{feature_store_url}/query", json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return {int(k): np.array(v, dtype=np.float32) for k, v in data.items()}


def get_embeddings_at_positions_cave(
    positions_nm: np.ndarray,
    client,
    feature_store_url: str,
) -> np.ndarray:
    """Return (N, D) embedding matrix for N spatial positions using CAVE.

    Workflow: position → supervoxel id → L2 id → feature store lookup.
    Missing embeddings are filled with NaN rows.
    """
    sv_ids = np.array([
        client.chunkedgraph.get_root_id(int(p[0]), int(p[1]), int(p[2]))
        for p in positions_nm
    ], dtype=np.uint64)
    l2_ids = client.chunkedgraph.get_leaves(sv_ids, stop_layer=2)
    emb_map = query_feature_store(l2_ids, feature_store_url)
    dim = next(iter(emb_map.values())).shape[0] if emb_map else 256
    out = np.full((len(positions_nm), dim), np.nan, dtype=np.float32)
    for i, l2 in enumerate(l2_ids):
        if l2 in emb_map:
            out[i] = emb_map[l2]
    return out


# ---------------------------------------------------------------------------
# Mock backend
# ---------------------------------------------------------------------------

class MockEmbeddingStore:
    """Structured synthetic embedding store for pipeline testing.

    Each neurite gets a base vector drawn from a unit sphere.  Embeddings
    along the same neurite are that base plus Gaussian noise whose std
    scales with `decorrelation_rate` and a per-skeleton-node index that
    mimics the fingerprint drifting with distance.  This makes the retrieval
    problem non-trivial: at small gaps the true match is clearly nearest, but
    at large gaps noise dominates.

    Parameters
    ----------
    n_neurites : int
        Number of distinct neurites to simulate.
    embedding_dim : int
        Embedding dimensionality (SegCLR uses 256 for MICrONS).
    decorrelation_rate : float
        Std of noise added per node step along the skeleton.  At 0.0
        all embeddings on the same neurite are identical; at 1.0 they
        are essentially random within ~10 nodes.
    seed : int
    """

    def __init__(
        self,
        n_neurites: int = 200,
        embedding_dim: int = 256,
        decorrelation_rate: float = 0.05,
        seed: int = 42,
    ):
        self.dim = embedding_dim
        self.rate = decorrelation_rate
        rng = np.random.default_rng(seed)
        bases = rng.standard_normal((n_neurites, embedding_dim)).astype(np.float32)
        norms = np.linalg.norm(bases, axis=1, keepdims=True)
        self._bases = bases / norms
        self._rng = np.random.default_rng(seed + 1)

    def get(self, neurite_id: int, node_index: int) -> np.ndarray:
        """Return a single embedding."""
        base = self._bases[neurite_id % len(self._bases)]
        noise = self._rng.standard_normal(self.dim).astype(np.float32)
        noise *= self.rate * np.sqrt(node_index + 1)
        v = base + noise
        return v / np.linalg.norm(v)

    def get_batch(
        self,
        neurite_ids: Sequence[int],
        node_indices: Sequence[int],
    ) -> np.ndarray:
        """Return (N, D) embedding matrix."""
        return np.stack([
            self.get(nid, ni) for nid, ni in zip(neurite_ids, node_indices)
        ])
