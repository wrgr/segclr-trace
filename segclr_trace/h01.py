"""
H01 public data access: skeletons from GCS SWC zip + SegCLR embeddings.

All data is publicly readable from gs://h01-release — no auth required.
Embeddings are at data/20220326/c3/embeddings/segclr_csvzips/{shard}.zip.
Proofread skeletons are at data/20210601/proofread_104/skeletons/104_proofread_neurons_swc.zip.

Coordinate system: x,y,z in voxels at 32 × 32 × 33 nm (H01 human cortex).

Node ID mismatch: SWC files use sequential per-fragment node IDs; embedding
CSVs use the original internal node IDs (non-contiguous).  We match by
nearest-neighbour in (x,y,z) using a KDTree.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np

# Physical voxel size in nm
VOXEL_NM = np.array([32.0, 32.0, 33.0])

# GCS paths
BUCKET = "h01-release"
SWC_BLOB = "data/20210601/proofread_104/skeletons/104_proofread_neurons_swc.zip"
EMB_PREFIX = "data/20220326/c3/embeddings/segclr_csvzips"
N_SHARDS = 10_000
EMB_DIM = 64


# ---------------------------------------------------------------------------
# Sharding
# ---------------------------------------------------------------------------

def md5_shard(segment_id: int, num_shards: int = N_SHARDS, byteorder: str = "little") -> int:
    md5 = hashlib.md5()
    md5.update(segment_id.to_bytes(64, byteorder))
    return int.from_bytes(md5.digest(), byteorder) % num_shards


# ---------------------------------------------------------------------------
# GCS helpers
# ---------------------------------------------------------------------------

def _gcs_client():
    from google.cloud import storage
    return storage.Client.create_anonymous_client()


def _download_blob(blob_path: str, cache_dir: Optional[Path] = None) -> bytes:
    """Download from GCS with optional local cache."""
    if cache_dir is not None:
        local = cache_dir / blob_path.replace("/", "_")
        if local.exists():
            return local.read_bytes()

    client = _gcs_client()
    bucket = client.bucket(BUCKET)
    data = bucket.blob(blob_path).download_as_bytes()

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)

    return data


# ---------------------------------------------------------------------------
# Skeleton loading
# ---------------------------------------------------------------------------

def load_swc_zip(cache_dir: Optional[Path] = None) -> zipfile.ZipFile:
    """Download and return the proofread SWC zip (104 neurons)."""
    data = _download_blob(SWC_BLOB, cache_dir)
    return zipfile.ZipFile(io.BytesIO(data))


def list_proofread_segment_ids(swc_zip: zipfile.ZipFile) -> list[int]:
    """Return unique segment IDs from the SWC filename list."""
    seen = set()
    for name in swc_zip.namelist():
        # filename: {segment_id}.{fragment_idx}.swc
        try:
            seg_id = int(name.split(".")[0])
            seen.add(seg_id)
        except ValueError:
            pass
    return sorted(seen)


def load_skeleton_from_swc(
    swc_zip: zipfile.ZipFile,
    segment_id: int,
) -> dict | None:
    """Load and concatenate all SWC fragments for one segment.

    Returns a skeleton dict:
      vertices : (N, 3) float64  voxel coordinates
      edges    : (E, 2) int32    vertex index pairs (global index)
      root_id  : int
    Returns None if no fragments found.
    """
    frags = sorted([f for f in swc_zip.namelist()
                    if f.startswith(f"{segment_id}.") and f.endswith(".swc")])
    if not frags:
        return None

    all_verts: list[np.ndarray] = []
    all_edges: list[tuple[int, int]] = []
    offset = 0

    for frag_name in frags:
        with swc_zip.open(frag_name) as fh:
            lines = [l.decode().strip() for l in fh.readlines()
                     if not l.startswith(b"#") and l.strip()]

        if not lines:
            continue

        # SWC columns: node_id, type, x, y, z, radius, parent_id
        local_id_to_global: dict[int, int] = {}
        frag_verts: list[np.ndarray] = []

        for line in lines:
            parts = line.split()
            if len(parts) < 7:
                continue
            local_id = int(parts[0])
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
            global_id = offset + len(frag_verts)
            local_id_to_global[local_id] = global_id
            frag_verts.append(np.array([x, y, z]))

        for line in lines:
            parts = line.split()
            if len(parts) < 7:
                continue
            local_id = int(parts[0])
            parent_id = int(parts[6])
            if parent_id != -1 and local_id in local_id_to_global and parent_id in local_id_to_global:
                all_edges.append((local_id_to_global[local_id],
                                  local_id_to_global[parent_id]))

        all_verts.extend(frag_verts)
        offset += len(frag_verts)

    if not all_verts:
        return None

    return {
        "vertices": np.array(all_verts, dtype=np.float64),
        "edges": np.array(all_edges, dtype=np.int32) if all_edges else np.zeros((0, 2), dtype=np.int32),
        "root_id": segment_id,
    }


# ---------------------------------------------------------------------------
# Embedding loading
# ---------------------------------------------------------------------------

def load_embeddings_for_segment(
    segment_id: int,
    cache_dir: Optional[Path] = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (positions_vox, embeddings) for one segment.

    positions_vox : (M, 3) float64  voxel coordinates (same system as SWC)
    embeddings    : (M, 64) float32  unnormalized SegCLR vectors
    Returns None if segment has no embeddings.
    """
    shard = md5_shard(segment_id)
    blob_path = f"{EMB_PREFIX}/{shard}.zip"
    shard_data = _download_blob(blob_path, cache_dir)
    zf = zipfile.ZipFile(io.BytesIO(shard_data))
    fname = f"{segment_id}.csv"
    if fname not in zf.namelist():
        return None

    with zf.open(fname) as f:
        lines = f.readlines()

    if not lines:
        return None

    rows = []
    for line in lines:
        parts = line.decode().strip().split(",")
        if len(parts) < 4 + EMB_DIM:
            continue
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        emb = np.array([float(v) for v in parts[4:4 + EMB_DIM]], dtype=np.float32)
        rows.append((x, y, z, emb))

    if not rows:
        return None

    positions = np.array([[r[0], r[1], r[2]] for r in rows], dtype=np.float64)
    embeddings = np.array([r[3] for r in rows], dtype=np.float32)

    # L2-normalise
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    embeddings = embeddings / norms

    return positions, embeddings


# ---------------------------------------------------------------------------
# Position-based skeleton ↔ embedding matching
# ---------------------------------------------------------------------------

def assign_embeddings_to_skeleton(
    skeleton: dict,
    emb_positions: np.ndarray,
    embeddings: np.ndarray,
    max_dist_vox: float = 5.0,
) -> np.ndarray:
    """Return (N,) array of embedding row indices for each skeleton vertex.

    Index is -1 for skeleton nodes that have no close embedding.
    Uses KDTree matching in physical-space (nm) to handle anisotropy.
    """
    from scipy.spatial import KDTree

    # Convert to nm for distance computation
    sk_nm = skeleton["vertices"] * VOXEL_NM
    em_nm = emb_positions * VOXEL_NM
    max_dist_nm = max_dist_vox * np.max(VOXEL_NM)

    tree = KDTree(em_nm)
    dists, indices = tree.query(sk_nm, k=1, workers=-1)
    result = np.where(dists <= max_dist_nm, indices, -1)
    return result.astype(np.int32)


# ---------------------------------------------------------------------------
# Convenience loader: skeleton + matched embeddings together
# ---------------------------------------------------------------------------

def load_neuron(
    segment_id: int,
    swc_zip: zipfile.ZipFile,
    cache_dir: Optional[Path] = None,
    verbose: bool = False,
) -> dict | None:
    """Load skeleton and assign SegCLR embeddings.

    Returns dict with keys:
      vertices         (N, 3) voxel positions
      vertices_nm      (N, 3) nm positions
      edges            (E, 2)
      root_id          int
      emb_index        (N,) int  — index into emb_positions/-1 if no match
      emb_positions    (M, 3) voxel positions of embedding nodes
      embeddings       (M, 64) L2-normalised
      n_matched        int  — skeleton nodes with an embedding
    Returns None on any failure.
    """
    sk = load_skeleton_from_swc(swc_zip, segment_id)
    if sk is None:
        return None

    result = load_embeddings_for_segment(segment_id, cache_dir)
    if result is None:
        return None
    emb_positions, embeddings = result

    emb_index = assign_embeddings_to_skeleton(sk, emb_positions, embeddings)
    n_matched = int((emb_index >= 0).sum())

    if verbose:
        print(f"  seg {segment_id}: {len(sk['vertices'])} skel nodes, "
              f"{len(embeddings)} emb nodes, {n_matched} matched")

    return {
        **sk,
        "vertices_nm": sk["vertices"] * VOXEL_NM,
        "emb_index": emb_index,
        "emb_positions": emb_positions,
        "embeddings": embeddings,
        "n_matched": n_matched,
    }
