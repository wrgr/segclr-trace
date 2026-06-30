#!/usr/bin/env python3
"""
Phase 0 on real H01 data.

Downloads public SegCLR embeddings and proofread skeletons from
gs://h01-release, runs the re-ID retrieval experiment, and prints results.

Usage:
    python scripts/run_phase0_h01.py [--cache-dir /tmp/h01_cache] [--n-neurons 30]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import networkx as nx
from tqdm import tqdm
from collections import defaultdict, deque

from segclr_trace.h01 import (
    load_swc_zip, list_proofread_segment_ids, load_neuron, VOXEL_NM
)
from segclr_trace.skeleton import build_graph, get_endpoint_tangent, _component_length
from segclr_trace.retrieval import (
    trajectory_gate, run_retrieval, summarise_by_gap, RetrievalResult
)

# ── defaults ──────────────────────────────────────────────────────────────────
GAP_SECTIONS    = [1, 2, 5, 10]
SECTION_NM      = 33.0           # H01: 33 nm per section (z-axis)
N_DISTRACTORS   = 49             # pool size = 50
MAX_DIST_NM     = 50_000.0       # 50 µm spatial gate
MAX_ANGLE_DEG   = 45.0
CUTS_PER_NEURON = 5
MIN_ARM_NM      = 15_000.0       # minimum fragment arm length
MIN_MATCHED     = 50             # minimum skeleton nodes with embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/tmp/h01_cache",
                        help="Local cache for GCS downloads")
    parser.add_argument("--n-neurons", type=int, default=30,
                        help="Number of proofread neurons to use")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # 1. Download SWC zip and pick neurons
    # ------------------------------------------------------------------
    print("Loading proofread SWC zip from GCS ...")
    swc_zip = load_swc_zip(cache_dir=cache_dir)
    all_seg_ids = list_proofread_segment_ids(swc_zip)
    print(f"  Found {len(all_seg_ids)} proofread segment IDs")

    chosen = all_seg_ids[:args.n_neurons]

    # ------------------------------------------------------------------
    # 2. Load neurons (skeleton + embeddings)
    # ------------------------------------------------------------------
    print(f"\nLoading {len(chosen)} neurons (skeleton + embeddings) ...")
    neurons = []
    for seg_id in tqdm(chosen, desc="Neurons"):
        n = load_neuron(seg_id, swc_zip, cache_dir=cache_dir, verbose=False)
        if n is None or n["n_matched"] < MIN_MATCHED:
            continue
        neurons.append(n)
    print(f"  {len(neurons)} neurons loaded with ≥{MIN_MATCHED} matched embedding nodes")

    if len(neurons) < 5:
        print("Not enough neurons — aborting.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 3. Build global endpoint pool (position + tangent + embedding)
    # ------------------------------------------------------------------
    print("\nBuilding endpoint pool ...")
    all_endpoints = []  # list of dicts

    for neuron in neurons:
        G = build_graph(neuron)
        verts_nm = neuron["vertices_nm"]
        emb_idx = neuron["emb_index"]
        embeddings = neuron["embeddings"]

        # Leaf nodes and sampled interior nodes that have embeddings
        leaves = [n for n in G.nodes if G.degree(n) == 1]
        interior = [n for n in G.nodes if G.degree(n) == 2]
        sample_interior = rng.choice(interior, size=min(30, len(interior)),
                                     replace=False).tolist() if interior else []
        candidates = leaves + sample_interior

        for node in candidates:
            ei = emb_idx[node]
            if ei < 0:
                continue
            tangent = get_endpoint_tangent(neuron, node, G)
            all_endpoints.append({
                "pos":      verts_nm[node],
                "tangent":  tangent,
                "emb":      embeddings[ei],
                "seg_id":   neuron["root_id"],
                "node":     node,
            })

    endpoint_positions = np.array([e["pos"] for e in all_endpoints])
    endpoint_tangents  = np.array([e["tangent"] for e in all_endpoints])
    endpoint_embs      = np.array([e["emb"] for e in all_endpoints])
    print(f"  Pool: {len(all_endpoints)} endpoints from {len(neurons)} neurons")

    # ------------------------------------------------------------------
    # 4. Simulate cuts and run retrieval
    # ------------------------------------------------------------------
    print("\nSimulating cuts and running retrieval ...")
    results: list[RetrievalResult] = []

    for neuron in tqdm(neurons, desc="Neurons"):
        G = build_graph(neuron)
        verts_nm = neuron["vertices_nm"]
        emb_idx  = neuron["emb_index"]
        embeddings = neuron["embeddings"]
        seg_id = neuron["root_id"]
        edges = list(map(tuple, neuron["edges"]))

        # Pre-compute rooted distance from an arbitrary root via DFS.
        # For a tree, the "arm length" on the v-side of edge (u,v) equals
        # subtree_length[v] when the tree is rooted at u (or any node not in v's subtree).
        # We approximate: root at node 0, compute cumulative path length from root,
        # then arm_length(v-side) = subtree_lengths[v], arm(u-side) = total - subtree_lengths[v].
        # This is O(N) total rather than O(N) per edge.
        if not edges:
            continue
        root = edges[0][0]
        # subtree_nm[node] = total edge length in the subtree rooted at node
        # Build parent map via BFS
        parent = {root: None}
        children: dict[int, list[int]] = defaultdict(list)
        visited = {root}
        queue = [root]
        topo_order = []
        while queue:
            cur = queue.pop()
            topo_order.append(cur)
            for nb in G.neighbors(cur):
                if nb not in visited:
                    visited.add(nb)
                    parent[nb] = cur
                    children[cur].append(nb)
                    queue.append(nb)

        # edge_len[node] = length of edge to its parent
        edge_len: dict[int, float] = {}
        for node in topo_order:
            p = parent[node]
            if p is not None:
                edge_len[node] = float(np.linalg.norm(verts_nm[node] - verts_nm[p]))

        # subtree_nm[node] = sum of edge lengths in subtree (not counting edge to parent)
        subtree_nm: dict[int, float] = {}
        for node in reversed(topo_order):
            subtree_nm[node] = sum(
                edge_len.get(c, 0) + subtree_nm.get(c, 0) for c in children[node]
            )

        total_nm = subtree_nm[root]

        # Sample eligible cut edges
        eligible = []
        for u, v in edges:
            if emb_idx[u] < 0 or emb_idx[v] < 0:
                continue
            # Determine which is the child in our rooted tree
            if parent.get(v) == u:
                child = v
            elif parent.get(u) == v:
                child = u
                u, v = v, u  # make u=parent, v=child consistently
            else:
                continue  # disconnected (shouldn't happen)
            len_child = edge_len.get(child, 0) + subtree_nm.get(child, 0)
            len_parent_side = total_nm - len_child
            if len_child >= MIN_ARM_NM and len_parent_side >= MIN_ARM_NM:
                eligible.append((u, v))

        if not eligible:
            continue

        n_cuts = min(CUTS_PER_NEURON, len(eligible))
        chosen_cuts = [eligible[i] for i in
                       rng.choice(len(eligible), size=n_cuts, replace=False)]

        for u, v in chosen_cuts:
            proximal_pos  = verts_nm[u]
            proximal_tang = get_endpoint_tangent(neuron, u, G)
            proximal_emb  = embeddings[emb_idx[u]]

            # Trajectory-gated distractors from OTHER neurons
            other_mask = np.array([e["seg_id"] != seg_id for e in all_endpoints])
            gate = trajectory_gate(
                query_pos=proximal_pos,
                query_tangent=proximal_tang,
                candidate_positions=endpoint_positions[other_mask],
                candidate_tangents=endpoint_tangents[other_mask],
                max_dist_nm=MAX_DIST_NM,
                max_angle_deg=MAX_ANGLE_DEG,
            )
            gated_idxs = np.where(other_mask)[0][gate]
            if len(gated_idxs) < 5:
                continue

            n_dist = min(N_DISTRACTORS, len(gated_idxs))
            chosen_dist = rng.choice(gated_idxs, size=n_dist, replace=False)
            distractor_embs = endpoint_embs[chosen_dist]

            # Gap simulation: nodes on v-side = subtree rooted at v (child side)
            # Collect via DFS from v without crossing back to u
            def subtree_nodes(start, blocked):
                seen = set()
                stack = [start]
                while stack:
                    cur = stack.pop()
                    if cur in seen or cur == blocked:
                        continue
                    seen.add(cur)
                    stack.extend(G.neighbors(cur))
                return seen

            comp_v = subtree_nodes(v, u)

            # Nodes on v-side with embeddings, sorted by z-distance from cut
            cut_z_nm = verts_nm[u][2]
            v_nodes_with_emb = [
                n for n in comp_v
                if emb_idx[n] >= 0
            ]
            if not v_nodes_with_emb:
                continue

            v_z_dists = {n: abs(verts_nm[n][2] - cut_z_nm) for n in v_nodes_with_emb}

            for gap in GAP_SECTIONS:
                target_z_dist = gap * SECTION_NM
                # Find the node whose z-distance is closest to target_z_dist
                best_node = min(v_nodes_with_emb, key=lambda n: abs(v_z_dists[n] - target_z_dist))
                true_emb = embeddings[emb_idx[best_node]]

                result = run_retrieval(
                    query_embedding=proximal_emb,
                    true_match_embedding=true_emb,
                    distractor_embeddings=distractor_embs,
                    gap_sections=gap,
                    neurite_id=seg_id,
                )
                results.append(result)

    print(f"\nTotal retrieval queries: {len(results)}")

    # ------------------------------------------------------------------
    # 5. Results
    # ------------------------------------------------------------------
    if not results:
        print("No results — check data connectivity or increase n-neurons.")
        sys.exit(1)

    summary = summarise_by_gap(results, k_values=(1, 5, 10))
    chance = 1 / (N_DISTRACTORS + 1)

    print(f"\n{'='*60}")
    print(f"H01 Phase 0 results  |  Pool K={N_DISTRACTORS+1}  |  Chance={chance:.3f}")
    print(f"{'='*60}")
    print(f"{'Gap':>8}  {'Gap(nm)':>8}  {'N':>6}  {'Top-1':>7}  {'Top-5':>7}  {'Top-10':>8}  {'TrueSim':>8}")
    print("-"*60)
    for gap, stats in sorted(summary.items()):
        gap_nm = gap * SECTION_NM
        print(f"{gap:>8}  {gap_nm:>8.0f}  "
              f"{stats['n']:>6}  "
              f"{stats['top1_acc']:>7.3f}  "
              f"{stats.get('top5_acc', float('nan')):>7.3f}  "
              f"{stats.get('top10_acc', float('nan')):>8.3f}  "
              f"{stats['mean_query_sim']:>8.4f}")
    print("="*60)

    top1_2sec = summary.get(2, {}).get("top1_acc", float("nan"))
    print(f"\nDecision: top-1 at 2-section gap = {top1_2sec:.3f}  "
          f"(threshold = {2*chance:.3f} = 2×chance)")
    if top1_2sec >= 2 * chance:
        print("✓ SIGNAL FOUND — proceed to Phase 1")
    else:
        print("✗ NO SIGNAL — released 32 nm embedding insufficient for re-ID")

    # Distractor availability report
    n_gated_skipped = sum(1 for r in results if r.n_candidates < N_DISTRACTORS + 1)
    print(f"\nNote: {n_gated_skipped}/{len(results)} queries had fewer than "
          f"{N_DISTRACTORS+1} gated distractors (used whatever was available)")

    return summary


if __name__ == "__main__":
    main()
