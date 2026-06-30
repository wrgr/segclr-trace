#!/usr/bin/env python3
"""
Phase 1 on real H01 data.

Builds the fragment-pair candidate graph, scores with geometry and SegCLR
baselines, calibrates abstention thresholds from Phase 0 ground truth,
and reports precision/recall/commit-rate for each scorer and ensemble.

Usage:
    python scripts/run_phase1_h01.py [--cache-dir /tmp/h01_cache] [--n-neurons 30]
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import networkx as nx
from scipy.spatial import KDTree
from tqdm import tqdm

from segclr_trace.h01 import load_swc_zip, list_proofread_segment_ids, load_neuron, VOXEL_NM
from segclr_trace.skeleton import build_graph, get_endpoint_tangent
from segclr_trace.candidates import EndpointRecord, CandidatePair, build_candidate_graph, endpoint_candidates
from segclr_trace.scoring import GeometryScorer, SegCLRScorer, FFNScorer, EnsembleScorer, ScorerWeight
from segclr_trace.abstention import (
    AbstentionThresholds, decide, calibrate, run_decisions,
    summarise_decisions, Decision, CalibrationResult
)

# ── defaults ──────────────────────────────────────────────────────────────────
GAP_SECTIONS      = [1, 2, 5, 10]
SECTION_NM        = 33.0
MAX_DIST_NM       = 20_000.0  # 20 µm — tighter for densely-packed real neurons
MIN_COS_TANGENT   = 0.0          # antiparallel check inside candidate builder
MAX_ANGLE_DEG     = 45.0         # stricter gate for Phase 0 severing eval
MIN_MATCHED       = 50
CUTS_PER_NEURON   = 8
MIN_ARM_NM        = 15_000.0
TARGET_PRECISION  = 0.95


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def neurons_to_endpoints(neurons: list[dict], rng: np.random.Generator) -> list[EndpointRecord]:
    """Extract endpoint records from loaded neurons."""
    records: list[EndpointRecord] = []
    for neuron in neurons:
        G = build_graph(neuron)
        verts_nm = neuron["vertices_nm"]
        emb_idx  = neuron["emb_index"]
        embeddings = neuron["embeddings"]
        seg_id = neuron["root_id"]

        leaves   = [n for n in G.nodes if G.degree(n) == 1]
        interior = [n for n in G.nodes if G.degree(n) == 2]
        sampled  = rng.choice(interior, size=min(40, len(interior)), replace=False).tolist() \
                   if interior else []

        for node in leaves + sampled:
            ei = emb_idx[node]
            emb = embeddings[ei] if ei >= 0 else None
            tangent = get_endpoint_tangent(neuron, node, G)
            records.append(EndpointRecord(
                seg_id=seg_id, node_idx=node,
                pos_nm=verts_nm[node], tangent=tangent,
                embedding=emb,
            ))
    return records


def sever_neuron_gt(
    neuron: dict,
    rng: np.random.Generator,
    n_cuts: int = CUTS_PER_NEURON,
    min_arm_nm: float = MIN_ARM_NM,
) -> list[tuple[EndpointRecord, EndpointRecord, int]]:
    """
    Simulate cuts in one neuron and return (proximal, distal, gap_sections) triples.
    Both endpoints carry the real SegCLR embedding.
    """
    G = build_graph(neuron)
    verts_nm = neuron["vertices_nm"]
    emb_idx  = neuron["emb_index"]
    embeddings = neuron["embeddings"]
    seg_id = neuron["root_id"]
    edges = list(map(tuple, neuron["edges"]))

    # Pre-compute subtree lengths (same O(N) trick as Phase 0 runner)
    if not edges:
        return []

    root = edges[0][0]
    parent = {root: None}
    children: dict = defaultdict(list)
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

    edge_len: dict = {}
    for node in topo_order:
        p = parent[node]
        if p is not None:
            edge_len[node] = float(np.linalg.norm(verts_nm[node] - verts_nm[p]))

    subtree_nm: dict = {}
    for node in reversed(topo_order):
        subtree_nm[node] = sum(
            edge_len.get(c, 0) + subtree_nm.get(c, 0) for c in children[node]
        )
    total_nm = subtree_nm[root]

    # Collect eligible edges
    eligible = []
    for u, v in edges:
        if emb_idx[u] < 0 or emb_idx[v] < 0:
            continue
        if parent.get(v) == u:
            child = v
        elif parent.get(u) == v:
            child = u
            u, v = v, u
        else:
            continue
        len_child = edge_len.get(child, 0) + subtree_nm.get(child, 0)
        len_parent = total_nm - len_child
        if len_child >= min_arm_nm and len_parent >= min_arm_nm:
            eligible.append((u, v, child))

    if not eligible:
        return []

    n_cuts = min(n_cuts, len(eligible))
    chosen = [eligible[i] for i in rng.choice(len(eligible), size=n_cuts, replace=False)]

    cut_triples = []
    for u, v, child in chosen:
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
        v_nodes_emb = [n for n in comp_v if emb_idx[n] >= 0]
        if not v_nodes_emb:
            continue

        prox_tang = get_endpoint_tangent(neuron, u, G)
        prox_emb  = embeddings[emb_idx[u]]

        cut_z_nm = verts_nm[u][2]
        v_z_dists = {n: abs(verts_nm[n][2] - cut_z_nm) for n in v_nodes_emb}

        for gap in GAP_SECTIONS:
            target_z = gap * SECTION_NM
            best_node = min(v_nodes_emb, key=lambda n: abs(v_z_dists[n] - target_z))
            dist_tang = get_endpoint_tangent(neuron, best_node, G)
            dist_emb  = embeddings[emb_idx[best_node]]

            proximal = EndpointRecord(
                seg_id=seg_id, node_idx=u,
                pos_nm=verts_nm[u], tangent=prox_tang, embedding=prox_emb,
            )
            distal = EndpointRecord(
                seg_id=seg_id, node_idx=best_node,
                pos_nm=verts_nm[best_node], tangent=dist_tang, embedding=dist_emb,
            )
            cut_triples.append((proximal, distal, gap))

    return cut_triples


# ---------------------------------------------------------------------------
# Phase 1 evaluation: score each GT pair + distractors, then decide
# ---------------------------------------------------------------------------

def eval_scorer_on_gt(
    scorer,
    gt_triples: list[tuple[EndpointRecord, EndpointRecord, int]],
    all_endpoints: list[EndpointRecord],
    endpoint_positions: np.ndarray,
    tree: KDTree,
    rng: np.random.Generator,
    n_distractors: int = 49,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """
    For each GT (proximal, distal, gap) triple:
      - Build candidate pool = [distal] + N trajectory-gated distractors
      - Score all candidates
      - Collect: score_of_true_match, scores_of_distractors, rank, margin

    Returns
    -------
    scores_pos   : (M,) score assigned to the true match
    scores_neg   : (M,) score assigned to the top-1 distractor (when not the true match)
    margins_pos  : (M,) margin when true match IS top1
    margins_neg  : (M,) margin when true match is NOT top1
    gap_labels   : list of gap_sections per query
    """
    from segclr_trace.retrieval import trajectory_gate

    scores_pos, scores_neg, margins_pos, margins_neg = [], [], [], []
    gap_labels = []

    for proximal, distal, gap in gt_triples:
        # Trajectory-gated distractors from OTHER segments
        other_mask = np.array([e.seg_id != proximal.seg_id for e in all_endpoints])
        other_pos  = endpoint_positions[other_mask]
        other_tang = np.array([e.tangent for e in all_endpoints])[other_mask]
        gate = trajectory_gate(
            query_pos=proximal.pos_nm,
            query_tangent=proximal.tangent,
            candidate_positions=other_pos,
            candidate_tangents=other_tang,
            max_dist_nm=MAX_DIST_NM,
            max_angle_deg=MAX_ANGLE_DEG,
        )
        gated_idxs = np.where(other_mask)[0][gate]
        if len(gated_idxs) < 2:
            continue

        n_dist = min(n_distractors, len(gated_idxs))
        chosen = rng.choice(gated_idxs, size=n_dist, replace=False)
        distractors = [all_endpoints[i] for i in chosen]

        # Build candidate pool: true match first (index 0), then distractors
        true_pair = CandidatePair(
            query=proximal, target=distal,
            **_feats(proximal, distal),
        )
        dist_pairs = [
            CandidatePair(query=proximal, target=d, **_feats(proximal, d))
            for d in distractors
        ]
        all_pairs = [true_pair] + dist_pairs
        scored = scorer.score_batch(all_pairs)

        s_true = float(scored[0])
        s_dists = scored[1:]
        order = np.argsort(-scored)
        rank = int(np.where(order == 0)[0][0]) + 1

        if rank == 1:
            s2 = float(s_dists.max()) if len(s_dists) > 0 else 0.0
            margin = s_true - s2
            scores_pos.append(s_true)
            scores_neg.append(float("nan"))
            margins_pos.append(margin)
            margins_neg.append(float("nan"))
        else:
            top1_dist_score = float(scored[order[0]])
            margin = top1_dist_score - s_true
            scores_pos.append(s_true)
            scores_neg.append(top1_dist_score)
            margins_pos.append(float("nan"))
            margins_neg.append(margin)

        gap_labels.append(gap)

    return (np.array(scores_pos), np.array(scores_neg),
            np.array(margins_pos), np.array(margins_neg),
            gap_labels)


def _feats(q: EndpointRecord, t: EndpointRecord) -> dict:
    from segclr_trace.candidates import _geometry_features
    return _geometry_features(q, t)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/tmp/h01_cache")
    parser.add_argument("--n-neurons", type=int, default=30)
    parser.add_argument("--n-distractors", type=int, default=49)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # 1. Load neurons
    # ------------------------------------------------------------------
    print("Loading proofread neurons from GCS ...")
    swc_zip = load_swc_zip(cache_dir=cache_dir)
    all_seg_ids = list_proofread_segment_ids(swc_zip)

    chosen_ids = all_seg_ids[:args.n_neurons]
    neurons = []
    for seg_id in tqdm(chosen_ids, desc="Neurons"):
        n = load_neuron(seg_id, swc_zip, cache_dir=cache_dir)
        if n is not None and n["n_matched"] >= MIN_MATCHED:
            neurons.append(n)
    print(f"  {len(neurons)} usable neurons")

    # ------------------------------------------------------------------
    # 2. Build endpoint pool
    # ------------------------------------------------------------------
    print("\nBuilding endpoint pool ...")
    all_endpoints = neurons_to_endpoints(neurons, rng)
    endpoint_positions = np.array([e.pos_nm for e in all_endpoints])
    endpoint_tree = KDTree(endpoint_positions)
    print(f"  {len(all_endpoints)} endpoints")

    # ------------------------------------------------------------------
    # 3. Candidate graph (between different segments)
    # ------------------------------------------------------------------
    print("\nBuilding candidate graph ...")
    candidates = build_candidate_graph(
        all_endpoints,
        max_dist_nm=MAX_DIST_NM,
        min_cos_tangent=np.cos(np.radians(180 - MAX_ANGLE_DEG)),
    )
    print(f"  {len(candidates)} candidate pairs")
    print(f"  Mean candidates per endpoint: {2*len(candidates)/max(1,len(all_endpoints)):.1f}")

    # ------------------------------------------------------------------
    # 4. Ground-truth severed pairs for calibration
    # ------------------------------------------------------------------
    print("\nGenerating ground-truth severed pairs ...")
    gt_triples: list[tuple] = []
    for neuron in neurons:
        gt_triples.extend(sever_neuron_gt(neuron, rng))
    print(f"  {len(gt_triples)} GT (proximal, distal, gap) triples")

    # ------------------------------------------------------------------
    # 5. Score and calibrate each scorer
    # ------------------------------------------------------------------
    scorers = {
        "geometry": GeometryScorer(dist_scale_nm=MAX_DIST_NM / 2),
        "segclr":   SegCLRScorer(),
        "ffn":      FFNScorer(),
        "ensemble": EnsembleScorer([
            ScorerWeight(GeometryScorer(dist_scale_nm=MAX_DIST_NM / 2), 0.3),
            ScorerWeight(SegCLRScorer(), 0.7),
        ]),
    }

    print("\n" + "=" * 70)
    print("Scorer calibration (target precision = {:.0%})".format(TARGET_PRECISION))
    print("=" * 70)

    calibration_results: dict[str, CalibrationResult] = {}

    for name, scorer in scorers.items():
        sp, sn, mp, mn, gaps = eval_scorer_on_gt(
            scorer, gt_triples, all_endpoints, endpoint_positions,
            endpoint_tree, rng, n_distractors=args.n_distractors,
        )

        # Filter NaN for calibration
        valid = ~np.isnan(sp) & ~np.isnan(sn)
        if valid.sum() < 5:
            print(f"\n  {name}: insufficient non-NaN results for calibration")
            continue

        # For calibration, use: scores_pos = sp[where top1 was correct or not],
        # but calibrate() expects (scores when top1=true, scores when top1=false)
        # We use sp as "score of true match" and sn as "score of best distractor when wrong"
        # Simpler: pass sp as positive class scores, sn as negative class scores
        sp_valid = sp[~np.isnan(sp)]
        sn_valid = sn[~np.isnan(sn)]
        mp_valid = mp[~np.isnan(mp)]
        mn_valid = mn[~np.isnan(mn)]

        # Build unified arrays for calibrate()
        # pos = queries where true match was top-1; neg = where it wasn't
        pos_mask = ~np.isnan(mp)  # margin_pos is set iff true match was top-1
        neg_mask = ~np.isnan(mn)

        if pos_mask.sum() < 2 or neg_mask.sum() < 2:
            print(f"\n  {name}: not enough pos/neg examples to calibrate")
            continue

        cal = calibrate(
            scores_pos=sp[pos_mask],
            scores_neg=sn[neg_mask],
            margins_pos=mp[pos_mask],
            margins_neg=mn[neg_mask],
            target_precision=TARGET_PRECISION,
        )
        calibration_results[name] = cal

        # Top-1 accuracy by gap (without abstention)
        top1_by_gap = {}
        for g in GAP_SECTIONS:
            g_mask = np.array([gap == g for gap in gaps])
            if g_mask.sum() == 0:
                continue
            top1_by_gap[g] = float(np.nanmean(np.isnan(sn[g_mask]) & ~np.isnan(sp[g_mask])))

        print(f"\n  ── {name.upper()} ──")
        print(f"  Calibrated thresholds: {cal.thresholds}")
        print(f"  Precision={cal.precision:.3f}  Recall={cal.recall:.3f}  "
              f"Commit rate={cal.commit_rate:.3f}  ({cal.n_committed}/{cal.n_total})")
        print(f"  Top-1 accuracy by gap (no abstention):")
        for g, acc in sorted(top1_by_gap.items()):
            print(f"    {g:>2} sections ({g*SECTION_NM:.0f} nm): {acc:.3f}")

    # ------------------------------------------------------------------
    # 6. Abstention analysis: commit vs abstain breakdown by scorer
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Abstention analysis on candidate graph")
    print("=" * 70)

    for name, scorer in scorers.items():
        if name not in calibration_results:
            continue
        thresholds = calibration_results[name].thresholds

        # Group candidates by query endpoint
        by_query: dict[int, list[CandidatePair]] = defaultdict(list)
        for i, ep in enumerate(all_endpoints):
            by_query[i]  # ensure key exists
        for pair in candidates:
            # Use id() of query EndpointRecord as key
            qi = id(pair.query)
            by_query[qi].append(pair)

        # Score and decide
        all_decisions = {}
        for qi, cands in by_query.items():
            if not cands:
                continue
            scored = scorer.score_batch(cands)
            all_decisions[qi] = decide(cands, scored, thresholds)

        summary = summarise_decisions(all_decisions)
        print(f"\n  {name}: commit={summary['commit_rate']:.1%}  "
              f"abstain={summary['abstain_rate']:.1%}  "
              f"mean_top1={summary['mean_top1_score']:.3f}  "
              f"mean_margin={summary['mean_margin']:.3f}")
        top_reasons = sorted(summary["reasons"].items(), key=lambda x: -x[1])[:4]
        for reason, count in top_reasons:
            print(f"    {reason}: {count}")

    print("\nPhase 1 complete.")


if __name__ == "__main__":
    main()
