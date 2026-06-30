#!/usr/bin/env python3
"""
Phase 3 on real H01 data.

Two-track evaluation:
  Track A — sever-and-rejoin retrieval (free GT), stratified by:
    · gap size (1/2/5/10 sections)
    · local membrane obliquity (angle between tangent and Z-axis)
    · geometry-scorer margin band (the region where geometry abstains)
    The claim: SegCLR lifts top-1 accuracy specifically in the low-margin
    band where geometry would abstain.

  Track B — abstention breakdown (see --abstention-detail flag):
    commit_correct   — committed, rank=1                (true positive)
    commit_wrong     — committed, rank>1                (false merge!)
    abstain_rank1    — abstained, true match was rank 1 (conservative miss)
    abstain_rank_poor — abstained, rank was poor        (correct abstain)

  Track C — precision-recall curve for SegCLR by sweeping the score floor,
    to show the commit-rate / precision trade-off.

Usage:
    python scripts/run_phase3_h01.py --cache-dir /tmp/h01_cache --n-neurons 20
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from scipy.spatial import KDTree
from tqdm import tqdm

from segclr_trace.h01 import load_swc_zip, list_proofread_segment_ids, load_neuron
from segclr_trace.skeleton import build_graph, get_endpoint_tangent
from segclr_trace.candidates import EndpointRecord, CandidatePair, _geometry_features
from segclr_trace.scoring import GeometryScorer, SegCLRScorer, EnsembleScorer, ScorerWeight
from segclr_trace.abstention import AbstentionThresholds, decide, Decision
from segclr_trace.retrieval import trajectory_gate

# Re-use the GT generation helpers from Phase 1
sys.path.insert(0, str(Path(__file__).parent))
from run_phase1_h01 import (
    neurons_to_endpoints, sever_neuron_gt, MIN_MATCHED, MIN_ARM_NM, CUTS_PER_NEURON
)

# ── constants ────────────────────────────────────────────────────────────────
GAP_SECTIONS   = [1, 2, 5, 10]
SECTION_NM     = 33.0
MAX_DIST_NM    = 20_000.0
MAX_ANGLE_DEG  = 45.0
N_DISTRACTORS  = 49
TARGET_PREC    = 0.95


# ---------------------------------------------------------------------------
# Per-query eval record — carries everything needed for all stratifications
# ---------------------------------------------------------------------------

@dataclass
class EvalRecord:
    gap_sections: int
    obliquity_deg: float        # angle between proximal tangent and Z-axis (0=along Z, 90=in XY)
    rank: int                   # rank of true match in scored pool (1 = top-1)
    n_pool: int                 # pool size (distractors + 1 true)
    score_true: float           # scorer's score for true match
    score_top1: float           # scorer's score for top-1 candidate
    margin: float               # score_top1 - score_2nd
    geom_score_true: float      # geometry score for true match (for margin-band analysis)
    geom_margin: float          # geometry top1 - top2 margin
    committed: bool             # did the abstention rule commit?
    commit_correct: bool        # committed AND rank==1
    commit_wrong: bool          # committed AND rank>1
    abstain_rank1: bool         # abstained AND rank==1  (had signal, chose to wait)
    abstain_rank_poor: bool     # abstained AND rank>1   (no good answer)


def obliquity_deg(tangent: np.ndarray) -> float:
    """Angle between tangent and Z-axis in degrees.  0°=along Z, 90°=in XY."""
    cos_z = float(abs(tangent[2]) / (np.linalg.norm(tangent) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(cos_z, 0, 1))))


def obliquity_band(deg: float) -> str:
    if deg < 30:
        return "low (<30°)"
    elif deg < 60:
        return "medium (30–60°)"
    else:
        return "high (>60°)"


def geom_margin_band(margin: float, lo: float = 0.05, hi: float = 0.15) -> str:
    if margin < lo:
        return f"low (<{lo:.2f})"
    elif margin < hi:
        return f"medium ({lo:.2f}–{hi:.2f})"
    else:
        return f"high (>{hi:.2f})"


# ---------------------------------------------------------------------------
# Core evaluation: build per-query EvalRecord for a given scorer
# ---------------------------------------------------------------------------

def eval_full(
    scorer,
    geom_scorer: GeometryScorer,
    gt_triples: list[tuple],
    all_endpoints: list[EndpointRecord],
    endpoint_positions: np.ndarray,
    rng: np.random.Generator,
    thresholds: AbstentionThresholds,
    n_distractors: int = N_DISTRACTORS,
) -> list[EvalRecord]:

    all_tangents = np.array([e.tangent for e in all_endpoints])
    records = []

    for proximal, distal, gap in gt_triples:
        # Trajectory-gated distractor pool
        other_mask = np.array([e.seg_id != proximal.seg_id for e in all_endpoints])
        gate = trajectory_gate(
            query_pos=proximal.pos_nm,
            query_tangent=proximal.tangent,
            candidate_positions=endpoint_positions[other_mask],
            candidate_tangents=all_tangents[other_mask],
            max_dist_nm=MAX_DIST_NM,
            max_angle_deg=MAX_ANGLE_DEG,
        )
        gated_idxs = np.where(other_mask)[0][gate]
        if len(gated_idxs) < 2:
            continue

        n_dist = min(n_distractors, len(gated_idxs))
        chosen = rng.choice(gated_idxs, size=n_dist, replace=False)
        distractors = [all_endpoints[i] for i in chosen]

        # Candidate pool: true match first
        true_pair = CandidatePair(query=proximal, target=distal,
                                  **_geometry_features(proximal, distal))
        dist_pairs = [CandidatePair(query=proximal, target=d,
                                    **_geometry_features(proximal, d))
                      for d in distractors]
        all_pairs = [true_pair] + dist_pairs

        # Primary scorer
        scores = scorer.score_batch(all_pairs)
        order = np.argsort(-scores)
        rank = int(np.where(order == 0)[0][0]) + 1
        s_true = float(scores[0])
        s_top1 = float(scores[order[0]])
        s_top2 = float(scores[order[1]]) if len(scores) > 1 else 0.0
        margin = s_top1 - s_top2

        # Geometry scorer (for margin-band stratification)
        g_scores = geom_scorer.score_batch(all_pairs)
        g_order = np.argsort(-g_scores)
        g_true = float(g_scores[0])
        g_top1 = float(g_scores[g_order[0]])
        g_top2 = float(g_scores[g_order[1]]) if len(g_scores) > 1 else 0.0
        g_margin = g_top1 - g_top2

        # Abstention decision
        md = decide(all_pairs, scores, thresholds)
        committed = md.decision == Decision.COMMIT

        obl = obliquity_deg(proximal.tangent)

        records.append(EvalRecord(
            gap_sections=gap,
            obliquity_deg=obl,
            rank=rank,
            n_pool=len(all_pairs),
            score_true=s_true,
            score_top1=s_top1,
            margin=margin,
            geom_score_true=g_true,
            geom_margin=g_margin,
            committed=committed,
            commit_correct=committed and rank == 1,
            commit_wrong=committed and rank > 1,
            abstain_rank1=(not committed) and rank == 1,
            abstain_rank_poor=(not committed) and rank > 1,
        ))

    return records


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------

def _top1_acc(recs: list[EvalRecord]) -> float:
    if not recs:
        return float("nan")
    return float(np.mean([r.rank == 1 for r in recs]))


def _commit_rate(recs: list[EvalRecord]) -> float:
    if not recs:
        return float("nan")
    return float(np.mean([r.committed for r in recs]))


def _precision(recs: list[EvalRecord]) -> float:
    committed = [r for r in recs if r.committed]
    if not committed:
        return float("nan")
    return float(np.mean([r.commit_correct for r in committed]))


def print_table_by_gap(records: list[EvalRecord], title: str):
    print(f"\n── {title} ──")
    print(f"{'Gap':>5}  {'N':>5}  {'Top1':>6}  {'Prec':>6}  {'Recall':>7}  {'Commit%':>8}  {'Abstain%':>9}")
    print("-" * 60)
    total = len(records)
    n_true = sum(1 for r in records if r.rank == 1)
    for gap in GAP_SECTIONS:
        recs = [r for r in records if r.gap_sections == gap]
        if not recs:
            continue
        n = len(recs)
        top1 = _top1_acc(recs)
        prec = _precision(recs)
        committed = sum(r.committed for r in recs)
        correct_committed = sum(r.commit_correct for r in recs)
        recall = correct_committed / max(1, sum(r.rank == 1 for r in recs))
        print(f"{gap:>5}  {n:>5}  {top1:>6.3f}  {prec:>6.3f}  {recall:>7.3f}  "
              f"{committed/n:>8.1%}  {1-committed/n:>9.1%}")


def print_table_by_stratum(
    records: list[EvalRecord],
    stratum_fn,
    title: str,
):
    print(f"\n── {title} ──")
    groups: dict[str, list[EvalRecord]] = defaultdict(list)
    for r in records:
        groups[stratum_fn(r)].append(r)

    print(f"{'Stratum':<26}  {'N':>5}  {'Top1':>6}  {'Prec':>6}  {'Recall':>7}  {'Commit%':>8}")
    print("-" * 70)
    for key in sorted(groups):
        recs = groups[key]
        n = len(recs)
        top1 = _top1_acc(recs)
        prec = _precision(recs)
        committed = sum(r.committed for r in recs)
        correct_committed = sum(r.commit_correct for r in recs)
        recall = correct_committed / max(1, sum(r.rank == 1 for r in recs))
        print(f"{key:<26}  {n:>5}  {top1:>6.3f}  {prec:>6.3f}  {recall:>7.3f}  {committed/n:>8.1%}")


def print_abstention_breakdown(records: list[EvalRecord], title: str):
    """The 2×2 table of (committed/abstained) × (rank=1/rank>1)."""
    n = len(records)
    cc  = sum(r.commit_correct  for r in records)
    cw  = sum(r.commit_wrong    for r in records)
    ar1 = sum(r.abstain_rank1   for r in records)
    arp = sum(r.abstain_rank_poor for r in records)
    assert cc + cw + ar1 + arp == n

    print(f"\n── {title} — Abstention breakdown ──")
    print(f"  Total queries: {n}")
    print(f"  ┌─────────────────────────────┬───────────────────────────┐")
    print(f"  │                             │   True match rank         │")
    print(f"  │                             │  rank=1      rank>1       │")
    print(f"  ├─────────────────────────────┼───────────────────────────┤")
    print(f"  │ COMMIT                      │  {cc:>5} ({cc/n:.1%})  {cw:>5} ({cw/n:.1%}) │")
    print(f"  │ ABSTAIN                     │  {ar1:>5} ({ar1/n:.1%})  {arp:>5} ({arp/n:.1%}) │")
    print(f"  └─────────────────────────────┴───────────────────────────┘")
    print()
    print(f"  commit_correct  (TP): {cc:>4}  — committed and correct")
    print(f"  commit_wrong    (FP): {cw:>4}  — committed but wrong  ← false merge risk")
    print(f"  abstain_rank1       : {ar1:>4}  — abstained; signal was there but margin low")
    print(f"  abstain_rank_poor   : {arp:>4}  — abstained; no good answer in pool (correct)")
    if (cc + cw) > 0:
        print(f"\n  Precision among commits: {cc/(cc+cw):.3f}")
    total_true = cc + ar1
    if total_true > 0:
        print(f"  Recall (committed TP / all rank=1): {cc/total_true:.3f}")


def print_pr_curve(records: list[EvalRecord], title: str, n_steps: int = 20):
    """Sweep score_floor and show precision / recall / commit-rate."""
    scores = np.array([r.score_true for r in records])
    is_top1 = np.array([r.rank == 1 for r in records])
    all_scores_flat = np.concatenate([
        [r.score_true, r.score_top1] for r in records
    ])
    floors = np.percentile(all_scores_flat, np.linspace(0, 98, n_steps))

    print(f"\n── {title} — PR curve (sweeping score floor, margin=0) ──")
    print(f"  {'Floor':>7}  {'Commit%':>8}  {'Precision':>10}  {'Recall':>8}")
    print("  " + "-" * 40)
    for fl in sorted(floors, reverse=True):
        committed_mask = np.array([r.score_top1 >= fl for r in records])
        committed_correct = committed_mask & is_top1
        n_comm = int(committed_mask.sum())
        n_corr = int(committed_correct.sum())
        if n_comm == 0:
            continue
        prec = n_corr / n_comm
        recall = n_corr / max(1, int(is_top1.sum()))
        print(f"  {fl:>7.4f}  {n_comm/len(records):>8.1%}  {prec:>10.3f}  {recall:>8.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/tmp/h01_cache")
    parser.add_argument("--n-neurons", type=int, default=20)
    parser.add_argument("--n-distractors", type=int, default=49)
    parser.add_argument("--geom-margin-lo", type=float, default=0.05)
    parser.add_argument("--geom-margin-hi", type=float, default=0.15)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    rng = np.random.default_rng(42)

    # ── 1. Load neurons ──────────────────────────────────────────────────
    print("Loading proofread neurons ...")
    swc_zip = load_swc_zip(cache_dir=cache_dir)
    all_seg_ids = list_proofread_segment_ids(swc_zip)
    neurons = []
    for seg_id in tqdm(all_seg_ids[:args.n_neurons], desc="Neurons"):
        n = load_neuron(seg_id, swc_zip, cache_dir=cache_dir)
        if n is not None and n["n_matched"] >= MIN_MATCHED:
            neurons.append(n)
    print(f"  {len(neurons)} usable neurons")

    # ── 2. Endpoint pool ─────────────────────────────────────────────────
    print("\nBuilding endpoint pool ...")
    all_endpoints = neurons_to_endpoints(neurons, rng)
    endpoint_positions = np.array([e.pos_nm for e in all_endpoints])
    print(f"  {len(all_endpoints)} endpoints")

    # ── 3. GT severed pairs ──────────────────────────────────────────────
    print("\nGenerating GT cuts ...")
    gt_triples = []
    for neuron in neurons:
        gt_triples.extend(sever_neuron_gt(neuron, rng))
    print(f"  {len(gt_triples)} (proximal, distal, gap) triples")

    # ── 4. Scorers and calibration ───────────────────────────────────────
    geom  = GeometryScorer(dist_scale_nm=MAX_DIST_NM / 2)
    segclr = SegCLRScorer()
    ensemble = EnsembleScorer([
        ScorerWeight(geom,   0.3),
        ScorerWeight(segclr, 0.7),
    ])

    # Quick calibration for each scorer (sweep score_floor only for PR curve)
    # For commit/abstain decisions, use Phase 1 calibrated thresholds:
    # SegCLR: floor=0.861, margin=0.024
    # These are baked in as defaults here; re-run Phase 1 to update.
    thresholds_segclr    = AbstentionThresholds(margin=0.024, floor=0.861)
    thresholds_geom      = AbstentionThresholds(margin=0.036, floor=0.843)
    thresholds_ensemble  = AbstentionThresholds(margin=0.128, floor=0.651)

    # ── 5. Full evaluation ───────────────────────────────────────────────
    print("\nRunning full evaluation ...")
    records_segclr   = eval_full(segclr, geom, gt_triples, all_endpoints,
                                 endpoint_positions, rng, thresholds_segclr,
                                 n_distractors=args.n_distractors)
    records_geom     = eval_full(geom, geom, gt_triples, all_endpoints,
                                 endpoint_positions, rng, thresholds_geom,
                                 n_distractors=args.n_distractors)
    records_ensemble = eval_full(ensemble, geom, gt_triples, all_endpoints,
                                 endpoint_positions, rng, thresholds_ensemble,
                                 n_distractors=args.n_distractors)
    print(f"  {len(records_segclr)} eval records")

    # ── 6. Print results ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 3 RESULTS")
    print("=" * 70)

    # Track A-1: by gap size
    for name, recs in [("SegCLR", records_segclr),
                        ("Geometry", records_geom),
                        ("Ensemble", records_ensemble)]:
        print_table_by_gap(recs, name)

    # Track A-2: SegCLR by obliquity band
    print_table_by_stratum(
        records_segclr,
        lambda r: obliquity_band(r.obliquity_deg),
        "SegCLR by obliquity band",
    )

    # Track A-3: SegCLR by geometry-margin band (THE KEY RESULT)
    print_table_by_stratum(
        records_segclr,
        lambda r: geom_margin_band(r.geom_margin,
                                    args.geom_margin_lo,
                                    args.geom_margin_hi),
        "SegCLR by geometry-margin band  ← SegCLR vs geometry abstention",
    )
    print("  (low margin = geometry would abstain; high margin = geometry is confident)")

    # Show geometry top-1 in the same bands for comparison
    print_table_by_stratum(
        records_geom,
        lambda r: geom_margin_band(r.geom_margin,
                                    args.geom_margin_lo,
                                    args.geom_margin_hi),
        "Geometry by geometry-margin band  ← same bands, geometry scorer",
    )

    # Track B: abstention breakdown
    print("\n" + "=" * 70)
    print("ABSTENTION BREAKDOWN")
    print("=" * 70)
    for name, recs in [("SegCLR", records_segclr),
                        ("Geometry", records_geom),
                        ("Ensemble", records_ensemble)]:
        print_abstention_breakdown(recs, name)

    # Track C: PR curve
    print("\n" + "=" * 70)
    print("PRECISION-RECALL CURVES")
    print("=" * 70)
    for name, recs in [("SegCLR", records_segclr), ("Geometry", records_geom)]:
        print_pr_curve(recs, name)

    # ── 7. Low-margin band deep-dive ─────────────────────────────────────
    print("\n" + "=" * 70)
    print("LOW GEOMETRY MARGIN BAND — gap-by-gap breakdown")
    print("(This is where geometry abstains; does SegCLR add discrimination here?)")
    print("=" * 70)

    lo_geom_recs   = [r for r in records_geom
                      if r.geom_margin < args.geom_margin_lo]
    lo_segclr_recs = [r for r in records_segclr
                      if r.geom_margin < args.geom_margin_lo]

    print(f"\n  {len(lo_geom_recs)} queries in low-margin band (geom margin < {args.geom_margin_lo:.2f})")
    print_table_by_gap(lo_segclr_recs, "SegCLR [low-geom-margin queries only]")
    print_table_by_gap(lo_geom_recs,   "Geometry [low-geom-margin queries only]")

    print("\nPhase 3 complete.")


if __name__ == "__main__":
    main()
