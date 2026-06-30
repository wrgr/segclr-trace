"""
Abstention scaffold for fragment merge decisions.

For each query endpoint and its ranked candidate pool, we decide:
  COMMIT   — accept the top-1 candidate as the true continuation
  ABSTAIN  — insufficient confidence; flag for human review or skip

Two conditions must both be met to commit:
  1. Margin:  score(top1) - score(top2) > margin_threshold
     (the top candidate is clearly better than the next best)
  2. Floor:   score(top1) > floor_threshold
     (the absolute score is high enough to trust)

Thresholds are calibrated from Phase 0 ground-truth retrieval results
to hit a target precision (true-positive rate among committed decisions).

All methods also accept scorer arrays directly so they can be used
outside the full pipeline (e.g. for sweep calibration).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence
import numpy as np

from segclr_trace.candidates import CandidatePair
from segclr_trace.scoring import Scorer


class Decision(str, Enum):
    COMMIT  = "commit"
    ABSTAIN = "abstain"


@dataclass
class MergeDecision:
    decision: Decision
    best_candidate: CandidatePair | None
    score_top1: float
    score_top2: float
    margin: float
    n_candidates: int
    reason: str = ""


@dataclass
class AbstentionThresholds:
    margin: float = 0.15
    floor: float  = 0.60

    def __repr__(self):
        return f"AbstentionThresholds(margin={self.margin:.3f}, floor={self.floor:.3f})"


# ---------------------------------------------------------------------------
# Decision function
# ---------------------------------------------------------------------------

def decide(
    candidates: Sequence[CandidatePair],
    scores: np.ndarray,
    thresholds: AbstentionThresholds,
) -> MergeDecision:
    """Make a commit/abstain decision for one query endpoint.

    Parameters
    ----------
    candidates : ordered list of CandidatePair (any order — we sort by score)
    scores     : (N,) float32 array from a Scorer.score_batch()
    thresholds : margin + floor thresholds
    """
    n = len(candidates)
    if n == 0:
        return MergeDecision(
            decision=Decision.ABSTAIN, best_candidate=None,
            score_top1=float("nan"), score_top2=float("nan"),
            margin=float("nan"), n_candidates=0,
            reason="no_candidates",
        )

    order = np.argsort(-scores)
    s1 = float(scores[order[0]])
    s2 = float(scores[order[1]]) if n > 1 else 0.0
    margin = s1 - s2
    best = candidates[order[0]]

    if np.isnan(s1):
        return MergeDecision(
            decision=Decision.ABSTAIN, best_candidate=best,
            score_top1=s1, score_top2=s2, margin=margin, n_candidates=n,
            reason="nan_score",
        )

    if s1 < thresholds.floor:
        return MergeDecision(
            decision=Decision.ABSTAIN, best_candidate=best,
            score_top1=s1, score_top2=s2, margin=margin, n_candidates=n,
            reason=f"below_floor({s1:.3f}<{thresholds.floor:.3f})",
        )

    if margin < thresholds.margin:
        return MergeDecision(
            decision=Decision.ABSTAIN, best_candidate=best,
            score_top1=s1, score_top2=s2, margin=margin, n_candidates=n,
            reason=f"low_margin({margin:.3f}<{thresholds.margin:.3f})",
        )

    return MergeDecision(
        decision=Decision.COMMIT, best_candidate=best,
        score_top1=s1, score_top2=s2, margin=margin, n_candidates=n,
        reason="ok",
    )


# ---------------------------------------------------------------------------
# Calibration from Phase 0 retrieval results
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    thresholds: AbstentionThresholds
    precision: float        # TP / (TP + FP) among committed decisions
    recall: float           # TP / (TP + FN) — fraction of true merges committed
    commit_rate: float      # fraction of all decisions committed
    n_total: int
    n_committed: int
    n_correct: int


def calibrate(
    scores_pos: np.ndarray,     # scores for true-match pairs (from Phase 0)
    scores_neg: np.ndarray,     # scores for distractor pairs (same pool)
    margins_pos: np.ndarray,    # top1-top2 margin when true match IS top1
    margins_neg: np.ndarray,    # top1-top2 margin when true match is NOT top1
    target_precision: float = 0.95,
    floor_steps: int = 20,
    margin_steps: int = 20,
) -> CalibrationResult:
    """Grid-search (floor, margin) to hit target_precision with max recall.

    Uses Phase 0 retrieval data:
      scores_pos   — score of the true-match candidate for each query
      scores_neg   — score of the top-1 candidate when it is NOT the true match
      margins_pos  — score gap (top1 - top2) when top1 IS correct
      margins_neg  — score gap when top1 is NOT correct

    Returns the (floor, margin) pair achieving target_precision with the
    highest recall (commit rate on positives).
    """
    all_scores  = np.concatenate([scores_pos, scores_neg])
    all_margins = np.concatenate([margins_pos, margins_neg])
    is_correct  = np.array([True] * len(scores_pos) + [False] * len(scores_neg))

    floor_grid  = np.linspace(all_scores.min(),  all_scores.max(),  floor_steps + 2)[1:-1]
    margin_grid = np.linspace(0.0, all_margins.max(), margin_steps + 2)[1:-1]

    best: CalibrationResult | None = None

    for fl in floor_grid:
        for mg in margin_grid:
            committed = (all_scores >= fl) & (all_margins >= mg)
            n_comm = int(committed.sum())
            if n_comm == 0:
                continue
            n_correct = int((committed & is_correct).sum())
            prec = n_correct / n_comm
            if prec < target_precision:
                continue
            recall = n_correct / max(1, int(is_correct.sum()))
            commit_rate = n_comm / len(is_correct)
            cr = CalibrationResult(
                thresholds=AbstentionThresholds(margin=float(mg), floor=float(fl)),
                precision=prec, recall=recall, commit_rate=commit_rate,
                n_total=len(is_correct), n_committed=n_comm, n_correct=n_correct,
            )
            if best is None or recall > best.recall:
                best = cr

    if best is None:
        # Target precision unachievable — return conservative thresholds
        best = CalibrationResult(
            thresholds=AbstentionThresholds(margin=0.3, floor=0.8),
            precision=float("nan"), recall=0.0, commit_rate=0.0,
            n_total=len(is_correct), n_committed=0, n_correct=0,
        )

    return best


# ---------------------------------------------------------------------------
# Per-query decision runner
# ---------------------------------------------------------------------------

def run_decisions(
    query_candidates: dict[int, list[CandidatePair]],
    scorer: Scorer,
    thresholds: AbstentionThresholds,
) -> dict[int, MergeDecision]:
    """Run decisions for multiple query endpoints.

    Parameters
    ----------
    query_candidates : query_id → list of CandidatePair
    scorer : Scorer instance
    thresholds : AbstentionThresholds

    Returns dict query_id → MergeDecision.
    """
    decisions = {}
    for qid, cands in query_candidates.items():
        if not cands:
            decisions[qid] = decide([], np.array([]), thresholds)
            continue
        scores = scorer.score_batch(cands)
        decisions[qid] = decide(cands, scores, thresholds)
    return decisions


def summarise_decisions(decisions: dict[int, MergeDecision]) -> dict:
    """Aggregate statistics over a set of decisions."""
    all_d = list(decisions.values())
    n_total    = len(all_d)
    n_commit   = sum(1 for d in all_d if d.decision == Decision.COMMIT)
    n_abstain  = n_total - n_commit
    reasons    = {}
    for d in all_d:
        reasons[d.reason] = reasons.get(d.reason, 0) + 1

    return {
        "n_total":      n_total,
        "n_commit":     n_commit,
        "n_abstain":    n_abstain,
        "commit_rate":  n_commit / max(1, n_total),
        "abstain_rate": n_abstain / max(1, n_total),
        "reasons":      reasons,
        "mean_top1_score": float(np.nanmean([d.score_top1 for d in all_d])),
        "mean_margin":     float(np.nanmean([d.margin for d in all_d
                                             if not np.isnan(d.margin)])),
    }
