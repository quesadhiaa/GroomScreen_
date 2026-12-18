"""
Predicted bouts vs. the primary annotator's annotations.

Implements Sections 2, 3, 4 and 5 (with 5.1, 5.2, 5.3) of
evaluation_protocol_ascii.md, SHA256 f2082a24a8b513faf222fa7b062521edff4e6411f0
2be4fb9d6e709c583300fb, frozen 2026-08-03, Section 8 log current to 2026-08-06.

This module implements the AMENDED text: Section 5 overrides 5.3
(force_missed_when_wholly_excluded=True, already the default), F1 is reported
for any-overlap ONLY, and precision is labelled any-overlap defined.

CANONICAL FILENAME: evaluation_protocol_ascii.md. A file named
evaluation_protocol.md is referred to in several prompts and handoff documents
but has never existed on this machine. Do not "correct" the name back.

The 2026-08-04 amendment narrows the allo_grooming excluded set to guard
regions only. This module receives `scored` from its caller, so the amendment
is honoured by what the caller passes, not by a change here. No detection
criterion, counting rule or metric definition is affected.

WHAT THE PROTOCOL FIXES AND THIS MODULE OBEYS

  2    Primary detection criterion is coverage >= 0.50 against the UNION of
       predicted intervals. IoU >= 0.30 and any-overlap are reported alongside
       it every time, so the sensitivity of the headline to the criterion is
       visible rather than hidden.
  3.1  A bout found by several predicted intervals is ONE true positive. The
       extra intervals are NOT false positives; they overlap a real behavior.
  3.2  One predicted interval spanning several annotated bouts may detect all
       of them. Each annotated bout is evaluated independently.
  3.3  A false positive is a predicted interval overlapping ZERO annotated
       bouts, where overlap means >= 1 frame, not the Section 2 threshold.
  3.4  No partial credit.
  4    Recall is never returned without precision at the same operating point.
  5.1  THE RECALL DENOMINATOR IS THE ANNOTATION SET, read from the full video
       frame grid, for BOTH arms. It is never read from the prediction file. A
       bout filtered out of the masked predictions still exists in the
       denominator; it simply has no chance of being detected.
  5    A bout falling entirely within excluded frames counts as MISSED and
       stays in the denominator.

ONE PLACE WHERE SECTION 5 AND SECTION 5.3 PULL AGAINST EACH OTHER

  Section 5 says a bout lying entirely inside excluded frames "counts as
  MISSED", rationale: a tool that declines to look still failed to surface it.
  Section 5.3 permits a predicted interval to be merged straight across an
  excluded stretch, rationale: the reviewer inspects the whole span including
  the excluded portion, "so the bout is surfaced".

  Those two rationales disagree about exactly this case: a wholly-excluded bout
  lying inside a merged interval. Section 5 states its rule absolutely and is
  the section about scoring, so it wins here by default and such a bout is
  forced MISSED under all three criteria. The switch is
  `force_missed_when_wholly_excluded`, default True = protocol-literal.

  This is flagged rather than silently resolved. If the intended reading is the
  other one, it is a Section 8 amendment, and it can only move recall upward.
  `n_bouts_wholly_excluded_but_covered` counts exactly the bouts affected, so
  the size of the disagreement is measurable before anyone rules on it.

ALL DURATIONS IN SECONDS (F13). `fps` is required and has no default.

READ ONLY with respect to project artifacts. Computes and returns; writes
nothing.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bout_convert import mask_from_intervals, runs_from_mask

CRITERIA = ("coverage_0.50", "iou_0.30", "any_overlap")
PRIMARY_CRITERION = "coverage_0.50"

COVERAGE_THRESHOLD = 0.50   # Section 2, primary
IOU_THRESHOLD = 0.30        # Section 2.2, secondary


@dataclass
class BoutEval:
    """One fold, one behavior, one operating point."""
    behavior: str
    held_out: str
    tau: float
    fps: float
    n_frames: int

    n_annotated_bouts: int                  # Section 5.1 denominator
    n_predicted_intervals: int

    detected: Dict[str, int]                # per criterion
    recall: Dict[str, float]                # per criterion
    f1: Dict[str, float]                    # per criterion, with the one precision

    n_intervals_hitting_a_bout: int
    precision: float                        # Section 4, single definition
    n_false_positive_intervals: int         # Section 3.3

    fraction_of_video_flagged: float        # Section 4
    predicted_sec: float
    annotated_sec: float
    bout_count_agreement: int               # predicted intervals - annotated bouts
    duration_agreement_sec: float           # predicted sec - annotated sec

    # Section 5, reported separately and never as a correction to recall
    n_bouts_wholly_excluded: int
    n_bouts_partly_excluded: int
    n_bouts_touching_excluded: int
    n_bouts_wholly_excluded_but_covered: int

    # Section 5.3 diagnostics, passed through from the conversion
    n_intervals_merged_across_excluded: int = 0
    excluded_sec_absorbed_by_merging: float = 0.0

    # Section 1.3, so a metric never travels without its parameters
    g_merge_sec: Optional[float] = None
    d_min_sec: Optional[float] = None
    g_merge_fallback_used: Optional[bool] = None

    def as_row(self) -> dict:
        """Flat dict for a results CSV. Section 4: bout count always adjacent."""
        row = {
            "behavior": self.behavior,
            "held_out": self.held_out,
            "tau": self.tau,
            "n_annotated_bouts": self.n_annotated_bouts,
            "n_predicted_intervals": self.n_predicted_intervals,
            "precision": round(self.precision, 6),
            "n_false_positive_intervals": self.n_false_positive_intervals,
            "fraction_of_video_flagged": round(self.fraction_of_video_flagged, 6),
            "predicted_sec": round(self.predicted_sec, 4),
            "annotated_sec": round(self.annotated_sec, 4),
            "bout_count_agreement": self.bout_count_agreement,
            "duration_agreement_sec": round(self.duration_agreement_sec, 4),
            "n_bouts_wholly_excluded": self.n_bouts_wholly_excluded,
            "n_bouts_partly_excluded": self.n_bouts_partly_excluded,
            "n_bouts_touching_excluded": self.n_bouts_touching_excluded,
            "n_bouts_wholly_excluded_but_covered":
                self.n_bouts_wholly_excluded_but_covered,
            "n_intervals_merged_across_excluded":
                self.n_intervals_merged_across_excluded,
            "excluded_sec_absorbed_by_merging":
                round(self.excluded_sec_absorbed_by_merging, 4),
            "G_merge_sec": self.g_merge_sec,
            "D_min_sec": self.d_min_sec,
            "G_merge_fallback_used": self.g_merge_fallback_used,
            "fps": self.fps,
            "n_frames": self.n_frames,
        }
        for c in CRITERIA:
            row[f"detected[{c}]"] = self.detected[c]
            row[f"recall[{c}]"] = round(self.recall[c], 6)
        # Amended 2026-08-03: F1 any-overlap only; precision explicitly labelled.
        row["F1[any_overlap]"] = round(self.f1["any_overlap"], 6)
        row["precision_definition"] = "any_overlap"
        return row


def _f1(precision: float, recall: float) -> float:
    return 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)


def evaluate_bouts(pred_intervals: Sequence[Tuple[int, int]],
                   y_true_full: np.ndarray,
                   scored: np.ndarray,
                   fps: float,
                   behavior: str,
                   held_out: str,
                   tau: float,
                   conversion=None,
                   force_missed_when_wholly_excluded: bool = True) -> BoutEval:
    """Score one fold, one behavior, one tau.

    pred_intervals : inclusive (start, end) frame pairs from bout_convert.
    y_true_full    : Section 5.1. The primary annotator's annotation on the FULL frame grid,
                     length n_frames, for BOTH arms. Never derived from the
                     prediction file.
    scored         : boolean, length n_frames. False = excluded by the validity
                     mask or a guard-flagged region.
    conversion     : optional BoutConversion, to carry Section 1.3 parameters
                     and Section 5.3 diagnostics into the result row.
    """
    y = np.asarray(y_true_full).astype(bool)
    scored = np.asarray(scored).astype(bool)
    n_frames = len(y)
    if len(scored) != n_frames:
        raise ValueError(f"scored has length {len(scored)}, expected {n_frames}")

    true_bouts = runs_from_mask(y)                    # Section 5.1 denominator
    n_true = len(true_bouts)
    pred_mask = mask_from_intervals(pred_intervals, n_frames)

    detected = {c: 0 for c in CRITERIA}
    n_wholly_excluded = 0
    n_partly_excluded = 0
    n_wholly_excluded_but_covered = 0

    for (bs, be) in true_bouts:
        span = slice(bs, be + 1)
        blen = be - bs + 1
        inter = int(pred_mask[span].sum())

        n_scored_in_bout = int(scored[span].sum())
        wholly_excluded = (n_scored_in_bout == 0)
        partly_excluded = (0 < n_scored_in_bout < blen)
        n_wholly_excluded += wholly_excluded
        n_partly_excluded += partly_excluded

        # Section 2, primary: coverage against the UNION (Section 3.1).
        cov = inter / blen
        hit = {
            "coverage_0.50": cov >= COVERAGE_THRESHOLD,
            "any_overlap": inter >= 1,
        }

        # Section 2.2: IoU for the BEST-MATCHING SINGLE predicted interval.
        best_iou = 0.0
        for (ps, pe) in pred_intervals:
            i = min(be, pe) - max(bs, ps) + 1
            if i <= 0:
                continue
            union = blen + (pe - ps + 1) - i
            if union > 0:
                best_iou = max(best_iou, i / union)
        hit["iou_0.30"] = best_iou >= IOU_THRESHOLD

        # Section 5: a bout entirely inside excluded frames counts as MISSED.
        if wholly_excluded:
            if any(hit.values()):
                n_wholly_excluded_but_covered += 1
            if force_missed_when_wholly_excluded:
                hit = {c: False for c in CRITERIA}

        for c in CRITERIA:
            detected[c] += int(hit[c])

    # Sections 3.3 and 4. Overlap here is >= 1 frame for every criterion:
    # a prediction that clips a real bout is not fabricated.
    n_hitting = sum(1 for (ps, pe) in pred_intervals if y[ps:pe + 1].any())
    n_pred = len(pred_intervals)
    n_fp = n_pred - n_hitting
    precision = (n_hitting / n_pred) if n_pred else 0.0

    recall = {c: (detected[c] / n_true if n_true else 0.0) for c in CRITERIA}
    # Amended 2026-08-03 (Section 8): F1 for ANY-OVERLAP ONLY. Precision is
    # any-overlap defined, so pairing it with coverage- or IoU-based recall
    # yields a quantity whose halves come from different criteria.
    f1 = {"any_overlap": _f1(precision, recall["any_overlap"])}

    pred_frames = int(pred_mask.sum())
    annotated_frames = int(y.sum())

    return BoutEval(
        behavior=behavior,
        held_out=held_out,
        tau=tau,
        fps=fps,
        n_frames=n_frames,
        n_annotated_bouts=n_true,
        n_predicted_intervals=n_pred,
        detected=detected,
        recall=recall,
        f1=f1,
        n_intervals_hitting_a_bout=n_hitting,
        precision=precision,
        n_false_positive_intervals=n_fp,
        fraction_of_video_flagged=(pred_frames / n_frames) if n_frames else 0.0,
        predicted_sec=pred_frames / fps,
        annotated_sec=annotated_frames / fps,
        bout_count_agreement=n_pred - n_true,
        duration_agreement_sec=(pred_frames - annotated_frames) / fps,
        n_bouts_wholly_excluded=n_wholly_excluded,
        n_bouts_partly_excluded=n_partly_excluded,
        n_bouts_touching_excluded=n_wholly_excluded + n_partly_excluded,
        n_bouts_wholly_excluded_but_covered=n_wholly_excluded_but_covered,
        n_intervals_merged_across_excluded=(
            conversion.n_intervals_merged_across_excluded if conversion else 0),
        excluded_sec_absorbed_by_merging=(
            conversion.excluded_sec_absorbed_by_merging if conversion else 0.0),
        g_merge_sec=conversion.params.g_merge_sec if conversion else None,
        d_min_sec=conversion.params.d_min_sec if conversion else None,
        g_merge_fallback_used=(
            conversion.params.g_merge_fallback_used if conversion else None),
    )


def pool(results: Sequence[BoutEval], behavior: str) -> dict:
    """Section 4 pooled summary.

    The protocol requires pooling by concatenating held-out predictions across
    folds and evaluating once, NOT by averaging or taking a median of per-fold
    values, because several folds carry very few allo-grooming bouts.

    Summing the counts below is identical to that concatenation: no predicted
    interval and no annotated bout spans a video boundary, so every per-bout
    and per-interval decision is unchanged by concatenating the videos, and
    each reported quantity is a ratio of two sums of those decisions.

    Pooled summaries may accompany per-fold numbers but never replace them.
    """
    rs = [r for r in results if r.behavior == behavior]
    if not rs:
        raise ValueError(f"no results for behavior '{behavior}'")

    n_true = sum(r.n_annotated_bouts for r in rs)
    n_pred = sum(r.n_predicted_intervals for r in rs)
    n_hit = sum(r.n_intervals_hitting_a_bout for r in rs)
    pred_frames = sum(r.predicted_sec * r.fps for r in rs)
    total_frames = sum(r.n_frames for r in rs)
    precision = (n_hit / n_pred) if n_pred else 0.0

    out = {
        "behavior": behavior,
        "n_folds": len(rs),
        "n_annotated_bouts": n_true,
        "n_predicted_intervals": n_pred,
        "precision": round(precision, 6),
        "n_false_positive_intervals": sum(r.n_false_positive_intervals for r in rs),
        "fraction_of_video_flagged": round(pred_frames / total_frames, 6) if total_frames else 0.0,
        "predicted_sec": round(sum(r.predicted_sec for r in rs), 4),
        "annotated_sec": round(sum(r.annotated_sec for r in rs), 4),
        "bout_count_agreement": n_pred - n_true,
        "n_bouts_wholly_excluded": sum(r.n_bouts_wholly_excluded for r in rs),
        "n_bouts_partly_excluded": sum(r.n_bouts_partly_excluded for r in rs),
        "n_bouts_wholly_excluded_but_covered":
            sum(r.n_bouts_wholly_excluded_but_covered for r in rs),
        "n_intervals_merged_across_excluded":
            sum(r.n_intervals_merged_across_excluded for r in rs),
        "excluded_sec_absorbed_by_merging":
            round(sum(r.excluded_sec_absorbed_by_merging for r in rs), 4),
    }
    for c in CRITERIA:
        det = sum(r.detected[c] for r in rs)
        out[f"detected[{c}]"] = det
        out[f"recall[{c}]"] = round(det / n_true if n_true else 0.0, 6)
    # Amended 2026-08-03: F1 any-overlap only; precision explicitly labelled.
    rec_any = (sum(r.detected["any_overlap"] for r in rs) / n_true) if n_true else 0.0
    out["F1[any_overlap]"] = round(_f1(precision, rec_any), 6)
    out["precision_definition"] = "any_overlap"
    return out
