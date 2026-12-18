"""
Per-frame probabilities -> predicted bouts.

Implements Section 1 (with 1.1, 1.2, 1.3) and Section 5.2 / 5.3 of
evaluation_protocol_ascii.md, SHA256 f2082a24a8b513faf222fa7b062521edff4e6411f0
2be4fb9d6e709c583300fb, frozen 2026-08-03, Section 8 log current to 2026-08-06.

This module implements the AMENDED text: G_merge is always the minimum with a
low_confidence_g_merge flag (no percentile fallback).

CANONICAL FILENAME: evaluation_protocol_ascii.md. A file named
evaluation_protocol.md is referred to in several prompts and handoff documents
but has never existed on this machine. Do not "correct" the name back.

The 2026-08-04 amendment changes which frames are excluded for allo_grooming,
not how bouts are built. This module takes the excluded set from its caller via
frame_idx, so no logic here changes.

ORDER IS FIXED BY THE PROTOCOL: threshold, then merge, then minimum duration.
Steps 2 and 3 are in that order deliberately, so two short runs that merge into
one long interval survive the duration filter (Section 1).

ALL DURATIONS IN SECONDS. Never frames (project convention F13). `fps` is a
required argument everywhere and has no default on purpose: region_guard.py
falls back to 15.0 when the pose file does not carry one, and silently
inheriting a wrong frame rate would corrupt every duration in the protocol.

G_merge AND D_min ARE DERIVED, NOT CHOSEN, AND FROM TRAINING FOLDS ONLY
(Sections 1.1, 1.2). They are returned alongside the bouts so they can be
written into every results file, because Section 1.3 says a metric reported
without them is not interpretable and does not leave the project.

SECTION 5.2: bout construction operates on the FULL video frame grid. The
masked arm of loao_predictions.csv stores only surviving rows, so the caller
must pass true frame indices. Merging on row position would join runs separated
by excluded stretches and is invalid. This module never sees row order - it
takes frame_idx explicitly.

SECTION 5.3: predicted intervals MAY be merged across excluded frames
regardless of the excluded stretch's length. G_merge applies only to gaps
composed of scored negative frames. Implemented by measuring a gap's length as
the number of SCORED frames it contains, so excluded frames contribute zero to
gap length. An entirely-excluded gap therefore measures 0 s and always merges,
which is what "regardless of length" requires, and a mixed gap is judged only on
its scored-negative content, which is what "G_merge applies only to gaps
composed of scored negative frames" requires.

READ ONLY with respect to project artifacts. This module computes and returns;
it writes nothing.
"""

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------
# basic interval helpers
# --------------------------------------------------------------------------

def runs_from_mask(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Contiguous runs of True as inclusive (start, end) frame-index pairs.

    Same bout definition used throughout the project (cf. loao_train.py).
    """
    mask = np.asarray(mask).astype(bool)
    if mask.size == 0:
        return []
    d = np.diff(mask.astype(np.int8))
    starts = list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1))
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(len(mask) - 1)
    return list(zip(starts, ends))


def mask_from_intervals(intervals: Sequence[Tuple[int, int]], n_frames: int) -> np.ndarray:
    """Inclusive (start, end) intervals -> boolean per-frame mask."""
    m = np.zeros(n_frames, dtype=bool)
    for s, e in intervals:
        m[s:e + 1] = True
    return m


def duration_sec(start: int, end: int, fps: float) -> float:
    """Inclusive frame span -> seconds."""
    return (end - start + 1) / fps


# --------------------------------------------------------------------------
# Section 1.1 / 1.2 - derived parameters
# --------------------------------------------------------------------------

@dataclass
class DerivedParams:
    """Section 1.3: these travel with every metric computed under them."""
    behavior: str
    g_merge_sec: float
    d_min_sec: float
    low_confidence_g_merge: bool
    n_inter_bout_gaps: int
    n_annotated_bouts: int
    n_training_videos: int
    fps: float

    @property
    def g_merge_fallback_used(self) -> bool:
        """Deprecated alias, kept so scripts written before the 2026-08-03
        amendment keep running. There is no longer a fallback; the flag now
        means 'fewer than 5 inter-bout gaps, so G_merge is low confidence'."""
        return self.low_confidence_g_merge

    def as_dict(self) -> dict:
        return {
            "behavior": self.behavior,
            "G_merge_sec": round(self.g_merge_sec, 6),
            "D_min_sec": round(self.d_min_sec, 6),
            "low_confidence_G_merge": self.low_confidence_g_merge,
            "n_inter_bout_gaps_train": self.n_inter_bout_gaps,
            "n_annotated_bouts_train": self.n_annotated_bouts,
            "n_training_videos": self.n_training_videos,
            "fps": self.fps,
        }


def inter_bout_gaps_sec(y_true_full: np.ndarray, fps: float) -> List[float]:
    """Gaps between consecutive annotated bouts of one behavior in ONE video.

    Gaps are never computed across a video boundary, which is why this takes a
    single video and the caller pools the results.
    """
    bouts = runs_from_mask(np.asarray(y_true_full).astype(bool))
    return [(bouts[i + 1][0] - bouts[i][1] - 1) / fps for i in range(len(bouts) - 1)]


def bout_durations_sec(y_true_full: np.ndarray, fps: float) -> List[float]:
    """Annotated bout durations in seconds for one video."""
    return [duration_sec(s, e, fps)
            for s, e in runs_from_mask(np.asarray(y_true_full).astype(bool))]


def derive_parameters(train_annotations: Sequence[np.ndarray],
                      fps: float,
                      behavior: str) -> DerivedParams:
    """Sections 1.1 and 1.2. TRAINING FOLDS ONLY - never pass the held-out fold.

    `train_annotations` is one full-frame-grid binary array per training video,
    for a single behavior. Section 0: behaviors are never pooled.

    1.1  G_merge = the smallest inter-bout gap the scorer left unmerged.
         If fewer than 5 inter-bout gaps exist, fall back to the 5th percentile
         of inter-bout gaps across all training folds pooled, and record it.
    1.2  D_min  = 5th percentile of annotated bout durations.
    """
    gaps: List[float] = []
    durations: List[float] = []
    for y in train_annotations:
        gaps.extend(inter_bout_gaps_sec(y, fps))
        durations.extend(bout_durations_sec(y, fps))

    if not durations:
        raise ValueError(
            f"D_min is underivable for '{behavior}': the training folds contain "
            f"zero annotated bouts. Protocol Section 1.2 specifies no behaviour "
            f"for this case. Not choosing one."
        )
    if not gaps:
        raise ValueError(
            f"G_merge is underivable for '{behavior}': the training folds contain "
            f"zero inter-bout gaps (every training video has at most one bout). "
            f"Protocol Section 1.1 defines neither the primary rule nor the "
            f"fallback on an empty set. Not choosing one."
        )

    # Amended 2026-08-03 (Section 8): G_merge is ALWAYS the minimum. The old
    # percentile fallback took the 5th percentile of the same pooled set the
    # primary rule uses, which on fewer than 5 values sits essentially at the
    # minimum - it looked like a different rule while reproducing the one it
    # replaced. Low confidence is now stated by a flag instead.
    low_confidence = len(gaps) < 5
    g_merge = float(min(gaps))
    d_min = float(np.percentile(durations, 5))

    return DerivedParams(
        behavior=behavior,
        g_merge_sec=g_merge,
        d_min_sec=d_min,
        low_confidence_g_merge=low_confidence,
        n_inter_bout_gaps=len(gaps),
        n_annotated_bouts=len(durations),
        n_training_videos=len(train_annotations),
        fps=fps,
    )


# --------------------------------------------------------------------------
# Section 1 - conversion
# --------------------------------------------------------------------------

@dataclass
class BoutConversion:
    """Predicted intervals plus everything Section 1.3 and 5.3 require."""
    intervals: List[Tuple[int, int]]
    params: DerivedParams
    tau: float
    n_frames: int
    fps: float
    # Section 5.3 diagnostics, reported and never used as a correction
    n_intervals_merged_across_excluded: int = 0
    excluded_sec_absorbed_by_merging: float = 0.0
    # book-keeping
    n_runs_before_merge: int = 0
    n_intervals_after_merge: int = 0
    n_intervals_dropped_by_d_min: int = 0
    scored: np.ndarray = field(default=None, repr=False)

    @property
    def predicted_frames(self) -> int:
        return int(sum(e - s + 1 for s, e in self.intervals))

    @property
    def predicted_sec(self) -> float:
        return self.predicted_frames / self.fps

    @property
    def fraction_of_video_flagged(self) -> float:
        """Section 4. Total predicted duration / total video duration."""
        return self.predicted_frames / self.n_frames if self.n_frames else 0.0

    def as_dict(self) -> dict:
        d = self.params.as_dict()
        d.update({
            "tau": self.tau,
            "n_predicted_intervals": len(self.intervals),
            "predicted_sec": round(self.predicted_sec, 4),
            "fraction_of_video_flagged": round(self.fraction_of_video_flagged, 6),
            "n_intervals_merged_across_excluded":
                self.n_intervals_merged_across_excluded,
            "excluded_sec_absorbed_by_merging":
                round(self.excluded_sec_absorbed_by_merging, 4),
            "n_runs_before_merge": self.n_runs_before_merge,
            "n_intervals_after_merge": self.n_intervals_after_merge,
            "n_intervals_dropped_by_D_min": self.n_intervals_dropped_by_d_min,
        })
        return d


def probabilities_to_bouts(frame_idx: np.ndarray,
                           p: np.ndarray,
                           n_frames: int,
                           tau: float,
                           params: DerivedParams,
                           fps: float) -> BoutConversion:
    """Section 1. Threshold, then merge, then minimum duration.

    frame_idx : TRUE frame numbers of each prediction (Section 5.2). On the
                unmasked arm this is 0..n_frames-1; on the masked arm it is the
                surviving subset. Frames absent from frame_idx are EXCLUDED:
                not scored, and never positive.
    p         : per-frame probability aligned with frame_idx.
    n_frames  : length of the full video frame grid.
    params    : from derive_parameters() on TRAINING FOLDS ONLY.
    """
    frame_idx = np.asarray(frame_idx).astype(np.int64)
    p = np.asarray(p, dtype=float)
    if frame_idx.shape != p.shape:
        raise ValueError(f"frame_idx {frame_idx.shape} and p {p.shape} differ")
    if frame_idx.size and (frame_idx.min() < 0 or frame_idx.max() >= n_frames):
        raise ValueError("frame_idx outside [0, n_frames)")
    if len(np.unique(frame_idx)) != len(frame_idx):
        raise ValueError("frame_idx contains duplicates")
    if abs(fps - params.fps) > 1e-9:
        raise ValueError(f"fps {fps} != params.fps {params.fps}; "
                         "derived parameters would be in different units")

    scored = np.zeros(n_frames, dtype=bool)
    scored[frame_idx] = True

    # 1. Threshold. An excluded frame is never positive.
    pos = np.zeros(n_frames, dtype=bool)
    pos[frame_idx] = (p >= tau)

    runs = runs_from_mask(pos)
    n_runs = len(runs)
    if not runs:
        return BoutConversion(intervals=[], params=params, tau=tau,
                              n_frames=n_frames, fps=fps, n_runs_before_merge=0,
                              n_intervals_after_merge=0, scored=scored)

    # cumulative scored-frame count, for O(1) gap measurement
    cum_scored = np.concatenate([[0], np.cumsum(scored)])

    def scored_between(a: int, b: int) -> int:
        """Number of SCORED frames in the inclusive range [a, b]."""
        if b < a:
            return 0
        return int(cum_scored[b + 1] - cum_scored[a])

    # 2. Merge. Section 5.3: gap length counts scored frames only, so an
    #    excluded stretch contributes nothing and is always crossed.
    merged: List[Tuple[int, int]] = [runs[0]]
    crossed_excluded = [False]          # did this interval absorb excluded frames?
    absorbed_frames = [0]               # how many, via merging
    for s, e in runs[1:]:
        ps, pe = merged[-1]
        gap_a, gap_b = pe + 1, s - 1
        gap_total = gap_b - gap_a + 1
        gap_scored = scored_between(gap_a, gap_b)
        gap_excluded = gap_total - gap_scored
        if (gap_scored / fps) < params.g_merge_sec:
            merged[-1] = (ps, e)
            if gap_excluded > 0:
                crossed_excluded[-1] = True
                absorbed_frames[-1] += gap_excluded
        else:
            merged.append((s, e))
            crossed_excluded.append(False)
            absorbed_frames.append(0)

    # 3. Minimum duration. Applied to the full span, including any excluded
    #    frames absorbed in step 2, because that is what a reviewer inspects.
    keep = [duration_sec(s, e, fps) >= params.d_min_sec for s, e in merged]
    intervals = [iv for iv, k in zip(merged, keep) if k]
    n_crossed = sum(1 for c, k in zip(crossed_excluded, keep) if k and c)
    absorbed = sum(a for a, k in zip(absorbed_frames, keep) if k)

    return BoutConversion(
        intervals=intervals,
        params=params,
        tau=tau,
        n_frames=n_frames,
        fps=fps,
        n_intervals_merged_across_excluded=n_crossed,
        excluded_sec_absorbed_by_merging=absorbed / fps,
        n_runs_before_merge=n_runs,
        n_intervals_after_merge=len(merged),
        n_intervals_dropped_by_d_min=len(merged) - len(intervals),
        scored=scored,
    )
