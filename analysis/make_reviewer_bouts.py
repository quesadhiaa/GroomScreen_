"""
Generate a bout table for one animal, as real input for browser-testing
bout_reviewer.html.

Source     : predictions_D3_full.csv, slice (allo_grooming, masked=False).
             The manifest records that this slice is model D3 - verified
             byte-for-byte on all 81,000 frames by phaseG_dref_wiring.py - and
             D3 is the shipped configuration from which the reviewer tool's
             operating threshold derives.
Conversion : bout_convert.probabilities_to_bouts, protocol Section 1
             (threshold -> merge -> minimum duration, order fixed).
Parameters : G_merge and D_min via derive_parameters on training folds only -
             the five animals other than the one being emitted (Sections 1.1,
             1.2). Never the held-out animal.
Threshold  : tau bisected to the frozen 0.25 flagged fraction, then
             cross-checked against phaseH_tau_vs_fraction.csv. A mismatch is
             reported, not silently accepted.

OUTPUT SCHEMA - exactly what bout_reviewer.html requires
(BOUT_REQUIRED = ["start_frame","end_frame","start_s","end_s","behavior"],
 confidence optional):

    start_frame, end_frame, start_s, end_s, behavior, confidence

Seconds follow the reviewer's own convention (bout_reviewer.html:268-269):
    start_s = start_frame / fps
    end_s   = (end_frame + 1) / fps      <- exclusive end
which agrees with bout_convert.duration_sec, so end_s - start_s is the bout
duration in seconds. All durations in seconds (project convention F13).

confidence = mean predicted probability over the scored frames inside the
interval. Excluded (guard-region) frames are omitted from the mean rather than
counted as zero, because they were never scored. Stated here because the
protocol does not define a per-bout confidence and this is a choice.

READ ONLY with respect to every project artifact. Writes exactly one new file.
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import predictions_io as pio                                        # noqa: E402
from bout_convert import derive_parameters, probabilities_to_bouts  # noqa: E402
import guard_status as gs                                    # noqa: E402

TARGETS = os.path.join(ROOT, "data", "simba", "social_grooming",
                       "project_folder", "csv", "targets_inserted")
GUARD_DIR = os.path.join(ROOT, "data", "guard")
PHASEH_CSV = os.path.join(ROOT, "phaseH_tau_vs_fraction.csv")

N, FPS, BEH = 13500, 15.0, "allo_grooming"
ANIMALS = ["No108_Reunion", "No110_Reunion", "No111_Reunion", "No128_Reunion",
           "NoXXX_Reunion", "NoYYY_Reunion"]
LAB = {"NoXXX_Reunion": "107", "NoYYY_Reunion": "114"}
TARGET_FRAC = 0.25

# The animal to emit. Change this constant, or pass a stem as argv[1]
# (e.g. `python make_reviewer_bouts.py No108_Reunion`).
EMIT = sys.argv[1] if len(sys.argv) > 1 else "No110_Reunion"

OUT_CSV = os.path.join(ROOT, "out", "artifacts", f"reviewer_bouts_{EMIT}_frac{TARGET_FRAC}.csv")


def w(s=""):
    print(s, flush=True)


w("=" * 96)
w("BOUT TABLE FOR REVIEWER BROWSER-TESTING")
w("=" * 96)
for line in pio.input_header(["D3_full", "evaluation_protocol_ascii.md"]):
    w(line)
w()
w(f"  emit animal        : {EMIT}  ({LAB.get(EMIT, EMIT.split('_')[0])})")
w(f"  behaviour          : {BEH}   (Section 0: behaviours are never pooled)")
w(f"  frozen fraction    : {TARGET_FRAC}")
w(f"  fps                : {FPS}")
w(f"  full frame grid    : {N}")
w()

# ---------------------------------------------------------------- load ------
pr, sha = pio.read_predictions("D3_full", behavior=BEH, masked=False)
w(f"  D3_full slice      : behavior={BEH}, masked=False  -> {len(pr):,} rows")
w(f"  sha256             : {sha}")

Y, SC, P = {}, {}, {}
for a in ANIMALS:
    Y[a] = pd.read_csv(os.path.join(TARGETS, f"{a}.csv"),
                       usecols=[BEH])[BEH].to_numpy().astype(int)
    g = np.zeros(N, bool)
    # F3 (2026-08-07): same intervals, same mask - but an animal with
    # no region_guard receipt now warns instead of passing silently
    # as fully scored. See guard_status.py.
    for _gs, _ge in gs.regions_checked(a.split('_')[0], GUARD_DIR):
        g[_gs:_ge + 1] = True
    SC[a] = ~g
    sub = pr[pr.held_out == a].sort_values("frame_idx")
    P[a] = sub["p"].to_numpy()
    if len(P[a]) != N:
        raise SystemExit(f"{a}: expected {N} rows, got {len(P[a])}")

w(f"  targets + guard    : loaded for {len(ANIMALS)} animals")
w()

# ------------------------------------------ derived parameters (LOAO) -------
# Sections 1.1/1.2: training folds only. The emitted animal is held out.
params = derive_parameters([Y[x] for x in ANIMALS if x != EMIT], FPS, BEH)
w("-" * 96)
w("DERIVED PARAMETERS (Section 1.3: a metric reported without these is not")
w("interpretable). Training folds only - the five animals other than "
  f"{EMIT}.")
w("-" * 96)
for k, v in params.as_dict().items():
    w(f"  {k:28s} {v}")
w()


def convert(a, tau):
    i = np.flatnonzero(SC[a])
    return probabilities_to_bouts(i, P[a][i], N, float(tau), params, FPS)


def tau_for_fraction(a, target, lo=1e-5, hi=0.999, iters=60):
    """Bisection on the monotone-decreasing tau -> flagged-fraction relation.
    Returns the best tau found AND the fraction it achieved, so a target that
    cannot be hit is visible rather than silently approximated."""
    best = None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c = convert(a, mid)
        f = c.fraction_of_video_flagged
        if best is None or abs(f - target) < abs(best[1] - target):
            best = (mid, f, c)
        if f > target:
            lo = mid
        else:
            hi = mid
    return best


tau, frac, conv = tau_for_fraction(EMIT, TARGET_FRAC)

# ------------------------------------------------- cross-check vs phaseH ----
w("-" * 96)
w("THRESHOLD")
w("-" * 96)
w(f"  tau (re-derived)   : {tau:.12g}")
w(f"  flagged achieved   : {frac:.6f}   (target {TARGET_FRAC})")

ph = pd.read_csv(PHASEH_CSV)
key = LAB.get(EMIT, EMIT)
row = ph[(ph.policy == "frozen_fraction") & (ph.setting == TARGET_FRAC) &
         (ph.animal == key)]
if len(row) == 1:
    ptau, pfrac = float(row.tau.iloc[0]), float(row.flagged.iloc[0])
    dt, df_ = abs(ptau - tau), abs(pfrac - frac)
    w(f"  phaseH recorded    : tau={ptau:.12g}  flagged={pfrac:.6f}")
    w(f"  agreement          : dtau={dt:.3g}  dfrac={df_:.3g}  "
      f"{'MATCH' if dt < 1e-9 and df_ < 1e-9 else '*** DIFFERS - investigate'}")
else:
    w(f"  phaseH recorded    : no unique row for animal={key} - not cross-checked")
w()

# ------------------------------------------------------------- bouts --------
w("-" * 96)
w("CONVERSION (Section 1: threshold -> merge -> minimum duration)")
w("-" * 96)
for k, v in conv.as_dict().items():
    w(f"  {k:36s} {v}")
w()

scored = SC[EMIT]
p_full = P[EMIT]

rows = []
for s, e in conv.intervals:
    sel = scored[s:e + 1]
    vals = p_full[s:e + 1][sel]
    rows.append({
        "start_frame": int(s),
        "end_frame": int(e),
        "start_s": round(s / FPS, 6),
        "end_s": round((e + 1) / FPS, 6),
        "behavior": BEH,
        "confidence": round(float(vals.mean()), 6) if vals.size else "",
    })

out = pd.DataFrame(rows, columns=["start_frame", "end_frame", "start_s",
                                  "end_s", "behavior", "confidence"])
out.to_csv(OUT_CSV, index=False)

w("-" * 96)
w("EMITTED TABLE")
w("-" * 96)
w(f"  file               : {OUT_CSV}")
w(f"  intervals          : {len(out)}")
if len(out):
    dur = out.end_s - out.start_s
    w(f"  duration sec       : min {dur.min():.3f}  median {dur.median():.3f}  "
      f"max {dur.max():.3f}  total {dur.sum():.2f}")
    w(f"  confidence         : min {out.confidence.min():.4f}  "
      f"median {out.confidence.median():.4f}  max {out.confidence.max():.4f}")
    w(f"  frame span         : {int(out.start_frame.min())} .. "
      f"{int(out.end_frame.max())}")
    w(f"  overlapping rows   : "
      f"{int((out.start_frame.values[1:] <= out.end_frame.values[:-1]).sum())}"
      f"  (must be 0 - reviewer asserts non-overlap for injected controls)")
w()
w("  first 10 rows:")
w(out.head(10).to_string(index=False))
w()

# ------------------------------------------- context: all six animals -------
w("-" * 96)
w(f"CONTEXT - every animal at the frozen {TARGET_FRAC} fraction (emitted: {EMIT})")
w("-" * 96)
w(f"{'animal':>16} {'tau':>14} {'flagged':>9} {'intervals':>10} "
  f"{'median_s':>9} {'total_s':>9}")
for a in ANIMALS:
    pr_ = derive_parameters([Y[x] for x in ANIMALS if x != a], FPS, BEH)
    saved = params
    globals()['params'] = pr_
    t_, f_, c_ = tau_for_fraction(a, TARGET_FRAC)
    globals()['params'] = saved
    d = [(e - s + 1) / FPS for s, e in c_.intervals]
    w(f"{LAB.get(a, a):>16} {t_:>14.8g} {f_:>9.4f} {len(c_.intervals):>10} "
      f"{(np.median(d) if d else 0):>9.3f} {sum(d):>9.2f}")
w()
w("  Change EMIT at the top of this script to emit a different animal.")
w("=" * 96)
