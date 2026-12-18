"""
Region-level undecidability guard.

Runs AFTER identity_correction (write=False) and flags regions where the implant
column carries no identity information, so the corrector's segmentation inside
them should not be trusted.

Motivating case: No110 frames 6850-8250. 93 seconds of continuous contact
(body_center separation median 28.1 px, max 39.6, never above 100), the implant
never moves in absolute terms (median displacement 1.23 px, zero jumps above
30 px), yet the storing column flips 126 times. The corrector applied 12 short
segments there, implying 18 identity exchanges in 93 s, which is not physical.

THIS GUARD IS NOT VALIDATED. Its thresholds are derived from one region on one
video. It is written to REPORT and to produce hand-checkable artifacts, not to
silently change any apply-set. Nothing is written to any .h5.

Built-in sanity check: run it on NoXXX/111/128, which are believed clean. If it
flags large portions of those, it is too aggressive.
"""

import os
import sys
import numpy as np
import pandas as pd

# repo root: one level up from src/
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSE_OUT = os.path.join(SCRIPT_DIR, "data", "pose")
REVIEW_DIR = os.path.join(SCRIPT_DIR, "data", "guard")

sys.path.insert(0, SCRIPT_DIR)

# ---------------------------------------------------------------------------
# RAW pose resolution, 2026-08-07 (codebase review F2).
#
# This script previously did:
#     files = sorted(glob.glob(os.path.join(POSE_OUT, "*_el.h5")))
# which is the same pattern confound_test.py:145 documents as a fixed bug. It
# matched 8 files once the guard's own downstream outputs existed - four raw
# and four _IDFIXED_GUARDED_el.h5 - and `basename.split("_")[0]` collapsed each
# pair onto one animal key, so the second pass silently overwrote the first.
#
# It was harmless on the 2026-07-29 run only because the corrected files did
# not exist yet.
#
# THIS SCRIPT NEEDS **RAW** POSE, not corrected: it calls
# ic.correct_identity(p, write=False) itself. Feeding it a corrected file would
# apply the corrector to already-corrected tracks. So it resolves the RAW file
# by exact suffix, with validity_mask.resolve_corrected()'s strictness - raise
# on missing or ambiguous, never fall back.
#
# CORRECTED_SUFFIXES is imported rather than re-declared so the two files
# cannot drift apart.
# ---------------------------------------------------------------------------
from validity_mask import CORRECTED_SUFFIXES     # noqa: E402

RAW_SUFFIX = "_el.h5"


def _is_raw(name):
    return (name.endswith(RAW_SUFFIX)
            and not any(name.endswith(s) for s in CORRECTED_SUFFIXES))


def list_raw_animals():
    """Animals with a raw pose file in POSE_OUT, by exact suffix."""
    return sorted({name.split("_")[0]
                   for name in os.listdir(POSE_OUT) if _is_raw(name)})


def resolve_raw(animal):
    """Locate the RAW pose file for one animal. Raise on missing or ambiguous."""
    hits = sorted({os.path.join(POSE_OUT, name)
                   for name in os.listdir(POSE_OUT)
                   if name.split("_")[0] == animal and _is_raw(name)})
    if not hits:
        raise SystemExit(
            f"no raw pose file for {animal}. Expected a file ending in "
            f"{RAW_SUFFIX!r} (and NOT in any of {CORRECTED_SUFFIXES}) inside "
            f"{POSE_OUT}. Refusing to guess.")
    if len(hits) > 1:
        raise SystemExit(
            f"ambiguous raw pose for {animal}: {hits}. Resolve by hand; the "
            f"guard will not guess.")
    return hits[0]


# ---------------- guard parameters, all documented ----------------
# Window length in SECONDS (F13 lesson: never denominate in frames).
WINDOW_SEC = 4.0
# Step between window starts, seconds.
STEP_SEC = 1.0
# A window is "in contact" if this fraction of its measurable frames have
# inter-animal separation below SEP_MULT * d_ref.
# SEP_MULT = 3.0 matches the corrector's existing head_sep_min, which is
# already justified geometrically: a NEAR anatomical reading cannot exclude the
# other head unless separation exceeds ~3 * d_ref.
SEP_MULT = 3.0
CONTACT_FRAC = 0.90
# A window is "flickering" if the implant column changes at least this often
# per 100 decided frames. No110's region ran 9.5; a clean far-swap runs ~0.
FLICKER_PER_100 = 4.0
# The implant must be CONTINUOUS in absolute terms: no single-frame jump above
# JUMP_MULT * d_ref anywhere in the window. A real transition produces a jump of
# roughly the head separation.
JUMP_MULT = 2.0
# Confidence thresholds, matching the corrector.
IMPLANT_CONF = 0.8
KP_CONF = 0.6
# Regions shorter than this are not worth flagging.
MIN_REGION_SEC = 2.0

BODYPARTS_10 = ["snout", "left_ear", "right_ear", "head", "body_center",
                "left_flank", "right_flank", "tail_base", "tail_end", "tail_mid"]


def load_pose(path):
    d = pd.read_hdf(path)
    return d[d.columns.get_level_values(0)[0]]


def per_frame_table(d):
    """Build the per-frame quantities the guard reasons over."""
    def arr(ind, bp):
        t = d[ind][bp]
        return t["x"].to_numpy(), t["y"].to_numpy(), t["likelihood"].to_numpy()

    ox, oy, ol = arr("observer", "body_center")
    dx, dy, dl = arr("demonstrator", "body_center")
    ohx, ohy, ohl = arr("observer", "head")
    dhx, dhy, dhl = arr("demonstrator", "head")
    oix, oiy, oil = arr("observer", "implant")
    dix, diy, dil = arr("demonstrator", "implant")
    n = len(ol)

    oi_ok = oil > IMPLANT_CONF
    di_ok = dil > IMPLANT_CONF

    imp_col = np.full(n, "none", dtype=object)
    imp_col[oi_ok & ~di_ok] = "obs"
    imp_col[di_ok & ~oi_ok] = "dem"
    imp_col[oi_ok & di_ok] = "both"

    # implant absolute position, following whichever single column holds it
    ix = np.where(oi_ok & ~di_ok, oix, np.where(di_ok & ~oi_ok, dix, np.nan))
    iy = np.where(oi_ok & ~di_ok, oiy, np.where(di_ok & ~oi_ok, diy, np.nan))

    def sep(x1, y1, l1, x2, y2, l2):
        ok = (l1 > KP_CONF) & (l2 > KP_CONF)
        out = np.full(n, np.nan)
        out[ok] = np.hypot(x1[ok] - x2[ok], y1[ok] - y2[ok])
        return out

    kp_obs = np.zeros(n, dtype=int)
    kp_dem = np.zeros(n, dtype=int)
    for bp in BODYPARTS_10:
        kp_obs += (d["observer"][bp]["likelihood"].to_numpy() > KP_CONF).astype(int)
        kp_dem += (d["demonstrator"][bp]["likelihood"].to_numpy() > KP_CONF).astype(int)

    return pd.DataFrame({
        "frame": np.arange(n),
        "imp_col": imp_col,
        "imp_x": ix, "imp_y": iy,
        "imp_disp": np.r_[np.nan, np.hypot(np.diff(ix), np.diff(iy))],
        "bc_sep": sep(ox, oy, ol, dx, dy, dl),
        "head_sep": sep(ohx, ohy, ohl, dhx, dhy, dhl),
        "kp_obs": kp_obs, "kp_dem": kp_dem,
    })


def scan(t, d_ref, fps):
    """Sliding-window scan. Returns a boolean per-frame flag plus window stats."""
    n = len(t)
    win = int(round(WINDOW_SEC * fps))
    step = max(1, int(round(STEP_SEC * fps)))
    sep_thr = SEP_MULT * d_ref
    jump_thr = JUMP_MULT * d_ref

    flag = np.zeros(n, dtype=bool)
    windows = []

    for s in range(0, n - win + 1, step):
        e = s + win
        w = t.iloc[s:e]

        # use body_center separation, falling back to head separation
        sep = w["bc_sep"].dropna()
        if len(sep) < win * 0.25:
            sep = w["head_sep"].dropna()
        if len(sep) < win * 0.25:
            continue
        contact_frac = float((sep < sep_thr).mean())

        decided = w.loc[w["imp_col"].isin(["obs", "dem"]), "imp_col"].to_numpy()
        if len(decided) < 10:
            continue
        transitions = int((decided[1:] != decided[:-1]).sum())
        flick = 100.0 * transitions / len(decided)

        disp = w["imp_disp"].dropna()
        max_jump = float(disp.max()) if len(disp) else np.nan
        continuous = (not np.isnan(max_jump)) and max_jump <= jump_thr

        hit = (contact_frac >= CONTACT_FRAC) and (flick >= FLICKER_PER_100) and continuous
        windows.append({
            "start": s, "end": e - 1, "contact_frac": round(contact_frac, 3),
            "flicker_per_100": round(flick, 1), "max_imp_jump": round(max_jump, 1)
            if not np.isnan(max_jump) else None, "continuous": continuous, "flagged": hit,
        })
        if hit:
            flag[s:e] = True

    return flag, pd.DataFrame(windows)


def to_regions(flag, fps):
    """Collapse a per-frame flag into contiguous regions above MIN_REGION_SEC."""
    regions = []
    i = 0
    n = len(flag)
    min_len = int(round(MIN_REGION_SEC * fps))
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            if (j - i + 1) >= min_len:
                regions.append((i, j))
            i = j + 1
        else:
            i += 1
    return regions


def main(only=None, pose_dir=None, review_dir=None):
    """`only` = list of animal prefixes to process, e.g. ["No111"]. Default all.
    Added 2026-08-07 so a change can be verified against existing region CSVs
    one animal at a time without regenerating the others.

    pose_dir / review_dir override the module directories for this call
    (2026-08-12, Pre-session workspace: Pre pose lives apart from Reunion pose
    because the animal prefix collides). The override rebinds the module
    globals because every helper reads them; the caller gets a fresh import if
    it needs the defaults back. Defaults leave behaviour identical."""
    global POSE_OUT, REVIEW_DIR
    if pose_dir is not None:
        POSE_OUT = pose_dir
    if review_dir is not None:
        REVIEW_DIR = review_dir
    ic_path = os.path.join(SCRIPT_DIR, "src", "identity_correction.py")
    if not os.path.exists(ic_path):
        raise SystemExit("identity_correction.py not found in " + SCRIPT_DIR)
    import identity_correction as ic

    os.makedirs(REVIEW_DIR, exist_ok=True)
    # F2: resolve one RAW file per animal by exact suffix. `only` restricts the
    # run to a single animal, for verifying a change against existing outputs.
    animals = list_raw_animals()
    if only:
        missing = [a for a in only if a not in animals]
        if missing:
            raise SystemExit(f"requested animals with no raw pose: {missing}; "
                             f"available: {animals}")
        animals = [a for a in animals if a in only]
    files = [resolve_raw(a) for a in animals]
    print(f"{len(files)} raw pose files (one per animal, exact-suffix resolved)")
    for p in files:
        print(f"  {os.path.basename(p)}")
    print()
    print("GUARD PARAMETERS")
    print(f"  window {WINDOW_SEC}s step {STEP_SEC}s")
    print(f"  contact: >= {CONTACT_FRAC:.0%} of frames with separation < {SEP_MULT} * d_ref")
    print(f"  flicker: >= {FLICKER_PER_100} column changes per 100 decided frames")
    print(f"  continuity: no implant jump > {JUMP_MULT} * d_ref")
    print(f"  min region {MIN_REGION_SEC}s")
    print("\nNOT VALIDATED - thresholds derived from one region on one video.\n")

    summary = []

    for p in files:
        animal = os.path.basename(p).split("_")[0]
        print("=" * 72)
        print(animal)
        print("=" * 72)

        res = ic.correct_identity(p, write=False)
        d_ref = res["d_ref"]
        # F4 (2026-08-07): this silently defaulted to 15.0. bout_convert.py's
        # docstring names exactly this line as the reason fps has no default in
        # the protocol modules - "silently inheriting a wrong frame rate would
        # corrupt every duration in the protocol". The default is retained (a
        # Tier 2 change would be needed to remove it) but it can no longer pass
        # unannounced: WINDOW_SEC, STEP_SEC, MIN_REGION_SEC and every region
        # boundary below are denominated in seconds and all scale with it.
        if "fps" in res:
            fps = res["fps"]
        else:
            fps = 15.0
            print(f"  WARNING: pose file carries no fps; assuming {fps}. "
                  f"Every duration below is wrong by (true fps / {fps}) if "
                  f"that assumption is false.", file=sys.stderr)
        applied = res["applied_segments"]
        n_applied = sum(e - s + 1 for s, e in applied)

        d = load_pose(p)
        t = per_frame_table(d)
        flag, windows = scan(t, d_ref, fps)
        regions = to_regions(flag, fps)

        print(f"d_ref {d_ref:.2f}  fps {fps}  frames {len(t)}")
        print(f"corrector applied {n_applied} frames "
              f"({100*n_applied/len(t):.1f}%) in {len(applied)} segments")
        print(f"\nflagged {len(regions)} undecidable region(s), "
              f"{int(flag.sum())} frames ({100*flag.mean():.1f}% of video)\n")

        dropped_total = 0
        for (a, b) in regions:
            w = t.iloc[a:b + 1]
            dec = w.loc[w["imp_col"].isin(["obs", "dem"]), "imp_col"].to_numpy()
            trans = int((dec[1:] != dec[:-1]).sum()) if len(dec) > 1 else 0
            sep = w["bc_sep"].dropna()
            hs = w["head_sep"].dropna()
            disp = w["imp_disp"].dropna()
            inside = [(s, e) for s, e in applied if not (e < a or s > b)]
            fully = [(s, e) for s, e in inside if s >= a and e <= b]
            partial = [se for se in inside if se not in fully]
            dropped = sum(e - s + 1 for s, e in fully)
            dropped_total += dropped

            print(f"  REGION [{a},{b}]  len {b-a+1} fr ({(b-a+1)/fps:.0f} s)")
            print(f"    bc_sep      n={len(sep):4d} median {sep.median():6.1f} "
                  f"max {sep.max():6.1f}  frac>100px {100*(sep>100).mean():.1f}%"
                  if len(sep) else "    bc_sep      no measurable frames")
            if len(hs):
                print(f"    head_sep    n={len(hs):4d} median {hs.median():6.1f} "
                      f"max {hs.max():6.1f}")
            print(f"    imp column  obs {int((w.imp_col=='obs').sum())} / "
                  f"dem {int((w.imp_col=='dem').sum())} / "
                  f"none {int((w.imp_col=='none').sum())} / "
                  f"both {int((w.imp_col=='both').sum())}   transitions {trans}")
            if len(disp):
                print(f"    imp_disp    median {disp.median():.2f} max {disp.max():.2f} "
                      f"jumps>{JUMP_MULT}*d_ref: {int((disp > JUMP_MULT*d_ref).sum())}")
            print(f"    median kp   obs {w.kp_obs.median():.0f}/10  dem {w.kp_dem.median():.0f}/10")
            print(f"    applied segments FULLY inside: {len(fully)} "
                  f"({dropped} frames) -> these would be DROPPED")
            if partial:
                print(f"    applied segments PARTIALLY overlapping: {partial} "
                      f"-> NEEDS A HUMAN DECISION, not dropped automatically")
            # representative frames for rendering
            reps = list(np.linspace(a, b, min(8, b - a + 1)).astype(int))
            print(f"    frames to render for hand-check: {reps}")
            w.to_csv(os.path.join(REVIEW_DIR, f"{animal}_region_{a}_{b}.csv"), index=False)
            print()

        kept = [se for se in applied
                if not any(s >= a and e <= b for (a, b) in regions for s, e in [se])]
        n_kept = sum(e - s + 1 for s, e in kept)
        print(f"  proposed apply-set after guard: {len(kept)} segments, {n_kept} frames "
              f"({100*n_kept/len(t):.1f}%)   [was {n_applied}]")
        print(f"  frames dropped: {dropped_total}\n")

        windows.to_csv(os.path.join(REVIEW_DIR, f"{animal}_windows.csv"), index=False)
        summary.append({
            "animal": animal, "d_ref": round(d_ref, 2),
            "applied_before": n_applied, "flagged_frames": int(flag.sum()),
            "regions": len(regions), "dropped": dropped_total,
            "applied_after": n_kept,
        })

    print("=" * 72)
    print("SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nper-region CSVs and window scans -> {REVIEW_DIR}")
    print("\nNOTHING WAS WRITTEN TO ANY .h5. The proposed apply-sets above are")
    print("suggestions for hand-checking, not applied changes.")


if __name__ == "__main__":
    main()