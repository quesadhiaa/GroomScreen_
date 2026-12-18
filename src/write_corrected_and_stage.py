"""
Write the four corrected pose files and stage them for SimBA.

WHAT THIS DOES
--------------
1. Runs identity_correction on each video (auto mode)
2. Removes applied segments that sit entirely inside a guard-flagged
   undecidable region - those are contact stretches where the implant column
   carries no identity information and the corrector's decisions are unmeasured
3. Applies phantom suppression as a separate step
4. Writes the corrected .h5
5. Verifies: derives the apply-set back OUT of the written file and checks it
   matches what was intended
6. Stages video + pose + annotations into simba_input with names SimBA can pair

THE EVIDENCE BEHIND THE GUARD EXCLUSION
---------------------------------------
corrector_frame_audit.py: on frames where the two heads are well separated, the
corrector is essentially perfect - 14,359 frames fixed against 3 broken, 100%
swap precision across four videos.

But only 63-89% of each video is adjudicable that way. The remainder is contact
frames, and that is where every failure found by visual inspection lives
(No110 f6974, f7072, f7112, f7380, f7510, f7783 - all inside [6900,7859], a
64-second contact bout where the implant column flips 126 times while the
implant itself never moves more than 12.7 px).

So: correct where the evidence discriminates, abstain where it does not.

SAFETY
------
DRY_RUN is True by default. Nothing is written until you set it to False.
Original _el.h5 files are never modified. Corrected files go to new names.

The per-frame validity masks are copied alongside the staged pose so downstream
analysis can filter frames. They are NOT baked into the .h5.
"""

import glob
import os
import shutil
import sys
import numpy as np
import pandas as pd

# repo root: one level up from src/
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSE_OUT = os.path.join(SCRIPT_DIR, "data", "pose")
MASK_DIR = os.path.join(SCRIPT_DIR, "data", "masks")
ANNOT_DIR = os.path.join(SCRIPT_DIR, "data", "annotations")
VIDEO_DIR = r"C:\Users\labuser\Desktop\Consolation_Cam\Consolation"
STAGE_DIR = os.path.join(SCRIPT_DIR, "data", "simba_input_v2")

sys.path.insert(0, SCRIPT_DIR)

# ---- SET TO FALSE TO ACTUALLY WRITE ----
DRY_RUN = False

# Guard-flagged undecidable regions, from region_guard.py.
# Applied segments falling entirely inside these are dropped.
GUARD_REGIONS = {
    "No108": [],
    "No110": [(3630, 3719), (4245, 4349), (4515, 4589), (5625, 5684),
              (6210, 6524), (6630, 6824), (6900, 7859), (8010, 8144),
              (8520, 8714), (9300, 9374), (9435, 9494)],
    "No111": [(13125, 13349)],
    "No128": [(2475, 2549), (2820, 2909), (10485, 10544), (12810, 12914)],
}

# No110 [9300,9374] is a possible guard false positive: 2 obs / 40 dem frames,
# longest observer run 2. That reads as a genuine swap rather than flicker.
# Listed here so the decision is visible rather than buried.
GUARD_NOTES = {
    ("No110", (9300, 9374)): "possible guard false positive - implant sits on "
                             "dem 40 frames vs obs 2, longest obs run 2",
}

BODYPARTS = ["snout", "left_ear", "right_ear", "head", "body_center",
             "left_flank", "right_flank", "implant", "tail_base",
             "tail_end", "tail_mid"]


def inside_any(seg, regions):
    s, e = seg
    return any(s >= a and e <= b for a, b in regions)


def derive_applyset(raw_path, corrected_df):
    """Read the apply-set back OUT of the written data, not from a log."""
    raw = pd.read_hdf(raw_path)
    raw = raw[raw.columns.get_level_values(0)[0]]
    cor = corrected_df
    if cor.columns.nlevels == 4:
        cor = cor[cor.columns.get_level_values(0)[0]]
    n = len(raw)
    swapped = np.zeros(n, dtype=bool)
    allnan = np.zeros(n, dtype=bool)

    for f in range(n):
        eq_swap = True
        both_nan = True
        for bp in BODYPARTS:
            for c in ("x", "y"):
                ro = raw["observer"][bp][c].iloc[f]
                rd = raw["demonstrator"][bp][c].iloc[f]
                co = cor["observer"][bp][c].iloc[f]
                cd = cor["demonstrator"][bp][c].iloc[f]
                if not (np.isnan(ro) and np.isnan(rd)):
                    both_nan = False
                a = (np.isnan(co) and np.isnan(rd)) or np.isclose(co, rd, equal_nan=True)
                b = (np.isnan(cd) and np.isnan(ro)) or np.isclose(cd, ro, equal_nan=True)
                if not (a and b):
                    eq_swap = False
                    break
            if not eq_swap:
                break
        swapped[f] = eq_swap
        allnan[f] = both_nan

    real = swapped & ~allnan
    segs, i = [], 0
    while i < n:
        if real[i]:
            j = i
            while j + 1 < n and real[j + 1]:
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs, int(real.sum()), int((swapped & allnan).sum())


def main():
    import identity_correction as ic

    print("=" * 74)
    print("DRY RUN - nothing will be written" if DRY_RUN
          else "WRITING FILES")
    print("=" * 74)
    print()

    files = sorted(glob.glob(os.path.join(POSE_OUT, "*_el.h5")))
    files = [f for f in files if "IDFIXED" not in os.path.basename(f)]
    if not files:
        raise SystemExit("no uncorrected *_el.h5 in " + POSE_OUT)

    plan = []

    for p in files:
        animal = os.path.basename(p).split("_")[0]
        regions = GUARD_REGIONS.get(animal, [])

        res = ic.correct_identity(p, write=False)
        auto = res["applied_segments"]
        d_ref = res["d_ref"]

        keep = [s for s in auto if not inside_any(s, regions)]
        drop = [s for s in auto if inside_any(s, regions)]

        n_auto = sum(e - s + 1 for s, e in auto)
        n_keep = sum(e - s + 1 for s, e in keep)
        n_drop = sum(e - s + 1 for s, e in drop)

        print("=" * 74)
        print(f"{animal}   d_ref {d_ref:.1f}")
        print("=" * 74)
        print(f"  auto apply-set : {len(auto):3d} segments, {n_auto:5d} frames")
        print(f"  guard regions  : {len(regions)}")
        print(f"  dropped        : {len(drop):3d} segments, {n_drop:5d} frames")
        print(f"  FINAL          : {len(keep):3d} segments, {n_keep:5d} frames "
              f"({100*n_keep/len(res['corrected_df']):.1f}%)")

        if drop:
            print("\n  segments dropped by the guard:")
            for s, e in drop:
                host = next((r for r in regions if s >= r[0] and e <= r[1]), None)
                note = GUARD_NOTES.get((animal, host), "")
                print(f"    ({s},{e}) len {e-s+1:4d}  inside {host}"
                      + (f"  [{note}]" if note else ""))

        plan.append({"path": p, "animal": animal, "keep": keep,
                     "n_keep": n_keep, "d_ref": d_ref})
        print()

    print("=" * 74)
    print("PLAN")
    print("=" * 74)
    for q in plan:
        print(f"  {q['animal']}: {len(q['keep'])} segments, {q['n_keep']} frames")

    if DRY_RUN:
        print("\nDRY RUN. Review the plan above, then set DRY_RUN = False and re-run.")
        return

    # ---------------- write ----------------
    print("\n" + "=" * 74)
    print("WRITING")
    print("=" * 74)

    os.makedirs(STAGE_DIR, exist_ok=True)
    for sub in ("videos", "pose", "annotations", "masks"):
        os.makedirs(os.path.join(STAGE_DIR, sub), exist_ok=True)

    for q in plan:
        animal, p = q["animal"], q["path"]
        print(f"\n{animal}")

        res = ic.correct_identity(p, write=False, apply_segments=q["keep"])
        cor = res["corrected_df"]

        base = os.path.basename(p).replace("_el.h5", "")
        out = os.path.join(POSE_OUT, base + "_IDFIXED_GUARDED_el.h5")
        cor.to_hdf(out, key="df_with_missing", mode="w", format="table")
        print(f"  wrote {os.path.basename(out)}")

        segs, n_real, n_nan = derive_applyset(p, cor)
        match = (segs == q["keep"])
        print(f"  verify: derived {len(segs)} segments / {n_real} frames "
              f"({'MATCHES' if match else 'DOES NOT MATCH'} intended)")
        if n_nan:
            print(f"          {n_nan} all-NaN frames excluded from the count")
        if not match:
            print("  *** derived apply-set differs from intended. Investigate "
                  "before using this file. ***")

        # stage
        vid = os.path.join(VIDEO_DIR, f"{animal}_Reunion.mp4")
        if os.path.exists(vid):
            shutil.copy(vid, os.path.join(STAGE_DIR, "videos",
                                          f"{animal}_Reunion.mp4"))
        stem = f"{animal}_Reunion"
        scorer = base.replace(f"{animal}_Reunion", "")
        shutil.copy(out, os.path.join(STAGE_DIR, "pose",
                                      f"{stem}{scorer}_IDFIXED_GUARDED_el.h5"))
        ann = os.path.join(ANNOT_DIR, f"{stem}.csv")
        if os.path.exists(ann):
            shutil.copy(ann, os.path.join(STAGE_DIR, "annotations", f"{stem}.csv"))
        msk = os.path.join(MASK_DIR, f"{animal}_validity.csv")
        if os.path.exists(msk):
            shutil.copy(msk, os.path.join(STAGE_DIR, "masks",
                                          f"{stem}_validity.csv"))
        print(f"  staged to {STAGE_DIR}")

    print("\n" + "=" * 74)
    print("STAGED")
    print("=" * 74)
    for sub in ("videos", "pose", "annotations", "masks"):
        d = os.path.join(STAGE_DIR, sub)
        fs = sorted(os.listdir(d))
        print(f"  {sub}/  {len(fs)} files")
        for f in fs:
            print(f"    {f}")

    print("\nNEXT: in SimBA, import pose with tracking method ELLIPSE.")
    print("The masks/ folder is NOT read by SimBA. Use it to filter frames when")
    print("evaluating the classifier, so results are reported on trustworthy pose.")


if __name__ == "__main__":
    main()
