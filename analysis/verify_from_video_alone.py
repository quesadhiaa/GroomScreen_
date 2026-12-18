"""Move a corpus animal's corrected pose aside, run the pipeline, compare.

THE POINT. Until 2026-08-10 identity correction was a manual prerequisite: the
runner resolved a corrected pose or raised. It now computes one autonomously, and
the only honest way to know whether that is trustworthy is to take an animal
whose answer is already known, hide the answer, and see if the pipeline finds it
again.

WHY THIS IS NOT A HOLLOW TEST even though the SimBA features are reused. `d_ref`
is derived from the CORRECTED POSE and divides 1403 of the 1452 feature columns.
Hide the corrected pose and the feature matrix the classifier sees is re-scaled
by whatever stage 2 produces. `swapped_fraction` and `implant_occupancy` are read
from the new pose too. A stage-2 difference propagates all the way to the bout
table; it does not stay local.

EVERYTHING MOVED IS RESTORED IN A finally BLOCK, including on Ctrl-C or a crash,
and the restore is verified by sha256 rather than assumed. Files are MOVED to a
holding directory, never deleted, and the holding directory is outside the
project. If this script cannot restore, it says so loudly and leaves the holding
directory in place.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

# repo root: this script lives in analysis/, one level below (3c)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DLC_PY = r"C:\Users\labuser\miniconda3\envs\dlc\python.exe"
HOLD = os.path.join(
    r"C:\Users\labuser\AppData\Local\Temp\claude"
    r"\c--Users-labuser-Documents-dhiaa-dlc"
    r"\b428ebdd-0318-4ec9-8989-2082f8696ab9\scratchpad", "held_pose")


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="No111_Reunion")
    ap.add_argument("--also-raw", action="store_true",
                    help="also hide the RAW pose, forcing stage 1 to re-run "
                         "DLC inference. Slow, and pose will not be "
                         "bit-identical (GPU non-determinism, 3.7e-05 px).")
    ap.add_argument("--also-simba", action="store_true",
                    help="also hide this animal's SimBA artifacts - input_csv, "
                         "outlier_corrected and features - so stage 4b has to "
                         "stage the pose into the project rather than finding "
                         "it already there. Without this the staging step is "
                         "SKIPPED and the run does not test it.")
    a = ap.parse_args()
    stem, alias = a.stem, a.stem.split("_")[0]

    import yaml
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import lab_config as _lc
    cfg = _lc.load(os.path.join(ROOT, "lab_config.yaml"))   # anchored (3b)
    from validity_mask import resolve_corrected

    video = os.path.join(cfg["paths"]["videos"], f"{stem}.mp4")
    table = os.path.join(ROOT, "out", f"bouts_{stem}_allo_grooming.csv")
    diagp = os.path.join(ROOT, "out",
                         f"diagnostics_{stem}_allo_grooming.json")
    before_table = sha256(table)
    before_diag = json.load(open(diagp, encoding="utf-8"))

    corrected = resolve_corrected(alias)
    to_hide = [corrected]
    if a.also_raw:
        pose_out = cfg["paths"]["pose_out"]
        rs = cfg["pose"]["raw_suffix"]
        cs = cfg["pose"]["corrected_suffixes"]
        for d in (pose_out, cfg["paths"]["to_dell"]):
            if not os.path.isdir(d):
                continue
            for n in sorted(os.listdir(d)):
                if n.split("_")[0] != alias or not n.endswith(rs):
                    continue
                if any(n.endswith(s) for s in cs) or "filtered" in n:
                    continue
                to_hide.append(os.path.join(d, n))
        # DLC's OWN intermediates must go too. It decides a video is already
        # analysed from these, not from the _el.h5; leave _full.pickle behind
        # and analyze_videos returns "already analyzed" without running
        # auto_track, so stage 1 fatals with no _el.h5. Measured, not assumed.
        for d in (pose_out, cfg["paths"]["to_dell"]):
            if not os.path.isdir(d):
                continue
            for n in sorted(os.listdir(d)):
                if n.split("_")[0] == alias and n.endswith((".pickle", ".pkl")):
                    to_hide.append(os.path.join(d, n))

    if a.also_simba:
        # Stage 5 reuses an existing feature matrix, and stage 4b skips any
        # step whose output is already present. Leaving these in place makes
        # the staging step a no-op, so a run that "passed" would have proved
        # nothing about it.
        proj = cfg["paths"]["simba_project"]
        for pth in (os.path.join(proj, "csv", "input_csv", f"{stem}.csv"),
                    os.path.join(cfg["paths"]["simba_outlier_corrected"],
                                 f"{stem}.csv"),
                    os.path.join(cfg["paths"]["simba_features_extracted"],
                                 f"{stem}.csv")):
            if os.path.exists(pth):
                to_hide.append(pth)

    os.makedirs(HOLD, exist_ok=True)
    moved = []
    # Refuse rather than risk it: a duplicate source path would mean hiding the
    # same file twice and restoring it once.
    if len(set(to_hide)) != len(to_hide):
        raise SystemExit("duplicate paths in the hide list: " + str(to_hide))
    digests = {p: sha256(p) for p in to_hide}
    result = {"stem": stem, "hidden": [], "restored_ok": None}
    try:
        for n, p in enumerate(to_hide):
            # PREFIXED WITH AN INDEX because basenames COLLIDE. The three SimBA
            # artifacts are all called <stem>.csv, in three different
            # directories. An earlier version keyed the holding directory on
            # basename alone, so each move overwrote the last: two originals
            # were destroyed and the restore put the FEATURE MATRIX back into
            # input_csv, a 274 MB file where a 12 MB one belonged. The bout
            # table still reproduced, which is exactly why this had to be found
            # by the restore check rather than by the result.
            dst = os.path.join(HOLD, f"{n:02d}__" + os.path.basename(p))
            shutil.move(p, dst)
            moved.append((p, dst))
            result["hidden"].append({"path": p, "sha256": digests[p]})
            print(f"  hidden  {os.path.basename(p)}")

        print(f"\n  running the pipeline on {stem} from video...")
        t0 = time.time()
        r = subprocess.run(
            [DLC_PY, os.path.join(ROOT, "run_pipeline.py"), "--video", video,
             "--config", os.path.join(ROOT, "lab_config.yaml")],
            capture_output=True, text=True, timeout=21600)
        wall = time.time() - t0
        result["exit_code"] = r.returncode
        result["wall_clock_s"] = round(wall, 1)
        result["stdout_tail"] = r.stdout[-4000:]
        result["stderr_tail"] = r.stderr[-2000:]
        print(f"  exit={r.returncode}  wall={wall:.1f}s")

        after_table = sha256(table) if os.path.exists(table) else None
        result["table_before"] = before_table
        result["table_after"] = after_table
        result["table_identical"] = (after_table == before_table)

        # the regenerated corrected pose, if stage 2 made one
        try:
            newc = resolve_corrected(alias)
            result["corrected_after"] = {"path": newc, "sha256": sha256(newc)}
            result["corrected_pose_identical"] = (
                sha256(newc) == digests[corrected])
        except SystemExit as e:
            result["corrected_after"] = f"unresolved: {e}"
            result["corrected_pose_identical"] = None

        if os.path.exists(diagp):
            d = json.load(open(diagp, encoding="utf-8"))
            pf = d.get("postflight", {})

            def pv(k):
                return (pf.get(k) or {}).get("value")
            result["diag_after"] = {
                "result": d.get("result"),
                "fatal": d.get("fatal"),
                "identity_correction": d.get("identity_correction"),
                "review_reasons": d.get("review_reasons"),
                "d_ref": pv("d_ref"),
                "implant_occupancy": pv("implant_occupancy"),
                "swapped_fraction": pv("swapped_fraction"),
                "tau": d.get("operating_point", {}).get("tau"),
                "achieved": d.get("operating_point", {})
                             .get("achieved_flagged_fraction"),
                "p_mean": d["stages"].get("classifier", {}).get("p_mean"),
            }
            bpf = before_diag.get("postflight", {})

            def bv(k):
                return (bpf.get(k) or {}).get("value")
            result["diag_before"] = {
                "d_ref": bv("d_ref"),
                "implant_occupancy": bv("implant_occupancy"),
                "swapped_fraction": bv("swapped_fraction"),
                "tau": before_diag.get("operating_point", {}).get("tau"),
                "achieved": before_diag.get("operating_point", {})
                                       .get("achieved_flagged_fraction"),
                "p_mean": before_diag["stages"]
                          .get("classifier", {}).get("p_mean"),
            }
    finally:
        # RESTORE. The regenerated corrected pose is removed first, or the
        # restore would leave two files matching the corrected suffix and
        # resolve_corrected() would refuse everything afterwards as ambiguous.
        # Stage 2 writes to the SAME filename it was given, so the generated
        # pose sits exactly where the original has to go back. It must be moved
        # out of the way unconditionally - the first version of this only moved
        # it when the path differed, which is never, so the restore silently
        # overwrote the very artifact the test exists to compare.
        try:
            newc = resolve_corrected(alias)
            gen = os.path.join(HOLD, "GENERATED_" + os.path.basename(newc))
            shutil.move(newc, gen)
            result["generated_pose_kept_at"] = gen
            result["generated_pose_sha256"] = sha256(gen)
            print(f"  kept the generated pose -> {os.path.basename(gen)}")
        except SystemExit:
            pass
        bad = []
        for orig, dst in moved:
            try:
                shutil.move(dst, orig)
                if sha256(orig) != digests[orig]:
                    bad.append(f"{orig}: sha changed after restore")
            except Exception as e:                                # noqa: BLE001
                bad.append(f"{orig}: {type(e).__name__}: {e}")
        result["restored_ok"] = not bad
        result["restore_errors"] = bad
        if bad:
            print("\n*** RESTORE FAILED - files are still in " + HOLD)
            for b in bad:
                print("   ", b)
        else:
            print(f"  restored {len(moved)} file(s), sha256 verified")
        # the bout table must also be back to its original bytes
        result["table_restored_identical"] = (sha256(table) == before_table) \
            if os.path.exists(table) else False

    with open(os.path.join(ROOT, "verify_from_video_alone.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("stdout_tail", "stderr_tail")}, indent=1))
    return 0 if result.get("table_identical") else 1


if __name__ == "__main__":
    sys.exit(main())
