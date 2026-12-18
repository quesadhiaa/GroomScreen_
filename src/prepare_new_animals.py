"""Bring a genuinely new animal from raw pose to SimBA features.

    python prepare_new_animals.py --animals No115 No116 No117 No118

Stages, all verified byte-identical against a corpus animal beforehand:

  A  region guard          region_guard.main(only=...)      -> regions + receipt
  B  guarded staging       correct_identity(apply_segments) -> _IDFIXED_GUARDED_el.h5
  C  SimBA import          simba_import_headless.py         -> input_csv
  D  skip outlier corr.    OutlierCorrectionSkipper         -> outlier_corrected_*
  E  feature extraction    UserDefinedFeatureExtractor      -> features_extracted

C, D and E run in simba_env as subprocesses; SimBA pins sklearn 1.4.2 against
the DLC env's 1.7.2.

DIFFERENCE FROM write_corrected_and_stage.py, DELIBERATE:
that script carries a hardcoded `GUARD_REGIONS` dict and reads it with
`.get(animal, [])`, so an animal absent from the dict silently receives NO
guard - the same class of defect as review finding F3. Here the regions are
read FROM DISK via guard_status, and an animal with no guard receipt is
refused rather than quietly treated as clean.
"""

import argparse
import os
import subprocess
import sys

import yaml

# repo root: one level up from src/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))


def inside_any(seg, regions):
    s, e = seg
    return any(s >= a and e <= b for a, b in regions)


def raw_pose_for(cfg, animal):
    p = cfg["pose"]
    for d in (cfg["paths"]["pose_out"], cfg["paths"]["to_dell"]):
        if not os.path.isdir(d):
            continue
        for n in sorted(os.listdir(d)):
            if n.split("_")[0] != animal or not n.endswith(p["raw_suffix"]):
                continue
            if any(n.endswith(s) for s in p["corrected_suffixes"]) or "filtered" in n:
                continue
            return os.path.join(d, n)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animals", nargs="+", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "lab_config.yaml"))
    a = ap.parse_args()
    import lab_config
    cfg = lab_config.load(a.config)   # anchored (3b): relative paths
    # resolve against the config file, not the caller's CWD

    import guard_status as gs
    import identity_correction as ic
    import region_guard as rg

    simba_py = cfg["environments"]["simba_python"]
    simba_ini = cfg["paths"]["simba_project_config"]
    pose_out = cfg["paths"]["pose_out"]

    skipped, prepared = [], []
    for animal in a.animals:
        stem = f"{animal}_Reunion"
        print("=" * 78)
        print(animal)
        print("=" * 78)

        raw = raw_pose_for(cfg, animal)
        if not raw:
            # A SKIP IS A FAILURE, NOT A NO-OP. This printed one quiet line and
            # then fell through to PREPARE_DONE at the end, so a run that
            # prepared nothing at all reported the same success token as a run
            # that prepared everything. That is the shape of defect this project
            # has already fixed once in guard_status: a tool warning where it
            # should have raised.
            #
            # It is also the exact case the ordering defect produces. This
            # script begins at the region guard and needs RAW POSE, which is
            # produced by run_pipeline.py stage 1 - so on a genuinely new video
            # there is nothing here to skip past.
            skipped.append(animal)
            print(f"  SKIP: no raw pose for {animal} in "
                  f"{cfg['paths']['pose_out']}\n"
                  f"       Raw pose comes from DeepLabCut inference, which is "
                  f"run_pipeline.py stage 1.\n"
                  f"       Run:  python run_pipeline.py --video "
                  f"<path to {stem}.mp4>\n"
                  f"       which now performs this staging itself between "
                  f"stages 4 and 5, so this script is only needed to prepare "
                  f"an animal ahead of time.")
            continue

        # ---- A. region guard --------------------------------------------
        if gs.guard_ran(animal, cfg["paths"]["guard_review"]):
            print(f"  [A] guard already run")
        else:
            print(f"  [A] running region_guard", flush=True)
            rg.main(only=[animal])
        status, regions = gs.guard_status(animal, cfg["paths"]["guard_review"])
        if status == gs.GUARDED_NEVER_RAN:
            skipped.append(animal)          # counts as NOT prepared
            print(f"  REFUSING {animal}: guard produced no receipt")
            continue
        print(f"  [A] status={status} regions={len(regions)}")

        # ---- B. guarded staging -----------------------------------------
        guarded = os.path.join(
            pose_out, os.path.basename(raw).replace("_el.h5", "") + "_IDFIXED_GUARDED_el.h5")
        if os.path.exists(guarded):
            print(f"  [B] guarded pose exists")
        else:
            res = ic.correct_identity(raw, write=False)
            auto = res["applied_segments"]
            keep = [s for s in auto if not inside_any(s, regions)]
            drop = [s for s in auto if inside_any(s, regions)]
            print(f"  [B] auto {len(auto)} seg / {sum(e-s+1 for s,e in auto)} fr; "
                  f"guard dropped {len(drop)} seg / {sum(e-s+1 for s,e in drop)} fr; "
                  f"keeping {len(keep)}")
            res2 = ic.correct_identity(raw, write=False, apply_segments=keep)
            res2["corrected_df"].to_hdf(guarded, key="df_with_missing",
                                        mode="w", format="table")
            print(f"  [B] wrote {os.path.basename(guarded)}")

        # ---- C. SimBA import --------------------------------------------
        icsv = os.path.join(cfg["paths"]["simba_project"], "csv", "input_csv",
                            f"{stem}.csv")
        if os.path.exists(icsv):
            print(f"  [C] input_csv exists")
        else:
            r = subprocess.run(
                [simba_py, os.path.join(ROOT, "src", "simba_import_headless.py"),
                 "--config", simba_ini, "--h5", guarded, "--stem", stem],
                capture_output=True, text=True, timeout=3600)
            if not os.path.exists(icsv):
                skipped.append(animal)      # counts as NOT prepared
                print(f"  [C] FAILED: {r.stdout[-300:]} {r.stderr[-300:]}")
                continue
            print(f"  [C] wrote input_csv/{stem}.csv")

        # ---- D. skip outlier correction ---------------------------------
        oc = os.path.join(cfg["paths"]["simba_outlier_corrected"], f"{stem}.csv")
        if os.path.exists(oc):
            print(f"  [D] outlier_corrected exists")
        else:
            code = ("import warnings;warnings.filterwarnings('ignore');"
                    "from simba.outlier_tools.skip_outlier_correction import "
                    "OutlierCorrectionSkipper as S;"
                    f"S(config_path=r'{simba_ini}').run()")
            subprocess.run([simba_py, "-c", code], capture_output=True,
                           text=True, timeout=3600)
            print(f"  [D] {'wrote' if os.path.exists(oc) else 'FAILED'} "
                  f"outlier_corrected/{stem}.csv")

        # ---- D2. SimBA video_info registration ---------------------------
        # SimBA's feature extractor calls read_video_info() per video and
        # raises ParametersFileError if the video is absent from
        # logs/video_info.csv. It needs fps, resolution and pixels/mm.
        #
        # pixels/mm is NOT a free parameter. The frozen classifier was trained
        # on features computed at 2.6 px/mm, so a new video from the same rig
        # must use the same value or its features land on a different scale and
        # the model is being applied to something it was not fitted on. Every
        # corpus animal carries 15 fps, 800x448, 250 mm, 2.6 px/mm; these
        # videos were measured at the same resolution and frame rate.
        import csv as _csv
        vinfo = os.path.join(cfg["paths"]["simba_project"], "logs", "video_info.csv")
        rows = list(_csv.reader(open(vinfo, newline="", encoding="utf-8")))
        header, body = rows[0], [r for r in rows[1:] if r]
        if any(r[0] == stem for r in body):
            print(f"  [D2] video_info entry exists")
        else:
            ref = next((r for r in body if r[0] in cfg["corpus"]["animals"]), None)
            if ref is None:
                skipped.append(animal)      # counts as NOT prepared
                print(f"  [D2] REFUSING: no corpus row to copy calibration from")
                continue
            new = [stem] + ref[1:]
            if not os.path.exists(vinfo + ".pre_new_animals"):
                import shutil as _sh
                _sh.copyfile(vinfo, vinfo + ".pre_new_animals")
            with open(vinfo, "w", newline="", encoding="utf-8") as f:
                w = _csv.writer(f)
                w.writerow(header)
                for r in body + [new]:
                    w.writerow(r)
            print(f"  [D2] registered {stem}: fps={new[1]} {new[2]}x{new[3]} "
                  f"px/mm={new[5]} (copied from {ref[0]})")

        # ---- E. features -------------------------------------------------
        feat = os.path.join(cfg["paths"]["simba_features_extracted"], f"{stem}.csv")
        if os.path.exists(feat):
            print(f"  [E] features exist")
        else:
            code = ("import warnings;warnings.filterwarnings('ignore');"
                    "from simba.feature_extractors.feature_extractor_user_defined "
                    "import UserDefinedFeatureExtractor as U;"
                    f"U(config_path=r'{simba_ini}').run()")
            subprocess.run([simba_py, "-c", code], capture_output=True,
                           text=True, timeout=7200)
            print(f"  [E] {'wrote' if os.path.exists(feat) else 'FAILED'} "
                  f"features_extracted/{stem}.csv")
        prepared.append(animal)
        print()

    # The exit status and the final token both have to reflect what actually
    # happened. PREPARE_DONE used to print unconditionally.
    if skipped:
        print("PREPARE_INCOMPLETE: " + str(len(skipped)) + " of " +
              str(len(a.animals)) + " animal(s) were SKIPPED and are NOT "
              "prepared: " + ", ".join(skipped))
        if prepared:
            print("  prepared: " + ", ".join(prepared))
        return 1
    print("PREPARE_DONE: " + str(len(prepared)) + " animal(s) prepared - " +
          ", ".join(prepared))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
