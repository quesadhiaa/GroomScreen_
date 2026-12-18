"""
Batch DeepLabCut inference on old-rig Consolation videos.

Runs analyze_videos with the existing snapshot (no retraining) and writes
_el.h5 pose files to POSE_OUT. Skips any video whose output already exists,
so it is safe to re-run after an interruption.

Prints timing per video and a summary at the end.
"""

import os
import time
import glob

CONFIG = r"C:\Users\labuser\Downloads\dlc_transfer\SocialGrooming-Dhiaa-2026-07-01\config.yaml"
VIDEO_DIR = r"C:\Users\labuser\Desktop\Consolation_Cam\Consolation"
POSE_OUT = r"C:/Users/labuser/Documents/grooming_pipeline/data/pose"

# animals with at least one observer allo-grooming bout, minus the three
# already processed on the Mac (107, 114, 130)
ANIMALS = ["108", "110", "111", "128"]


def already_done(animal):
    hits = glob.glob(os.path.join(POSE_OUT, f"No{animal}_Reunion*_el.h5"))
    return hits[0] if hits else None


def main():
    import deeplabcut
    import torch

    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device: {torch.cuda.get_device_name(0)}")
    print()

    os.makedirs(POSE_OUT, exist_ok=True)

    todo = []
    for a in ANIMALS:
        vid = os.path.join(VIDEO_DIR, f"No{a}_Reunion.mp4")
        if not os.path.exists(vid):
            print(f"SKIP {a}: video not found at {vid}")
            continue
        done = already_done(a)
        if done:
            print(f"SKIP {a}: pose already exists -> {os.path.basename(done)}")
            continue
        todo.append((a, vid))

    if not todo:
        print("\nNothing to do.")
        return

    print(f"\n{len(todo)} video(s) to analyze: {[a for a, _ in todo]}\n")

    results = []
    for i, (a, vid) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] No{a}_Reunion ...")
        t0 = time.time()
        try:
            deeplabcut.analyze_videos(
                CONFIG,
                [vid],
                destfolder=POSE_OUT,
                auto_track=True,
                save_as_csv=False,
            )
            dt = time.time() - t0
            out = already_done(a)
            status = "OK" if out else "RAN BUT NO _el.h5 FOUND"
            print(f"    {status}  {dt/60:.1f} min\n")
            results.append((a, status, round(dt / 60, 1)))
        except Exception as e:
            dt = time.time() - t0
            print(f"    FAILED after {dt/60:.1f} min: {type(e).__name__}: {e}\n")
            results.append((a, f"FAILED: {type(e).__name__}", round(dt / 60, 1)))

    print("=" * 60)
    print("SUMMARY")
    for a, status, mins in results:
        print(f"  No{a}_Reunion  {status:32s} {mins:6.1f} min")
    print("\nPose files in:", POSE_OUT)
    for f in sorted(glob.glob(os.path.join(POSE_OUT, "*_el.h5"))):
        print("   ", os.path.basename(f), f"{os.path.getsize(f)/1e6:.1f} MB")


if __name__ == "__main__":
    main()