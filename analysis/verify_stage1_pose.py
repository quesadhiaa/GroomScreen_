"""5b.1 - reproduce Stage 1 (DLC inference) and compare against the corpus pose.

Replicates run_dlc_batch.py's call exactly:

    deeplabcut.analyze_videos(CONFIG, [video], destfolder=..., auto_track=True,
                              save_as_csv=False)

which uses shuffle 1 by default, snapshotindex -1 (= snapshot-best-100) and the
project's default_track_method (ellipse), producing `..._el.h5`.

Writes into a scratch folder, never into pose_out, so the corpus artifacts the
project's numbers rest on cannot be disturbed.

Compares three ways, because "byte-identical" on an HDF5 file is a stronger
claim than the data warranting it: HDF5 embeds creation timestamps and chunk
layout, so two runs with identical numbers can differ in bytes. The decisive
comparison is the DataFrame.
"""

import argparse
import hashlib
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

# repo root: this script lives in analysis/, one level below (3c)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DLC_PROJECT = r"C:\Users\labuser\Downloads\dlc_transfer\SocialGrooming-Dhiaa-2026-07-01\config.yaml"
POSE_OUT = os.path.join(ROOT, "data", "pose")
SCRATCH = os.path.join(ROOT, "_stage1_verify")


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def find_el(folder, stem):
    out = []
    for n in sorted(os.listdir(folder)):
        if not n.startswith(stem) or not n.endswith("_el.h5"):
            continue
        if "IDFIXED" in n or "GUARDED" in n or "filtered" in n:
            continue
        out.append(os.path.join(folder, n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animal", default="No108_Reunion")
    ap.add_argument("--video", default=None)
    a = ap.parse_args()

    video = a.video or os.path.join(
        ROOT, "dhiaa_simba", "social_grooming", "project_folder", "videos",
        f"{a.animal}.mp4")
    ref = find_el(POSE_OUT, a.animal)
    if not ref:
        raise SystemExit(f"no reference _el.h5 for {a.animal} in {POSE_OUT}")
    ref = ref[0]

    os.makedirs(SCRATCH, exist_ok=True)
    for n in os.listdir(SCRATCH):
        if n.startswith(a.animal):
            os.remove(os.path.join(SCRATCH, n))

    print("=" * 78)
    print(f"STAGE 1 VERIFICATION - {a.animal}")
    print("=" * 78)
    print(f"dlc project : {DLC_PROJECT}")
    print(f"video       : {video}")
    print(f"reference   : {os.path.basename(ref)}")
    print(f"  sha256    : {sha256(ref)}")
    print(f"  mtime     : {time.ctime(os.path.getmtime(ref))}")
    print()

    import deeplabcut
    print(f"deeplabcut {deeplabcut.__version__}")
    t0 = time.time()
    deeplabcut.analyze_videos(DLC_PROJECT, [video], destfolder=SCRATCH,
                              auto_track=True, save_as_csv=False)
    print(f"\nanalyze_videos took {time.time()-t0:.0f}s\n")

    new = find_el(SCRATCH, a.animal)
    if not new:
        print("files produced:", sorted(os.listdir(SCRATCH)))
        raise SystemExit("no _el.h5 produced")
    new = new[0]

    print("-" * 78)
    print("COMPARISON")
    print("-" * 78)
    print(f"reference : {os.path.basename(ref)}")
    print(f"new       : {os.path.basename(new)}")
    hr, hn = sha256(ref), sha256(new)
    print(f"sha256 ref: {hr}")
    print(f"sha256 new: {hn}")
    print(f"1. FILE BYTES IDENTICAL : {hr == hn}")

    A, B = pd.read_hdf(ref), pd.read_hdf(new)
    print(f"2. shape                : {A.shape} vs {B.shape}  "
          f"{'same' if A.shape == B.shape else 'DIFFERENT'}")
    same_cols = list(A.columns) == list(B.columns)
    print(f"3. columns identical    : {same_cols}")
    if A.shape == B.shape and same_cols:
        an, bn = A.to_numpy(dtype=float), B.to_numpy(dtype=float)
        both_nan = np.isnan(an) & np.isnan(bn)
        d = np.abs(np.where(both_nan, 0.0, an - bn))
        nan_mismatch = int((np.isnan(an) != np.isnan(bn)).sum())
        print(f"4. NaN pattern identical: {nan_mismatch == 0} "
              f"({nan_mismatch} cells differ)")
        print(f"5. max abs difference   : {np.nanmax(d):.6g}")
        print(f"6. cells differing      : {int((d > 0).sum())} of {d.size}")
        print(f"7. DATAFRAME IDENTICAL  : {A.equals(B)}")
    print("=" * 78)


if __name__ == "__main__":
    main()
