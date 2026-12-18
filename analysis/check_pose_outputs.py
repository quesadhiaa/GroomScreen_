"""
Verify the four new pose files contain distinct data, then compute d_ref and
likelihood coverage as a no-labels sanity check on cross-animal transfer.
"""

import glob
import hashlib
import os
import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # derived (3c)
POSE_OUT = os.path.join(_ROOT, "data", "pose")
D_REF_REFERENCE = {"107": 15.4, "114": 16.3, "130": 16.0, "test90": 15.9}


def load(p):
    d = pd.read_hdf(p)
    return d[d.columns.get_level_values(0)[0]]


def d_ref(d):
    """Median implant-to-nearest-skull distance, following the implant."""
    vals = []
    skull = ["head", "left_ear", "right_ear", "snout"]
    for ind in ["observer", "demonstrator"]:
        try:
            imp = d[ind]["implant"]
        except KeyError:
            continue
        ok = imp["likelihood"] > 0.8
        if ok.sum() == 0:
            continue
        for own in ["observer", "demonstrator"]:
            for bp in skull:
                try:
                    t = d[own][bp]
                except KeyError:
                    continue
                m = ok & (t["likelihood"] > 0.6)
                if m.sum() == 0:
                    continue
                dist = np.hypot(imp["x"][m] - t["x"][m], imp["y"][m] - t["y"][m])
                vals.append(pd.Series(dist))
    if not vals:
        return np.nan
    allv = pd.concat(vals, axis=1)
    return float(np.nanmedian(allv.min(axis=1)))


files = sorted(glob.glob(os.path.join(POSE_OUT, "*_el.h5")))
print(f"{len(files)} pose files\n")

print("=== FILE IDENTITY CHECK ===")
hashes = {}
for p in files:
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    hashes[os.path.basename(p)] = h
    print(f"  {h}  {os.path.getsize(p):>10,}  {os.path.basename(p)[:28]}")
if len(set(hashes.values())) != len(hashes):
    print("\n  *** WARNING: DUPLICATE FILE CONTENT. Inference did not produce")
    print("      independent results. Stop and investigate. ***")
else:
    print("\n  All files distinct.")

print("\n=== PER-VIDEO STATS ===")
for p in files:
    name = os.path.basename(p)
    animal = name.split("_")[0].replace("No", "")
    d = load(p)
    n = len(d)
    dr = d_ref(d)
    print(f"\nNo{animal}  frames={n}  d_ref={dr:.2f}  (reference 15.4-16.3)")
    print("  bodypart          obs%    dem%")
    for bp in ["snout", "left_ear", "right_ear", "head", "body_center",
               "left_flank", "right_flank", "implant", "tail_base",
               "tail_end", "tail_mid"]:
        row = []
        for ind in ["observer", "demonstrator"]:
            try:
                row.append(100.0 * (d[ind][bp]["likelihood"] > 0.6).mean())
            except KeyError:
                row.append(float("nan"))
        print(f"  {bp:16s} {row[0]:6.1f}  {row[1]:6.1f}")
    # first-frame coordinates, a quick tell for duplicated content
    print(f"  frame0 obs body_center: "
          f"({d['observer']['body_center']['x'].iloc[0]:.1f}, "
          f"{d['observer']['body_center']['y'].iloc[0]:.1f})")