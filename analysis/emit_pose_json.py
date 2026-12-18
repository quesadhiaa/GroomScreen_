"""Emit pose JSON for runs that predate stage 8, so none is left without one.

Six corpus animals, 115-118, and No141/No142.

ADDITIVE ONLY. This writes pose_<stem>.json and touches nothing else. It hashes
every existing bout table before and after and refuses to report success if any
byte moved.

SOURCE RESOLUTION, and the one place it cannot use resolve_corrected():
    corpus + 115-118  -> validity_mask.resolve_corrected(), exact suffix, in
                         dhiaa_dlc's POSE_DIRS.
    No141 / No142     -> those live under dhiaa_dlc_newrig, outside POSE_DIRS,
                         so resolve_corrected() cannot see them. The same
                         strictness is applied by hand: exact filename, raise on
                         missing or ambiguous, never a glob tail.
"""

import glob
import hashlib
import json
import os
import sys

import pandas as pd

# repo root: this script lives in analysis/, one level below (3c)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pose_export as PE                                          # noqa: E402
from validity_mask import resolve_corrected                       # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # derived (3c)
NR = os.path.join(_ROOT, "archive", "newrig")
OUT = os.path.join(ROOT, "data", "pose_json")
CORPUS = ["No108", "No110", "No111", "No128", "NoXXX", "NoYYY"]
NEWER = ["No115", "No116", "No117", "No118"]
NEWRIG = {
    "No141_Reunion": os.path.join(NR, "pose", "D_full_corrected",
                                  "No141_Reunion_v3est_IDFIXED_el.h5"),
    "No142_Reunion": os.path.join(NR, "pose", "D_full_corrected",
                                  "No142_Reunion_v3est_IDFIXED_el.h5"),
}


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def bout_tables():
    """Every existing bout table, so byte-identity can be proved."""
    pats = [os.path.join(ROOT, "out", "artifacts", "reviewer_bouts_*.csv"),
            os.path.join(ROOT, "out", "bouts_*.csv"),
            os.path.join(NR, "reports", "bouts_*.csv")]
    out = {}
    for pat in pats:
        for f in sorted(glob.glob(pat)):
            out[f] = sha256(f)
    return out


def intervals_for(stem):
    for cand in (os.path.join(ROOT, "out", "artifacts", f"reviewer_bouts_{stem}_frac0.25.csv"),
                 os.path.join(NR, "reports", f"bouts_{stem}_frac0.25.csv")):
        if os.path.exists(cand):
            d = pd.read_csv(cand)
            return [(int(r.start_frame), int(r.end_frame))
                    for r in d.itertuples()], os.path.basename(cand)
    return [], None


def main():
    os.makedirs(OUT, exist_ok=True)
    before = bout_tables()
    print(f"bout tables hashed before: {len(before)}")

    jobs = []
    for a in CORPUS + NEWER:
        jobs.append((f"{a}_Reunion", resolve_corrected(a)))
    for stem, p in NEWRIG.items():
        if not os.path.exists(p):
            raise SystemExit(f"corrected pose missing for {stem}: {p}")
        jobs.append((stem, p))

    rows = []
    for stem, h5 in jobs:
        iv, bt = intervals_for(stem)
        r = PE.export(h5, os.path.join(OUT, f"pose_{stem}.json"),
                      fps=15.0, width=800, height=448,
                      intervals=iv, pad_s=1.5, scope="all",
                      extra_header=dict(video_stem=stem,
                                        bout_table=bt or "(none found)"))
        rows.append(dict(stem=stem, **r, n_intervals=len(iv)))
        print(f"  {stem:16s} {r['n_frames_exported']:6d} frames  "
              f"{r['bytes']/1e6:6.2f} MB  from {r['pose_file'][:46]}")

    after = bout_tables()
    changed = [f for f in before if before[f] != after.get(f)]
    missing = [f for f in before if f not in after]
    print()
    print(f"bout tables after: {len(after)}   changed: {len(changed)}   "
          f"missing: {len(missing)}")
    if changed or missing:
        print("*** BOUT TABLES MOVED - this was supposed to be additive")
        for f in changed + missing:
            print("   ", f)
        return 2
    print("all bout tables byte-identical")

    with open(os.path.join(ROOT, "out", "artifacts", "pose_json_manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(exported=rows,
                       bodyparts=PE.BODYPARTS, skeleton=PE.SKELETON,
                       bout_tables_unchanged=True,
                       bout_table_count=len(before)), fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
