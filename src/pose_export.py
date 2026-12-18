"""Pose JSON for the reviewer overlay.

THE STRUCTURE IS READ OFF THE CONSUMER, NOT INVENTED. bout_reviewer.html's
drawOverlay() (the `/* OVERLAY */` block) requires exactly:

    {
      "fps":       number     - optional; the reviewer WARNS if it differs
                                from the session fps
      "width":     number     - native pose width,  defaults to 800 in the tool
      "height":    number     - native pose height, defaults to 448
      "bodyparts": [name,...] - the tool finds the implant by
                                bodyparts.indexOf("implant") and rings it
      "skeleton":  [[i,j],..] - INDEX pairs into bodyparts, drawn at overlay
                                level 2 only when both ends exceed 0.6
      "frames": { "<frame>": { "<individual>": [[x,y,likelihood],...] } }
    }

Details that matter and are easy to get wrong:

  * `frames` keys are STRINGS. The tool does S.pose.frames[String(S.curFrame)].
  * each individual's value is an ARRAY INDEX-ALIGNED WITH `bodyparts`, not a
    dict keyed by name.
  * a point may be `null`; the tool skips it (`if (!p) return`). That is how an
    undetected keypoint is expressed - NOT as [0,0,0], which would draw a dot
    in the corner.
  * likelihood is optional and defaults to 1 in the tool. It is always written
    here, because a missing likelihood would render at full opacity and read as
    a confident detection.
  * individual names must be "observer" / "demonstrator": drawOverlay colours
    on those exact keys and falls back to grey for anything else.
  * A MISSING FRAME RENDERS NOTHING, SILENTLY. There is no runtime signal. That
    is why this exports every frame by default - see `scope` below.

SOURCE. The CORRECTED pose, the same file the features were extracted from,
resolved by exact suffix through validity_mask.resolve_corrected() - never by
glob. Its sha256 goes in the JSON header and in the diagnostics, so an overlay
cannot be silently drawn from a different pose file than the one that produced
the flags.

READ ONLY with respect to pose. This module writes one .json and nothing else.
"""

import hashlib
import json
import os

import numpy as np
import pandas as pd
import yaml

# repo root: one level up from src/
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Anchored load (Phase 3b): relative paths resolve against the config file's
# own directory. lab_config.py sits beside this module.
import lab_config as _lab_config
_CFG = _lab_config.load(os.path.join(_HERE, "lab_config.yaml"))

BODYPARTS = list(_CFG["pose"]["bodyparts"])
INDIVIDUALS = list(_CFG["pose"]["individuals"])

# From the DLC project config's `skeleton`, converted from names to indices in
# BODYPARTS order. Taken from the project rather than invented so the overlay
# draws the same connectivity the network was trained with.
#
# Note the tail is NOT chained: the project skeleton connects body_center to
# tail_base and stops. tail_mid and tail_end are unconnected points. That is the
# project's definition, reproduced rather than "fixed" here.
_SKELETON_NAMES = [
    ("snout", "head"), ("head", "left_ear"), ("head", "right_ear"),
    ("head", "implant"), ("head", "body_center"),
    ("body_center", "left_flank"), ("body_center", "right_flank"),
    ("body_center", "tail_base"),
]
SKELETON = [[BODYPARTS.index(a), BODYPARTS.index(b)] for a, b in _SKELETON_NAMES]

XY_DP, LK_DP = 2, 3


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _stacks(h5_path):
    d = pd.read_hdf(h5_path)
    d = d[d.columns.get_level_values(0)[0]]
    out = {}
    for ind in INDIVIDUALS:
        try:
            out[ind] = np.stack(
                [np.stack([d[ind][bp]["x"].to_numpy(),
                           d[ind][bp]["y"].to_numpy(),
                           d[ind][bp]["likelihood"].to_numpy()], axis=1)
                 for bp in BODYPARTS], axis=1)
        except KeyError:
            pass
    return out, len(d)


def covered_frames(intervals, n_frames, pad_frames):
    """Frame indices inside any interval, padded, clipped to the grid."""
    keep = np.zeros(n_frames, bool)
    for s, e in intervals:
        keep[max(0, int(s) - pad_frames):min(n_frames, int(e) + 1 + pad_frames)] = True
    return keep


def export(h5_path, out_path, *, fps, width, height, intervals=None,
           pad_s=1.5, scope="all", extra_header=None, orientation=None,
           dref=None):
    """Write the reviewer pose JSON. Returns a small summary dict.

    scope="all"     every frame. The default, deliberately.
    scope="queue"   only frames within `intervals` padded by `pad_s`.

    WHY "all" IS THE DEFAULT. The brief asked for queue-scoped export with the
    covered range recorded in the header so a reviewer who widens padding gets
    "a clear absence rather than a silently blank overlay". The reviewer cannot
    give a clear absence: drawOverlay() returns on a missing frame with no
    warning, and it never reads a coverage field. So a scoped file produces
    exactly the confusing gap the brief wanted to avoid, the moment anyone
    raises Padding above the value used at export.

    The brief's own fallback applies - "a few MB is cheaper than a confusing
    gap" - and the measured difference is small (see POSE_EXPORT_REPORT.md).
    scope="queue" is implemented and honest about its coverage for anyone who
    wants it; nothing in the pipeline selects it.

    orientation: optional per-frame DataFrame from orientation.compute(). Adds
    an "orientation" block (and orientation_version / orientation_meta) so the
    reviewer can draw heading rays and the angle readout. A JSON without the
    block is valid - the reviewer's orientation overlay is simply unavailable.
    Undefined values are null, never imputed; each frame carries its
    undefined_reason so the readout can say WHY rather than going blank.
    dref: the video's canonical d_ref, used by the reviewer to scale rays.
    """
    stacks, n_frames = _stacks(h5_path)
    pad_frames = int(round(pad_s * fps))

    if scope == "queue":
        if not intervals:
            raise ValueError("scope='queue' needs intervals")
        keep = covered_frames(intervals, n_frames, pad_frames)
    else:
        keep = np.ones(n_frames, bool)

    frames = {}
    for f in np.flatnonzero(keep):
        rec = {}
        for ind, A in stacks.items():
            pts = []
            for k in range(len(BODYPARTS)):
                x, y, lk = A[f, k]
                if not (np.isfinite(x) and np.isfinite(y)):
                    pts.append(None)          # tool skips null; [0,0,0] would draw
                else:
                    pts.append([round(float(x), XY_DP), round(float(y), XY_DP),
                                round(float(lk) if np.isfinite(lk) else 0.0, LK_DP)])
            rec[ind] = pts
        frames[str(int(f))] = rec

    covered = [[int(a), int(b)] for a, b in _runs(keep)]
    doc = {
        "_source": dict(
            pose_file=os.path.basename(h5_path),
            pose_sha256=sha256(h5_path),
            note=("CORRECTED pose, resolved by exact suffix. The overlay and "
                  "the flags come from the same file; compare this sha256 "
                  "against the diagnostics before trusting an overlay."),
            **(extra_header or {})),
        "scope": scope,
        "pad_s": pad_s,
        "n_frames_native": int(n_frames),
        "n_frames_exported": int(len(frames)),
        "covered_frame_ranges": covered,
        "coverage_note": ("The reviewer draws nothing for a frame absent from "
                          "`frames` and gives no warning. With scope='all' "
                          "that cannot happen."),
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "bodyparts": BODYPARTS,
        "skeleton": SKELETON,
        "frames": frames,
    }
    if orientation is not None:
        o = orientation
        blk = {}
        idx = np.flatnonzero(keep)
        r2 = lambda v: None if (v is None or not np.isfinite(v)) else round(float(v), 2)
        r1 = lambda v: None if (v is None or not np.isfinite(v)) else round(float(v), 1)
        for f in idx:
            row = o.iloc[int(f)]
            blk[str(int(f))] = {
                "obs_heading": ([r2(row["obs_heading_x"]), r2(row["obs_heading_y"])]
                                if np.isfinite(row["obs_heading_x"]) else None),
                "dem_heading": ([r2(row["dem_heading_x"]), r2(row["dem_heading_y"])]
                                if np.isfinite(row["dem_heading_x"]) else None),
                "theta_toward": r1(row["theta_toward_obs_to_dem"]),
                "theta_mutual": r1(row["theta_mutual"]),
                "dist_px": r1(row["dist_body_center_px"]),
                "reason": str(row["undefined_reason"]),
            }
            if "obs_heading_method" in o.columns:
                blk[str(int(f))]["obs_m"] = str(row["obs_heading_method"])
                blk[str(int(f))]["dem_m"] = str(row["dem_heading_method"])
        doc["orientation_version"] = 1
        doc["orientation_meta"] = {
            "d_ref": None if dref is None else round(float(dref), 4),
            "sign_convention": "positive = clockwise on screen, y down",
            "note": "null is undefined, never imputed; reason says why",
        }
        doc["orientation"] = blk
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    return dict(path=out_path, sha256=sha256(out_path),
                bytes=os.path.getsize(out_path),
                n_frames_exported=len(frames), scope=scope,
                pose_file=os.path.basename(h5_path),
                pose_sha256=doc["_source"]["pose_sha256"])


def _runs(mask):
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(m.astype(np.int8))
    starts = list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1))
    if m[0]:
        starts.insert(0, 0)
    if m[-1]:
        ends.append(len(m) - 1)
    return list(zip(starts, ends))
