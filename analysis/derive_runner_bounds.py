"""Derive the pipeline runner's preflight and postflight bounds FROM ARTIFACTS.

Phase 4 gives indicative ranges in prose ("d_ref 15.36-16.33, guard-flagged
under 5% except No110, swapped fraction under 60% except No110 and No114") and
then says: derive the exact bounds from artifacts rather than from this
paragraph. Writes runner_bounds.json.

Everything here is measured on the six processed animals:
  d_ref                canonical, median implant-to-own-head over confident frames
  swapped fraction     frames inside corrector-applied swap segments / n_frames
  implant occupancy    frames with observer-track implant likelihood > IMP_CONF
  guard-flagged        guard region frames / n_frames  (guard_status)
  video properties     width, height, fps, duration, saturated-pixel fraction

Read-only. Writes one JSON.
"""

import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import guard_status as gs                                          # noqa: E402
from validity_mask import resolve_corrected, IMP_CONF, load as vm_load  # noqa: E402
import identity_correction as ic                                   # noqa: E402

N = 13500
ANIMALS = ["No108", "No110", "No111", "No128", "NoXXX", "NoYYY"]
VIDEO_DIR = os.path.join(ROOT, "data", "simba", "social_grooming",
                         "project_folder", "videos")
VIDEO_OF = {"NoXXX": "NoXXX_Reunion.mp4", "NoYYY": "NoYYY_Reunion.mp4"}
OUT = os.path.join(ROOT, "runner_bounds.json")


def dref_canonical(path):
    """Identical to loao_train.dref_canonical - the one surviving definition."""
    d = vm_load(path)
    inds = list(dict.fromkeys(d.columns.get_level_values(0)))
    s = []
    for ind in inds:
        t, h = d[ind]["implant"], d[ind]["head"]
        ok = t["likelihood"].to_numpy() > IMP_CONF
        s.append(np.hypot(t["x"].to_numpy()[ok] - h["x"].to_numpy()[ok],
                          t["y"].to_numpy()[ok] - h["y"].to_numpy()[ok]))
    return float(np.nanmedian(np.concatenate(s)))


def implant_occupancy(path):
    """Fraction of frames whose OBSERVER track carries a confident implant.

    The observer is the implanted animal, so this is how much of the video the
    identity marker is actually visible for. A low value means the marker is
    absent and every identity decision downstream is weakly supported.
    """
    d = vm_load(path)
    inds = list(dict.fromkeys(d.columns.get_level_values(0)))
    obs = next((i for i in inds if "observer" in str(i).lower()), inds[0])
    lik = d[obs]["implant"]["likelihood"].to_numpy(dtype=float)
    return float((np.nan_to_num(lik, nan=0.0) > IMP_CONF).sum()) / len(lik)


def video_props(path):
    """width, height, fps, duration, saturated-pixel fraction via ffprobe/ffmpeg."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
             "-of", "json", path],
            capture_output=True, text=True, timeout=120).stdout
        st = json.loads(out)["streams"][0]
        num, den = st["r_frame_rate"].split("/")
        fps = float(num) / float(den)
        dur = float(st.get("duration") or 0)
        return dict(width=st["width"], height=st["height"], fps=fps,
                    duration_s=dur,
                    n_frames=int(st.get("nb_frames") or round(dur * fps)))
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {e}")


def saturation(path, n_samples=30):
    """Fraction of pixels at or near full white, averaged over sampled frames.

    Phase 4: new-rig footage is 45.6% saturated and must be refused at the door.
    Measured here on the validated corpus so the threshold is derived, not
    guessed.
    """
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or N
    fracs = []
    for i in np.linspace(0, max(0, total - 1), n_samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        fracs.append(float((g >= 250).mean()))
    cap.release()
    return float(np.mean(fracs)) if fracs else None


def main():
    rows = {}
    for a in ANIMALS:
        print(f"--- {a}", flush=True)
        pose = resolve_corrected(a)
        r = {"corrected_pose": os.path.basename(pose)}
        r["d_ref"] = dref_canonical(pose)
        r["implant_occupancy"] = implant_occupancy(pose)

        scored, status, regions = gs.scored_mask(a, N)
        r["guard_status"] = status
        r["guard_regions"] = len(regions)
        r["guard_flagged_fraction"] = float((~scored).sum()) / N

        # swapped fraction: frames the corrector reassigned, on RAW pose
        raw = os.path.join(ROOT, "data", "pose",
                           f"{a}_ReunionDLC_Resnet50_SocialGroomingJul1shuffle1"
                           f"_snapshot_best-100_el.h5")
        if not os.path.exists(raw):
            raw = None
            for d in (os.path.join(ROOT, "data", "pose_to_dell"),):
                for nm in os.listdir(d):
                    if nm.startswith(a + "_") and nm.endswith("_el.h5") \
                       and "IDFIXED" not in nm and "filtered" not in nm:
                        raw = os.path.join(d, nm)
        if raw and os.path.exists(raw):
            res = ic.correct_identity(raw, write=False)
            seg = res.get("applied_segments") or []
            r["swapped_fraction"] = float(sum(e - s + 1 for s, e in seg)) / N
            r["swap_segments"] = len(seg)
            r["d_ref_from_corrector"] = float(res.get("d_ref", float("nan")))
        else:
            r["swapped_fraction"] = None
            r["swap_segments"] = None

        vid = os.path.join(VIDEO_DIR, VIDEO_OF.get(a, f"{a}_Reunion.mp4"))
        if os.path.exists(vid):
            r["video"] = video_props(vid)
            r["saturated_fraction"] = saturation(vid)
        else:
            r["video"] = {"error": "video not present"}
            r["saturated_fraction"] = None
        rows[a] = r
        print(json.dumps(r, indent=2), flush=True)

    def rng(key, sub=None):
        vals = [(rows[a][key] if sub is None else rows[a][key].get(sub))
                for a in ANIMALS]
        vals = [v for v in vals if isinstance(v, (int, float))]
        return dict(min=min(vals), max=max(vals),
                    median=float(np.median(vals)), n=len(vals)) if vals else None

    summary = {
        "n_animals": len(ANIMALS),
        "d_ref": rng("d_ref"),
        "implant_occupancy": rng("implant_occupancy"),
        "guard_flagged_fraction": rng("guard_flagged_fraction"),
        "swapped_fraction": rng("swapped_fraction"),
        "saturated_fraction": rng("saturated_fraction"),
        "video_width": rng("video", "width"),
        "video_height": rng("video", "height"),
        "video_fps": rng("video", "fps"),
        "video_n_frames": rng("video", "n_frames"),
    }
    out = {"per_animal": rows, "observed_range": summary}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n=== OBSERVED RANGE ACROSS THE SIX PROCESSED ANIMALS ===")
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
