"""The pipeline runner. One command, video in, bout table out.

    python run_pipeline.py --video <path> --config lab_config.yaml

STAGES
    0  preflight            resolution, fps, duration, pixel saturation
    1  DLC inference        raw pose            (reused if present)
    2  identity correction  corrected pose      (reused if present)
    3  region guard         flagged regions     (reused if present)
    4  guarded staging      scored-frame mask
    4b SimBA staging        import + outlier skip + video_info registration
                            (each step skipped if its output exists)
    5  SimBA features       feature matrix      (reused if present)
    6  frozen classifier    per-frame p
    7  bout conversion      bout table CSV
    8  pose export          pose JSON for the reviewer overlay
    9  review folder        review\<stem>\ - browser-playable video copy,
                            bouts.csv, pose.json, README.txt

THE REVIEW FOLDER'S VIDEO IS A LOSSY VIEW COPY AND MUST NEVER FEED THE PIPELINE.
Windows cannot decode the lossless master's profile (High 4:4:4 Predictive);
browsers can. Measured with a same-source control in BLACK_SCREEN_CAUSE.md.
The master stays the pipeline input.

Every stage is followed by a postflight range-check.

AUTONOMY: autonomous with a review flag. The runner completes unattended and
emits REVIEW_REQUIRED with named reasons when a diagnostic drifts out of the
corpus range. It does not block. Preflight is the exception: outside the
validated envelope it REFUSES and names the failed check.

REUSE: an artifact already on disk is used and its SHA256 recorded, never
recomputed - the project's numbers were built on those exact files.
--force-reinference recomputes stages 1 and 2, explicitly and never as a
fallback. Stage 5 refuses, naming the exact missing path, if SimBA staging
itself fails; it does not fall back to another directory or substitute
targets_inserted.

ZERO HARDCODED PATHS. Everything comes from lab_config.yaml, loaded with
relative paths anchored to the config file's own location (src/lab_config.py).
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))   # the runner's modules live in src/

import pose_export                                                # noqa: E402
import review_folder                                              # noqa: E402


# --------------------------------------------------------------------------- util
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        r = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None
    except Exception:
        return None


def git_worktree_state():
    """Commit plus whether the working tree differed from it at run time.

    A run against uncommitted changes cites a commit whose tree does not
    contain what ran, while config_sha256 identifies the config bytes exactly -
    two provenance fields describing different states. This makes that
    inconsistency visible at the moment it occurs. Incident that motivated it:
    docs/DESIGN_NOTES.md.
    """
    out = {"git_commit": git_commit(), "working_tree_dirty": None,
           "dirty_files": [], "git_status_porcelain": None}
    try:
        r = subprocess.run(["git", "-C", ROOT, "status", "--porcelain"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return out
        porcelain = r.stdout.rstrip("\n")
        out["git_status_porcelain"] = porcelain
        lines = [ln for ln in porcelain.splitlines() if ln.strip()]
        # untracked-only is not "dirty" for provenance: an untracked file
        # cannot have changed the behaviour of tracked code.
        modified = [ln for ln in lines if not ln.startswith("??")]
        out["working_tree_dirty"] = bool(modified)
        out["dirty_files"] = [ln[3:] if len(ln) > 3 else ln for ln in modified]
        out["untracked_files"] = [ln[3:] for ln in lines if ln.startswith("??")]
    except Exception as e:
        out["git_status_porcelain"] = f"unavailable: {type(e).__name__}"
    return out


class Run:
    """Collects diagnostics, review reasons and hard failures."""

    def __init__(self, cfg, cfg_path):
        self.cfg = cfg
        self.diag = {
            "generated": datetime.now().isoformat(timespec="seconds"),
            "config": os.path.basename(cfg_path),
            "config_sha256": sha256(cfg_path),
            "runner": os.path.basename(__file__),
            "stages": {}, "inputs": {}, "postflight": {},
        }
        self.diag.update(git_worktree_state())
        self.review = []
        self.fatal = []
        # A dirty tree is normal during development, so this flags rather than
        # stops. It earns its place precisely then: it is when the recorded
        # commit stops describing the code and config that ran.
        if self.diag.get("working_tree_dirty"):
            n = len(self.diag["dirty_files"])
            shown = ", ".join(self.diag["dirty_files"][:6])
            more = f" (+{n - 6} more)" if n > 6 else ""
            self.review.append(
                f"working_tree_dirty: {n} tracked file(s) modified but not "
                f"committed at run time [{shown}{more}]. git_commit "
                f"{str(self.diag.get('git_commit'))[:12]} points at a tree that "
                f"does NOT contain what ran. config_sha256 identifies the "
                f"config bytes uniquely, so this record is internally "
                f"inconsistent rather than incomplete: commit and config hash "
                f"describe different states. Commit before a run whose "
                f"provenance must stand.")

    def note(self, k, v):
        self.diag[k] = v

    def stage(self, name, **kw):
        self.diag["stages"][name] = kw
        print(f"  [{name}] " + "  ".join(f"{a}={b}" for a, b in kw.items()),
              flush=True)

    def input(self, label, path):
        self.diag["inputs"][label] = {
            "path": str(path),
            "sha256": sha256(path) if path and os.path.exists(path) else None,
        }

    def flag(self, reason):
        if reason not in self.review:
            self.review.append(reason)
            print(f"  REVIEW: {reason}", flush=True)

    def check(self, key, value, spec=None):
        """Range-check one postflight number. Flags, never blocks."""
        spec = spec or self.cfg["postflight"].get(key, {})
        rec = {"value": value, "min": spec.get("min"), "max": spec.get("max"),
               "in_range": True}
        if value is None:
            rec["in_range"] = None
        else:
            lo, hi = spec.get("min"), spec.get("max")
            if lo is not None and value < lo:
                rec["in_range"] = False
                self.flag(f"{key}={value:.4g} below corpus minimum {lo}")
            if hi is not None and value > hi:
                rec["in_range"] = False
                self.flag(f"{key}={value:.4g} above corpus maximum {hi}")
        self.diag["postflight"][key] = rec
        mark = {True: "ok", False: "OUT OF RANGE", None: "n/a"}[rec["in_range"]]
        print(f"    postflight {key:26s} "
              f"{'None' if value is None else format(value, '.4g'):>10}  {mark}",
              flush=True)
        return rec["in_range"]


# ----------------------------------------------------------------- stage 0
def probe_video(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames,duration", "-of", "json",
         path], capture_output=True, text=True, timeout=180).stdout
    st = json.loads(out)["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    dur = float(st.get("duration") or 0)
    return {"width": int(st["width"]), "height": int(st["height"]), "fps": fps,
            "duration_s": dur,
            "n_frames": int(st.get("nb_frames") or round(dur * fps))}


def saturation(path, n):
    import cv2
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    v = []
    for i in np.linspace(0, max(0, total - 1), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            import cv2 as c
            v.append(float((c.cvtColor(fr, c.COLOR_BGR2GRAY) >= 250).mean()))
    cap.release()
    return float(np.mean(v)) if v else None


def check_guard_receipt(run, video):
    """REFUSE when region_guard.py left no receipt for this animal.

    region_guard.py writes `<prefix>_windows.csv` for EVERY animal it scans,
    whether or not it flags anything, so these are always distinguishable on
    disk:

        guard RAN, found nothing   -> receipt present, zero region files
        guard NEVER RAN            -> no receipt

    An empty excluded set has to be EARNED: a warning is not a guard, and this
    REFUSES. (History of the warning that was not enough: docs/DESIGN_NOTES.md.)

    THE EXEMPTION IS DATA, NOT A CODE PATH. 107 and 114 (NoXXX / NoYYY)
    genuinely predate the guard - loao_train.py:86-90 and
    phase1b_excluded_sets.txt:47 both record it, and the shipped numbers were
    computed that way. Refusing them outright would block the two animals
    carrying most of the annotated bouts. So they are exempted EXPLICITLY in
    lab_config under preflight.guard_receipt.exempt, each with a reason, where
    the exemption is visible and auditable rather than inherited by silence.
    A new animal is never exempt by default.
    """
    spec = (run.cfg.get("preflight", {}) or {}).get("guard_receipt") or {}
    if not spec.get("required", True):
        return []
    import guard_status as _gs
    stem = os.path.splitext(os.path.basename(video))[0]
    prefix = _gs.prefix_for(stem)
    gdir = run.cfg["paths"]["guard_review"]
    if _gs.guard_ran(prefix, gdir):
        return []
    exempt = spec.get("exempt") or {}
    if prefix in exempt:
        run.flag(f"no region_guard receipt for {prefix}; EXEMPT by "
                 f"lab_config preflight.guard_receipt.exempt - "
                 f"{exempt[prefix]}. Its empty excluded set means nothing "
                 f"looked, not that nothing was found.")
        return []
    return [f"no region_guard receipt for {prefix}: expected "
            f"{prefix}_windows.csv in {gdir}. region_guard.py writes that file "
            f"whether or not it flags anything, so its absence means the guard "
            f"never ran. An empty excluded set from an unguarded animal is not "
            f"evidence of anything. Run region_guard.py, or add an explicit "
            f"exemption with a reason under preflight.guard_receipt.exempt."]


def preflight(run, video):
    pf = run.cfg["preflight"]
    props = probe_video(video)
    sat = saturation(video, pf.get("saturation_sample_frames", 30))
    props["saturated_fraction"] = sat
    run.stage("preflight", **{k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in props.items()})
    run.diag["video"] = props

    fails = []
    for key, spec in pf["video"].items():
        val = props.get(key)
        if "equals" in spec:
            tol = spec.get("tolerance", 0)
            if val is None or abs(val - spec["equals"]) > tol:
                fails.append(f"{key}={val}, validated value is {spec['equals']}"
                             + (f" +/- {tol}" if tol else ""))
        if "min" in spec and (val is None or val < spec["min"]):
            fails.append(f"{key}={val} below minimum {spec['min']}")
        if "max" in spec and (val is not None and val > spec["max"]):
            fails.append(f"{key}={val} above maximum {spec['max']}")
    smax = pf["saturated_fraction"]["max"]
    if sat is None:
        run.flag("pixel saturation could not be measured (opencv unavailable)")
    elif sat > smax:
        fails.append(f"saturated_fraction={sat:.4f} above maximum {smax}. "
                     f"New-rig footage (~0.456, inverted implant channel) is "
                     f"out of scope and must not be processed.")

    fails += check_session(run, video)
    fails += check_pixels_per_mm(run, video)
    fails += check_guard_receipt(run, video)
    return fails


def check_session(run, video):
    """REFUSE when the video stem's session does not match the config's own.

    THE DEFECT THIS CLOSES. Nothing in either config declared which session its
    workspaces held. The two differ in exactly seven keys, all paths, so the only
    signal that lab_config_pre.yaml was "the Pre one" was the substring `_pre`
    inside path values, which no code read. A corpus Reunion animal run with
    --config lab_config_pre.yaml therefore passed every gate: its row IS in the
    pre workspace's video_info.csv (seeded from the main project, E-22, and
    load-bearing at the stage-4b calibration copy), and paths.output is `out\\` in
    BOTH configs, so the run would have written
    out\\bouts_<stem>_allo_grooming.csv - the same path as the corpus bout table.
    E-43 recorded that corpus artifacts in out\\ are protected by stem-distinct
    filenames; that protection does not cover this case, because the stem is
    identical.

    SYMMETRIC, AND THE SYMMETRY IS NOT TIDINESS. The hazard was one-directional
    when found: the shared workspace held zero Pre rows, so a Pre video under the
    default config refused. But it refused because no Pre stem had ever been
    REGISTERED there - an accident of history, not a guarantee - and stage 4b
    registers new stems automatically (see the video_info write below). The first
    Pre stem to land in the shared workspace would silently remove that
    protection with nothing announcing it. Asserting both directions costs one
    comparison and removes the dependency on an accident.

    Absent `project.session` this is a no-op, so a config that predates the key
    behaves exactly as before rather than refusing everything.
    """
    declared = (run.cfg.get("project") or {}).get("session")
    rec = {"declared": declared, "stem_session": None, "status": None}
    if not declared:
        rec["status"] = "not declared; check skipped"
        run.diag["session"] = rec
        return []
    stem = os.path.splitext(os.path.basename(video))[0]
    suffix = stem.rsplit("_", 1)[-1].lower() if "_" in stem else ""
    rec["stem_session"] = suffix or None
    want = str(declared).strip().lower()
    if suffix not in ("pre", "reunion"):
        # An unrecognised stem is NOT refused here. The session convention is a
        # naming habit, not a contract, and refusing on it would block any future
        # stem shape for a reason unrelated to the data. Flagged so it is visible.
        rec["status"] = "stem carries no recognised session suffix; not checked"
        run.diag["session"] = rec
        run.flag(f"session could not be read from the stem {stem!r}, so the "
                 f"config/session assertion did not run. config declares "
                 f"{want!r}. Stems are expected to end _Pre or _Reunion.")
        return []
    if suffix != want:
        rec["status"] = "MISMATCH"
        run.diag["session"] = rec
        return [f"session mismatch: {stem} is a {suffix!r} video but "
                f"{run.diag['config']} declares project.session "
                f"{want!r}. This config points pose_out at "
                f"{run.cfg['paths']['pose_out']} and simba_project at "
                f"{run.cfg['paths']['simba_project']}, which are the {want!r} "
                f"workspaces. Running it would write {suffix!r} artifacts into "
                f"the {want!r} tree under a stem that may already exist there. "
                f"Use the config for {suffix!r} sessions."]
    rec["status"] = "ok"
    run.diag["session"] = rec
    print(f"  [preflight] session {suffix} matches config  ok", flush=True)
    return []


def check_pixels_per_mm(run, video):
    """The registered px/mm must equal the value the frozen model was fitted at.

    A MISSING registration is already loud: UserDefinedFeatureExtractor raises
    ParametersFileError. A WRONG one is silent - extraction succeeds and every
    length feature is quietly on a different scale than the classifier was
    trained on. This closes that.
    """
    spec = run.cfg["preflight"].get("pixels_per_mm")
    if not spec:
        return []
    stem = os.path.splitext(os.path.basename(video))[0]
    vinfo = os.path.join(run.cfg["paths"]["simba_project"], "logs",
                         "video_info.csv")
    rec = {"video_info": vinfo, "expected": spec["equals"],
           "trained_at": spec.get("trained_at"), "registered": None}
    if not os.path.exists(vinfo):
        run.diag["pixels_per_mm"] = dict(rec, status="video_info.csv missing")
        return [f"SimBA video_info.csv not found at {vinfo}; px/mm cannot be "
                f"checked against the value the model was trained at "
                f"({spec['equals']})."]
    try:
        vi = pd.read_csv(vinfo)
        col = next(c for c in vi.columns if c.strip().lower() in
                   ("pixels/mm", "pixels_per_mm", "px/mm"))
        row = vi[vi[vi.columns[0]].astype(str) == stem]
    except Exception as e:
        run.diag["pixels_per_mm"] = dict(rec, status=f"unreadable: {e}")
        return [f"could not read px/mm from {vinfo}: {type(e).__name__}: {e}"]

    if len(row) == 0:
        run.diag["pixels_per_mm"] = dict(rec, status="not registered")
        return [f"{stem} is not registered in {os.path.basename(vinfo)}. "
                f"SimBA feature extraction would raise ParametersFileError. "
                f"Register it at px/mm {spec['equals']} (the value the frozen "
                f"classifier was fitted at) before running."]

    got = float(row.iloc[0][col])
    rec["registered"] = got
    tol = float(spec.get("tolerance", 0.0))
    ok = abs(got - float(spec["equals"])) <= tol
    rec["status"] = "ok" if ok else "MISMATCH"
    run.diag["pixels_per_mm"] = rec
    print(f"  [preflight] pixels_per_mm registered={got} "
          f"trained_at={spec['equals']}  {'ok' if ok else 'MISMATCH'}",
          flush=True)
    if ok:
        return []
    return [f"pixels/mm mismatch for {stem}: registered as {got} in "
            f"{os.path.basename(vinfo)}, but the frozen classifier was trained "
            f"at {spec['equals']}. Every length feature would be on a "
            f"different scale than the model was fitted on, silently. Either "
            f"re-register the video at {spec['equals']}, or retrain and give "
            f"the new model its own identifier."]


# ----------------------------------------------------------------- annotations
def resolve_annotation_workbook(run):
    """Pin the workbook, verify its hash, and flag if a newer one exists."""
    a = run.cfg["annotation_source"]
    d, fn = a["directory"], a["filename"]
    p = os.path.join(d, fn)
    info = {"directory": d, "filename": fn, "path": p, "exists": os.path.exists(p)}
    if not os.path.exists(p):
        run.fatal.append(
            f"annotation workbook not found: {p}. lab_config.yaml "
            f"annotation_source.filename pins it; update the config rather than "
            f"editing source.")
        run.diag["annotation_workbook"] = info
        return info

    info["sha256"] = sha256(p)
    info["expected_sha256"] = a.get("expected_sha256")
    info["hash_matches"] = (info["sha256"] == a.get("expected_sha256"))
    if not info["hash_matches"]:
        msg = (f"annotation workbook hash differs from lab_config.yaml "
               f"(got {info['sha256'][:16]}..., expected "
               f"{str(a.get('expected_sha256'))[:16]}...)")
        if a.get("on_hash_mismatch") == "error":
            run.fatal.append(msg)
        else:
            run.flag(msg)

    # staleness: is there a newer dated workbook beside the pinned one?
    import glob as _g
    cands = sorted(_g.glob(os.path.join(d, a.get("glob", "*.xlsx"))),
                   key=lambda x: os.path.getmtime(x))
    info["workbooks_present"] = [os.path.basename(c) for c in cands]
    if cands and os.path.basename(cands[-1]) != fn:
        newer = os.path.basename(cands[-1])
        info["newer_available"] = newer
        m = (f"a newer annotation workbook exists ({newer}) but the config pins "
             f"{fn}. The pipeline is reading older scoring.")
        if a.get("on_newer_available") == "error":
            run.fatal.append(m)
        else:
            run.flag(m)
    else:
        info["newer_available"] = None

    run.diag["annotation_workbook"] = info
    run.input("annotation_workbook", p)
    return info


def check_event_map(run, workbook_path):
    """Assert the behaviour map covers every code in the workbook.

    convert_annotations.py used EVENT_MAP.get(code, code): an unmapped code
    passed through unchanged and then matched nothing downstream, so those rows
    vanished from the label stream silently.
    """
    b = run.cfg["behaviours"]
    emap, internal = b["event_map"], set(b["internal"])
    try:
        d = pd.read_excel(workbook_path)
    except Exception as e:
        run.fatal.append(f"could not read {os.path.basename(workbook_path)}: "
                         f"{type(e).__name__}: {e}")
        return None
    missing_cols = [c for c in run.cfg["annotation_source"]["required_columns"]
                    if c not in d.columns]
    if missing_cols:
        run.fatal.append(f"annotation workbook lacks column(s): {missing_cols}")
        return None

    codes = sorted(set(d["event"].dropna().astype(str).unique()))
    unmapped = [c for c in codes
                if c not in emap and c not in internal]
    rows_unmapped = int(d["event"].astype(str).isin(unmapped).sum()) if unmapped else 0
    rec = {"codes_present": codes, "mapped": sorted(emap),
           "unmapped": unmapped, "rows_that_would_be_dropped": rows_unmapped}
    run.diag["behaviour_codes"] = rec
    if unmapped:
        msg = (f"behaviour code(s) {unmapped} appear in "
               f"{os.path.basename(workbook_path)} ({rows_unmapped} rows) but "
               f"are absent from behaviours.event_map. Previously these passed "
               f"through unchanged and vanished downstream. Add them to "
               f"lab_config.yaml.")
        if b.get("on_unmapped_code") == "error":
            run.fatal.append(msg)
        else:
            run.flag(msg)
    print(f"  [behaviour codes] present={codes} unmapped={unmapped or 'none'}",
          flush=True)
    return rec


# ----------------------------------------------------------------- stages 1-4
def _pose_dirs(cfg):
    """The pose directories THIS RUN searches, from config - not the module
    default. Pre and Reunion sessions of one animal share a prefix; resolving
    them from one directory set would be ambiguous, so each config points at
    its own."""
    return (cfg["paths"]["pose_out"], cfg["paths"]["to_dell"])


def resolve_pose(run, stem):
    """Corrected pose by EXACT suffix, raising on missing or ambiguous."""
    from validity_mask import resolve_corrected
    alias = stem.split("_")[0]
    p = resolve_corrected(alias, dirs=_pose_dirs(run.cfg))
    run.input("corrected_pose", p)
    return p


# The three videos whose apply-sets were examined by a human, historically.
# Everything else has only ever been corrected by the algorithm. This list is
# the whole basis on which the runner is allowed to say "hand-curated", and it
# is not inferred from anything at run time - a file's existence says nothing
# about whether a person looked at it.
HAND_CURATED = ("NoXXX_Reunion", "No108_Reunion", "No110_Reunion")


def stage2_identity_correction(run, raw, stem, force=False):
    """Corrected pose: reuse what exists, or compute it AUTONOMOUSLY.

    REUSE IS THE DEFAULT AND IT IS NOT A FALLBACK. If a corrected pose exists it
    is used and recorded as reused, never regenerated - the project's numbers
    were built on those exact files, and quietly producing a different one would
    invalidate the comparison it was meant to support. --force-reinference is
    the only way to regenerate, and it is explicit.

    AUTONOMY, STATED HONESTLY. When this stage computes a correction there is no
    human in the loop. The diagnostics record `curation: "autonomous"` and the
    run carries a review flag naming that fact, because the downstream numbers
    are only as good as an uninspected apply-set. Three videos were hand-curated
    historically (HAND_CURATED); for a REUSED file the runner reports which of
    those it is and otherwise says the provenance is unknown. It never claims
    curation that did not happen, and "the file was already there" is not
    evidence that anyone looked at it.

    The safety net is the postflight range check, not this stage: d_ref, swapped
    fraction and implant occupancy are all compared against the full-precision
    corpus bounds by the caller, and an autonomous correction that drifts out of
    range raises REVIEW_REQUIRED rather than passing quietly.
    """
    from validity_mask import resolve_corrected
    alias = stem.split("_")[0]
    existing = None
    try:
        existing = resolve_corrected(alias, dirs=_pose_dirs(run.cfg))
    except SystemExit:
        existing = None                      # absent is the normal new-video case

    if existing and not force:
        curated = stem in HAND_CURATED
        rec = {"action": "reused", "file": os.path.basename(existing),
               "sha256": sha256(existing),
               "curation": "hand_curated_historically" if curated
                           else "unknown_provenance",
               "curation_note": (
                   f"{stem} is one of the three videos whose apply-set was "
                   f"examined by a human historically." if curated else
                   "This file was on disk before the run. Nothing here "
                   "establishes whether a human ever inspected its apply-set; "
                   "reuse is not evidence of curation.")}
        run.stage("identity_correction", **{k: rec[k] for k in
                                            ("action", "file", "curation")})
        run.diag["identity_correction"] = rec
        run.input("corrected_pose", existing)
        return existing

    if existing and force:
        print(f"  [identity_correction] --force-reinference: recomputing over "
              f"{os.path.basename(existing)}", flush=True)

    import identity_correction as ic
    ico = run.cfg["identity_correction"]
    suffix = run.cfg["pose"]["corrected_suffixes"][0]
    out = os.path.join(run.cfg["paths"]["pose_out"],
                       os.path.basename(raw)[:-len(run.cfg["pose"]["raw_suffix"])]
                       + suffix)
    print(f"  [identity_correction] computing autonomously for {stem}", flush=True)
    res = ic.correct_identity(
        raw, out_path=out, write=True, verbose=False,
        continuity_threshold=ico["continuity_threshold_px"],
        continuity_mode=ico["continuity_mode"], anat_tol=ico["anat_tol"],
        head_sep_mult=ico["far_mult"], fps=run.cfg["corpus"]["fps"])
    if not os.path.exists(out):
        run.fatal.append(f"identity correction wrote no {out}")
        return None
    seg = res.get("applied_segments") or []
    rec = {"action": "computed", "file": os.path.basename(out),
           "sha256": sha256(out), "curation": "autonomous",
           "applied_segments": len(seg),
           "frames_swapped": int(res.get("frames_swapped") or 0),
           "curation_note": "Computed by identity_correction.py with NO human "
                            "review of the apply-set. Not curated."}
    run.stage("identity_correction", action="computed", file=rec["file"],
              curation="autonomous", segments=len(seg))
    run.diag["identity_correction"] = rec
    run.flag(f"identity_correction_autonomous: the corrected pose for {stem} "
             f"was computed by the algorithm with no human review of its "
             f"apply-set ({len(seg)} segment(s), "
             f"{rec['frames_swapped']} frames swapped). The postflight bounds "
             f"on d_ref, swapped_fraction and implant_occupancy are the only "
             f"check on it. Three corpus videos were hand-curated historically; "
             f"this is not one of them.")
    run.input("corrected_pose", out)
    return out


def stage_guard(run, stem, n_frames):
    import guard_status as gs
    scored, status, regions = gs.scored_mask(stem, n_frames,
                                             run.cfg["paths"]["guard_review"])
    run.stage("region_guard", status=status, regions=len(regions),
              excluded_frames=int((~scored).sum()))
    if status == gs.GUARDED_NEVER_RAN:
        run.flag(f"region_guard has never been run on {stem.split('_')[0]} "
                 f"(no {run.cfg['region_guard']['receipt_suffix']} receipt). "
                 f"Its empty excluded set means nothing looked, not that "
                 f"nothing was found.")
    return scored, status, regions


def d_ref_and_occupancy(run, pose_path):
    from validity_mask import load as vm_load
    imp = run.cfg["pose"]["implant_confidence"]
    d = vm_load(pose_path)
    inds = list(dict.fromkeys(d.columns.get_level_values(0)))
    s = []
    for ind in inds:
        t, h = d[ind]["implant"], d[ind]["head"]
        ok = t["likelihood"].to_numpy() > imp
        s.append(np.hypot(t["x"].to_numpy()[ok] - h["x"].to_numpy()[ok],
                          t["y"].to_numpy()[ok] - h["y"].to_numpy()[ok]))
    dref = float(np.nanmedian(np.concatenate(s)))
    obs = next((i for i in inds if "observer" in str(i).lower()), inds[0])
    lik = d[obs]["implant"]["likelihood"].to_numpy(dtype=float)
    occ = float((np.nan_to_num(lik, nan=0.0) > imp).sum()) / len(lik)
    return dref, occ


def swapped_fraction(run, stem, n_frames):
    """Frames the corrector reassigned, measured on RAW pose."""
    import identity_correction as ic
    alias = stem.split("_")[0]
    cfgp = run.cfg["pose"]
    raw = None
    for d in (run.cfg["paths"]["pose_out"], run.cfg["paths"]["to_dell"]):
        if not os.path.isdir(d):
            continue
        for nm in sorted(os.listdir(d)):
            if nm.split("_")[0] != alias or not nm.endswith(cfgp["raw_suffix"]):
                continue
            if any(nm.endswith(s) for s in cfgp["corrected_suffixes"]):
                continue
            if "filtered" in nm:
                continue
            raw = os.path.join(d, nm)
    if not raw:
        return None, None
    res = ic.correct_identity(raw, write=False)
    seg = res.get("applied_segments") or []
    return float(sum(e - s + 1 for s, e in seg)) / n_frames, len(seg)


# ----------------------------------------------------------------- stages 5-7
def stage1_dlc_inference(run, video, stem, force=False):
    """Produce raw pose if it is not already on disk.

    Replicates run_dlc_batch.py exactly: shuffle 1,
    snapshotindex -1 (= snapshot-best-100), auto_track with the project's
    ellipse track method, giving `..._el.h5`. Verified against the corpus pose
    by verify_stage1_pose.py.
    """
    st = run.cfg["stages"]["dlc_inference"]
    pose_out = run.cfg["paths"]["pose_out"]
    cfgp = run.cfg["pose"]

    def existing():
        hits = []
        for d in (pose_out, run.cfg["paths"]["to_dell"]):
            if not os.path.isdir(d):
                continue
            for n in sorted(os.listdir(d)):
                if n.split("_")[0] != stem.split("_")[0]:
                    continue
                if not n.endswith(cfgp["raw_suffix"]) or "filtered" in n:
                    continue
                if any(n.endswith(s) for s in cfgp["corrected_suffixes"]):
                    continue
                hits.append(os.path.join(d, n))
        return sorted(set(hits))

    hits = existing()
    if hits and not force:
        run.stage("dlc_inference", action="reused",
                  file=os.path.basename(hits[0]))
        run.input("raw_pose", hits[0])
        return hits[0]
    if hits and force:
        print(f"  [dlc_inference] --force-reinference: re-running over "
              f"{os.path.basename(hits[0])}", flush=True)

    dlc_cfg = run.cfg["paths"]["dlc_project_config"]
    if not os.path.exists(dlc_cfg):
        run.fatal.append(f"DLC project config not found: {dlc_cfg}")
        return None
    print(f"  [dlc_inference] no raw pose for {stem}; running analyze_videos "
          f"(shuffle {st['shuffle']})", flush=True)
    import deeplabcut
    os.makedirs(pose_out, exist_ok=True)
    deeplabcut.analyze_videos(dlc_cfg, [video], shuffle=st["shuffle"],
                              destfolder=pose_out,
                              auto_track=st.get("auto_track", True),
                              save_as_csv=st.get("save_as_csv", False))
    hits = existing()
    if not hits:
        # DeepLabCut decides a video is already analysed from its own
        # INTERMEDIATES, not from the _el.h5 this stage looks for. Delete an
        # _el.h5 while leaving _full.pickle behind and analyze_videos prints
        # "already analyzed", never runs auto_track, and no _el.h5 appears.
        # Measured; see TESTING_NOTES rule 7.
        stale = []
        for d in (pose_out, run.cfg["paths"]["to_dell"]):
            if not os.path.isdir(d):
                continue
            stale += [os.path.join(d, n) for n in sorted(os.listdir(d))
                      if n.split("_")[0] == stem.split("_")[0]
                      and n.endswith((".pickle", ".pkl"))]
        msg = (f"analyze_videos produced no {cfgp['raw_suffix']} for {stem} in "
               f"{pose_out}")
        if stale:
            msg += ("\n  DeepLabCut intermediates for this animal are still on "
                    "disk, and DLC treats their presence as 'already analysed' "
                    "- it then returns without running auto_track, so no "
                    f"{cfgp['raw_suffix']} is written:\n    "
                    + "\n    ".join(os.path.basename(x) for x in stale)
                    + "\n  Move those aside as well to force a genuine "
                      "re-analysis. They are NOT deleted automatically: they "
                      "are the expensive part of the computation, and this "
                      "stage does not destroy artifacts to make itself work.")
        run.fatal.append(msg)
        return None
    run.stage("dlc_inference", action="computed",
              file=os.path.basename(hits[0]))
    run.input("raw_pose", hits[0])
    return hits[0]


def stage4b_simba_staging(run, stem):
    """Import the corrected pose into the SimBA project. Stages 4 -> 5.

    Three steps, the same ones and the same order prepare_new_animals.py uses:

        C   simba_import_headless.py     -> csv/input_csv/<stem>.csv
        D   OutlierCorrectionSkipper     -> csv/outlier_corrected_movement_location/
        D2  a logs/video_info.csv row    -> fps, resolution, px/mm

    NOT its step B. prepare_new_animals rewrites the corrected pose, dropping
    identity-correction segments that fall inside guard regions. This runner
    does not: stage 2 applies every segment the corrector finds, and stage 4
    expresses the guard as a SCORED-FRAME MASK instead. The two treatments
    disagree for any animal with guard regions, and stage 2's is the one that
    matches the corpus - No111 has a guard region and its from-video-alone rerun
    reproduced the corpus pose in all 891,000 cells. Re-deriving the pose here
    would silently substitute the other convention, so this starts at C and uses
    the pose stage 2 already wrote.

    Each step is skipped if its output exists, so this is safe to re-enter and
    never overwrites an artifact the project's numbers were built on.
    """
    from validity_mask import resolve_corrected
    cfg = run.cfg
    py = cfg["environments"]["simba_python"]
    ini = cfg["paths"]["simba_project_config"]
    proj = cfg["paths"]["simba_project"]
    try:
        guarded = resolve_corrected(stem.split("_")[0], dirs=_pose_dirs(cfg))
    except SystemExit as e:
        run.fatal.append(f"SimBA staging cannot start: {e}")
        return False

    done = []
    # ---- C. import the corrected pose
    icsv = os.path.join(proj, "csv", "input_csv", f"{stem}.csv")
    if os.path.exists(icsv):
        done.append("input_csv reused")
    else:
        print(f"  [simba_staging] importing {os.path.basename(guarded)}", flush=True)
        r = subprocess.run(
            [py, os.path.join(ROOT, "src", "simba_import_headless.py"),
             "--config", ini, "--h5", guarded, "--stem", stem],
            capture_output=True, text=True, timeout=3600)
        if not os.path.exists(icsv):
            run.fatal.append(
                f"SimBA import produced no {icsv}.\n"
                f"stdout: {r.stdout[-400:]}\nstderr: {r.stderr[-400:]}")
            return False
        done.append("input_csv written")

    # ---- D. skip outlier correction (the project has both criteria set to None)
    oc = os.path.join(cfg["paths"]["simba_outlier_corrected"], f"{stem}.csv")
    if os.path.exists(oc):
        done.append("outlier_corrected reused")
    else:
        code = ("import warnings;warnings.filterwarnings('ignore');"
                "from simba.outlier_tools.skip_outlier_correction import "
                "OutlierCorrectionSkipper as S;"
                f"S(config_path=r'{ini}').run()")
        r = subprocess.run([py, "-c", code], capture_output=True, text=True,
                           timeout=3600)
        if not os.path.exists(oc):
            run.fatal.append(
                f"OutlierCorrectionSkipper produced no {oc}.\n"
                f"stderr: {r.stderr[-400:]}")
            return False
        done.append("outlier_corrected written")

    # ---- D2. video_info registration.
    # px/mm is NOT a free parameter: the frozen classifier was fitted on
    # features computed at the corpus value, so a new video must carry the same
    # one or its features land on a different scale. Copied from a corpus row
    # rather than guessed, and refused outright if there is no row to copy.
    import csv as _csv
    vinfo = os.path.join(proj, "logs", "video_info.csv")
    rows = list(_csv.reader(open(vinfo, newline="", encoding="utf-8")))
    header, body = rows[0], [x for x in rows[1:] if x]
    if any(x[0] == stem for x in body):
        done.append("video_info reused")
    else:
        ref = next((x for x in body if x[0] in cfg["corpus"]["animals"]), None)
        if ref is None:
            run.fatal.append(
                "SimBA staging cannot register " + stem + " in video_info.csv: "
                "no corpus row to copy the calibration from. px/mm is not a free "
                "parameter - the frozen classifier was fitted at the corpus "
                "value - so this refuses rather than inventing one.")
            return False
        if not os.path.exists(vinfo + ".pre_stage4b"):
            import shutil as _sh
            _sh.copyfile(vinfo, vinfo + ".pre_stage4b")
        with open(vinfo, "w", newline="", encoding="utf-8") as fh:
            w = _csv.writer(fh)
            w.writerow(header)
            for x in body + [[stem] + ref[1:]]:
                w.writerow(x)
        done.append(f"video_info registered from {ref[0]} (px/mm={ref[5]})")

    run.stage("simba_staging", steps="; ".join(done))
    run.diag["simba_staging"] = {"steps": done, "pose": guarded,
                                 "pose_sha256": sha256(guarded)}
    return True


def stage5_simba_features(run, stem):
    """Produce the SimBA feature matrix if it is not already on disk.

    Wired 2026-08-07 (5b.2). UserDefinedFeatureExtractor is the correct
    extractor for 2 animals x 11 bodyparts - the named extractors
    (4/7/8/9/14/16bp) all assume a fixed skeleton. Verified to reproduce
    features_extracted\\No108_Reunion.csv byte-identically, all 1452 feature
    columns in order.

    Runs as a SUBPROCESS in simba_env: SimBA pins sklearn 1.4.2 and the DLC env
    has 1.7.2, so they cannot share an interpreter.
    """
    feat_dir = run.cfg["paths"]["simba_features_extracted"]
    f = os.path.join(feat_dir, f"{stem}.csv")
    if os.path.exists(f):
        run.stage("simba_features", action="reused", file=os.path.basename(f))
        return f

    src = os.path.join(run.cfg["paths"]["simba_outlier_corrected"], f"{stem}.csv")
    if not os.path.exists(src):
        # Stage the pose on demand; the refusal below fires only if staging
        # itself failed. (Why this is not a separate manual step:
        # docs/DESIGN_NOTES.md, ordering defect.)
        if not stage4b_simba_staging(run, stem):
            return None                       # it fataled with the real reason
        if not os.path.exists(src):
            run.fatal.append(
                f"SimBA staging ran but produced no outlier-corrected input for "
                f"{stem}: {src}\nStage 5 extracts features from that directory.")
            return None

    py = run.cfg["environments"]["simba_python"]
    ini = run.cfg["paths"]["simba_project_config"]
    code = ("import warnings;warnings.filterwarnings('ignore');"
            "from simba.feature_extractors.feature_extractor_user_defined "
            "import UserDefinedFeatureExtractor as U;"
            f"U(config_path=r'{ini}').run()")
    print(f"  [simba_features] extracting for {stem} in simba_env", flush=True)
    r = subprocess.run([py, "-c", code], capture_output=True, text=True,
                       timeout=7200)
    if not os.path.exists(f):
        run.fatal.append(f"SimBA feature extraction produced no {f}. "
                         f"stderr tail: {r.stderr[-400:]}")
        return None
    run.stage("simba_features", action="computed", file=os.path.basename(f))
    return f


def load_features(run, stem):
    """Feature matrix for one video, d_ref-normalised.

    Prefers features_extracted over targets_inserted. targets_inserted is
    features PLUS label columns, and a genuinely new video has no labels; the
    classifier needs only the 1452 features, which both files carry identically.
    """
    import loao_train as lt
    from validity_mask import resolve_corrected
    f = stage5_simba_features(run, stem)
    if f is None:
        ti = os.path.join(run.cfg["paths"]["simba_targets_inserted"], f"{stem}.csv")
        if not os.path.exists(ti):
            return None, None, None
        run.fatal.clear()
        f = ti
        run.stage("simba_features", action="reused_targets_inserted",
                  file=os.path.basename(ti))
    run.input("simba_features", f)
    d = pd.read_csv(f)
    beh_all = run.cfg["behaviours"]["internal"]
    X = d.drop(columns=[b for b in beh_all if b in d.columns])
    X = X.select_dtypes(include=[np.number])
    drop_idx = [c for c in X.columns
                if str(c).startswith("Unnamed") or str(c).strip() == ""]
    if drop_idx:
        X = X.drop(columns=drop_idx)
    dref = lt.dref_canonical(
        resolve_corrected(stem.split("_")[0], dirs=_pose_dirs(run.cfg)))
    M = X.to_numpy(dtype=np.float32)
    sc = [i for i, c in enumerate(X.columns)
          if lt.LEN_PAT.search(str(c)) and not lt.NOSCALE_PAT.search(str(c))]
    M[:, sc] /= np.float32(dref)
    X = pd.DataFrame(M, columns=X.columns)
    y = {b: d[b].to_numpy().astype(int) for b in beh_all if b in d.columns}
    return X, y, len(d)


def pick_model(run, stem, force_production):
    """LOAO model for a corpus animal, production model otherwise."""
    import joblib
    mdir = run.cfg["paths"]["models"]
    beh = run.cfg["operating_point"]["behaviour"]
    corpus = run.cfg["corpus"]["animals"]
    in_corpus = stem in corpus
    loao = os.path.join(mdir, f"model_loao_{stem}_{beh}.joblib")
    prod = os.path.join(mdir, f"model_production_{beh}.joblib")

    if in_corpus and not force_production:
        if not os.path.exists(loao):
            run.fatal.append(f"{stem} is in the training corpus and its "
                             f"held-out model is missing: {loao}. Run "
                             f"freeze_model.py.")
            return None, None
        path, kind = loao, "loao"
    else:
        if in_corpus and force_production:
            run.flag(f"{stem} is IN the training corpus and was scored with the "
                     f"production model (--force-production). Its probabilities "
                     f"are optimistic; this is not a held-out measurement.")
        if not os.path.exists(prod):
            run.fatal.append(f"production model missing: {prod}. Run "
                             f"freeze_model.py.")
            return None, None
        path, kind = prod, "production"

    run.input("classifier", path)
    obj = joblib.load(path)
    prov = path + ".provenance.json"
    run.diag["model"] = {
        "kind": kind, "file": os.path.basename(path), "sha256": sha256(path),
        "in_training_corpus": in_corpus,
        "provenance": json.load(open(prov, encoding="utf-8")) if os.path.exists(prov) else None,
    }
    print(f"  [classifier] {kind}  {os.path.basename(path)}", flush=True)
    return obj, kind


def tau_for_fraction(convert, target, lo, hi, iters):
    best = None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c = convert(mid)
        f = c.fraction_of_video_flagged
        if best is None or abs(f - target) < abs(best[1] - target):
            best = (mid, f, c)
        if f > target:
            lo = mid
        else:
            hi = mid
    return best


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="W4.1 pipeline runner")
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "lab_config.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--force-reinference", action="store_true",
                    help="recompute raw pose and identity correction even if "
                         "they already exist. EXPLICIT ONLY - it is never a "
                         "fallback, because regenerating a corrected pose the "
                         "project's numbers were built on would invalidate "
                         "them silently.")
    ap.add_argument("--force-production", action="store_true",
                    help="score a corpus animal with the production model "
                         "(leaky; flagged in diagnostics)")
    ap.add_argument("--skip-annotations", action="store_true",
                    help="skip the annotation-workbook checks (no labels needed "
                         "to produce a bout table)")
    a = ap.parse_args()

    # Anchored load (Phase 3b): relative paths in the config resolve against
    # the config file's own directory, never the caller's CWD.
    import lab_config
    cfg = lab_config.load(a.config)
    run = Run(cfg, a.config)
    video = os.path.abspath(a.video)
    stem = os.path.splitext(os.path.basename(video))[0]
    beh = cfg["operating_point"]["behaviour"]
    outdir = a.out or cfg["paths"]["output"]
    os.makedirs(outdir, exist_ok=True)

    print("=" * 78)
    print(f"PIPELINE RUNNER   video={os.path.basename(video)}   behaviour={beh}")
    print("=" * 78)
    run.note("video_path", video)
    run.note("video_stem", stem)
    run.note("behaviour", beh)
    run.input("video", video)
    for lbl in ("protocol", "sampling_protocol"):
        p = cfg["paths"].get(lbl)
        if p and os.path.exists(p):
            run.input(lbl, p)

    # ---- stage 0
    fails = preflight(run, video)
    if fails:
        run.diag["preflight_failures"] = fails
        run.diag["result"] = "REFUSED"
        print("\nPREFLIGHT REFUSED:")
        for f in fails:
            print("  - " + f)
        _write(run, outdir, stem, beh, None)
        return 2

    # ---- annotations (source + behaviour-code coverage)
    if not a.skip_annotations:
        wb = resolve_annotation_workbook(run)
        if wb.get("exists") and not run.fatal:
            check_event_map(run, wb["path"])
        # A fatal that does not stop the run is a comment: act on run.fatal
        # here, before anything downstream writes.
        if run.fatal:
            run.diag["result"] = "FAILED"
            _write(run, outdir, stem, beh, None)
            print("\nFATAL:")
            for m in run.fatal:
                print("  - " + m)
            return 3

    # ---- stages 1-4
    raw = stage1_dlc_inference(run, video, stem,
                               force=a.force_reinference)
    if raw is None:
        run.diag["result"] = "FAILED"
        _write(run, outdir, stem, beh, None)
        for m in run.fatal:
            print("\nFATAL: " + m)
        return 3
    pose = stage2_identity_correction(run, raw, stem,
                                      force=a.force_reinference)
    if pose is None:
        run.diag["result"] = "FAILED"
        _write(run, outdir, stem, beh, None)
        for m in run.fatal:
            print("\nFATAL: " + m)
        return 3
    dref, occ = d_ref_and_occupancy(run, pose)
    X, y, n_frames = load_features(run, stem)
    if X is None:
        run.diag["result"] = "FAILED"
        _write(run, outdir, stem, beh, None)
        for m in run.fatal:
            print("\nFATAL: " + m)
        return 3
    scored, gstatus, regions = stage_guard(run, stem, n_frames)
    swf, nseg = swapped_fraction(run, stem, n_frames)

    run.check("d_ref", dref)
    run.check("implant_occupancy", occ)
    run.check("guard_flagged_fraction", float((~scored).sum()) / n_frames)
    run.check("swapped_fraction", swf)

    # ---- stages 6-7
    model, kind = pick_model(run, stem, a.force_production)
    if model is None:
        run.diag["result"] = "FAILED"
        _write(run, outdir, stem, beh, None)
        for m in run.fatal:
            print("\nFATAL: " + m)
        return 3
    cols = model["columns"]
    if list(X.columns) != cols:
        run.fatal.append(
            f"feature columns differ from the frozen model "
            f"({len(X.columns)} vs {len(cols)}). Refusing - a model is only "
            f"valid against the column order it was fitted on.")
        run.diag["result"] = "FAILED"
        _write(run, outdir, stem, beh, None)
        print("\nFATAL: " + run.fatal[-1])
        return 3
    p = model["model"].predict_proba(X[cols])[:, 1]
    run.stage("classifier", n_frames=len(p), p_mean=round(float(p.mean()), 6))

    from bout_convert import derive_parameters, probabilities_to_bouts
    fps = cfg["corpus"]["fps"]
    train_stems = [s for s in cfg["corpus"]["animals"] if s != stem]
    tgt_dir = cfg["paths"]["simba_targets_inserted"]
    train_y = []
    for s in train_stems:
        f = os.path.join(tgt_dir, f"{s}.csv")
        train_y.append(pd.read_csv(f, usecols=[beh])[beh].to_numpy().astype(int))
    params = derive_parameters(train_y, fps, beh)
    run.diag["derived_parameters"] = params.as_dict()
    run.diag["derived_parameters"]["derived_from"] = train_stems
    print(f"  [derived] G_merge={params.g_merge_sec:.4f}s "
          f"D_min={params.d_min_sec:.4f}s from {len(train_stems)} training folds")

    idx = np.flatnonzero(scored)

    def convert(tau):
        return probabilities_to_bouts(idx, p[idx], n_frames, float(tau), params, fps)

    op = cfg["operating_point"]
    tau, frac, conv = tau_for_fraction(convert, op["target_flagged_fraction"],
                                       op["tau_search"]["lo"],
                                       op["tau_search"]["hi"],
                                       op["tau_search"]["iterations"])
    target = op["target_flagged_fraction"]
    tol = op["floor_shortfall_tolerance"]
    shortfall = abs(frac - target) > tol
    run.stage("bout_conversion", tau=round(tau, 12),
              achieved_flagged_fraction=round(frac, 6),
              target=target, intervals=len(conv.intervals))
    run.diag["operating_point"] = {
        "behaviour": beh, "target_flagged_fraction": target,
        "achieved_flagged_fraction": frac, "tau": tau,
        "floor_shortfall": bool(shortfall),
        "conversion": conv.as_dict(),
    }
    if shortfall:
        run.flag(f"floor_shortfall: target flagged fraction {target} not "
                 f"achieved; the achievable value is {frac:.4f} "
                 f"({'ceiling' if frac < target else 'floor'}). The achieved "
                 f"value is reported; the target is NOT reported as met.")
    run.check("achieved_flagged_fraction", frac)
    run.check("predicted_intervals", len(conv.intervals))

    rows = []
    for s, e in conv.intervals:
        sel = scored[s:e + 1]
        vals = p[s:e + 1][sel]
        rows.append({"start_frame": int(s), "end_frame": int(e),
                     "start_s": round(s / fps, 6),
                     "end_s": round((e + 1) / fps, 6),
                     "behavior": beh,
                     "confidence": round(float(vals.mean()), 6) if vals.size else ""})
    table = pd.DataFrame(rows, columns=["start_frame", "end_frame", "start_s",
                                        "end_s", "behavior", "confidence"])
    tpath = os.path.join(outdir, f"bouts_{stem}_{beh}.csv")
    table.to_csv(tpath, index=False)
    run.diag["bout_table"] = {"path": tpath, "n_intervals": len(table),
                              "sha256": sha256(tpath)}

    # Orientation is computed ONCE here and handed to both consumers - the
    # pose JSON block (stage 8) and the CSV (stage 10) - so the overlay and the
    # table cannot disagree.
    ori_df = None
    try:
        ori_df = _compute_orientation(run, stem, pose, dref)
    except Exception as e:                                        # noqa: BLE001
        run.flag(f"orientation not computed: {type(e).__name__}: {e}")

    # ---- stage 8: pose JSON for the reviewer overlay
    # Additive. `pose` is the CORRECTED file resolve_pose() already resolved by
    # exact suffix, so the overlay and the flags provably come from the same
    # bytes - its sha256 is recorded here AND in the pose JSON header.
    ppath = os.path.join(outdir, f"pose_{stem}.json")
    try:
        vid = run.diag.get("video") or {}
        psum = pose_export.export(
            pose, ppath, fps=fps,
            width=int(vid.get("width") or 800),
            height=int(vid.get("height") or 448),
            intervals=[(int(s), int(e)) for s, e in conv.intervals],
            pad_s=1.5, scope="all",
            extra_header=dict(video_stem=stem, behaviour=beh,
                              bout_table=os.path.basename(tpath),
                              bout_table_sha256=run.diag["bout_table"]["sha256"]),
            orientation=ori_df, dref=dref)
        run.diag["pose_json"] = psum
    except Exception as e:                                        # noqa: BLE001
        # Never let the overlay cost the run its bout table.
        ppath = None
        run.diag["pose_json"] = {"error": f"{type(e).__name__}: {e}"}
        run.flag(f"pose JSON not written: {type(e).__name__}: {e}")

    # ---- stage 9: review folder
    # Everything the reviewer needs, in one place, with a BROWSER-PLAYABLE copy
    # of the video. Nothing is moved: the master and the bout table stay where
    # they are and this holds copies, each traced by sha256 in README.txt.
    rpath = None
    try:
        # --out redirects EVERY artifact of the run, the review folder
        # included. Without this, a run given a scratch --out still rebuilt
        # the LIVE review/<stem>/ - the guard tests did exactly that on every
        # suite run, leaving No108_Reunion holding the last case's mutated
        # bout table (caught 2026-08-13 by analysis/check_review_integrity.py).
        rroot = os.path.join(a.out, "review") if a.out \
            else os.path.join(ROOT, "review")
        rsum = review_folder.build(
            stem, video, tpath, ppath, rroot, fps=fps,
            n_intervals=len(table),
            flagged_fraction=conv.fraction_of_video_flagged)
        rpath = rsum["folder"]
        run.diag["review_folder"] = rsum
        if rsum["master_profile"] != rsum["view_profile"]:
            run.diag["review_folder"]["note"] = (
                f"master is {rsum['master_profile']}, view copy is "
                f"{rsum['view_profile']}; Windows cannot decode 4:4:4 (Explorer "
                f"preview and Movies & TV fail), browsers can - see "
                f"BLACK_SCREEN_CAUSE.md")
    except Exception as e:                                        # noqa: BLE001
        run.diag["review_folder"] = {"error": f"{type(e).__name__}: {e}"}
        run.flag(f"review folder not built: {type(e).__name__}: {e}")

    # ---- stage 10: orientation angles (additive; touches nothing upstream)
    opath = None
    try:
        opath = stage10_orientation(run, stem, beh, pose, dref, outdir, rpath,
                                    ori_df=ori_df)
    except Exception as e:                                        # noqa: BLE001
        run.diag["orientation"] = {"error": f"{type(e).__name__}: {e}"}
        run.flag(f"orientation CSV not written: {type(e).__name__}: {e}")

    # ---- stage 11: review-folder integrity. A review folder drifted from
    # its sources once with a green suite (E-30), so the runner now proves at
    # the point of use that what it installed is byte-identical to what it
    # wrote. A mismatch is FATAL, not a flag: a drifted folder puts wrong
    # data in front of a reviewer.
    if rpath and os.path.isdir(rpath):
        pairs = [("bouts.csv", tpath)]
        if ppath and os.path.exists(ppath):
            pairs.append(("pose.json", ppath))
        if opath and os.path.exists(opath):
            pairs.append(("orientation.csv", opath))
        ifails = review_folder.verify_copies(rpath, pairs)
        run.diag["review_integrity"] = {"checked": [n for n, _ in pairs],
                                        "failures": ifails}
        run.stage("review_integrity", checked=len(pairs),
                  status="FAILED" if ifails else "ok")
        if ifails:
            for m in ifails:
                run.fatal.append(f"review folder drifted from source: {m}")
            run.diag["result"] = "FAILED"
            _write(run, outdir, stem, beh, tpath, ppath, rpath)
            return 1

    run.diag["result"] = "REVIEW_REQUIRED" if run.review else "OK"
    _write(run, outdir, stem, beh, tpath, ppath, rpath)
    return 0


def _compute_orientation(run, stem, pose, dref):
    """orientation.compute() with this video's feature matrix and registered
    pixels-per-mm resolved from the SimBA project."""
    import csv as _csv
    import orientation as ori
    feat = os.path.join(run.cfg["paths"]["simba_features_extracted"],
                        f"{stem}.csv")
    feat = feat if os.path.exists(feat) else None
    ppm = None
    vinfo = os.path.join(run.cfg["paths"]["simba_project"], "logs",
                         "video_info.csv")
    if os.path.exists(vinfo):
        for row_ in list(_csv.reader(open(vinfo, newline="", encoding="utf-8")))[1:]:
            if row_ and row_[0] == stem:
                ppm = float(row_[5])
                break
    # hierarchy=True since 2026-08-13: heading falls back m1->m5 per frame
    # and every row carries obs/dem_heading_method - the method is part of
    # the datum. See docs/predictions/HIERARCHY_PREDICTIONS.md.
    df = ori.compute(pose, dref, features=feat, ppm=ppm, hierarchy=True)
    df.attrs["distance_source"] = ("simba_features" if feat else
                                   (f"pose / ppm {ppm}" if ppm
                                    else "pose only, mm NaN"))
    return df


def stage10_orientation(run, stem, beh, pose, dref, outdir, rpath, ori_df=None):
    """Per-frame orientation CSV beside the bout table. Additive only.

    Reads the corrected pose (already resolved), the video's canonical d_ref
    (already computed), the SimBA feature matrix for the millimetre distance,
    and the registered pixels-per-mm from video_info.csv. Writes
    orientation_<stem>.csv into out/ and copies it into the review folder as
    orientation.csv, appending one README line if absent.

    NO REVIEW FLAG ON LOW COVERAGE: low coverage is the expected state, not an
    anomaly, and a flag that always fires is noise. The numbers are recorded in
    the diagnostics instead.
    """
    df = ori_df if ori_df is not None else _compute_orientation(
        run, stem, pose, dref)
    opath = os.path.join(outdir, f"orientation_{stem}.csv")
    df.to_csv(opath, index=False, float_format="%.6g")

    thetas = ("theta_toward_obs_to_dem", "theta_toward_dem_to_obs",
              "theta_mutual")
    cov = {c: round(float(df[c].notna().mean()), 6) for c in thetas}
    cov_in = None
    tgt = os.path.join(run.cfg["paths"]["simba_targets_inserted"], f"{stem}.csv")
    if os.path.exists(tgt):
        lab = pd.read_csv(tgt, usecols=[beh])[beh].to_numpy(int)
        if len(lab) == len(df) and lab.sum():
            inb = lab == 1
            cov_in = {c: round(float(df[c].notna().to_numpy()[inb].mean()), 6)
                      for c in thetas}
    med = df["abs_theta_toward_obs_to_dem"].median()
    run.diag["orientation"] = {
        "path": opath, "sha256": sha256(opath),
        "orientation_coverage_defined_fraction": cov,
        "orientation_coverage_in_bouts": cov_in,
        "orientation_median_abs_theta_toward": None if pd.isna(med)
                                               else round(float(med), 3),
        "orientation_undefined_reason_counts":
            df["undefined_reason"].value_counts().to_dict(),
        "distance_source": df.attrs.get("distance_source", "unknown"),
    }
    run.stage("orientation", frames=len(df),
              toward_cov=cov["theta_toward_obs_to_dem"],
              mutual_cov=cov["theta_mutual"])

    if rpath and os.path.isdir(rpath):
        import shutil as _sh
        _sh.copyfile(opath, os.path.join(rpath, "orientation.csv"))
        readme = os.path.join(rpath, "README.txt")
        line = ("Orientation:  orientation.csv  (per-frame heading angles and "
                "distances; undefined is empty, never imputed)")
        if os.path.exists(readme):
            txt = open(readme, encoding="utf-8").read()
            if line not in txt:
                with open(readme, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
    return opath


def _write(run, outdir, stem, beh, tpath, ppath=None, rpath=None):
    run.diag["review_required"] = bool(run.review)
    run.diag["review_reasons"] = run.review
    run.diag["fatal"] = run.fatal
    dpath = os.path.join(outdir, f"diagnostics_{stem}_{beh}.json")
    with open(dpath, "w", encoding="utf-8") as f:
        json.dump(run.diag, f, indent=2, default=str)
    print()
    print("=" * 78)
    print(f"RESULT: {run.diag.get('result')}")
    if run.review:
        print("REVIEW_REQUIRED, reasons:")
        for r in run.review:
            print("  - " + r)
    if tpath:
        print(f"bout table  -> {tpath}")
    if ppath:
        print(f"pose json   -> {ppath}")
    if rpath:
        print(f"review      -> {rpath}   (video + bouts + pose + README)")
    print(f"diagnostics -> {dpath}")
    print("=" * 78)


if __name__ == "__main__":
    sys.exit(main())
