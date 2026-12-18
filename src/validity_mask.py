"""
Per-frame validity mask for two-mouse DLC pose.

Answers one question per frame: is this frame's pose trustworthy enough to use
downstream? Frames that fail are EXCLUDED, not corrected. The identity corrector
assumes each track is a coherent animal whose label might be wrong; when that
assumption breaks (keypoints assembled across both bodies), swapping labels
cannot help and may make things worse.

Checks, each motivated by an observed failure in No110:
  C1 ANATOMY      a track's own body length is implausible vs this video's median
                  (frames 6974, 7380: observer skeleton drawn across the
                  demonstrator's body)
  C2 SEPARABILITY the two tracks' keypoints are spatially interleaved rather than
                  forming two clusters
                  SCOPE LIMIT: a COMPLETE label swap is internally coherent -
                  each track still clusters tightly around its own anchor - so
                  C2 returns 0.0 and cannot detect it. Verified on synthetic
                  data. Complete swaps are the identity corrector's job. C2
                  catches only PARTIAL interleaving, where some keypoints have
                  crossed between tracks while others have not.
  C3 IMPLANT      implant detached from its own track's head
  C4 TWO_IMPLANT  both tracks carry a confident implant; one is fabricated
  C5 DETECTION    too few keypoints to evaluate anything
  C6 CONTINUITY   body_center displacement beyond what a mouse can move

All reference values are derived from the video's OWN high-confidence frames.
No labels required, no cross-video constants.

READ ONLY. Writes a CSV mask per video; touches no .h5.
"""

import datetime
import hashlib
import json
import os
import numpy as np
import pandas as pd

# repo root: one level up from src/
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSE_OUT = os.path.join(SCRIPT_DIR, "data", "pose")
TO_DELL = os.path.join(SCRIPT_DIR, "data", "pose_to_dell")
OUTDIR = os.path.join(SCRIPT_DIR, "data", "masks")

# ---------------------------------------------------------------------------
# INPUT RESOLUTION. Fixed 2026-08-04.
#
# The previous code did  sorted(glob.glob(POSE_OUT/"*_el.h5"))  and keyed the
# animal on basename.split("_")[0]. That pattern matches BOTH the raw
# "..._el.h5" and the corrected "..._IDFIXED_GUARDED_el.h5", both of which map
# to the same output filename, and sorted() puts the raw file second - so the
# raw file silently overwrote the corrected one. Every mask written before this
# fix was therefore derived from RAW, uncorrected pose.
#
# The mask now selects the corrected file by EXACT SUFFIX and raises if it is
# missing or ambiguous. There is deliberately no fallback: a missing corrected
# file must stop the run, never quietly downgrade to raw.
# ---------------------------------------------------------------------------
CORRECTED_SUFFIXES = (
    "_IDFIXED_GUARDED_el.h5",   # Dell animals: corrector + region-guard exclusions
    "_IDFIXED_2E_el.h5",        # 107/114 from the Mac: corrector only, no guard pass
)
POSE_DIRS = (POSE_OUT, TO_DELL)
EXPECTED_ANIMALS = ["No108", "No110", "No111", "No128", "NoXXX", "NoYYY"]

KP_CONF = 0.6
IMP_CONF = 0.8

# --- thresholds, with provenance ---
# C1: a track spanning two animals is longer than one mouse. NoXXX median
# snout->tail_base is 87.2 px; a stitched track runs substantially longer.
# 1.5x sits above normal postural stretch and below two body lengths.
BODY_LEN_MULT_HI = 1.5
BODY_LEN_MULT_LO = 0.4          # implausibly compressed is also suspect
# C2: fraction of a track's keypoints closer to the OTHER track's anchor than to
# its own. Above this, the assignment is scrambled.
# 0.25 means roughly a quarter of the skeleton has crossed over. NOTE: this
# threshold has NO real-data calibration - there is no hand-verified instance of
# partial interleaving to fit it to. It was set on synthetic data where 30% of
# keypoints were deliberately crossed. Treat C2 counts as provisional.
INTERLEAVE_FRAC = 0.25
# C3: implant beyond this multiple of d_ref from its own track's skull.
# 3.0 reuses the corrector's head_sep_min, which has a geometric basis.
IMPLANT_DETACH_MULT = 3.0
# C5: minimum confident keypoints per track (of 11) to evaluate the frame.
MIN_KP = 5
# C6: percentile of the video's own displacement distribution.
TELEPORT_PCTILE = 99.9

BODYPARTS = ["snout", "left_ear", "right_ear", "head", "body_center",
             "left_flank", "right_flank", "implant", "tail_base",
             "tail_end", "tail_mid"]

# Frames flagged by eye in No110. Used as a built-in validation set: the mask
# should catch these. If it misses them, the thresholds are wrong.
KNOWN_BAD = {
    "No110": {
        6974: "corrector SWAPPED; skeleton on wrong body, implant detached",
        7072: "missed swap; implant on dem, skeletons flipped",
        7112: "missed swap; skeletons interleaved on one animal",
        7380: "observer skeleton across dem body, implant floating free",
        7510: "corrector SWAPPED a frame that was already correct",
        7783: "missed swap; implant on dem, skeletons flipped",
    }
}


def load(path):
    d = pd.read_hdf(path)
    return d[d.columns.get_level_values(0)[0]]


def stack(d, ind):
    """(n_frames, n_bodyparts, 3) array of x, y, likelihood."""
    return np.stack(
        [np.stack([d[ind][bp]["x"].to_numpy(),
                   d[ind][bp]["y"].to_numpy(),
                   d[ind][bp]["likelihood"].to_numpy()], axis=1)
         for bp in BODYPARTS],
        axis=1,
    )


def pair_dist(A, i, j):
    """Distance between bodyparts i and j, NaN where either is unconfident."""
    ok = (A[:, i, 2] > KP_CONF) & (A[:, j, 2] > KP_CONF)
    out = np.full(len(A), np.nan)
    dx = A[ok, i, 0] - A[ok, j, 0]
    dy = A[ok, i, 1] - A[ok, j, 1]
    out[ok] = np.hypot(dx, dy)
    return out


def analyze(path):
    d = load(path)
    n = len(d)
    O = stack(d, "observer")
    D = stack(d, "demonstrator")
    idx = {bp: k for k, bp in enumerate(BODYPARTS)}
    skull = [idx["head"], idx["left_ear"], idx["right_ear"], idx["snout"]]

    rows = {"frame": np.arange(n)}

    # ---------- reference distributions from this video's own clean frames ----------
    kp_o = (O[:, :, 2] > KP_CONF).sum(axis=1)
    kp_d = (D[:, :, 2] > KP_CONF).sum(axis=1)

    bc_ok = (O[:, idx["body_center"], 2] > KP_CONF) & (D[:, idx["body_center"], 2] > KP_CONF)
    bc_sep = np.full(n, np.nan)
    dx = O[bc_ok, idx["body_center"], 0] - D[bc_ok, idx["body_center"], 0]
    dy = O[bc_ok, idx["body_center"], 1] - D[bc_ok, idx["body_center"], 1]
    bc_sep[bc_ok] = np.hypot(dx, dy)

    body_o = pair_dist(O, idx["snout"], idx["tail_base"])
    body_d = pair_dist(D, idx["snout"], idx["tail_base"])
    ear_o = pair_dist(O, idx["left_ear"], idx["right_ear"])
    ear_d = pair_dist(D, idx["left_ear"], idx["right_ear"])

    # "clean" = both tracks well detected AND well separated, so assembly is
    # most likely correct. This is the calibration set for C1.
    clean = (kp_o >= 9) & (kp_d >= 9) & (bc_sep > 100)
    ref_pool = np.concatenate([body_o[clean], body_d[clean]])
    ref_pool = ref_pool[~np.isnan(ref_pool)]
    if len(ref_pool) < 50:
        ref_pool = np.concatenate([body_o, body_d])
        ref_pool = ref_pool[~np.isnan(ref_pool)]
        clean_note = "FALLBACK: fewer than 50 clean frames, calibrated on all frames"
    else:
        clean_note = f"{int(clean.sum())} clean calibration frames"
    body_ref = float(np.median(ref_pool)) if len(ref_pool) else np.nan

    ear_pool = np.concatenate([ear_o[clean], ear_d[clean]])
    ear_pool = ear_pool[~np.isnan(ear_pool)]
    ear_ref = float(np.median(ear_pool)) if len(ear_pool) else np.nan

    # d_ref: implant to NEAREST skull point, following the implant.
    # Swap-invariant by construction: it does not care which column the implant
    # is filed under, only how far it sits from the closest skull keypoint on
    # either track.
    #
    # The per-frame MINIMUM is essential. Pooling every implant-to-skull pair and
    # taking a global median mixes in implant-to-other-animal distances, which
    # are large, and roughly doubles the result. That was the original bug here.
    dref_per_frame = np.full(n, np.inf)
    for A in (O, D):
        has = A[:, idx["implant"], 2] > IMP_CONF
        for B in (O, D):
            for s in skull:
                ok = has & (B[:, s, 2] > KP_CONF)
                if not ok.any():
                    continue
                ddx = A[ok, idx["implant"], 0] - B[ok, s, 0]
                ddy = A[ok, idx["implant"], 1] - B[ok, s, 1]
                cand = np.full(n, np.inf)
                cand[ok] = np.hypot(ddx, ddy)
                dref_per_frame = np.minimum(dref_per_frame, cand)
    finite = dref_per_frame[np.isfinite(dref_per_frame)]
    d_ref = float(np.median(finite)) if len(finite) else np.nan

    # ---------- C1 anatomy ----------
    hi = body_ref * BODY_LEN_MULT_HI
    lo = body_ref * BODY_LEN_MULT_LO
    c1_o = (~np.isnan(body_o)) & ((body_o > hi) | (body_o < lo))
    c1_d = (~np.isnan(body_d)) & ((body_d > hi) | (body_d < lo))
    rows["body_len_obs"] = body_o
    rows["body_len_dem"] = body_d
    rows["C1_anatomy"] = c1_o | c1_d

    # ---------- C2 separability ----------
    inter = np.full(n, np.nan)
    for f in range(n):
        mo = O[f, :, 2] > KP_CONF
        md = D[f, :, 2] > KP_CONF
        if mo.sum() < 4 or md.sum() < 4:
            continue
        # anchor: body_center when confident (anatomically central and the most
        # reliably detected keypoint), else the median of confident points.
        # Median rather than mean because misassigned points drag a mean anchor
        # toward themselves and mask the very contamination being measured.
        bc = idx["body_center"]
        co = O[f, bc, :2] if O[f, bc, 2] > KP_CONF else np.median(O[f, mo, :2], axis=0)
        cd = D[f, bc, :2] if D[f, bc, 2] > KP_CONF else np.median(D[f, md, :2], axis=0)
        if np.hypot(co[0] - cd[0], co[1] - cd[1]) < 1e-6:
            inter[f] = 1.0
            continue
        d_oo = np.hypot(O[f, mo, 0] - co[0], O[f, mo, 1] - co[1])
        d_od = np.hypot(O[f, mo, 0] - cd[0], O[f, mo, 1] - cd[1])
        d_dd = np.hypot(D[f, md, 0] - cd[0], D[f, md, 1] - cd[1])
        d_do = np.hypot(D[f, md, 0] - co[0], D[f, md, 1] - co[1])
        inter[f] = max((d_od < d_oo).mean(), (d_do < d_dd).mean())
    rows["interleave_frac"] = inter
    rows["C2_separability"] = (~np.isnan(inter)) & (inter > INTERLEAVE_FRAC)

    # ---------- C3 implant detachment ----------
    det = np.zeros(n, dtype=bool)
    imp_own = np.full(n, np.inf)
    for A in (O, D):
        has = A[:, idx["implant"], 2] > IMP_CONF
        best = np.full(n, np.inf)
        any_head = np.zeros(n, dtype=bool)
        for s in skull:
            ok = has & (A[:, s, 2] > KP_CONF)
            dist = np.full(n, np.inf)
            sdx = A[ok, idx["implant"], 0] - A[ok, s, 0]
            sdy = A[ok, idx["implant"], 1] - A[ok, s, 1]
            dist[ok] = np.hypot(sdx, sdy)
            best = np.minimum(best, dist)
            any_head |= ok
        judge = has & any_head
        imp_own = np.where(judge, np.minimum(imp_own, best), imp_own)
        det |= judge & (best > IMPLANT_DETACH_MULT * d_ref)
    imp_own[np.isinf(imp_own)] = np.nan
    rows["implant_to_own_skull"] = imp_own
    rows["C3_implant_detached"] = det

    # ---------- C4 two implants ----------
    rows["C4_two_implants"] = ((O[:, idx["implant"], 2] > IMP_CONF) &
                               (D[:, idx["implant"], 2] > IMP_CONF))

    # ---------- C5 detection ----------
    rows["kp_obs"] = kp_o
    rows["kp_dem"] = kp_d
    rows["C5_low_detection"] = (kp_o < MIN_KP) | (kp_d < MIN_KP)

    # ---------- C6 continuity ----------
    disp = {}
    for tag, A in (("obs", O), ("dem", D)):
        x = A[:, idx["body_center"], 0]
        y = A[:, idx["body_center"], 1]
        ok = A[:, idx["body_center"], 2] > KP_CONF
        v = np.full(n, np.nan)
        both = ok[1:] & ok[:-1]
        v[1:][both] = np.hypot(np.diff(x)[both], np.diff(y)[both])
        disp[tag] = v
    pooled = np.concatenate([disp["obs"], disp["dem"]])
    pooled = pooled[~np.isnan(pooled)]
    teleport = float(np.percentile(pooled, TELEPORT_PCTILE)) if len(pooled) else np.nan
    rows["disp_obs"] = disp["obs"]
    rows["disp_dem"] = disp["dem"]
    with np.errstate(invalid="ignore"):
        rows["C6_teleport"] = (disp["obs"] > teleport) | (disp["dem"] > teleport)

    m = pd.DataFrame(rows)
    checks = ["C1_anatomy", "C2_separability", "C3_implant_detached",
              "C4_two_implants", "C5_low_detection", "C6_teleport"]
    for c in checks:
        m[c] = m[c].fillna(False).astype(bool)
    m["n_failed"] = m[checks].sum(axis=1)
    m["valid"] = m["n_failed"] == 0
    m["reasons"] = m[checks].apply(
        lambda r: "|".join(c.split("_", 1)[1] for c in checks if r[c]) or "-",
        axis=1,
    )

    refs = {
        "body_ref": body_ref, "ear_ref": ear_ref, "d_ref": d_ref,
        "teleport": teleport, "clean_note": clean_note,
        "body_hi": hi, "body_lo": lo,
    }
    return m, refs, checks


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def resolve_corrected(animal, dirs=None):
    """Locate the CORRECTED pose file for one animal, by exact suffix.

    Never matches the raw "..._el.h5" or "..._el_filtered.h5", because the
    match is against a full corrected suffix rather than a glob tail. Raises
    on missing or ambiguous rather than falling back to anything.

    dirs: directories to search; defaults to the module's POSE_DIRS. Added
    2026-08-12 for the Pre-session workspace: Pre and Reunion artifacts share
    an animal prefix, so they must live in separate directory sets or every
    lookup for that animal becomes ambiguous - which this function refuses, by
    design. Default unchanged; Reunion behaviour identical.
    """
    hits = []
    for d in (dirs if dirs is not None else POSE_DIRS):
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            if not name.startswith(animal + "_"):
                continue
            if name.split("_")[0] != animal:
                continue
            if any(name.endswith(s) for s in CORRECTED_SUFFIXES):
                hits.append(os.path.join(d, name))
    hits = sorted(set(hits))
    if not hits:
        raise SystemExit(
            f"no corrected pose file for {animal}. Expected a file ending in "
            f"one of {CORRECTED_SUFFIXES} inside one of "
            f"{dirs if dirs is not None else POSE_DIRS}. "
            f"Refusing to fall back to raw pose."
        )
    if len(hits) > 1:
        raise SystemExit(
            f"ambiguous corrected pose for {animal}: {hits}. "
            f"Resolve by hand; the mask will not guess."
        )
    return hits[0]


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    resolved = {a: resolve_corrected(a) for a in EXPECTED_ANIMALS}
    files = [resolved[a] for a in EXPECTED_ANIMALS]

    print("RESOLVED INPUTS (corrected pose only, selected by exact suffix)")
    for a in EXPECTED_ANIMALS:
        print(f"  {a:6s} {resolved[a]}")
    print()

    print(f"{len(files)} pose files\n")
    print("THRESHOLDS (reference values self-calibrated per video)")
    print(f"  C1 body length outside [{BODY_LEN_MULT_LO}, {BODY_LEN_MULT_HI}] x video median")
    print(f"  C2 interleave fraction > {INTERLEAVE_FRAC}")
    print(f"  C3 implant > {IMPLANT_DETACH_MULT} x d_ref from its own skull")
    print(f"  C4 both tracks carry a confident implant")
    print(f"  C5 either track has < {MIN_KP}/11 confident keypoints")
    print(f"  C6 body_center displacement above the {TELEPORT_PCTILE} percentile")
    print("\nNOT VALIDATED. C1 and C2 thresholds are first estimates. The built-in")
    print("test is the No110 known-bad frame table below.\n")

    summary = []
    provenance = {}
    for animal in EXPECTED_ANIMALS:
        p = resolved[animal]
        m, refs, checks = analyze(p)
        n = len(m)

        print("=" * 74)
        print(animal)
        print("=" * 74)
        print(f"  body_ref {refs['body_ref']:.1f} px  (valid range "
              f"{refs['body_lo']:.0f}-{refs['body_hi']:.0f})   {refs['clean_note']}")
        print(f"  ear_ref {refs['ear_ref']:.1f} px   d_ref {refs['d_ref']:.1f} px   "
              f"teleport {refs['teleport']:.1f} px")
        print(f"\n  VALID: {int(m['valid'].sum())}/{n} ({100 * m['valid'].mean():.1f}%)\n")
        print("  check                   frames     pct")
        for c in checks:
            print(f"    {c:22s} {int(m[c].sum()):6d}   {100 * m[c].mean():5.1f}%")

        combo = m.loc[~m["valid"], "reasons"].value_counts().head(8)
        print("\n  most common failure combinations:")
        for k, v in combo.items():
            print(f"    {k:46s} {v:6d}")

        if animal in KNOWN_BAD:
            print(f"\n  VALIDATION against {animal} frames flagged by eye:")
            hits = 0
            for f, note in sorted(KNOWN_BAD[animal].items()):
                r = m.iloc[f]
                caught = not r["valid"]
                hits += caught
                print(f"    f{f}  {'CAUGHT' if caught else 'MISSED':6s}  [{r['reasons']}]")
                print(f"           {note}")
                bo = r["body_len_obs"]
                bd = r["body_len_dem"]
                il = r["interleave_frac"]
                print(f"           body obs={bo if np.isnan(bo) else round(bo)} "
                      f"dem={bd if np.isnan(bd) else round(bd)}  "
                      f"interleave={il if np.isnan(il) else round(il, 2)}  "
                      f"kp={int(r['kp_obs'])}/{int(r['kp_dem'])}")
            print(f"\n    caught {hits}/{len(KNOWN_BAD[animal])}")

        out = os.path.join(OUTDIR, f"{animal}_validity.csv")
        m.to_csv(out, index=False)

        # Provenance lives in the artifact, not in filesystem timestamps. The
        # previous masks could only be traced to raw pose by comparing mtimes,
        # which is exactly how the bug stayed invisible.
        prov = {
            "animal": animal,
            "input_pose_path": p,
            "input_pose_sha256": sha256(p),
            "input_pose_mtime": datetime.datetime.fromtimestamp(
                os.path.getmtime(p)).isoformat(timespec="seconds"),
            "input_generation": "corrected",
            "matched_suffix": next(s for s in CORRECTED_SUFFIXES if p.endswith(s)),
            "guard_applied": p.endswith("_IDFIXED_GUARDED_el.h5"),
            "written": datetime.datetime.now().isoformat(timespec="seconds"),
            "n_frames": int(n),
            "n_valid": int(m["valid"].sum()),
            "checks": {c: int(m[c].sum()) for c in checks},
            "refs": {k: (None if v is None or (isinstance(v, float) and np.isnan(v))
                         else (float(v) if isinstance(v, (int, float, np.floating)) else v))
                     for k, v in refs.items()},
            "thresholds": {
                "KP_CONF": KP_CONF, "IMP_CONF": IMP_CONF,
                "BODY_LEN_MULT_LO": BODY_LEN_MULT_LO,
                "BODY_LEN_MULT_HI": BODY_LEN_MULT_HI,
                "INTERLEAVE_FRAC": INTERLEAVE_FRAC,
                "IMPLANT_DETACH_MULT": IMPLANT_DETACH_MULT,
                "MIN_KP": MIN_KP, "TELEPORT_PCTILE": TELEPORT_PCTILE,
            },
        }
        provenance[animal] = prov
        with open(os.path.join(OUTDIR, f"{animal}_validity.provenance.json"),
                  "w", encoding="utf-8") as fh:
            json.dump(prov, fh, indent=2)

        print(f"\n  input  {p}")
        print(f"  -> {out}\n")

        summary.append({
            "animal": animal, "frames": n,
            "valid": int(m["valid"].sum()),
            "pct_valid": round(100 * m["valid"].mean(), 1),
            **{c.split("_", 1)[1]: int(m[c].sum()) for c in checks},
        })

    with open(os.path.join(OUTDIR, "_provenance.json"), "w", encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=2)

    print("=" * 74)
    print("SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\nInputs used (all corrected pose, resolved by exact suffix):")
    for a in EXPECTED_ANIMALS:
        print(f"  {a:6s} guard_applied={provenance[a]['guard_applied']!s:5s} "
              f"{os.path.basename(provenance[a]['input_pose_path'])}")
    print(f"\nProvenance sidecars -> {OUTDIR}\\<animal>_validity.provenance.json")
    print("\nNothing written to any .h5. Masks are advisory until reviewed.")


if __name__ == "__main__":
    main()