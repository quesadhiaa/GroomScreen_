"""Orientation angles between the two animals. Pure computation, no I/O beyond
reading a pose file and, optionally, the SimBA feature matrix.

ORIENTATION, NOT GAZE. Whether a mouse is looking at something is not
recoverable from a top-down snout vector - murine eyes are lateral with a very
wide field. Head direction is a proxy at best, and the column names say so.

HEADING
    head_center = (left_ear + right_ear) / 2
    heading     = snout - head_center

Defined only when snout, left_ear and right_ear are all at or above the 0.6
likelihood threshold on that animal, AND |heading| >= 0.3 * d_ref (a shorter
vector is too short to carry a direction). No fallback, no substitution: a
centroid over a variable subset is a moving anatomical reference.

MEASURES (atan2 of cross and dot - numerically stable across the full range,
no arccos endpoint precision loss; signed, degrees, (-180, 180]):

    theta_toward_obs_to_dem   angle from the observer's heading to the line
                              from its head centre to the demonstrator's
                              body_center. ~0 = oriented at the demonstrator.
    theta_toward_dem_to_obs   the reciprocal, same construction.
    theta_mutual              angle between the two headings. ~0 = facing the
                              same way, ~±180 = facing each other or apart.

SIGN CONVENTION, in image coordinates where y increases DOWNWARD: positive
theta means the second vector lies CLOCKWISE from the first as displayed on
screen (the mathematical counter-clockwise of y-up coordinates flips).

UNDEFINED IS NaN AND NEVER IMPUTED. No interpolation, no forward-fill, no
zero. In-bout coverage for the mutual measure is 0.2%; any imputation scheme
manufactures the positive class outright. `undefined_reason` distinguishes
"not trackable" from "degenerate heading" from "never computed", with one
reason per frame in a fixed precedence:

    obs_kp_missing > obs_heading_degenerate > dem_kp_missing
    > dem_heading_degenerate > dem_center_missing > obs_center_missing
    > defined

`defined` means every emitted ANGLE measure is defined on that frame (audited:
reason == 'defined' if and only if no theta column is NaN, over all 36
reachable definedness states and over the full corpus). Per-measure
definedness is recoverable exactly from the NaN pattern and the two
*_heading_defined booleans. obs_center_missing was added by ruling
(2026-08-12) after 12 corpus frames proved reachable but unrepresentable - a
reason code blind to a reachable state is a silent one.

DISTANCES - THREE UNITS, EACH NAMED, because units is where the confusion
recurs (ruling 2026-08-12):

    dist_body_center_mm    the SimBA column
                           Euclidean_distance_body_center_1_body_center_2
                           (animal _1 is the observer). It is MILLIMETRES:
                           SimBA divides pixel distance by the registered
                           pixels-per-mm, 2.6 for every video in this project.
                           Verified on No108: recomputed_px / simba_column is
                           2.6000 at every percentile checked, and
                           recomputed_px / 2.6 matches the column to 2.3e-05.
                           Read from the feature matrix when one is supplied;
                           computed as px/ppm when only ppm is given; NaN
                           otherwise - never guessed.
    dist_body_center_px    recomputed from pose. Raw pixels.
    dist_body_center_dref  px divided by this video's canonical d_ref (median
                           implant-to-own-head distance at implant likelihood
                           > 0.8; 15.4-16.3 px per animal).

verify_distance_against_features() cross-checks the recomputation against the
SimBA column at the ppm relationship; two implementations of one quantity
drift. dist_snout_snout_px is recomputed from pose (SimBA's snout column is
also millimetres).

Distances follow SimBA's own convention and are NOT likelihood-gated: they are
computed from the coordinates as stored, like the feature matrix they mirror.
`undefined_reason` describes the ANGLE measures only.
"""

import numpy as np
import pandas as pd

KP_CONF = 0.6            # matches lab_config pose.keypoint_confidence
DEGENERATE_FRAC = 0.3    # of the video's canonical d_ref

REASONS = ["defined", "obs_kp_missing", "dem_kp_missing",
           "obs_heading_degenerate", "dem_heading_degenerate",
           "dem_center_missing", "obs_center_missing"]

FEAT_BC = "Euclidean_distance_body_center_1_body_center_2"
FEAT_SN = "Euclidean_distance_snout_1_snout_2"


def _xyl(pose, ind, bp):
    b = pose[ind][bp]
    return (b["x"].to_numpy(float), b["y"].to_numpy(float),
            b["likelihood"].to_numpy(float))


def _heading(pose, ind, dref):
    """Heading vector, its defined mask, and the two failure masks."""
    sx, sy, sp = _xyl(pose, ind, "snout")
    lx, ly, lp = _xyl(pose, ind, "left_ear")
    rx, ry, rp = _xyl(pose, ind, "right_ear")
    kp_ok = ((np.nan_to_num(sp) >= KP_CONF)
             & (np.nan_to_num(lp) >= KP_CONF)
             & (np.nan_to_num(rp) >= KP_CONF))
    hx = sx - (lx + rx) / 2.0
    hy = sy - (ly + ry) / 2.0
    degenerate = kp_ok & (np.hypot(hx, hy) < DEGENERATE_FRAC * dref)
    defined = kp_ok & ~degenerate
    hx = np.where(defined, hx, np.nan)
    hy = np.where(defined, hy, np.nan)
    mx, my = (lx + rx) / 2.0, (ly + ry) / 2.0
    return hx, hy, mx, my, defined, ~kp_ok, degenerate


def signed_angle_deg(ax, ay, bx, by):
    """Signed angle from (ax,ay) to (bx,by), degrees, (-180, 180].

    atan2(cross, dot). In image coordinates (y down), positive = b clockwise
    from a on screen. NaN in -> NaN out.
    """
    ang = np.degrees(np.arctan2(ax * by - ay * bx, ax * bx + ay * by))
    # atan2 returns [-180, 180]; fold exact -180 to +180 for the (-180, 180] contract
    return np.where(ang == -180.0, 180.0, ang)


METHODS = ("m1", "m2", "m3", "m4", "m5")


def _kp(pose, ind, bp, dref):
    x, y, l = _xyl(pose, ind, bp)
    return x, y, np.nan_to_num(l) >= KP_CONF


def _hierarchy(pose, ind, dref):
    """The fallback hierarchy, best first, one winning method per frame.

    m1  interaural_midpoint -> snout      (the original definition)
    m2  perpendicular to the interaural axis, direction disambiguated by
        body_center (away from the body). Both ears + body_center, no snout.
        Guards: inter-ear >= 0.3*d_ref (a collapsed ear pair has no stable
        perpendicular) AND |midpoint - body_center| >= 0.3*d_ref (a
        disambiguator at the origin cannot disambiguate).
    m3  body_center -> snout              BODY AXIS, not head direction
    m4  body_center -> head               body axis
    m5  body_center -> interaural_midpoint  body axis

    No rigid-template inference: placing a template requires the orientation
    being solved for. Returns heading (NaN where nothing is defined), the
    ray origin (interaural midpoint for m1/m2, body_center for m3-m5), the
    defined mask, and the winning method per frame ("" where none).
    Every consumer must carry the method - a mixed-method column whose method
    is not recoverable per frame is worse than a sparse single-method one.
    """
    sx, sy, s_ok = _kp(pose, ind, "snout", dref)
    lx, ly, l_ok = _kp(pose, ind, "left_ear", dref)
    rx, ry, r_ok = _kp(pose, ind, "right_ear", dref)
    hx_, hy_, h_ok = _kp(pose, ind, "head", dref)
    cx, cy, c_ok = _kp(pose, ind, "body_center", dref)
    mx, my = (lx + rx) / 2.0, (ly + ry) / 2.0
    ears = l_ok & r_ok
    g = DEGENERATE_FRAC * dref
    n = len(sx)

    cand = {}
    v = (sx - mx, sy - my)
    cand["m1"] = (v[0], v[1], mx, my,
                  s_ok & ears & (np.hypot(*v) >= g))
    ex, ey = rx - lx, ry - ly
    px_, py_ = -ey, ex
    away = px_ * (mx - cx) + py_ * (my - cy)
    sgn = np.sign(away)
    scale = np.hypot(ex, ey)
    with np.errstate(invalid="ignore", divide="ignore"):
        ux, uy = sgn * px_ / scale, sgn * py_ / scale
    m2v = (ux * scale / 2.0, uy * scale / 2.0)     # half inter-ear, real px
    cand["m2"] = (m2v[0], m2v[1], mx, my,
                  ears & c_ok & (scale >= g)
                  & (np.hypot(mx - cx, my - cy) >= g) & (away != 0))
    for name, tx, ty, t_ok in (("m3", sx, sy, s_ok), ("m4", hx_, hy_, h_ok),
                               ("m5", mx, my, ears)):
        v = (tx - cx, ty - cy)
        cand[name] = (v[0], v[1], cx, cy,
                      t_ok & c_ok & (np.hypot(*v) >= g))
    hx = np.full(n, np.nan); hy = np.full(n, np.nan)
    ox = np.full(n, np.nan); oy = np.full(n, np.nan)
    method = np.full(n, "", dtype=object)
    taken = np.zeros(n, bool)
    for m in METHODS:
        vx, vy, gx, gy, ok = cand[m]
        use = ok & ~taken
        hx[use] = vx[use]; hy[use] = vy[use]
        ox[use] = gx[use] if isinstance(gx, np.ndarray) else gx
        oy[use] = gy[use] if isinstance(gy, np.ndarray) else gy
        method[use] = m
        taken |= use
    return hx, hy, ox, oy, taken, method, cand


def compute(pose, dref, features=None, ppm=None, hierarchy=False):
    """Per-frame orientation table for one video.

    pose      the corrected-pose DataFrame (validity_mask.load) or a path to it
    dref      that video's canonical d_ref, pixels
    features  optional path to (or DataFrame of) the SimBA feature matrix;
              when given, dist_body_center_mm is read from it
    ppm       registered pixels-per-mm for this video, for
              dist_body_center_mm when no feature matrix is given
    hierarchy False (default) = the original m1-only definition, exactly as
              shipped. True = the fallback hierarchy m1..m5 per frame, with
              obs_heading_method / dem_heading_method columns added so the
              method is recoverable per frame - a mixed-method column whose
              method is not recoverable is worse than a sparse single-method
              one. Ray origins follow the method (interaural midpoint for
              m1/m2, body_center for m3-m5), and the line of sight for
              theta_toward starts at that origin. undefined_reason keeps its
              audited contract: 'defined' iff no theta is NaN; the diagnostic
              labels describe the FAILING side's keypoints when no method at
              all could produce a heading.
    """
    if isinstance(pose, str):
        from validity_mask import load as vm_load
        pose = vm_load(pose)
    if hierarchy:
        ohx, ohy, omx, omy, obs_def, obs_m, _ = _hierarchy(pose, "observer", dref)
        dhx, dhy, dmx, dmy, dem_def, dem_m, _ = _hierarchy(pose, "demonstrator", dref)
        # diagnostics for the reason column: what the PRIMARY definition sees
        _, _, _, _, _, obs_kp_bad, obs_dgn = _heading(pose, "observer", dref)
        _, _, _, _, _, dem_kp_bad, dem_dgn = _heading(pose, "demonstrator", dref)
    else:
        ohx, ohy, omx, omy, obs_def, obs_kp_bad, obs_dgn = _heading(pose, "observer", dref)
        dhx, dhy, dmx, dmy, dem_def, dem_kp_bad, dem_dgn = _heading(pose, "demonstrator", dref)
        obs_m = dem_m = None
    ocx, ocy, ocp = _xyl(pose, "observer", "body_center")
    dcx, dcy, dcp = _xyl(pose, "demonstrator", "body_center")
    obs_bc_ok = np.nan_to_num(ocp) >= KP_CONF
    dem_bc_ok = np.nan_to_num(dcp) >= KP_CONF
    n = len(ohx)

    # line of sight, from each animal's head centre to the other's body_center
    los_od_x = np.where(dem_bc_ok, dcx, np.nan) - omx
    los_od_y = np.where(dem_bc_ok, dcy, np.nan) - omy
    los_do_x = np.where(obs_bc_ok, ocx, np.nan) - dmx
    los_do_y = np.where(obs_bc_ok, ocy, np.nan) - dmy

    t_od = np.where(obs_def & dem_bc_ok,
                    signed_angle_deg(ohx, ohy, los_od_x, los_od_y), np.nan)
    t_do = np.where(dem_def & obs_bc_ok,
                    signed_angle_deg(dhx, dhy, los_do_x, los_do_y), np.nan)
    t_mu = np.where(obs_def & dem_def,
                    signed_angle_deg(ohx, ohy, dhx, dhy), np.nan)

    # one reason per frame, fixed precedence (docstring); 'defined' means every
    # measure is defined
    reason = np.full(n, "defined", dtype=object)
    all_def = obs_def & dem_def & dem_bc_ok & obs_bc_ok
    reason[~all_def & ~obs_bc_ok] = "obs_center_missing"
    reason[~all_def & ~dem_bc_ok] = "dem_center_missing"
    # heading-side labels apply only where that side's heading is genuinely
    # undefined - under the hierarchy a frame can fail m1 yet carry an m2-m5
    # heading, and labelling it by m1's failure would contradict the audited
    # contract (reason == 'defined' iff no theta is NaN)
    reason[~all_def & ~dem_def & dem_dgn] = "dem_heading_degenerate"
    reason[~all_def & ~dem_def & dem_kp_bad] = "dem_kp_missing"
    reason[~all_def & ~obs_def & obs_dgn] = "obs_heading_degenerate"
    reason[~all_def & ~obs_def & obs_kp_bad] = "obs_kp_missing"

    # pixels: always recomputed from pose. millimetres: the SimBA column when a
    # feature matrix is given, px/ppm when only ppm is given, NaN otherwise -
    # never guessed.
    dist_bc_px = np.hypot(ocx - dcx, ocy - dcy)
    osx, osy, _ = _xyl(pose, "observer", "snout")
    dsx, dsy, _ = _xyl(pose, "demonstrator", "snout")
    dist_sn_px = np.hypot(osx - dsx, osy - dsy)
    if features is not None:
        f = pd.read_csv(features, usecols=[FEAT_BC]) \
            if isinstance(features, str) else features
        dist_bc_mm = f[FEAT_BC].to_numpy(float)
        if len(dist_bc_mm) != n:
            raise ValueError(f"feature matrix has {len(dist_bc_mm)} rows, pose has {n}")
    elif ppm is not None:
        dist_bc_mm = dist_bc_px / float(ppm)
    else:
        dist_bc_mm = np.full(n, np.nan)

    out = pd.DataFrame({
        "frame": np.arange(n, dtype=int),
        "obs_heading_x": ohx, "obs_heading_y": ohy,
        "dem_heading_x": dhx, "dem_heading_y": dhy,
        "obs_heading_defined": obs_def, "dem_heading_defined": dem_def,
        "theta_toward_obs_to_dem": t_od,
        "theta_toward_dem_to_obs": t_do,
        "theta_mutual": t_mu,
        "abs_theta_toward_obs_to_dem": np.abs(t_od),
        "abs_theta_toward_dem_to_obs": np.abs(t_do),
        "abs_theta_mutual": np.abs(t_mu),
        "dist_body_center_mm": dist_bc_mm,
        "dist_body_center_px": dist_bc_px,
        "dist_body_center_dref": dist_bc_px / float(dref),
        "dist_snout_snout_px": dist_sn_px,
        "undefined_reason": reason,
    })
    if hierarchy:
        out.insert(7, "obs_heading_method", obs_m)
        out.insert(8, "dem_heading_method", dem_m)
    return out


def verify_distance_against_features(pose_path, features_path, ppm=2.6,
                                     atol=1e-4):
    """Recomputed pose distance (px / ppm) vs the SimBA MILLIMETRE column, one
    video. The SimBA column is pixel distance divided by the registered
    pixels-per-mm; this checks the two agree at that relationship. Two
    implementations of one quantity drift."""
    from validity_mask import load as vm_load
    pose = vm_load(pose_path)
    ocx, ocy, _ = _xyl(pose, "observer", "body_center")
    dcx, dcy, _ = _xyl(pose, "demonstrator", "body_center")
    osx, osy, _ = _xyl(pose, "observer", "snout")
    dsx, dsy, _ = _xyl(pose, "demonstrator", "snout")
    f = pd.read_csv(features_path, usecols=[FEAT_BC, FEAT_SN])
    d_bc = float(np.nanmax(np.abs(np.hypot(ocx - dcx, ocy - dcy) / ppm
                                  - f[FEAT_BC].to_numpy(float))))
    d_sn = float(np.nanmax(np.abs(np.hypot(osx - dsx, osy - dsy) / ppm
                                  - f[FEAT_SN].to_numpy(float))))
    return {"max_abs_diff_body_center_mm": d_bc, "max_abs_diff_snout_mm": d_sn,
            "ppm": ppm, "within_tolerance": bool(d_bc <= atol and d_sn <= atol),
            "atol": atol}
