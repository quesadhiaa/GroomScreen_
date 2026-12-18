"""Unit tests for src/orientation.py - hand-computed expected values.

Covers the spec's list: sign convention at the four cardinal angles (stated
against image coordinates, y down), the degenerate-heading guard, keypoint
dropout with the right reason, mutual symmetry under animal swap, and
theta_toward at directly-ahead / directly-behind.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import orientation as ori                                          # noqa: E402

BPS = ["snout", "left_ear", "right_ear", "head", "body_center"]
DREF = 16.0          # a representative canonical d_ref; guard = 4.8 px
R = []


def T(name, ok, evidence):
    R.append((name, bool(ok), evidence))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"        {evidence}")


def make_pose(obs, dem):
    """Synthetic one-frame pose. obs/dem: {bodypart: (x, y, likelihood)}."""
    cols = pd.MultiIndex.from_product(
        [["observer", "demonstrator"], BPS, ["x", "y", "likelihood"]])
    d = pd.DataFrame(np.zeros((1, len(cols))), columns=cols)
    for ind, spec in (("observer", obs), ("demonstrator", dem)):
        for bp, (x, y, p) in spec.items():
            d[(ind, bp, "x")] = float(x)
            d[(ind, bp, "y")] = float(y)
            d[(ind, bp, "likelihood")] = float(p)
    return d


def animal(cx, cy, hx, hy, p=0.99):
    """An animal at body_center (cx,cy) whose heading is the unit-ish vector
    (hx,hy) scaled to 20 px: ears straddle the head centre, snout ahead."""
    hx, hy = np.array([hx, hy]) / np.hypot(hx, hy)
    mx, my = cx + 10 * hx, cy + 10 * hy            # head centre
    px, py = -hy, hx                                # perpendicular
    return {
        "snout": (mx + 20 * hx, my + 20 * hy, p),
        "left_ear": (mx + 8 * px, my + 8 * py, p),
        "right_ear": (mx - 8 * px, my - 8 * py, p),
        "head": (mx, my, p),
        "body_center": (cx, cy, p),
    }


def row(pose):
    return ori.compute(pose, DREF).iloc[0]


# ---- sign convention at the cardinals. Image coordinates, y DOWN: positive
# theta = second vector clockwise from the first as displayed on screen.
base = row(make_pose(animal(100, 100, 1, 0), animal(200, 100, 1, 0)))
T("dem directly ahead -> theta_toward ~ 0",
  abs(base["theta_toward_obs_to_dem"]) < 1e-9,
  f"got {base['theta_toward_obs_to_dem']}")

behind = row(make_pose(animal(100, 100, -1, 0), animal(200, 100, 1, 0)))
T("dem directly behind -> |theta_toward| ~ 180",
  abs(abs(behind["theta_toward_obs_to_dem"]) - 180) < 1e-6,
  f"got {behind['theta_toward_obs_to_dem']}")

# dem below on screen (y+), observer heading east: line of sight is clockwise
# from heading on screen -> positive 90
# the line of sight originates at the observer's HEAD CENTRE (here 110,100),
# so the demonstrator sits at x=110 for a vertical line of sight
below = row(make_pose(animal(100, 100, 1, 0), animal(110, 200, 1, 0)))
T("dem below on screen -> theta_toward = +90 (clockwise positive)",
  abs(below["theta_toward_obs_to_dem"] - 90) < 1e-6,
  f"got {below['theta_toward_obs_to_dem']}")

above = row(make_pose(animal(100, 100, 1, 0), animal(110, 20, 1, 0)))
T("dem above on screen -> theta_toward = -90",
  abs(above["theta_toward_obs_to_dem"] + 90) < 1e-6,
  f"got {above['theta_toward_obs_to_dem']}")

# ---- mutual at the cardinals
for hx, hy, want in ((1, 0, 0.0), (0, 1, 90.0), (-1, 0, 180.0), (0, -1, -90.0)):
    r = row(make_pose(animal(100, 100, 1, 0), animal(200, 200, hx, hy)))
    got = r["theta_mutual"]
    ok = abs(got - want) < 1e-6 or (want == 180.0 and abs(abs(got) - 180) < 1e-6)
    T(f"mutual: obs east, dem ({hx},{hy}) -> {want}", ok, f"got {got}")

# the (-180, 180] contract: exact opposition must read +180, never -180
opp = row(make_pose(animal(100, 100, 1, 0), animal(200, 200, -1, 0)))
T("exact opposition reads +180 (contract half-open interval)",
  opp["theta_mutual"] == 180.0, f"got {opp['theta_mutual']}")

# ---- mutual antisymmetry under swapping the animals
a, b = animal(100, 100, 1, 0), animal(200, 200, 0.5, 0.7)
r1 = row(make_pose(a, b))
r2 = row(make_pose(b, a))
T("theta_mutual antisymmetric under animal swap",
  abs(r1["theta_mutual"] + r2["theta_mutual"]) < 1e-9,
  f"{r1['theta_mutual']} vs {r2['theta_mutual']}")

# ---- degenerate guard: heading shorter than 0.3 * d_ref
tiny = animal(100, 100, 1, 0)
mx, my = 110, 100
tiny["snout"] = (mx + 0.2 * DREF, my, 0.99)        # 3.2 px < 4.8 px guard
r = row(make_pose(tiny, animal(200, 100, 1, 0)))
T("degenerate heading -> theta NaN, defined False, right reason",
  np.isnan(r["theta_toward_obs_to_dem"]) and not r["obs_heading_defined"]
  and r["undefined_reason"] == "obs_heading_degenerate",
  f"defined={r['obs_heading_defined']} reason={r['undefined_reason']}")

# ---- keypoint below threshold -> undefined with the right reason
drop = animal(100, 100, 1, 0)
drop["left_ear"] = (drop["left_ear"][0], drop["left_ear"][1], 0.4)
r = row(make_pose(drop, animal(200, 100, 1, 0)))
T("obs ear at 0.4 -> obs_kp_missing, heading NaN",
  np.isnan(r["obs_heading_x"]) and r["undefined_reason"] == "obs_kp_missing",
  f"reason={r['undefined_reason']}")

r = row(make_pose(animal(100, 100, 1, 0),
                  {**animal(200, 100, 1, 0), "snout": (230, 100, 0.1)}))
T("dem snout at 0.1 -> dem_kp_missing, mutual NaN, toward obs->dem STILL defined",
  np.isnan(r["theta_mutual"]) and r["undefined_reason"] == "dem_kp_missing"
  and not np.isnan(r["theta_toward_obs_to_dem"]),
  f"reason={r['undefined_reason']} toward={r['theta_toward_obs_to_dem']}")

dc = animal(200, 100, 1, 0)
dc["body_center"] = (200, 100, 0.2)
r = row(make_pose(animal(100, 100, 1, 0), dc))
T("dem body_center at 0.2 -> dem_center_missing, toward NaN, mutual defined",
  np.isnan(r["theta_toward_obs_to_dem"]) and not np.isnan(r["theta_mutual"])
  and r["undefined_reason"] == "dem_center_missing",
  f"reason={r['undefined_reason']}")

# ---- abs columns and NaN propagation
r = row(make_pose(animal(100, 100, 1, 0), animal(110, 20, 1, 0)))
T("abs_theta is |theta|", r["abs_theta_toward_obs_to_dem"] == 90.0,
  f"got {r['abs_theta_toward_obs_to_dem']}")

# ---- distances: recomputed path, units in the name
r = row(make_pose(animal(100, 100, 1, 0), animal(160, 180, 1, 0)))
want = float(np.hypot(60, 80))
T("dist_body_center_px from pose", abs(r["dist_body_center_px"] - want) < 1e-9,
  f"got {r['dist_body_center_px']} want {want}")
T("dist_body_center_dref = px / d_ref",
  abs(r["dist_body_center_dref"] - want / DREF) < 1e-12,
  f"got {r['dist_body_center_dref']}")

# ---- ENUM AUDIT (ruling 2026-08-12): over every reachable definedness
# state - obs heading (kp_missing / degenerate / ok) x dem heading x obs
# body_center (ok / missing) x dem body_center = 36 combinations - the reason
# must read 'defined' if and only if no theta column is NaN. A reason code
# blind to a reachable state is a silent one.
def with_state(hstate, bc_ok, cx, cy, hx, hy):
    aa = animal(cx, cy, hx, hy)
    if hstate == "kp":
        aa["snout"] = (aa["snout"][0], aa["snout"][1], 0.3)
    elif hstate == "degen":
        mx, my = aa["head"][0], aa["head"][1]
        aa["snout"] = (mx + 0.1 * DREF, my, 0.99)
    if not bc_ok:
        aa["body_center"] = (cx, cy, 0.2)
    return aa

audit_bad = []
for oh in ("kp", "degen", "ok"):
    for dh in ("kp", "degen", "ok"):
        for obc in (True, False):
            for dbc in (True, False):
                r = row(make_pose(with_state(oh, obc, 100, 100, 1, 0),
                                  with_state(dh, dbc, 200, 180, -1, 0.2)))
                any_nan = any(np.isnan(r[c]) for c in
                              ("theta_toward_obs_to_dem",
                               "theta_toward_dem_to_obs", "theta_mutual"))
                ok = (r["undefined_reason"] == "defined") == (not any_nan)
                if not ok:
                    audit_bad.append((oh, dh, obc, dbc, r["undefined_reason"],
                                      any_nan))
T("enum audit: reason=='defined' iff no theta NaN, all 36 states",
  not audit_bad, str(audit_bad[:4]))

# ---- HIERARCHY MODE (2026-08-13). Default-mode tests above are untouched;
# these exercise compute(..., hierarchy=True).
def hrow(pose):
    return ori.compute(pose, DREF, hierarchy=True).iloc[0]

r = hrow(make_pose(animal(100, 100, 1, 0), animal(200, 100, 1, 0)))
T("hierarchy: snout present -> m1 wins, theta unchanged",
  r["obs_heading_method"] == "m1" and abs(r["theta_toward_obs_to_dem"]) < 1e-9,
  f"method={r['obs_heading_method']} theta={r['theta_toward_obs_to_dem']}")

nosnout = animal(100, 100, 1, 0)
nosnout["snout"] = (nosnout["snout"][0], nosnout["snout"][1], 0.2)
r = hrow(make_pose(nosnout, animal(200, 100, 1, 0)))
T("hierarchy: snout dropped -> m2 rescues, direction matches m1 within 1e-6 deg",
  r["obs_heading_method"] == "m2" and abs(r["theta_toward_obs_to_dem"]) < 1e-6
  and r["obs_heading_defined"],
  f"method={r['obs_heading_method']} theta={r['theta_toward_obs_to_dem']}")

# m2 disambiguation: the heading must point AWAY from body_center
r = hrow(make_pose(nosnout, animal(100, 220, 1, 0)))
T("hierarchy: m2 points away from the body (dem below -> +90)",
  abs(r["theta_toward_obs_to_dem"] - 90) < 5,
  f"theta={r['theta_toward_obs_to_dem']}")

headloss = animal(100, 100, 1, 0)
for bp in ("snout", "left_ear", "right_ear"):
    headloss[bp] = (headloss[bp][0], headloss[bp][1], 0.2)
r = hrow(make_pose(headloss, animal(200, 100, 1, 0)))
T("hierarchy: full head loss -> m4 (body_center -> head), method recorded",
  r["obs_heading_method"] == "m4" and r["obs_heading_defined"],
  f"method={r['obs_heading_method']} defined={r['obs_heading_defined']}")

allloss = dict(headloss)
allloss["head"] = (allloss["head"][0], allloss["head"][1], 0.2)
r = hrow(make_pose(allloss, animal(200, 100, 1, 0)))
T("hierarchy: everything above body_center lost -> undefined, method empty",
  not r["obs_heading_defined"] and r["obs_heading_method"] == ""
  and r["undefined_reason"] == "obs_kp_missing",
  f"method={r['obs_heading_method']!r} reason={r['undefined_reason']}")

# the audited contract holds in hierarchy mode across all 36 states
audit_bad_h = []
for oh in ("kp", "degen", "ok"):
    for dh in ("kp", "degen", "ok"):
        for obc in (True, False):
            for dbc in (True, False):
                r = hrow(make_pose(with_state(oh, obc, 100, 100, 1, 0),
                                   with_state(dh, dbc, 200, 180, -1, 0.2)))
                any_nan = any(np.isnan(r[c]) for c in
                              ("theta_toward_obs_to_dem",
                               "theta_toward_dem_to_obs", "theta_mutual"))
                if (r["undefined_reason"] == "defined") != (not any_nan):
                    audit_bad_h.append((oh, dh, obc, dbc,
                                        r["undefined_reason"], any_nan))
T("hierarchy: enum audit holds over all 36 states",
  not audit_bad_h, str(audit_bad_h[:4]))

fails = [n for n, ok, _ in R if not ok]
print(f"\n{len(R) - len(fails)}/{len(R)} passed")
sys.exit(1 if fails else 0)
