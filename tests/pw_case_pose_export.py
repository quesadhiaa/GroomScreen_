"""Acceptance case 23, against a real exported pose JSON.

Case 23 is "overlay lands on the animal at a display size other than the native
800x448". pw_cases_pose.py already covers it with a synthetic fixture; this runs
it against the file run_pipeline.py now actually emits, on No141, so a structural
mistake in the exporter cannot hide behind a hand-made fixture.

Checks:
  the JSON loads and the tool does not warn about it
  the overlay paints at a display width deliberately != 800
  painted points sit inside the video rect and scale with it
  the implant ring is drawn (bodyparts.indexOf("implant") resolved)
  skeleton edges draw at overlay level 2
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pw_harness lives beside this file
from pw_harness import ROOT, Server, start_session                # noqa: E402

from playwright.sync_api import sync_playwright                   # noqa: E402

NR = os.path.join(ROOT, "archive", "newrig")
VIDEO = os.path.join(NR, "transformed", "D_full", "No141_Reunion_v3est.mp4")
BOUTS = os.path.join(NR, "reports", "bouts_No141_Reunion_frac0.25.csv")
POSE = os.path.join(ROOT, "data", "pose_json", "pose_No141_Reunion.json")
OUT = os.path.join(ROOT, "pw_case_pose_export.txt")

# deliberately not 800x448, and not a clean multiple of it
DISPLAY_W = 1123

PROBE = """() => {
  const v = document.getElementById('vid'), o = document.getElementById('ov');
  const vr = v.getBoundingClientRect(), orr = o.getBoundingClientRect();
  return {
    vidW: v.clientWidth, vidH: v.clientHeight,
    ovW: o.width, ovH: o.height,
    vidRect: [vr.x, vr.y, vr.width, vr.height],
    ovRect: [orr.x, orr.y, orr.width, orr.height],
    poseLoaded: !!(typeof S !== 'undefined' && S.pose),
    nBodyparts: (typeof S !== 'undefined' && S.pose) ? S.pose.bodyparts.length : -1,
    nSkeleton: (typeof S !== 'undefined' && S.pose) ? S.pose.skeleton.length : -1,
    poseW: (typeof S !== 'undefined' && S.pose) ? S.pose.width : -1,
    poseH: (typeof S !== 'undefined' && S.pose) ? S.pose.height : -1,
    overlay: (typeof S !== 'undefined') ? S.overlay : -1,
    curFrame: (typeof S !== 'undefined') ? S.curFrame : -1
  };
}"""

# intercept canvas draw calls to measure what was drawn, not pixels
TAP = """() => {
  const o = document.getElementById('ov');
  const c = o.getContext('2d');
  window.__calls = [];
  ['arc','moveTo','lineTo'].forEach(fn => {
    const orig = c[fn].bind(c);
    c[fn] = function(...a){ window.__calls.push({op:fn, a:a.slice(0,4)}); return orig(...a); };
  });
  const os = c.stroke.bind(c);
  c.stroke = function(){ window.__calls.push({op:'stroke', a:[]}); return os(); };
  return true;
}"""


def main():
    res, fails = {}, []
    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_context(viewport={"width": DISPLAY_W + 480,
                                       "height": 900}).new_page()
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        err = start_session(page, srv.base, mode="review", video=VIDEO,
                            bouts=BOUTS, pose=POSE, fps=15, reviewer="TEST")
        if err:
            print("setup refused:", err)
            return 2
        warn = page.inner_text("#setupWarn") + page.inner_text("#banner")
        page.wait_for_timeout(1200)
        # Force a materially non-native display size. Widening the viewport
        # alone left the video at 801px - scale 1.0012 - which passes the letter
        # of case 23 while testing nothing. Pin the element instead, so the
        # overlay has to scale by ~0.55x and a missing sx/sy would be obvious.
        page.evaluate("""() => {
            const v = document.getElementById('vid');
            v.style.width = '440px'; v.style.height = 'auto';
        }""")
        page.wait_for_timeout(500)
        page.evaluate(TAP)
        page.keyboard.press("o")          # overlay level 1
        page.wait_for_timeout(400)
        s1 = page.evaluate(PROBE)
        c1 = page.evaluate("() => window.__calls.slice()")
        page.evaluate("() => { window.__calls = []; }")
        page.keyboard.press("o")          # overlay level 2 - skeleton
        page.wait_for_timeout(400)
        s2 = page.evaluate(PROBE)
        c2 = page.evaluate("() => window.__calls.slice()")
        b.close()

    doc = json.load(open(POSE, encoding="utf-8"))
    res["json"] = dict(bodyparts=len(doc["bodyparts"]),
                       skeleton=len(doc["skeleton"]),
                       frames=len(doc["frames"]),
                       width=doc["width"], height=doc["height"],
                       pose_sha256=doc["_source"]["pose_sha256"])

    arcs1 = [c for c in c1 if c["op"] == "arc"]
    arcs2 = [c for c in c2 if c["op"] == "arc"]
    lines2 = [c for c in c2 if c["op"] == "lineTo"]

    if not s1["poseLoaded"]:
        fails.append("pose JSON did not load")
    if "Pose JSON" in warn:
        fails.append(f"tool warned about the pose JSON: {warn.strip()[:200]}")
    if s1["poseW"] != 800 or s1["poseH"] != 448:
        fails.append(f"native size wrong: {s1['poseW']}x{s1['poseH']}")
    if s1["nBodyparts"] != 11:
        fails.append(f"bodyparts {s1['nBodyparts']} != 11")
    if s1["nSkeleton"] != 8:
        fails.append(f"skeleton {s1['nSkeleton']} != 8")
    if abs(s1["vidW"] - 800) < 40:
        fails.append(f"display width {s1['vidW']} is ~native; case 23 needs a "
                     f"materially different size or it tests nothing")
    if s1["ovW"] != s1["vidW"] or s1["ovH"] != s1["vidH"]:
        fails.append(f"overlay canvas {s1['ovW']}x{s1['ovH']} != video "
                     f"{s1['vidW']}x{s1['vidH']}")
    if not arcs1:
        fails.append("overlay level 1 painted no points")
    if not lines2:
        fails.append("overlay level 2 drew no skeleton edges")

    # every painted point must sit inside the canvas, i.e. scaled not clipped
    sx = s1["vidW"] / 800.0
    out_of_bounds = [a for a in arcs1
                     if not (-2 <= a["a"][0] <= s1["vidW"] + 2
                             and -2 <= a["a"][1] <= s1["vidH"] + 2)]
    if out_of_bounds:
        fails.append(f"{len(out_of_bounds)} painted points outside the canvas "
                     f"- scaling wrong at {s1['vidW']}px")
    rings = [a for a in arcs1 if abs(a["a"][2] - 9) < 0.01]
    if not rings:
        fails.append("no implant ring drawn (radius 9)")

    res["display"] = dict(vid=[s1["vidW"], s1["vidH"]],
                          scale_x=round(sx, 4),
                          arcs_lvl1=len(arcs1), arcs_lvl2=len(arcs2),
                          skeleton_lines_lvl2=len(lines2),
                          implant_rings=len(rings),
                          out_of_bounds=len(out_of_bounds))
    res["page_errors"] = errs
    if errs:
        fails.append(f"page errors: {errs[:2]}")

    verdict = "FAIL" if fails else "PASS"
    lines = [f"[23] {verdict}  overlay from the EXPORTED pose json at "
             f"{s1['vidW']}x{s1['vidH']} (native 800x448)",
             json.dumps(res, indent=2)]
    lines += ["  - " + f for f in fails]
    txt = "\n".join(lines)
    open(OUT, "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
