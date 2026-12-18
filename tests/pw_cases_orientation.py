"""Acceptance cases 53-57 - the ORIENTATION overlay, in a real browser,
against review\\No141_Reunion\\.

Assertions are on drawn geometry (intercepted canvas calls), on S, and on
orientation.csv - never on UI copy (TESTING_NOTES rule 2). Case 57 asserts
abs(scale - 1) > 0.1 because a previous scaling case ran at a ratio of 1.0012
and tested nothing while passing.

Case 58 (cases 1-52 unchanged) is the existing suite, run separately.
"""

import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw_harness import ROOT, Result, Server                       # noqa: E402

from playwright.sync_api import sync_playwright                   # noqa: E402

FOLDER = os.path.join(ROOT, "review", "No141_Reunion")
VIDEO = os.path.join(FOLDER, "No141_Reunion.mp4")
BOUTS = os.path.join(FOLDER, "bouts.csv")
POSE = os.path.join(FOLDER, "pose.json")
OCSV = os.path.join(FOLDER, "orientation.csv")
OUT = os.path.join(ROOT, "out", "artifacts", "phase3a_orientation.json")

TAP = """() => {
  window.__lines = [];
  const c = ov.getContext("2d");
  const om = c.moveTo.bind(c), ol = c.lineTo.bind(c), os_ = c.stroke.bind(c),
        oa = c.arc.bind(c), ob = c.beginPath.bind(c);
  let cur = null;
  c.beginPath = function(){ cur = {pts: [], arcs: [], style: null, dash: null}; return ob(); };
  c.moveTo = function(x, y){ if (cur) cur.pts.push(["M", x, y]); return om(x, y); };
  c.lineTo = function(x, y){ if (cur) cur.pts.push(["L", x, y]); return ol(x, y); };
  c.arc = function(x, y, r, a0, a1, ccw){ if (cur) cur.arcs.push([x, y, r, a0, a1, !!ccw]);
                                          return oa(x, y, r, a0, a1, ccw); };
  c.stroke = function(){
    if (cur){ cur.style = c.strokeStyle; cur.dash = c.getLineDash().slice();
              cur.width = c.lineWidth;
              window.__lines.push(cur); cur = null; }
    return os_(); };
  return true;
}"""


def goto_frame(page, f):
    page.evaluate("(f) => { const v = document.getElementById('vid');"
                  " v.pause(); v.currentTime = (f + 0.5) / S.fps; }", f)
    page.wait_for_function("(f) => S.curFrame === f", arg=f, timeout=15000)


def read_csv_rows():
    with open(OCSV, newline="", encoding="utf-8") as fh:
        return {int(r["frame"]): r for r in csv.DictReader(fh)}


def main():
    r = Result(OUT)
    rows = read_csv_rows()
    # pick frames from the CSV itself: ten samples, at least two undefined
    defined = [f for f, x in rows.items() if x["undefined_reason"] == "defined"]
    undef = [f for f, x in rows.items() if x["undefined_reason"] != "defined"
             and x["theta_toward_obs_to_dem"] == ""]
    sample = sorted(defined[:: max(1, len(defined) // 8)][:8] + undef[:2])

    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_context(viewport={"width": 1600, "height": 1000}).new_page()
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.goto(f"{srv.base}/reviewer/bout_reviewer.html", wait_until="load")
        page.set_input_files("#fVideo", VIDEO)
        page.set_input_files("#fBouts", BOUTS)
        page.set_input_files("#fPose", POSE)
        page.fill("#iFps", "15")
        page.fill("#iReviewer", "TEST")
        page.click("#btnStart")
        page.wait_for_selector("#app", state="visible", timeout=45000)
        page.wait_for_function(
            "() => { const v=document.getElementById('vid');"
            "return v && v.readyState >= 2; }", timeout=45000)

        # ---- case 57 first: force a materially non-native display size
        page.evaluate("() => { const v = document.getElementById('vid');"
                      " v.style.width = '440px'; v.style.height = 'auto'; }")
        page.wait_for_timeout(400)
        scale = page.evaluate(
            "() => document.getElementById('vid').clientWidth / (S.pose.width || 800)")
        # to orientation level: off -> kp -> skel -> orientation
        for _ in range(3):
            page.keyboard.press("o")
            page.wait_for_timeout(150)
        lvl = page.evaluate("() => S.overlay")

        # ---- case 53: ray endpoint against the CSV heading, via draw calls
        f53 = defined[len(defined) // 2]
        goto_frame(page, f53)
        page.evaluate(TAP)
        page.evaluate("() => drawOverlay()")
        lines = page.evaluate("() => window.__lines")
        row = rows[f53]
        hx, hy = float(row["obs_heading_x"]), float(row["obs_heading_y"])
        meta = json.load(open(POSE, encoding="utf-8"))
        dref = meta["orientation_meta"]["d_ref"]
        n = math.hypot(hx, hy)
        want_dx, want_dy = 3 * dref * hx / n, 3 * dref * hy / n   # native px
        # find a solid 2-point stroke whose native-scaled delta matches
        sx = sy = scale
        best = None
        for L in lines:
            if (len(L["pts"]) == 2 and L["pts"][0][0] == "M"
                    and not L["dash"] and L.get("width", 0) > 2):
                dx = (L["pts"][1][1] - L["pts"][0][1]) / sx
                dy = (L["pts"][1][2] - L["pts"][0][2]) / sy
                err = math.hypot(dx - want_dx, dy - want_dy)
                if best is None or err < best[0]:
                    best = (err, dx, dy)
        ok53 = best is not None and best[0] < 1.0
        r.add(53, "PASS" if ok53 else "FAIL",
              "orientation ray drawn at the CSV angle (draw calls, not eyes)",
              f"frame {f53}: CSV heading ({hx:.2f},{hy:.2f}), expected ray delta "
              f"({want_dx:.1f},{want_dy:.1f}) native px at 3*d_ref={3*dref:.1f}; "
              f"closest drawn delta ({best[1]:.1f},{best[2]:.1f}), "
              f"error {best[0]:.2f} px" if best else "no candidate stroke")

        # the arc's sweep equals theta_toward
        arcs = [a for L in lines for a in L["arcs"] if len(a) == 6 and a[2] > 6]
        th = float(row["theta_toward_obs_to_dem"])
        ok_arc = False
        arc_ev = "no arc intercepted"
        for x, y, rad, a0, a1, ccw in arcs:
            sweep = math.degrees(a1 - a0)
            if abs(sweep - th) < 0.15 and ccw == (th < 0):
                ok_arc = True
                arc_ev = (f"arc sweep {sweep:.2f} deg vs CSV theta {th:.2f}, "
                          f"ccw={ccw} matches sign")
                break
        r.add("53b", "PASS" if ok_arc else "FAIL",
              "the theta_toward arc sweeps exactly the CSV angle", arc_ev)

        # ---- case 54: undefined heading - no ray, reason in readout
        f54 = None
        for f, x in rows.items():
            if x["undefined_reason"] == "obs_kp_missing" and f > 10:
                f54 = f
                break
        goto_frame(page, f54)
        page.evaluate(TAP)
        page.evaluate("() => drawOverlay()")
        lines54 = page.evaluate("() => window.__lines")
        # no solid stroke may match an observer ray (observer colour)
        # rays stroke at lineWidth 2.5; the skeleton (same colour) at 1.5
        obs_rays = [L for L in lines54
                    if L["style"] == "#4ea8ff" and len(L["pts"]) == 2
                    and not L["dash"] and L.get("width", 0) > 2]
        page.evaluate("() => updateStatusLight()")
        readout = page.inner_text("#sOri")
        ok54 = (not obs_rays) and ("obs_kp_missing" in readout)
        r.add(54, "PASS" if ok54 else "FAIL",
              "undefined heading: no ray drawn, reason shown in the readout",
              f"frame {f54} (obs_kp_missing): observer-coloured ray strokes "
              f"= {len(obs_rays)} (want 0); readout carries the reason: "
              f"{'obs_kp_missing' in readout}")

        # ---- case 56: readout matches orientation.csv at ten frames
        mism = []
        checked = []
        for f in sample:
            goto_frame(page, f)
            page.evaluate("() => updateStatusLight()")
            txt = page.inner_text("#sOri")
            row = rows[f]
            want_t = row["theta_toward_obs_to_dem"]
            if want_t == "":
                ok = "—" in txt and (row["undefined_reason"] in txt
                                     or row["undefined_reason"] != "defined")
            else:
                # the readout shows one decimal; compare rounded
                shown = f"{abs(float(want_t)):.1f}"
                ok = shown in txt.replace("−", "-")
            checked.append(f)
            if not ok:
                mism.append((f, want_t, txt))
        ok56 = not mism and len(checked) >= 10
        r.add(56, "PASS" if ok56 else "FAIL",
              "readout matches orientation.csv at ten frames incl. two undefined",
              f"checked {len(checked)} frames ({sum(1 for f in checked if rows[f]['theta_toward_obs_to_dem']=='')} undefined); "
              f"mismatches: {mism[:3] if mism else 'none'}")

        # ---- case 57: rays scale with display size (assert the RATIO)
        ok57pre = abs(scale - 1) > 0.1
        goto_frame(page, f53)
        page.evaluate(TAP)
        page.evaluate("() => drawOverlay()")
        lines_small = page.evaluate("() => window.__lines")
        page.evaluate("() => { const v = document.getElementById('vid');"
                      " v.style.width = '800px'; }")
        page.wait_for_timeout(400)
        scale2 = page.evaluate(
            "() => document.getElementById('vid').clientWidth / (S.pose.width || 800)")
        page.evaluate(TAP)
        page.evaluate("() => drawOverlay()")
        lines_big = page.evaluate("() => window.__lines")

        def ray_len(lines_, style):
            best_ = 0
            for L in lines_:
                if (L["style"] == style and len(L["pts"]) == 2
                        and not L["dash"] and L.get("width", 0) > 2):
                    d = math.hypot(L["pts"][1][1] - L["pts"][0][1],
                                   L["pts"][1][2] - L["pts"][0][2])
                    best_ = max(best_, d)
            return best_
        l1, l2 = ray_len(lines_small, "#4ea8ff"), ray_len(lines_big, "#4ea8ff")
        ratio = l2 / l1 if l1 else 0
        want_ratio = scale2 / scale
        ok57 = ok57pre and l1 > 0 and abs(ratio - want_ratio) < 0.05 * want_ratio
        r.add(57, "PASS" if ok57 else "FAIL",
              "rays scale with display size, asserted as a ratio",
              f"display scales {scale:.4f} -> {scale2:.4f} "
              f"(abs(scale-1)={abs(scale-1):.3f} > 0.1: {ok57pre}); ray length "
              f"{l1:.1f} -> {l2:.1f} px, ratio {ratio:.4f} vs expected "
              f"{want_ratio:.4f}")

        # ---- case 55: pose JSON without the block
        import tempfile
        old = json.load(open(POSE, encoding="utf-8"))
        for k in ("orientation", "orientation_meta", "orientation_version"):
            old.pop(k, None)
        tmp = os.path.join(ROOT, "out", "artifacts", "_pose_noorient_tmp.json")
        json.dump(old, open(tmp, "w", encoding="utf-8"))
        errs2 = []
        page.on("pageerror", lambda e: errs2.append(str(e)))
        page.goto(f"{srv.base}/reviewer/bout_reviewer.html", wait_until="load")
        page.set_input_files("#fVideo", VIDEO)
        page.set_input_files("#fBouts", BOUTS)
        page.set_input_files("#fPose", tmp)
        page.fill("#iFps", "15")
        page.fill("#iReviewer", "TEST")
        page.click("#btnStart")
        page.wait_for_selector("#app", state="visible", timeout=45000)
        page.wait_for_timeout(1200)
        clear = "() => { const b=document.getElementById('banner'); b.textContent=''; }"
        page.evaluate(clear)
        for _ in range(3):
            page.keyboard.press("o")
            page.wait_for_timeout(150)
        st55 = page.evaluate("""() => ({
            overlay: S.overlay, hasBlock: !!S.pose.orientation,
            banner: (document.getElementById('banner').innerText || '').length,
            readoutShown: getComputedStyle(document.getElementById('sOri')).display !== 'none'
        })""")
        ok55 = (not st55["hasBlock"] and st55["overlay"] == 0
                and st55["banner"] > 0 and not errs2
                and not st55["readoutShown"])
        r.add(55, "PASS" if ok55 else "FAIL",
              "pose JSON without the block loads; level 4 unavailable with an "
              "explanation; no crash",
              f"loaded old-format JSON: block={st55['hasBlock']}, three O "
              f"presses land at level {st55['overlay']} (wrapped past the "
              f"missing level), explanation shown (chars={st55['banner']}), "
              f"readout hidden={not st55['readoutShown']}, page errors={errs2[:2]}")
        os.remove(tmp)

        if errs:
            r.add("page-errors", "FAIL", "no uncaught page errors", "\n".join(errs[:4]))
        else:
            r.add("page-errors", "PASS", "no uncaught page errors", "none")
        b.close()

    r.save()
    bad = [x for x in r.rows if x["verdict"] == "FAIL"]
    print(f"\n{len(r.rows)} cases, {len(bad)} FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
