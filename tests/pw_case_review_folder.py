"""Verify review/No141_Reunion/ end to end in a browser.

The check that matters is decode, not metadata. A video can fire loadedmetadata,
report a duration and seek without error while painting nothing, and every
readyState assertion passes on a black rectangle. So this draws the video into a
canvas and measures the pixels.

Two arms:
  view copy  review/No141_Reunion/No141_Reunion.mp4
  master     the lossless High 4:4:4 Predictive transform master

The master arm was written as a control expecting it not to decode. It decoded.
That falsified the premise the review folder was built on and is recorded in
H264_444_DECODE_PROBE.md and review_folder.py; the master arm now asserts the
measured behaviour - both decode - so this test fails if either stops working.
The comparison is still worth running: the two arms must show the same frame,
which is what makes the view copy a faithful copy rather than merely a video.

Also acceptance case 23: the overlay is checked at a display size deliberately
far from native, because an overlay that assumes 800x448 passes at 1.0x and
silently misregisters everywhere else.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pw_harness lives beside this file
from pw_harness import ROOT, Server, start_session               # noqa: E402

from playwright.sync_api import sync_playwright                  # noqa: E402

NR = os.path.join(ROOT, "archive", "newrig")
FOLDER = os.path.join(ROOT, "review", "No141_Reunion")
VIEW = os.path.join(FOLDER, "No141_Reunion.mp4")
BOUTS = os.path.join(FOLDER, "bouts.csv")
POSE = os.path.join(FOLDER, "pose.json")
MASTER = os.path.join(NR, "transformed", "D_full", "No141_Reunion_v3est.mp4")
OUT = os.path.join(ROOT, "pw_case_review_folder.txt")

# Draw the <video> into a canvas and measure. A black/undecoded frame gives
# stdev 0 and a single distinct value; a real frame gives hundreds.
DECODE_JS = """() => {
  const v = document.getElementById('vid');
  const c = document.createElement('canvas');
  c.width = 160; c.height = 90;
  const x = c.getContext('2d', {willReadFrequently:true});
  try { x.drawImage(v, 0, 0, c.width, c.height); }
  catch (e) { return {error: String(e)}; }
  const d = x.getImageData(0, 0, c.width, c.height).data;
  const lum = [];
  for (let i = 0; i < d.length; i += 4)
    lum.push(0.299*d[i] + 0.587*d[i+1] + 0.114*d[i+2]);
  const n = lum.length, mean = lum.reduce((a,b)=>a+b,0)/n;
  const sd = Math.sqrt(lum.reduce((a,b)=>a+(b-mean)*(b-mean),0)/n);
  return {mean: +mean.toFixed(3), stdev: +sd.toFixed(3),
          distinct: new Set(lum.map(v=>Math.round(v))).size,
          vw: v.videoWidth, vh: v.videoHeight,
          readyState: v.readyState, duration: v.duration};
}"""


def arm(page, base, video, pose, label):
    err = start_session(page, base, mode="review", video=video, bouts=BOUTS,
                        pose=pose, fps=15, reviewer="TEST")
    if err:
        return {"label": label, "setup_error": err}
    page.wait_for_timeout(1500)
    page.evaluate("() => { const v=document.getElementById('vid');"
                  " v.currentTime = 20; }")
    page.wait_for_timeout(2500)
    d = page.evaluate(DECODE_JS)
    d["label"] = label
    return d


def main():
    fails, res = [], {}
    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_context(viewport={"width": 1500, "height": 950}).new_page()
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))

        res["view"] = arm(page, srv.base, VIEW, POSE, "view copy")
        # Force a materially non-native display size (case 23). Widening the
        # viewport alone left the video at 801px - scale 1.0012 - which passes
        # the letter of the case while testing nothing; the first run of this
        # file did exactly that. Pin the element so the overlay must scale
        # ~0.55x and a missing sx/sy would be obvious.
        page.evaluate("""() => { const v = document.getElementById('vid');
                                 v.style.width = '440px'; v.style.height = 'auto'; }""")
        page.wait_for_timeout(500)
        # overlay on the view arm. Twice -> level 2, keypoints + skeleton,
        # which exercises S.pose.skeleton as well as the keypoint scaling.
        page.keyboard.press("o")
        page.wait_for_timeout(250)
        page.keyboard.press("o")
        page.wait_for_timeout(500)
        res["overlay"] = page.evaluate("""() => {
            const o = document.getElementById('ov');
            const x = o.getContext('2d', {willReadFrequently:true});
            const d = x.getImageData(0,0,o.width,o.height).data;
            let painted = 0;
            for (let i = 3; i < d.length; i += 4) if (d[i] > 0) painted++;
            const v = document.getElementById('vid');
            return {painted: painted, w: o.width, h: o.height,
                    dispW: v.clientWidth, dispH: v.clientHeight,
                    scale: +(v.clientWidth / (S.pose.width||800)).toFixed(4),
                    overlay: (typeof S !== 'undefined') ? S.overlay : -1,
                    poseLoaded: !!(typeof S !== 'undefined' && S.pose)};
        }""")

        res["master"] = arm(page, srv.base, MASTER, None, "lossless master")
        b.close()

    v, m, ov = res["view"], res["master"], res["overlay"]
    if v.get("setup_error"):
        fails.append(f"view copy refused at setup: {v['setup_error']}")
    if v.get("stdev", 0) < 5:
        fails.append(f"VIEW COPY DID NOT DECODE: stdev={v.get('stdev')} "
                     f"distinct={v.get('distinct')} - a black frame")
    # Not asserted as 800. These masters carry SAR 1288:1287, so a browser
    # reports videoWidth 801 for an 800-wide video. Asserting 800 here failed
    # the first run and the assertion was the thing that was wrong.
    if v.get("vw") not in (800, 801) or v.get("vh") != 448:
        fails.append(f"view copy videoWidth/Height {v.get('vw')}x{v.get('vh')}, "
                     "expected 800 or 801 (SAR 1288:1287) x 448")
    if not ov["poseLoaded"]:
        fails.append("pose.json did not load from the review folder")
    if ov["painted"] < 50:
        fails.append(f"overlay painted {ov['painted']} px")
    if ov["overlay"] != 2:
        fails.append(f"overlay level {ov['overlay']}, expected 2 (skeleton)")
    if abs(ov["scale"] - 1.0) < 0.02:
        fails.append(f"display scale {ov['scale']} is ~1.0 - the overlay was "
                     "not tested at a size other than native")
    # Measured 2026-08-10: the master does decode in chromium, Chrome and Edge.
    # Asserted so that a change in either direction is caught, rather than the
    # test quietly agreeing with whatever happens.
    master_black = m.get("stdev", 99) < 5
    res["master_decoded"] = not master_black
    if master_black:
        fails.append(
            "the High 4:4:4 Predictive master did NOT decode. Measured as "
            "decoding on 2026-08-10 in three engines (H264_444_DECODE_PROBE.md). "
            "If this is now a real decode failure the view copy is load-bearing "
            "after all and review_folder.py's docstring needs correcting back.")
    elif abs(m.get("mean", 0) - v.get("mean", 0)) > 2.0:
        fails.append(f"view copy shows a DIFFERENT frame from the master: "
                     f"mean {v.get('mean')} vs {m.get('mean')} - the copy is "
                     "not faithful, or the two are not aligned in time")
    if errs:
        fails.append(f"page errors: {errs[:2]}")

    verdict = "FAIL" if fails else "PASS"
    lines = [f"[review folder] {verdict}  review/No141_Reunion/ in a browser",
             "",
             f"  view copy   mean={v.get('mean')} stdev={v.get('stdev')} "
             f"distinct={v.get('distinct')} {v.get('vw')}x{v.get('vh')} "
             f"readyState={v.get('readyState')}",
             f"  master      mean={m.get('mean')} stdev={m.get('stdev')} "
             f"distinct={m.get('distinct')} {m.get('vw')}x{m.get('vh')} "
             f"readyState={m.get('readyState')}",
             f"  master decoded: {res['master_decoded']}"
             + ("   <- UNEXPECTED, see the failure below"
                if master_black else
                "   <- as measured 2026-08-10. The view copy is kept for size "
                "and portability, not to fix a decode failure"),
             f"  overlay     painted={ov['painted']} px on {ov['w']}x{ov['h']}, "
             f"level={ov['overlay']}, pose loaded={ov['poseLoaded']}",
             f"  display     {ov['dispW']}x{ov['dispH']} = {ov['scale']}x native "
             f"(case 23: overlay must scale, not assume 800x448)",
             ""]
    lines += ["  - " + f for f in fails]
    txt = "\n".join(lines)
    open(OUT, "w", encoding="utf-8").write(txt + "\n" + json.dumps(res, indent=2) + "\n")
    print(txt)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
