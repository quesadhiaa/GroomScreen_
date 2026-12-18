"""ACCEPTANCE CASES 21, 22, 23 - the POSE OVERLAY group.

Driven in a real browser against bout_reviewer.html served by serve_reviewer.py
(HTTP 206 on Range; python -m http.server would break seeking).

POSE JSON SHAPE, read out of drawOverlay() in bout_reviewer.html:

    { "fps": <number>,                    // warned about if != session fps
      "width":  <native px>,              // defaults to 800 if absent
      "height": <native px>,              // defaults to 448 if absent
      "bodyparts": ["...", "implant", ...],   // index of "implant" is ringed
      "skeleton": [[i, j], ...],          // bodypart index pairs, overlay mode 2
      "frames": { "<frame_idx>": { "<individual>": [ [x, y, likelihood], ... ] } } }

    drawOverlay reads   fr = S.pose.frames[String(S.curFrame)]
    and scales with     sx = vid.clientWidth  / (S.pose.width  || 800)
                        sy = vid.clientHeight / (S.pose.height || 448)
    Individual colours: observer #4ea8ff (78,168,255), demonstrator #ff7ab6
    (255,122,182); anything else #cccccc. Marker alpha = 0.25 + 0.75*likelihood.

The two fixtures below are generated from that shape, not guessed.

  21  pose JSON absent entirely -> overlay toggle disabled with an explanation,
      pressing 'O' must not crash (a pageerror listener is armed).
  22  frames missing from the pose JSON -> nothing rendered for those frames and
      no stale overlay. Proven by reading the overlay canvas back with
      getImageData, not by looking at it.
  23  video displayed at a size other than 800x448 -> keypoints still align.
      Proven numerically: the coordinates actually handed to ovx.arc() are
      compared against native_coord * (displayed_size / native_size) at five
      viewport sizes, and cross-checked end-to-end against the alpha-weighted
      centroid of the painted pixels.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw_harness import BOUTS, ROOT, Result, Server, VIDEO, start_session, state

from playwright.sync_api import sync_playwright

OUT = os.path.join(ROOT, "phase3a_pose.json")
POSE22 = os.path.join(ROOT, "pw_fixture_pose_case22_partial.json")
POSE23 = os.path.join(ROOT, "pw_fixture_pose_case23_scale.json")
SHOT = os.path.join(ROOT, "phase3a_pose_case23.png")

NAT_W, NAT_H, FPS = 800, 448, 15          # ffprobe: 800x448, 15/1, 13500 frames
OBS_RGB = [78, 168, 255]                  # #4ea8ff
DEM_RGB = [255, 122, 182]                 # #ff7ab6

# ---- case 22 fixture: two covered bands with a hole between them -----------
B1 = list(range(4000, 4050))
HOLE = list(range(4050, 4200))
B2 = list(range(4200, 4250))
B1_OBS = [[200.0, 120.0, 1.0], [240.0, 150.0, 1.0], [280.0, 180.0, 1.0]]
B1_DEM = [[600.0, 300.0, 1.0], [640.0, 330.0, 1.0], [680.0, 360.0, 1.0]]
B2_OBS = [[120.0, 380.0, 1.0], [160.0, 360.0, 1.0], [200.0, 340.0, 1.0]]
B2_DEM = [[700.0, 80.0, 1.0], [660.0, 100.0, 1.0], [620.0, 120.0, 1.0]]

# ---- case 23 fixture: one wide band, every frame identical -----------------
B23 = list(range(3900, 4101))
P23_OBS = [[40.0, 30.0, 1.0], [760.0, 30.0, 1.0],
           [40.0, 418.0, 1.0], [400.0, 224.0, 1.0]]
P23_DEM = [[700.0, 380.0, 1.0]]           # the lone pink blob, pixel-checked


def write_fixtures():
    f22 = {}
    for f in B1:
        f22[str(f)] = {"observer": B1_OBS, "demonstrator": B1_DEM}
    for f in B2:
        f22[str(f)] = {"observer": B2_OBS, "demonstrator": B2_DEM}
    with open(POSE22, "w", encoding="utf-8") as fh:
        json.dump({"fps": FPS, "width": NAT_W, "height": NAT_H,
                   "bodyparts": ["nose", "mid", "tail"],
                   "skeleton": [[0, 1], [1, 2]], "frames": f22}, fh)

    f23 = {str(f): {"observer": P23_OBS, "demonstrator": P23_DEM} for f in B23}
    with open(POSE23, "w", encoding="utf-8") as fh:
        json.dump({"fps": FPS, "width": NAT_W, "height": NAT_H,
                   "bodyparts": ["p0", "p1", "p2", "p3"],
                   "skeleton": [], "frames": f23}, fh)


# =========================================================================
# JS payloads.  `S`, `vid`, `ov`, `drawOverlay` are top-level bindings in a
# classic script: global BINDINGS but not properties of window, so they are
# referenced bare.
# =========================================================================

SEEK_JS = """
(f) => new Promise(res => {
  vid.pause();
  let done = false;
  const fin = () => { if (done) return; done = true;
    vid.removeEventListener('seeked', fin);
    res({t: vid.currentTime, paused: vid.paused}); };
  vid.addEventListener('seeked', fin);
  vid.currentTime = (f + 0.5) / S.fps;
  setTimeout(fin, 8000);
})
"""

# Whole-canvas readback. Counts every pixel with any alpha at all, so a single
# stale antialiased edge pixel would be caught.
PIXELS_JS = """
() => {
  const c = ov.getContext('2d');
  const w = ov.width, h = ov.height;
  if (!w || !h) return {w, h, painted: 0, bbox: null, centroid: null,
                        colours: [], curFrame: S.curFrame, overlay: S.overlay,
                        paused: vid.paused, t: +vid.currentTime.toFixed(4),
                        zeroSizedCanvas: true};
  const d = c.getImageData(0, 0, w, h).data;
  let n = 0, sx = 0, sy = 0, minx = 1e9, miny = 1e9, maxx = -1, maxy = -1;
  const cols = {};
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4, a = d[i + 3];
    if (!a) continue;
    n++; sx += x; sy += y;
    if (x < minx) minx = x; if (x > maxx) maxx = x;
    if (y < miny) miny = y; if (y > maxy) maxy = y;
    if (a > 200) { const k = d[i] + ',' + d[i+1] + ',' + d[i+2];
                   cols[k] = (cols[k] || 0) + 1; }
  }
  return {w, h, painted: n,
          centroid: n ? [+(sx/n + 0.5).toFixed(2), +(sy/n + 0.5).toFixed(2)] : null,
          bbox: n ? [minx, miny, maxx, maxy] : null,
          colours: Object.entries(cols).sort((a,b)=>b[1]-a[1]).slice(0,4),
          curFrame: S.curFrame, overlay: S.overlay, paused: vid.paused,
          t: +vid.currentTime.toFixed(4), zeroSizedCanvas: false};
}
"""

# Liveness: drawOverlay() calls clearRect exactly once per invocation, BEFORE
# the `if (!fr) return` early exit. Counting clearRect over a window proves the
# overlay really is being redrawn while we sit on the uncovered frame, so a
# blank canvas means "cleared and nothing drawn", not "renderer stopped".
REDRAW_COUNT_JS = """
(ms) => new Promise(res => {
  const c = ov.getContext('2d');
  const orig = c.clearRect.bind(c);
  let n = 0;
  c.clearRect = function(a,b,w,h){ n++; return orig(a,b,w,h); };
  setTimeout(() => { delete c.clearRect; res(n); }, ms);
})
"""

# Case 23. Record the coordinates actually passed to ovx.arc() during one real
# drawOverlay(), together with the geometry needed to predict them. Restored
# synchronously in the same task, so no rAF-driven call can slip through.
ARCS_JS = """
() => {
  const c = ov.getContext('2d');
  const calls = [];
  const orig = c.arc.bind(c);
  // FULL precision. Rounding here would be indistinguishable from a scaling
  // error of the same magnitude; toFixed(5) alone produced 4e-6 px "deviations"
  // that belonged to the test, not to the tool.
  c.arc = function(x, y, r, a, b, cc){
    calls.push({x: x, y: y, r: r,
                fill: String(c.fillStyle), alpha: c.globalAlpha});
    return orig(x, y, r, a, b, cc);
  };
  drawOverlay();
  delete c.arc;
  const vr = vid.getBoundingClientRect(), orct = ov.getBoundingClientRect();
  return {calls,
          clientW: vid.clientWidth, clientH: vid.clientHeight,
          videoW: vid.videoWidth, videoH: vid.videoHeight,
          ovW: ov.width, ovH: ov.height,
          ovCssW: ov.style.width, ovCssH: ov.style.height,
          poseW: S.pose && S.pose.width, poseH: S.pose && S.pose.height,
          curFrame: S.curFrame, overlay: S.overlay,
          vidRect: [+vr.left.toFixed(3), +vr.top.toFixed(3),
                    +vr.width.toFixed(3), +vr.height.toFixed(3)],
          ovRect: [+orct.left.toFixed(3), +orct.top.toFixed(3),
                   +orct.width.toFixed(3), +orct.height.toFixed(3)],
          inner: [innerWidth, innerHeight]};
}
"""

# Alpha-weighted centroid of pixels matching a target colour. Pixel (x,y)
# covers [x,x+1) so its centre is x+0.5; the +0.5 removes that bias, otherwise
# every measurement sits half a pixel low and left.
BLOBS_JS = """
(spec) => {
  const c = ov.getContext('2d');
  const w = ov.width, h = ov.height;
  const d = c.getImageData(0, 0, w, h).data;
  const acc = spec.map(() => ({wsum:0, sx:0, sy:0, n:0}));
  let painted = 0, unmatched = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y*w+x)*4, a = d[i+3];
    if (!a) continue;
    painted++;
    let hit = -1;
    for (let k = 0; k < spec.length; k++) {
      const t = spec[k].rgb;
      if (Math.abs(d[i]-t[0]) <= 20 && Math.abs(d[i+1]-t[1]) <= 20 &&
          Math.abs(d[i+2]-t[2]) <= 20) { hit = k; break; }
    }
    if (hit < 0) { unmatched++; continue; }
    const o = acc[hit]; o.wsum += a; o.sx += a*x; o.sy += a*y; o.n++;
  }
  return {painted, unmatched, w, h,
          blobs: spec.map((s, k) => ({name: s.name, n: acc[k].n,
            cx: acc[k].wsum ? +(acc[k].sx/acc[k].wsum + 0.5).toFixed(3) : null,
            cy: acc[k].wsum ? +(acc[k].sy/acc[k].wsum + 0.5).toFixed(3) : null}))};
}
"""

BANNER_JS = """
() => { const b = document.getElementById('banner');
  return {text: b.textContent, on: b.classList.contains('on'),
          display: getComputedStyle(b).display}; }
"""


def seek(page, f, settle=350):
    """Pause, seek to the middle of frame f, let the rAF loop catch up."""
    r = page.evaluate(SEEK_JS, f)
    page.wait_for_timeout(settle)
    try:
        page.wait_for_function("(f) => S.curFrame === f", arg=f, timeout=4000)
    except Exception:
        pass
    return r


def press_o(page, n=1):
    for _ in range(n):
        page.keyboard.press("o")
        page.wait_for_timeout(120)


# =========================================================================
def main():
    write_fixtures()
    r = Result(OUT)
    errs = []          # pageerror
    cerr = []          # console error

    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1600, "height": 1000})
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.on("console", lambda m: cerr.append(m.text)
                if m.type == "error" else None)

        # =================================================================
        # CASE 21 - pose JSON absent entirely
        # =================================================================
        print("\n=== CASE 21: no pose JSON ===")
        start_session(page, srv.base, mode="review", pose=None)
        st = state(page)
        print(f"  session: {st['n']} intervals, duration {st['duration']:.2f}s")

        pre = page.evaluate("() => ({pose: S.pose, overlay: S.overlay,"
                            " sOv: document.getElementById('sOv').textContent})")
        banner0 = page.evaluate(BANNER_JS)
        # Is there ANY clickable overlay affordance in the DOM?
        affordance = page.evaluate("""() => {
            const els = [...document.querySelectorAll(
                '#app button, #app input, #app select, #app [role=button]')];
            return els.map(e => e.id + '|' + e.tagName + '|' +
                                (e.textContent||'').trim().slice(0,24)); }""")
        errs.clear()
        page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); }")
        press_o(page, 5)
        post = page.evaluate("() => ({pose: S.pose, overlay: S.overlay,"
                             " sOv: document.getElementById('sOv').textContent})")
        banner1 = page.evaluate(BANNER_JS)
        px21 = page.evaluate(PIXELS_JS)
        o_errs = list(errs)

        # ---- CONTROL A: are keystrokes actually reaching the handler? -----
        idx_before = page.evaluate("() => S.idx")
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(250)
        idx_after = page.evaluate("() => S.idx")
        ctrl_a = (idx_before, idx_after, idx_after != idx_before)

        # ---- CONTROL B: does the pageerror listener actually fire? --------
        errs.clear()
        page.evaluate("() => { setTimeout(() => { "
                      "throw new Error('CONTROL_PAGEERROR_PROBE'); }, 0); }")
        page.wait_for_timeout(400)
        ctrl_b = any("CONTROL_PAGEERROR_PROBE" in e for e in errs)
        errs.clear()

        ok21 = (pre["pose"] is None and post["overlay"] == 0
                and post["sOv"] == "off" and not o_errs
                and banner1["on"] and banner1["display"] != "none"
                # case-insensitive: the fragment is stable, the wording is not
                and "overlay unavailable" in (banner1["text"] or "").lower()
                and px21["painted"] == 0
                and ctrl_a[2] and ctrl_b)

        ev21 = [
            f"S.pose after start = {pre['pose']!r} (no pose file supplied)",
            f"banner at start: on={banner0['on']} text={banner0['text']!r}",
            f"pressed 'O' 5x -> S.overlay {pre['overlay']} -> {post['overlay']}, "
            f"status readout #sOv {pre['sOv']!r} -> {post['sOv']!r} (toggle inert)",
            f"banner after 'O': on={banner1['on']} display={banner1['display']} "
            f"text={banner1['text']!r}",
            f"overlay canvas {px21['w']}x{px21['h']}, painted pixels = "
            f"{px21['painted']} (nothing drawn)",
            f"pageerror events during the 5 'O' presses: {o_errs or 'NONE'}",
            f"console errors so far: {cerr or 'NONE'}",
            f"clickable controls inside #app: {affordance} -- there is no "
            f"overlay button; the only toggle affordance is the 'O' key, so "
            f"'disabled' is realised as an inert key plus the explanation banner.",
            f"CONTROL A (keystrokes are delivered): ArrowRight moved S.idx "
            f"{ctrl_a[0]} -> {ctrl_a[1]} via the same page.keyboard.press path, "
            f"so 'O' doing nothing is not a dead-keyboard artifact.",
            f"CONTROL B (the pageerror listener works): a deliberate "
            f"CONTROL_PAGEERROR_PROBE throw WAS captured = {ctrl_b}, so 'no "
            f"pageerror' is a real observation and not a deaf listener.",
        ]

        # =================================================================
        # CASE 22 - frames missing from the pose JSON
        # =================================================================
        print("\n=== CASE 22: partial pose JSON ===")
        errs.clear()
        start_session(page, srv.base, mode="review", pose=POSE22)
        loaded = page.evaluate("() => ({has: !!S.pose, "
                               "nFrames: S.pose ? Object.keys(S.pose.frames).length : 0,"
                               "w: S.pose && S.pose.width, h: S.pose && S.pose.height,"
                               "bps: S.pose && S.pose.bodyparts})")
        page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); }")

        # ---- CONTROL C for case 21, and the enabling step for case 22 -----
        ov_seq = [page.evaluate("() => S.overlay")]
        for _ in range(3):
            press_o(page)
            ov_seq.append(page.evaluate("() => S.overlay"))
        ctrl_c = ov_seq == [0, 1, 2, 0]
        press_o(page)                      # back to 1 = keypoints
        ov_mode = page.evaluate("() => S.overlay")

        probes = []
        for label, frame in [("covered band 1", 4020), ("HOLE", 4120),
                             ("covered band 2", 4220), ("HOLE again", 4100),
                             ("covered band 1 again", 4010)]:
            seek(page, frame)
            redraws = page.evaluate(REDRAW_COUNT_JS, 350)
            px = page.evaluate(PIXELS_JS)
            covered = page.evaluate("(f) => !!(S.pose.frames[String(f)])",
                                    px["curFrame"])
            probes.append(dict(label=label, want=frame, got=px["curFrame"],
                               covered=covered, painted=px["painted"],
                               bbox=px["bbox"], centroid=px["centroid"],
                               colours=px["colours"], redraws=redraws,
                               overlay=px["overlay"], t=px["t"],
                               canvas=f"{px['w']}x{px['h']}"))
            print(f"  {label:<22} frame {px['curFrame']:>5} covered={covered!s:<5} "
                  f"painted={px['painted']:<6} redraws={redraws:<4} "
                  f"bbox={px['bbox']}")

        # skeleton mode over the hole too (mode 2 takes a different branch)
        press_o(page)
        seek(page, 4130)
        px_sk = page.evaluate(PIXELS_JS)
        seek(page, 4030)
        px_sk_cov = page.evaluate(PIXELS_JS)
        press_o(page, 2)                   # back to keypoints

        e22 = list(errs)
        banner22 = page.evaluate(BANNER_JS)

        cov = [q for q in probes if q["covered"]]
        unc = [q for q in probes if not q["covered"]]
        bad_unc = [q for q in unc if q["painted"] != 0]
        bad_cov = [q for q in cov if q["painted"] == 0]
        dead = [q for q in unc if q["redraws"] < 2]
        # bands must differ, else "no stale overlay" could not be told apart
        # from "the same overlay redrawn"
        b1 = next(q for q in probes if q["label"] == "covered band 1")
        b2 = next(q for q in probes if q["label"] == "covered band 2")
        bands_differ = b1["bbox"] != b2["bbox"]

        ok22 = (loaded["has"] and not bad_unc and not bad_cov and not dead
                and bands_differ and not e22 and px_sk["painted"] == 0
                and px_sk_cov["painted"] > 0)

        ev22 = [
            f"pose JSON loaded: {loaded['nFrames']} frames covered "
            f"({B1[0]}-{B1[-1]} and {B2[0]}-{B2[-1]}), hole {HOLE[0]}-{HOLE[-1]}, "
            f"native {loaded['w']}x{loaded['h']}, bodyparts {loaded['bps']}",
            f"overlay set to mode {ov_mode} (keypoints) before probing",
        ]
        for q in probes:
            ev22.append(
                f"  {q['label']:<22} seek frame {q['want']} -> S.curFrame "
                f"{q['got']} (t={q['t']}s), in pose JSON = {q['covered']}, "
                f"canvas {q['canvas']}, PAINTED PIXELS = {q['painted']}, "
                f"bbox={q['bbox']}, colours={q['colours']}")
        ev22 += [
            f"skeleton mode (overlay=2) over the hole: frame {px_sk['curFrame']}, "
            f"painted = {px_sk['painted']}; back on a covered frame "
            f"{px_sk_cov['curFrame']}: painted = {px_sk_cov['painted']}",
            f"pageerror during case 22: {e22 or 'NONE'}",
            f"banner: on={banner22['on']} text={banner22['text']!r}",
            f"CONTROL 1 (the readback is not blind): the same getImageData path "
            f"reports {b1['painted']} and {b2['painted']} painted pixels on the "
            f"two covered bands, so 0 on an uncovered frame is a real clearing.",
            f"CONTROL 2 (the renderer is alive while blank): clearRect was "
            f"counted over a 350 ms window at each stop; on the uncovered frames "
            f"drawOverlay ran "
            f"{[q['redraws'] for q in unc]} times and still painted nothing, so "
            f"the blank canvas is 'cleared then early-returned', not 'renderer "
            f"stopped'.",
            f"CONTROL 3 (staleness is detectable at all): band 1 draws at "
            f"bbox {b1['bbox']} and band 2 at {b2['bbox']} - different regions - "
            f"so a stale overlay carried across the hole would have shown up as "
            f"the previous band's pixels. It did not.",
            f"CONTROL 4 (order dependence): the hole was visited both after "
            f"band 1 and after band 2, and both times painted 0.",
        ]

        # =================================================================
        # CASE 23 - video displayed at a size other than 800x448
        # =================================================================
        print("\n=== CASE 23: display size != 800x448 ===")
        errs.clear()
        start_session(page, srv.base, mode="review", pose=POSE23)
        page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); }")
        press_o(page)                                  # keypoints on
        seek(page, 4000)

        expected_native = [(x, y) for x, y, _ in P23_OBS] + \
                          [(x, y) for x, y, _ in P23_DEM]
        spec = [{"name": "demonstrator(pink)", "rgb": DEM_RGB},
                {"name": "observer(blue)", "rgb": OBS_RGB}]

        VIEWPORTS = [(1600, 1000), (1000, 800), (1400, 420), (760, 900), (640, 480)]
        rows, fails = [], []
        for vw, vh in VIEWPORTS:
            page.set_viewport_size({"width": vw, "height": vh})
            page.wait_for_timeout(500)
            a = page.evaluate(ARCS_JS)
            blob = page.evaluate(BLOBS_JS, spec)
            w, h = a["clientW"], a["clientH"]
            nw = a["poseW"] or 800
            nh = a["poseH"] or 448
            sx, sy = w / nw, h / nh
            calls = a["calls"]
            worst = None
            if len(calls) != len(expected_native):
                fails.append(f"{vw}x{vh}: expected {len(expected_native)} arc "
                             f"calls, saw {len(calls)}")
            else:
                d = []
                for (nx, ny), c in zip(expected_native, calls):
                    d.append((abs(c["x"] - nx * sx), abs(c["y"] - ny * sy)))
                worst = max(max(p) for p in d)
                # JS computes p[0] * (clientWidth / poseWidth); Python repeats
                # the identical two IEEE-754 double operations, so an exact
                # implementation must agree bit for bit. 1e-9 is slack, not
                # tolerance.
                if worst > 1e-9:
                    fails.append(f"{vw}x{vh}: arc coords deviate from "
                                 f"native*scale by up to {worst:.6g} px")
            # end-to-end pixel cross-check on the lone pink marker
            pink = blob["blobs"][0]
            exp_px = (P23_DEM[0][0] * sx, P23_DEM[0][1] * sy)
            perr = None
            if pink["cx"] is None:
                fails.append(f"{vw}x{vh}: no pink pixels found on the canvas")
            else:
                perr = max(abs(pink["cx"] - exp_px[0]), abs(pink["cy"] - exp_px[1]))
                if perr > 0.75:
                    fails.append(f"{vw}x{vh}: painted pink centroid "
                                 f"({pink['cx']},{pink['cy']}) is {perr:.3f} px "
                                 f"from the expected ({exp_px[0]:.3f},"
                                 f"{exp_px[1]:.3f})")
            # geometry: canvas must sit exactly on the video
            rect_d = max(abs(a["ovRect"][i] - a["vidRect"][i]) for i in range(4))
            if rect_d > 1.0:
                fails.append(f"{vw}x{vh}: overlay canvas rect {a['ovRect']} vs "
                             f"video rect {a['vidRect']}, off by {rect_d:.3f} px")
            ar = (w / h) / (NAT_W / NAT_H) - 1.0
            if abs(ar) > 0.01:
                fails.append(f"{vw}x{vh}: video element {w}x{h} does not keep the "
                             f"{NAT_W}:{NAT_H} intrinsic ratio ({ar*100:+.2f}%), "
                             f"so the content is letterboxed inside the element "
                             f"and w/nw is the wrong scale")
            rows.append(dict(vp=f"{vw}x{vh}", disp=f"{w}x{h}",
                             scale=(round(sx, 6), round(sy, 6)),
                             arcs=len(calls),
                             worst_arc_err=None if worst is None
                             else float(f"{worst:.6g}"),
                             drawn=[(round(c["x"], 4), round(c["y"], 4))
                                    for c in calls],
                             pink_centroid=(pink["cx"], pink["cy"]),
                             pink_expected=(round(exp_px[0], 3), round(exp_px[1], 3)),
                             pink_err=None if perr is None else round(perr, 4),
                             rect_delta=round(rect_d, 4),
                             ov=f"{a['ovW']}x{a['ovH']}",
                             videoNative=f"{a['videoW']}x{a['videoH']}",
                             frame=a["curFrame"], painted=blob["painted"],
                             unmatched=blob["unmatched"]))
            print(f"  vp {vw}x{vh:<5} display {w}x{h:<5} scale "
                  f"({sx:.4f},{sy:.4f})  arcs={len(calls)} worst={worst}  "
                  f"pinkErr={perr}  rectDelta={rect_d}")

        non_native = [q for q in rows if q["disp"] != f"{NAT_W}x{NAT_H}"]

        # ---- CONTROL: would this test actually catch a scale bug? ---------
        # Lie about the native width. If the assertion has any power the
        # measured arc x must now disagree with native*(w/800).
        page.set_viewport_size({"width": 1000, "height": 800})
        page.wait_for_timeout(400)
        a_ok = page.evaluate(ARCS_JS)
        page.evaluate("() => { S.pose.width = 400; }")
        page.wait_for_timeout(200)
        a_bad = page.evaluate(ARCS_JS)
        page.evaluate("() => { S.pose.width = 800; }")
        page.wait_for_timeout(300)
        a_rest = page.evaluate(ARCS_JS)
        w_ctrl = a_ok["clientW"]
        exp_ctrl = P23_OBS[1][0] * w_ctrl / 800.0
        ctrl_sens = (round(a_ok["calls"][1]["x"], 4),
                     round(a_bad["calls"][1]["x"], 4),
                     round(a_rest["calls"][1]["x"], 4),
                     round(exp_ctrl, 4))
        sensitive = (abs(a_ok["calls"][1]["x"] - exp_ctrl) < 1e-6
                     and abs(a_bad["calls"][1]["x"] - exp_ctrl) > 1.0
                     and abs(a_rest["calls"][1]["x"] - exp_ctrl) < 1e-6)

        e23 = list(errs)
        ok23 = (not fails and len(non_native) >= 3 and sensitive and not e23)

        ev23 = [
            f"native video (ffprobe and vid.videoWidth/Height): "
            f"{rows[0]['videoNative']}; pose JSON declares {NAT_W}x{NAT_H}",
            f"keypoints in the fixture (native px): {expected_native}",
            "per viewport - drawn arc coordinates vs native*(displayed/native):",
        ]
        for q in rows:
            ev23.append(
                f"  viewport {q['vp']:<9} video displayed {q['disp']:<9} "
                f"scale {q['scale']} canvas {q['ov']}  {q['arcs']} arcs at "
                f"{q['drawn']}, max |drawn - expected| = "
                f"{q['worst_arc_err']} px; "
                f"pink blob centroid {q['pink_centroid']} vs expected "
                f"{q['pink_expected']} (err {q['pink_err']} px); "
                f"overlay/video rect delta {q['rect_delta']} px; "
                f"frame {q['frame']}, {q['painted']} painted px "
                f"({q['unmatched']} unclassified)")
        ev23 += [
            f"{len(non_native)} of {len(rows)} viewports display the video at a "
            f"size other than {NAT_W}x{NAT_H}: "
            f"{[q['disp'] for q in non_native]}",
            f"CONTROL (the check has teeth): at 1000x800 the drawn x for the "
            f"native-x=760 keypoint is {ctrl_sens[0]} px, matching "
            f"760*{w_ctrl}/800 = {ctrl_sens[3]}. Setting S.pose.width=400 - a "
            f"deliberate scale bug - moves it to {ctrl_sens[1]} px, which the "
            f"assertion rejects; restoring 800 returns it to {ctrl_sens[2]}. So "
            f"the equality is not vacuous. sensitive={sensitive}",
            f"CONTROL (two independent measurements agree): the arc-call "
            f"coordinates are what the code asks for; the alpha-weighted "
            f"centroid of the painted pink disc is what actually landed on the "
            f"canvas. Both were compared against the same prediction.",
            f"pageerror during case 23: {e23 or 'NONE'}",
        ]
        if fails:
            ev23.append("FAILURES: " + " | ".join(fails))

        page.set_viewport_size({"width": 900, "height": 700})
        page.wait_for_timeout(400)
        page.screenshot(path=SHOT, full_page=False)

        r.add(21, "PASS" if ok21 else "FAIL",
              "pose JSON absent: overlay toggle disabled with an explanation, "
              "'O' does not crash", "\n".join(ev21))
        ev22.insert(2, f"CONTROL 5 / case-21 control C: with a pose JSON present "
                       f"the SAME 'O' key cycles S.overlay {ov_seq} "
                       f"(off->keypoints->skeleton->off) = {ctrl_c}, proving the "
                       f"key is bound and that its inertness in case 21 is caused "
                       f"by the missing pose JSON, not by a broken binding.")
        r.add(22, "PASS" if ok22 else "FAIL",
              "frames missing from the pose JSON render nothing and leave no "
              "stale overlay", "\n".join(ev22))
        r.add(23, "PASS" if ok23 else "FAIL",
              "keypoints scale correctly when the video is displayed at a size "
              "other than 800x448", "\n".join(ev23))

        b.close()

    r.save()
    return 1 if any(x["verdict"] == "FAIL" for x in r.rows) else 0


if __name__ == "__main__":
    sys.exit(main())
