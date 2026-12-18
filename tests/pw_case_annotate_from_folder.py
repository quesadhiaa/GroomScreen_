"""Can a reviewer open annotate mode from review\\No141_Reunion\\ and nothing else?

Case 51 established that annotation mode does not read the sampling protocol.
This asks the operational version of the same question: given ONLY the three
files in the folder a reviewer is actually handed, does the session start and
work - no protocol file, no protocol hash, no probability trace, nothing from
elsewhere in the project.

The folder contents are enumerated from disk rather than assumed, so if a fourth
file appears there later this test notices instead of quietly ignoring it.

Every file input on the setup form is inspected after start: the three that the
folder provides must be populated and every other one must be empty. That is the
part that makes this more than a restatement of case 51 - it proves nothing else
was supplied, rather than proving the protocol was not read.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pw_harness lives beside this file
from pw_harness import ROOT, Server                                # noqa: E402

from playwright.sync_api import sync_playwright                    # noqa: E402

FOLDER = os.path.join(ROOT, "review", "No141_Reunion")
OUT = os.path.join(ROOT, "pw_case_annotate_from_folder.txt")


def main():
    present = sorted(os.listdir(FOLDER))
    video = os.path.join(FOLDER, "No141_Reunion.mp4")
    bouts = os.path.join(FOLDER, "bouts.csv")
    pose = os.path.join(FOLDER, "pose.json")
    fails, res = [], {"folder_contents": present}

    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_context(viewport={"width": 1600, "height": 1000}).new_page()
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))

        page.goto(f"{srv.base}/reviewer/bout_reviewer.html", wait_until="load")
        page.click("#mAnnotate")
        # Only these three. Nothing else is touched.
        page.set_input_files("#fVideo", video)
        page.set_input_files("#fBouts", bouts)
        page.set_input_files("#fPose", pose)
        page.fill("#iFps", "15")
        page.fill("#iReviewer", "ReviewerB")
        page.click("#btnStart")

        try:
            page.wait_for_selector("#app", state="visible", timeout=45000)
        except Exception as e:                                    # noqa: BLE001
            fails.append(f"session did not start: {type(e).__name__}")
            res["setup_error"] = page.inner_text("#setupErr")
        page.wait_for_timeout(2500)

        res["inputs"] = page.evaluate("""() => {
            const out = {};
            document.querySelectorAll('input[type=file]').forEach(i => {
                out[i.id] = i.files && i.files.length ? i.files[0].name : null;
            });
            return out;
        }""")
        res["state"] = page.evaluate("""() => ({
            mode: S.mode, queue: S.queue.length, margin: S.margin, fps: S.fps,
            protoHash: S.protoHash, traceLoaded: !!S.trace,
            terciles: S.terciles, poseLoaded: !!S.pose,
            injected: S.queue.filter(q => q.source === 'injected').length,
            videoSha: (S.videoSha || '').slice(0, 16),
            boutsSha: (S.boutsSha || '').slice(0, 16),
            duration: Math.round(S.duration),
            annPanel: getComputedStyle(document.getElementById('annPanel')).display,
            scrub: getComputedStyle(document.getElementById('scrub')).display,
            blindCard: getComputedStyle(document.getElementById('blindCard')).display
        })""")
        # the video must actually decode, and the overlay must draw from pose.json
        page.evaluate("() => { const v=document.getElementById('vid');"
                      " v.pause(); v.currentTime = 20; }")
        page.wait_for_timeout(2500)
        page.keyboard.press("o")
        page.wait_for_timeout(300)
        page.keyboard.press("o")
        page.wait_for_timeout(500)
        res["render"] = page.evaluate("""() => {
            const v = document.getElementById('vid');
            const c = document.createElement('canvas'); c.width=160; c.height=90;
            const x = c.getContext('2d', {willReadFrequently:true});
            let stdev = null;
            try {
              x.drawImage(v, 0, 0, c.width, c.height);
              const d = x.getImageData(0,0,c.width,c.height).data, l=[];
              for (let i=0;i<d.length;i+=4) l.push(0.299*d[i]+0.587*d[i+1]+0.114*d[i+2]);
              const n=l.length, m=l.reduce((a,b)=>a+b,0)/n;
              stdev = +Math.sqrt(l.reduce((a,b)=>a+(b-m)*(b-m),0)/n).toFixed(2);
            } catch(e){}
            const o = document.getElementById('ov');
            const ox = o.getContext('2d', {willReadFrequently:true});
            const od = ox.getImageData(0,0,o.width,o.height).data;
            let painted = 0;
            for (let i=3;i<od.length;i+=4) if (od[i] > 0) painted++;
            const sc = document.getElementById('scrub');
            const sx = sc.getContext('2d', {willReadFrequently:true});
            const sd = sx.getImageData(0,0,sc.width,sc.height).data;
            let sPainted = 0;
            for (let i=3;i<sd.length;i+=4) if (sd[i] > 0) sPainted++;
            return {videoStdev: stdev, overlayPx: painted, overlayLevel: S.overlay,
                    scrubPx: sPainted, scrubW: sc.width};
        }""")
        # And a bout can actually be scored, from this folder alone.
        #
        # Seek back inside the active interval's permitted span first. The
        # decode check above parked the playhead at 20 s, which is outside
        # interval 0's span of frames 0-250, and annotation clamps to the span -
        # so both key presses landed on the same clamped frame and the
        # zero-length rule correctly refused the bout. That is the tool behaving
        # as specified; the test was asking in the wrong place.
        span = page.evaluate("() => annSpanNow()")
        res["span_used"] = span
        f0 = span["lo"] + 20
        page.evaluate("(f) => { const v=document.getElementById('vid');"
                      " v.pause(); v.currentTime = (f + 0.5) / S.fps; }", f0)
        page.wait_for_function("(f) => S.curFrame === f", arg=f0, timeout=15000)
        page.keyboard.press("f")
        page.wait_for_timeout(150)
        page.keyboard.press("a")
        page.wait_for_timeout(200)
        page.evaluate("(f) => { const v=document.getElementById('vid');"
                      " v.currentTime = (f + 0.5) / S.fps; }", f0 + 22)
        page.wait_for_function("(f) => S.curFrame === f", arg=f0 + 22, timeout=15000)
        page.keyboard.press("a")
        page.wait_for_timeout(400)
        res["scored"] = page.evaluate("() => ({n: S.ann.length, "
                                      "first: S.ann[0] || null})")
        b.close()

    st, inp = res["state"], res["inputs"]
    supplied = {k: v for k, v in inp.items() if v}
    extra = {k: v for k, v in supplied.items()
             if k not in ("fVideo", "fBouts", "fPose")}
    if extra:
        fails.append(f"inputs other than the folder's three were populated: {extra}")
    if st["mode"] != "annotate":
        fails.append(f"mode is {st['mode']}")
    if st["queue"] != 34:
        fails.append(f"queue is {st['queue']}, expected 34 flagged intervals")
    if st["injected"]:
        fails.append(f"{st['injected']} injected intervals - sampling ran")
    if st["protoHash"] or st["traceLoaded"] or st["terciles"] is not None:
        fails.append("protocol or trace state is populated")
    if not st["poseLoaded"]:
        fails.append("pose.json from the folder did not load")
    if not st["videoSha"] or not st["boutsSha"]:
        fails.append("video or bout table sha256 was not computed, so this "
                     "session could not be resumed")
    if res["render"]["videoStdev"] is None or res["render"]["videoStdev"] < 5:
        fails.append(f"video did not decode (stdev {res['render']['videoStdev']})")
    if res["render"]["overlayPx"] < 50:
        fails.append(f"overlay drew {res['render']['overlayPx']} px")
    if res["render"]["scrubPx"] < 50:
        fails.append(f"scrub bar drew {res['render']['scrubPx']} px")
    if res["scored"]["n"] != 1:
        fails.append(f"scoring a bout produced {res['scored']['n']} annotations")
    if errs:
        fails.append(f"page errors: {errs[:3]}")

    verdict = "FAIL" if fails else "PASS"
    lines = [f"[annotate from folder] {verdict}", "",
             f"  folder: review\\No141_Reunion\\  contains {len(present)} files:",
             "    " + "  ".join(present), "",
             "  file inputs populated at start:",
             "    " + json.dumps(supplied),
             "    every other file input empty: " + str(not extra), "",
             f"  mode={st['mode']}  queue={st['queue']} intervals  "
             f"injected={st['injected']}  margin={st['margin']}s  fps={st['fps']}",
             f"  protocol hash={st['protoHash']!r}  trace loaded={st['traceLoaded']}  "
             f"terciles={st['terciles']}",
             f"  video sha {st['videoSha']}...  bouts sha {st['boutsSha']}...  "
             f"duration {st['duration']}s",
             f"  video decoded (stdev {res['render']['videoStdev']}), "
             f"overlay {res['render']['overlayPx']} px at level "
             f"{res['render']['overlayLevel']}, scrub bar "
             f"{res['render']['scrubPx']} px wide {res['render']['scrubW']}",
             f"  scored a bout from this folder alone: {res['scored']['first']}",
             ""]
    lines += ["  - " + f for f in fails]
    txt = "\n".join(lines)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n\n" + json.dumps(res, indent=1) + "\n")
    print(txt)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
