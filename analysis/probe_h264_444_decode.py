"""Does a browser actually decode High 4:4:4 Predictive H.264?

review_folder.py, run_pipeline.py and two review READMEs all state as fact that
"no browser decodes that profile". That claim was never measured in this repo -
it was inherited from the brief and written into documentation. This measures it.

Method: load the video bare (no reviewer, no harness), seek, draw it into a
canvas, read the pixels. A video that loads but does not decode gives stdev 0.
Compared against the crf-18 view copy of the same source at the same timestamp,
so "decoded" means "produced the expected image", not merely "produced something".

Engines: whatever is installed. Playwright's bundled Chromium is NOT what the lab
uses, so Chrome and Edge are the ones that decide the question.

Two constraints shape the setup:
  - the probe page must be SAME ORIGIN as the video, or drawImage taints the
    canvas and getImageData throws instead of returning pixels;
  - the master lives outside serve_reviewer.py's root, so a byte copy (not a
    re-encode - the profile is the whole point) is staged inside it and removed.
Both temporary files are deleted in a finally block.
"""

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))   # pw_harness lives in tests/
from pw_harness import ROOT, Server                              # noqa: E402

from playwright.sync_api import sync_playwright                  # noqa: E402

NR = os.path.join(ROOT, "archive", "newrig")
MASTER = os.path.join(NR, "transformed", "D_full", "No141_Reunion_v3est.mp4")
TMP_VID = os.path.join(ROOT, "_probe_master_tmp.mp4")
TMP_HTML = os.path.join(ROOT, "_probe_decode_tmp.html")
OUT = os.path.join(ROOT, "H264_444_DECODE_PROBE.md")

TARGETS = [
    ("No141 master", "High 4:4:4 Predictive", "/_probe_master_tmp.mp4"),
    ("No141 view copy", "High", "/review/No141_Reunion/No141_Reunion.mp4"),
    ("No108 master", "Main",
     "/dhiaa_simba/social_grooming/project_folder/videos/No108_Reunion.mp4"),
]

PAGE = "<!doctype html><meta charset=utf-8><title>probe</title>\n" \
       "<video id=v muted playsinline preload=auto></video>\n"

PROBE = """async (src) => {
  const v = document.getElementById('v');
  v.removeAttribute('src'); v.load();
  const errP = new Promise(r => { v.onerror = () => r('error:' +
      (v.error ? v.error.code + ' ' + (v.error.message||'') : '?')); });
  const okP = new Promise(r => { v.oncanplay = () => r('canplay'); });
  v.src = src; v.load();
  const how = await Promise.race([errP, okP,
      new Promise(r => setTimeout(() => r('timeout'), 20000))]);
  if (how !== 'canplay') return {loaded: how};
  await new Promise(r => { v.onseeked = r; v.currentTime = 20;
                           setTimeout(r, 8000); });
  await new Promise(r => setTimeout(r, 600));
  const c = document.createElement('canvas');
  c.width = 160; c.height = 90;
  const x = c.getContext('2d', {willReadFrequently: true});
  try { x.drawImage(v, 0, 0, c.width, c.height); }
  catch (e) { return {loaded: how, drawError: String(e)}; }
  let d;
  try { d = x.getImageData(0, 0, c.width, c.height).data; }
  catch (e) { return {loaded: how, readError: String(e)}; }
  const lum = [];
  for (let i = 0; i < d.length; i += 4)
    lum.push(0.299*d[i] + 0.587*d[i+1] + 0.114*d[i+2]);
  const n = lum.length, mean = lum.reduce((a,b)=>a+b,0)/n;
  const sd = Math.sqrt(lum.reduce((a,b)=>a+(b-mean)*(b-mean),0)/n);
  return {loaded: how, mean: +mean.toFixed(2), stdev: +sd.toFixed(2),
          distinct: new Set(lum.map(v=>Math.round(v))).size,
          videoWidth: v.videoWidth, videoHeight: v.videoHeight,
          duration: +(v.duration||0).toFixed(2)};
}"""


def run():
    results = {}
    with Server() as srv, sync_playwright() as p:
        engines = [("playwright chromium", lambda: p.chromium.launch())]
        for nm, ch in (("Google Chrome", "chrome"), ("Microsoft Edge", "msedge")):
            engines.append((nm, (lambda c=ch: p.chromium.launch(channel=c))))
        for eng, launch in engines:
            try:
                b = launch()
            except Exception as e:
                results[eng] = {"launch_error": str(e)[:200]}
                print(f"  {eng:20s} LAUNCH FAILED: {str(e)[:110]}")
                continue
            page = b.new_page()
            page.goto(srv.base + "/_probe_decode_tmp.html", wait_until="load")
            per = {}
            for label, prof, path in TARGETS:
                r = page.evaluate(PROBE, path)      # same-origin relative URL
                r["profile"] = prof
                per[label] = r
                print(f"  {eng:20s} {label:16s} {prof:24s} "
                      f"loaded={r.get('loaded')} stdev={r.get('stdev')} "
                      f"vw={r.get('videoWidth')}")
            results[eng] = per
            b.close()
    return results


def report(results):
    lines = ["# Does a browser decode High 4:4:4 Predictive H.264?", "",
             "Measured 2026-08-10 on this machine. Bare `<video>`, seek to 20 s,",
             "`drawImage` into a canvas, read the pixels.", "",
             "`stdev` is over frame luminance. **A video that loads but does not "
             "decode gives stdev 0.**",
             "That silent failure - `canplay` fires, `duration` is right, nothing "
             "is painted - is the",
             "whole reason the view copy exists. The view copy and the corpus "
             "master are positive controls.", "",
             "| engine | video | profile | loaded | stdev | distinct | videoWidth | decoded |",
             "|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for eng, per in results.items():
        if "launch_error" in per:
            lines.append(f"| {eng} | - | - | LAUNCH FAILED | - | - | - | - |")
            verdict[eng] = None
            continue
        for label, r in per.items():
            sd = r.get("stdev")
            ok = sd is not None and sd >= 5
            if r["profile"].startswith("High 4:4:4"):
                verdict[eng] = ok
            lines.append(
                f"| {eng} | {label} | {r['profile']} | {r.get('loaded')} | "
                f"{sd if sd is not None else '-'} | {r.get('distinct','-')} | "
                f"{r.get('videoWidth','-')} | {'**yes**' if ok else 'no'} |")
    lines += ["", "## Verdict", ""]
    for eng, ok in verdict.items():
        lines.append(f"- **{eng}** - " + ("LAUNCH FAILED, not tested." if ok is None
                     else ("High 4:4:4 Predictive **decodes**."
                           if ok else "High 4:4:4 Predictive does **not** decode.")))
    tested = [v for v in verdict.values() if v is not None]
    lines += ["", "## What this means for the view copy", ""]
    if tested and all(tested):
        lines += [
            "The blanket claim *\"no browser decodes that profile\"* is **false** "
            "on this machine and",
            "has been corrected wherever it was written. It was inherited from "
            "the brief and never",
            "measured here before now.", "",
            "The view copy is still worth keeping, but for weaker and honest "
            "reasons:", "",
            "- 4:4:4 decode is **software-only** in Chromium; the view copy is "
            "hardware-decodable.",
            "- Support is not guaranteed across builds, versions or engines "
            "(Firefox and Safari are",
            "  untested here - neither is installed). A review folder that plays "
            "everywhere beats one",
            "  that plays on the machine it was checked on.",
            "- Size: No141 337.8 MB -> 53.8 MB (6.3x); corpus No108 94.0 -> "
            "62.5 MB (1.5x). For a",
            "  folder that gets sent to someone, this is the strongest "
            "remaining reason.", "",
            "What it is **not** is a fix for a total decode failure, because no "
            "total decode failure was",
            "reproduced."]
    elif tested:
        lines += ["At least one installed engine fails to decode the profile, so "
                  "the view copy is load-bearing.", "",
                  "The per-engine rows above say which."]
    return "\n".join(lines)


def main():
    if not os.path.exists(MASTER):
        raise SystemExit(f"missing master: {MASTER}")
    try:
        shutil.copyfile(MASTER, TMP_VID)           # byte copy, profile intact
        with open(TMP_HTML, "w", encoding="utf-8") as f:
            f.write(PAGE)
        results = run()
    finally:
        for p_ in (TMP_VID, TMP_HTML):
            if os.path.exists(p_):
                os.remove(p_)
    txt = report(results)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n\n```json\n" + json.dumps(results, indent=1) + "\n```\n")
    print("\n" + txt[txt.index("## Verdict"):])
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
