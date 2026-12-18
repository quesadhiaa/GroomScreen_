"""Item 1 - reproduce the black screen, or establish that it does not reproduce.

Three engines decode the High 4:4:4 Predictive master (H264_444_DECODE_PROBE.md),
so if a black screen was ever seen the cause was something else. The candidates
worth testing are TRANSPORT and LOAD PATH, not the codec.

Matrix, each arm measured on decoded FRAMES rather than on metadata:

    transport            load path                     what it models
    serve_reviewer 206   reviewer + File input         the supported setup
    serve_reviewer 206   bare <video src>              transport isolated
    serve_reviewer 206   direct navigation to the mp4  "opened the video itself"
    file://              reviewer + File input         double-clicked the HTML
    file://              bare <video src=file:///>     local page, local video
    file://              direct navigation to the mp4  double-clicked the mp4
    http.server 200      bare <video src>              the forbidden server

MEASURING THROUGH A TAINTED CANVAS. A file:// video taints the canvas, so
getImageData throws SecurityError - which is an ORIGIN rule and says nothing
about decoding. So every arm reports getVideoPlaybackQuality().totalVideoFrames,
which counts frames the decoder actually produced and works regardless of taint.
Pixels are read too wherever the canvas is clean, as a second, independent
witness. An arm is "decoded" only on totalVideoFrames > 0.
"""

import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))   # pw_harness lives in tests/
from pw_harness import ROOT, Server, free_port                   # noqa: E402

from playwright.sync_api import sync_playwright                  # noqa: E402

NR = os.path.join(ROOT, "archive", "newrig")
MASTER = os.path.join(NR, "transformed", "D_full", "No141_Reunion_v3est.mp4")
TMP_VID = os.path.join(ROOT, "_probe_master_tmp.mp4")
TMP_HTML = os.path.join(ROOT, "_probe_bare_tmp.html")
BOUTS = os.path.join(ROOT, "review", "No141_Reunion", "bouts.csv")
POSE = os.path.join(ROOT, "review", "No141_Reunion", "pose.json")
OUT_MD = os.path.join(ROOT, "BLACK_SCREEN_CAUSE.md")
OUT_JSON = os.path.join(ROOT, "black_screen_cause.json")
DLC_PY = r"C:\Users\labuser\miniconda3\envs\dlc\python.exe"

PAGE = "<!doctype html><meta charset=utf-8><title>bare</title>\n" \
       "<video id=v muted playsinline preload=auto></video>\n"

# Load a video, seek, and report what the decoder did. Never assumes the canvas
# is readable.
BARE = """async (src) => {
  const v = document.getElementById('v');
  const t0 = performance.now();
  v.removeAttribute('src'); v.load();
  const ev = [];
  for (const n of ['loadstart','loadedmetadata','loadeddata','canplay','error','stalled','suspend'])
    v.addEventListener(n, () => ev.push([n, Math.round(performance.now()-t0)]), {once:true});
  const errP = new Promise(r => { v.onerror = () => r('error:' +
      (v.error ? v.error.code + ' ' + (v.error.message||'') : '?')); });
  const okP  = new Promise(r => { v.oncanplay = () => r('canplay'); });
  v.src = src; v.load();
  const how = await Promise.race([errP, okP,
      new Promise(r => setTimeout(() => r('TIMEOUT_20s'), 20000))]);
  const out = {loaded: how, events: ev, ms_to_outcome: Math.round(performance.now()-t0)};
  if (how !== 'canplay') {
    out.readyState = v.readyState; out.networkState = v.networkState;
    out.buffered = v.buffered.length ? v.buffered.end(0) : 0;
    return out;
  }
  await new Promise(r => { v.onseeked = r; v.currentTime = 20; setTimeout(r, 10000); });
  await new Promise(r => setTimeout(r, 700));
  const q = v.getVideoPlaybackQuality ? v.getVideoPlaybackQuality() : null;
  out.totalVideoFrames = q ? q.totalVideoFrames : null;
  out.droppedVideoFrames = q ? q.droppedVideoFrames : null;
  out.readyState = v.readyState; out.videoWidth = v.videoWidth;
  out.currentTime = +v.currentTime.toFixed(3);
  out.duration = +(v.duration||0).toFixed(2);
  const c = document.createElement('canvas'); c.width=160; c.height=90;
  const x = c.getContext('2d', {willReadFrequently:true});
  try { x.drawImage(v, 0, 0, c.width, c.height); }
  catch (e) { out.drawError = String(e).slice(0,120); return out; }
  try {
    const d = x.getImageData(0,0,c.width,c.height).data, lum=[];
    for (let i=0;i<d.length;i+=4) lum.push(0.299*d[i]+0.587*d[i+1]+0.114*d[i+2]);
    const n=lum.length, mean=lum.reduce((a,b)=>a+b,0)/n;
    out.mean=+mean.toFixed(2);
    out.stdev=+Math.sqrt(lum.reduce((a,b)=>a+(b-mean)*(b-mean),0)/n).toFixed(2);
  } catch (e) { out.readError = String(e).slice(0,120); }   // tainted: expected on file://
  return out;
}"""

# For direct navigation, Chrome builds its own document around a <video>.
NAV = """() => {
  const v = document.querySelector('video');
  if (!v) return {noVideoElement: true, body: document.body.innerText.slice(0,200)};
  const q = v.getVideoPlaybackQuality ? v.getVideoPlaybackQuality() : null;
  return {readyState: v.readyState, videoWidth: v.videoWidth,
          duration: +(v.duration||0).toFixed(2),
          totalVideoFrames: q ? q.totalVideoFrames : null,
          error: v.error ? v.error.code : null};
}"""


class PlainServer:
    """python -m http.server: answers Range with 200 and the whole file."""

    def __init__(self):
        self.port = free_port()
        self.proc = None

    def __enter__(self):
        self.proc = subprocess.Popen(
            [DLC_PY, "-m", "http.server", str(self.port)], cwd=ROOT,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(80):
            try:
                with contextlib.closing(socket.create_connection(
                        ("127.0.0.1", self.port), timeout=0.25)):
                    break
            except OSError:
                time.sleep(0.25)
        return self

    @property
    def base(self):
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *a):
        if self.proc:
            self.proc.terminate()
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=10)


def range_check(base, path):
    """Does this server honour a Range request? 206 = yes, 200 = whole file."""
    import urllib.request
    req = urllib.request.Request(base + path, headers={"Range": "bytes=0-99"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return {"status": r.status,
                    "content_range": r.headers.get("Content-Range"),
                    "content_length": r.headers.get("Content-Length")}
    except Exception as e:                                        # noqa: BLE001
        return {"error": str(e)[:150]}


def main():
    shutil.copyfile(MASTER, TMP_VID)
    with open(TMP_HTML, "w", encoding="utf-8") as f:
        f.write(PAGE)
    file_html = "file:///" + TMP_HTML.replace("\\", "/")
    file_vid = "file:///" + TMP_VID.replace("\\", "/")
    file_rev = "file:///" + os.path.join(ROOT, "reviewer", "bout_reviewer.html").replace("\\", "/")
    R = {}
    try:
        with Server() as srv, PlainServer() as plain, sync_playwright() as p:
            R["_range_serve_reviewer"] = range_check(srv.base, "/_probe_master_tmp.mp4")
            R["_range_http_server"] = range_check(plain.base, "/_probe_master_tmp.mp4")
            print("serve_reviewer Range ->", R["_range_serve_reviewer"])
            print("http.server    Range ->", R["_range_http_server"])

            b = p.chromium.launch()
            pg = b.new_page()

            # --- bare element, three transports
            pg.goto(srv.base + "/_probe_bare_tmp.html", wait_until="load")
            R["http206 + bare <video>"] = pg.evaluate(BARE, "/_probe_master_tmp.mp4")
            pg.goto(plain.base + "/_probe_bare_tmp.html", wait_until="load")
            R["http200 + bare <video>  (python -m http.server)"] = \
                pg.evaluate(BARE, plain.base + "/_probe_master_tmp.mp4")
            pg.goto(file_html, wait_until="load")
            R["file:// + bare <video>"] = pg.evaluate(BARE, file_vid)

            # --- direct navigation, "opened the video itself"
            for label, url in (("http206 direct navigation to .mp4",
                                srv.base + "/_probe_master_tmp.mp4"),
                               ("file:// direct navigation to .mp4", file_vid)):
                try:
                    pg.goto(url, wait_until="load", timeout=60000)
                    pg.wait_for_timeout(3500)
                    pg.evaluate("() => { const v=document.querySelector('video');"
                                " if (v) { v.muted=true; v.currentTime=20; } }")
                    pg.wait_for_timeout(3500)
                    R[label] = pg.evaluate(NAV)
                except Exception as e:                            # noqa: BLE001
                    R[label] = {"navError": str(e)[:200]}

            # --- the reviewer itself, both transports, video via File input
            from pw_harness import start_session
            for label, base in (("http206 + reviewer + File input", srv.base),
                                ("file:// + reviewer + File input", None)):
                try:
                    if base:
                        err = start_session(pg, base, mode="review",
                                            video=TMP_VID, bouts=BOUTS,
                                            pose=POSE, fps=15, reviewer="TEST")
                    else:
                        # start_session goes through base + "/bout_reviewer.html";
                        # for file:// the page is opened directly instead.
                        pg.goto(file_rev, wait_until="load")
                        pg.set_input_files("#fVideo", TMP_VID)
                        pg.set_input_files("#fBouts", BOUTS)
                        pg.set_input_files("#fPose", POSE)
                        pg.fill("#iFps", "15")
                        pg.fill("#iReviewer", "TEST")
                        pg.fill("#iPad", "1.5")
                        pg.click("#btnStart")
                        pg.wait_for_selector("#app", state="visible", timeout=45000)
                        err = ""
                    pg.wait_for_timeout(2500)
                    pg.evaluate("() => { document.getElementById('vid').currentTime = 20; }")
                    pg.wait_for_timeout(2500)
                    R[label] = pg.evaluate("""() => {
                        const v = document.getElementById('vid');
                        const q = v.getVideoPlaybackQuality ? v.getVideoPlaybackQuality() : null;
                        const o = {readyState: v.readyState, videoWidth: v.videoWidth,
                                   duration: +(v.duration||0).toFixed(2),
                                   src_scheme: (v.currentSrc||'').split(':')[0],
                                   totalVideoFrames: q ? q.totalVideoFrames : null,
                                   banner: (document.getElementById('banner')||{}).innerText||'',
                                   vidMsg: (document.getElementById('vidMsg')||{}).innerText||''};
                        const c=document.createElement('canvas'); c.width=160;c.height=90;
                        const x=c.getContext('2d',{willReadFrequently:true});
                        try { x.drawImage(v,0,0,c.width,c.height);
                              const d=x.getImageData(0,0,c.width,c.height).data,l=[];
                              for(let i=0;i<d.length;i+=4) l.push(0.299*d[i]+0.587*d[i+1]+0.114*d[i+2]);
                              const n=l.length,m=l.reduce((a,b)=>a+b,0)/n;
                              o.mean=+m.toFixed(2);
                              o.stdev=+Math.sqrt(l.reduce((a,b)=>a+(b-m)*(b-m),0)/n).toFixed(2);
                        } catch(e){ o.readError=String(e).slice(0,120); }
                        return o;
                    }""")
                    R[label]["setup_error"] = err
                except Exception as e:                            # noqa: BLE001
                    R[label] = {"error": f"{type(e).__name__}: {str(e)[:250]}"}
            b.close()
    finally:
        for f_ in (TMP_VID, TMP_HTML):
            if os.path.exists(f_):
                os.remove(f_)

    for k, v in R.items():
        if k.startswith("_"):
            continue
        print(f"  {k:52s} frames={v.get('totalVideoFrames')} "
              f"rs={v.get('readyState')} stdev={v.get('stdev')} "
              f"{v.get('loaded','')} {v.get('error','')}{v.get('readError','')[:28]}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1)
    return R


if __name__ == "__main__":
    main()
