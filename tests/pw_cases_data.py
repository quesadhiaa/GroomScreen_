"""ACCEPTANCE CASES 8 and 9 - the two data-handling cases about the VIDEO.

  8. Video shorter than the bout table implies
     "Detected and flagged on load with a specific message naming the
      mismatch. Does not silently truncate the queue."

  9. Video fails to load
     "Explicit error banner. Not a silent black rectangle. The 15 s timeout
      fires."

Both are driven in a real Chromium via Playwright against bout_reviewer.html
served by serve_reviewer.py (HTTP 206 on Range).

FIXTURES. Case 8 needs a video that is genuinely shorter than the bout table.
It is produced honestly by stream-copying the first 60 s of the real recording:

    ffmpeg -i No108_Reunion.mp4 -t 60 -c copy _case8_short60_No108_Reunion.mp4

so the frames are the real ones, only fewer of them. The real table
reviewer_bouts_No108_Reunion_frac0.25.csv runs to 858.60 s, so the mismatch is
858.60 s of table against ~60.07 s of video. Case 9 needs an undecodable file;
_case9_not_a_video.mp4 is written as plain bytes with an .mp4 name - it is not
a video and is not claimed to be one.

CASE 9 HAS TWO BRANCHES, and the tool reaches only one per run (setup.start
races vid.onerror against a 15 s setTimeout, and whichever fires first sets
`settled`):

  9a  onerror   - undecodable file, banner "VIDEO FAILED TO LOAD".
  9b  timeout   - the source never yields metadata, banner "VIDEO METADATA
                  TIMED OUT after 15 s".

9b cannot be reached with a File, because a blob URL hits EOF in milliseconds
and the demuxer then errors: every local file lands on the onerror branch. The
timeout branch only exists for a source that STALLS. So the stall is injected
at the environment level, not in the tool: URL.createObjectURL is stubbed to
hand back a URL served by a socket server that sends video/mp4 headers and then
never sends a byte. The tool's own code is untouched, the file supplied is the
real, good recording, and the only difference from a normal run is that its
bytes never arrive. That is disclosed in the evidence rather than glossed.

CONTROLS (per the reporting rule - a FAIL must be distinguished from a test
artifact, and so must a PASS):

  ctl-A  negative control, run in every case: the identical flow with the FULL
         900 s video and no stub raises NO banner at all. So a banner is caused
         by the fixture, not emitted on every session.
  ctl-B  case 8: the browser's own S.duration is cross-checked against ffprobe
         on the trimmed file, so "the video is 60.07 s" is a real property of
         the fixture and not a number the test invented.
  ctl-C  case 8: queue length is compared against the CSV row count read from
         disk AND against the queue length of the full-video control run. A
         truncation would show as 35 -> fewer.
  ctl-D  case 9a: vid.error.code is read back. Code 4
         (MEDIA_ERR_SRC_NOT_SUPPORTED) proves the browser genuinely rejected
         the file, so the banner reports a real failure.
  ctl-E  case 9b: at the moment the banner appeared, readyState / networkState
         / vid.error and the recorded media-event list are captured. If no
         'loadedmetadata' and no 'error' ever fired and the element is still
         NETWORK_LOADING with readyState 0, then nothing but the 15 s timer
         could have ended the wait - which is exactly the claim.

Timing is measured IN THE PAGE (a MutationObserver on #banner minus the video
'loadstart' timestamp), not by Playwright wall clock, so form-filling and IPC
latency cannot be mistaken for the tool's 15 s.
"""

import csv
import json
import os
import re
import socketserver
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw_harness import (BOUTS, ROOT, Result, Server, VIDEO, free_port,
                        start_session, state)

from playwright.sync_api import sync_playwright

OUT = os.path.join(ROOT, "phase3a_data.json")
SHORT = os.path.join(ROOT, "tests", "fixtures", "_case8_short60_No108_Reunion.mp4")
BROKEN = os.path.join(ROOT, "tests", "fixtures", "_case9_not_a_video.mp4")

FFMPEG = r"C:\Users\labuser\Documents\Repository\ffmpeg\bin\ffmpeg.exe"
FFPROBE = r"C:\Users\labuser\Documents\Repository\ffmpeg\bin\ffprobe.exe"


# ------------------------------------------------------------------ fixtures
def ffprobe_duration(path):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def make_short_video():
    """First 60 s of the real recording, stream-copied (no re-encode)."""
    if not os.path.exists(FFMPEG):
        return None, "ffmpeg not found at " + FFMPEG
    if not os.path.exists(SHORT):
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", VIDEO,
                        "-t", "60", "-c", "copy", SHORT], check=True)
    return ffprobe_duration(SHORT), None


def make_broken_file():
    """NOT a video. Plain bytes under an .mp4 name - no container, no codec."""
    with open(BROKEN, "wb") as f:
        f.write(b"this file is not a video. bout_reviewer case 9 fixture.\n"
                * 4096)
    return os.path.getsize(BROKEN)


def bout_table_facts():
    with open(BOUTS, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    return len(rows), max(float(r["end_s"]) for r in rows)


# -------------------------------------------------------------- stall server
class StallServer:
    """Sends video/mp4 headers, then never sends a byte. The media element
    stays in NETWORK_LOADING and neither loadedmetadata nor error fires."""

    def __init__(self):
        self.port = free_port()
        self.log = []
        self.stop = threading.Event()
        self.srv = None

    def __enter__(self):
        outer = self

        class H(socketserver.BaseRequestHandler):
            def handle(self):
                try:
                    self.request.settimeout(5)
                    try:
                        req = self.request.recv(65536)
                    except OSError:
                        req = b""
                    first = req.decode("latin-1", "replace").split("\r\n")[0]
                    outer.log.append(first)
                    self.request.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: video/mp4\r\n"
                        b"Accept-Ranges: bytes\r\n"
                        b"Content-Length: 94013049\r\n"
                        b"Connection: keep-alive\r\n\r\n")
                    t0 = time.time()
                    while time.time() - t0 < 90 and not outer.stop.is_set():
                        time.sleep(0.2)
                except Exception:
                    pass

        self.srv = socketserver.ThreadingTCPServer(("127.0.0.1", self.port), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return self

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/stalled_video.mp4"

    def __exit__(self, *exc):
        self.stop.set()
        if self.srv:
            self.srv.shutdown()
            self.srv.server_close()


# ------------------------------------------------------------------ page JS
# NOTE: add_init_script evaluates the string as a SCRIPT, not as a function to
# call, so these two must be self-invoking. A bare `() => {...}` is a value
# expression that does nothing, and the probe would silently never install.
PROBE_JS = """
(() => {
  window.__probe = {ev: [], bannerAt: null, bannerText: null};
  const install = () => {
    const v = document.getElementById('vid'), b = document.getElementById('banner');
    if (!v || !b) return false;
    ['loadstart','loadedmetadata','loadeddata','canplay','error','stalled',
     'suspend','abort','emptied','progress','waiting'].forEach(t =>
      v.addEventListener(t, () => window.__probe.ev.push(
        {t: t, at: +performance.now().toFixed(1),
         readyState: v.readyState, networkState: v.networkState})));
    const mo = new MutationObserver(() => {
      if (window.__probe.bannerAt === null && b.textContent.trim() !== ''){
        window.__probe.bannerAt = +performance.now().toFixed(1);
        window.__probe.bannerText = b.textContent;
        window.__probe.atBanner = {readyState: v.readyState,
          networkState: v.networkState,
          err: v.error ? {code: v.error.code, msg: v.error.message} : null,
          duration: v.duration, currentSrc: v.currentSrc};
      }
    });
    mo.observe(b, {childList: true, characterData: true, subtree: true});
    return true;
  };
  if (!install()) document.addEventListener('DOMContentLoaded', install);
})();
"""

STUB_TMPL = """
(() => {
  const orig = URL.createObjectURL.bind(URL);
  window.__stallUsed = false;
  URL.createObjectURL = function(o){
    const ty = (o && o.type) ? String(o.type) : '';
    if (ty.indexOf('video') === 0){ window.__stallUsed = true; return "%s"; }
    return orig(o);
  };
})();
"""

READ_JS = """
() => {
  const b = document.getElementById('banner'), cs = getComputedStyle(b);
  const v = document.getElementById('vid');
  const app = document.getElementById('app');
  return {
    bannerText: b.textContent,
    bannerClass: b.className,
    bannerOn: b.classList.contains('on'),
    bannerDisplay: cs.display,
    bannerVisible: b.getClientRects().length > 0 && b.getBoundingClientRect().height > 0,
    vidMsg: document.getElementById('vidMsg').textContent,
    vidMsgVisible: document.getElementById('vidMsg').getClientRects().length > 0,
    appOn: app.classList.contains('on'),
    setupErr: document.getElementById('setupErr').textContent,
    qi: document.querySelectorAll('#queue .qi').length,
    qcount: document.getElementById('qcount').textContent,
    sDecided: document.getElementById('sDecided').textContent,
    vidReadyState: v.readyState, vidNetworkState: v.networkState,
    vidError: v.error ? {code: v.error.code, msg: v.error.message} : null,
    vidDuration: isFinite(v.duration) ? v.duration : null,
    vidSrcIsBlob: String(v.src).slice(0, 5) === 'blob:',
    probe: window.__probe || null,
    stallUsed: (typeof window.__stallUsed === 'undefined') ? null : window.__stallUsed
  };
}
"""

S_JS = """
() => {
  try {
    return {ok: true, n: S.queue.length, duration: S.duration,
            totalFrames: S.totalFrames, idx: S.idx, mode: S.mode,
            decided: Object.keys(S.dec).length,
            maxEnd: S.bouts.reduce((m, b) => Math.max(m, b.end_s), 0),
            ids: S.queue.map(q => q.id)};
  } catch (e) { return {ok: false, err: String(e)}; }
}
"""


def new_page(browser, stall_url=None):
    ctx = browser.new_context(viewport={"width": 1600, "height": 1000})
    if stall_url:
        ctx.add_init_script(STUB_TMPL % stall_url)
    ctx.add_init_script(PROBE_JS)
    page = ctx.new_page()
    page.on("pageerror", lambda e: print("  PAGEERROR:", e))
    return page


def wait_for_banner(page, timeout_s):
    """Poll the page for banner text. Returns the in-page probe or None."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        p = page.evaluate("() => window.__probe && window.__probe.bannerAt")
        if p is not None:
            return page.evaluate("() => window.__probe")
        page.wait_for_timeout(150)
    return None


MEDIA_ERR = {1: "MEDIA_ERR_ABORTED", 2: "MEDIA_ERR_NETWORK",
             3: "MEDIA_ERR_DECODE", 4: "MEDIA_ERR_SRC_NOT_SUPPORTED"}


def elapsed_ms(probe):
    """Milliseconds from the video element's 'loadstart' to the banner."""
    if not probe:
        return None
    ls = [e["at"] for e in probe["ev"] if e["t"] == "loadstart"]
    if not ls or probe.get("bannerAt") is None:
        return None
    return round(probe["bannerAt"] - ls[0], 1)


# ---------------------------------------------------------------------- main
def main():
    r = Result(OUT)
    n_rows, max_end = bout_table_facts()
    short_dur, ffmpeg_err = make_short_video()
    broken_bytes = make_broken_file()
    full_dur = ffprobe_duration(VIDEO)

    print(f"\n  fixtures")
    print(f"    bout table  : {BOUTS}")
    print(f"                  {n_rows} rows, max end_s = {max_end:.6f}")
    print(f"    full video  : {full_dur:.3f} s (ffprobe)")
    print(f"    short video : {SHORT}")
    print(f"                  {short_dur} s (ffprobe)" if short_dur else
          f"                  MISSING: {ffmpeg_err}")
    print(f"    broken file : {BROKEN} ({broken_bytes} bytes, not a video)\n")

    with Server() as srv, StallServer() as stall, sync_playwright() as p:
        b = p.chromium.launch()

        # ================= ctl-A : full video, no stub, no banner ==========
        page = new_page(b)
        start_session(page, srv.base, video=VIDEO, bouts=BOUTS)
        ctlA = page.evaluate(READ_JS)
        ctlA_S = page.evaluate(S_JS)
        print(f"  ctl-A (full {full_dur:.2f} s video): bannerOn="
              f"{ctlA['bannerOn']} text={ctlA['bannerText']!r} "
              f"S.duration={ctlA_S['duration']:.3f} n={ctlA_S['n']}\n")
        page.context.close()

        # ============================== CASE 8 =============================
        if short_dur is None:
            r.add(8, "NOT EXERCISED", "video shorter than the bout table implies",
                  f"could not build a short video: {ffmpeg_err}")
        else:
            page = new_page(b)
            start_session(page, srv.base, video=SHORT, bouts=BOUTS)
            d8 = page.evaluate(READ_JS)
            s8 = page.evaluate(S_JS)

            m = re.search(r"implies\s+([\d.]+)\s*s\s+but the video is\s+([\d.]+)\s*s",
                          d8["bannerText"])
            f8 = []
            if not d8["bannerOn"]:
                f8.append("no banner raised on load (#banner lacks class 'on')")
            if not d8["bannerVisible"] or d8["bannerDisplay"] == "none":
                f8.append(f"banner not visible: display={d8['bannerDisplay']} "
                          f"rects={d8['bannerVisible']}")
            if not m:
                f8.append("banner does not name the mismatch; text = "
                          + repr(d8["bannerText"]))
            else:
                said_table, said_video = float(m.group(1)), float(m.group(2))
                if abs(said_table - max_end) > 0.01:
                    f8.append(f"banner says the table implies {said_table} s "
                              f"but the CSV's max end_s is {max_end}")
                if abs(said_video - short_dur) > 0.06:
                    f8.append(f"banner says the video is {said_video} s but "
                              f"ffprobe says {short_dur}")
            if abs(s8["duration"] - short_dur) > 0.06:
                f8.append(f"S.duration {s8['duration']} disagrees with ffprobe "
                          f"{short_dur} - the browser did not load the short file")

            r.add(8, "FAIL" if f8 else "PASS",
                  "short video detected and flagged on load, naming the mismatch",
                  "\n".join(f8) + f"\nbanner: {d8['bannerText']!r}" if f8 else
                  f"banner raised on load, class={d8['bannerClass']!r} "
                  f"display={d8['bannerDisplay']} visible={d8['bannerVisible']}\n"
                  f"text: {d8['bannerText']!r}\n"
                  f"the message names BOTH sides of the mismatch: table "
                  f"{m.group(1)} s (CSV max end_s = {max_end:.6f}) vs video "
                  f"{m.group(2)} s (ffprobe = {short_dur}).\n"
                  f"ctl-B: browser S.duration = {s8['duration']:.6f} s, ffprobe "
                  f"= {short_dur} s - the fixture really is ~{short_dur:.0f} s.\n"
                  f"ctl-A: the same flow with the full {full_dur:.2f} s video "
                  f"raised NO banner (bannerOn={ctlA['bannerOn']}, text="
                  f"{ctlA['bannerText']!r}), so this message is caused by the "
                  f"short video, not printed on every session.")

            # ---- queue not truncated --------------------------------------
            f8b = []
            if s8["n"] != n_rows:
                f8b.append(f"queue holds {s8['n']} items for a {n_rows}-row "
                           f"bout table - rows were dropped")
            if d8["qi"] != n_rows:
                f8b.append(f"queue list rendered {d8['qi']} rows, expected {n_rows}")
            if d8["qcount"] != f"0/{n_rows}":
                f8b.append(f"queue counter reads {d8['qcount']!r}, expected "
                           f"'0/{n_rows}'")
            if ctlA_S["n"] != s8["n"]:
                f8b.append(f"full-video run queued {ctlA_S['n']} but short-video "
                           f"run queued {s8['n']}")

            # the strongest form of "not truncated": an interval that lies
            # entirely PAST the end of the short video is still reachable,
            # still seeks inside [0, duration], and is still decidable.
            past = [i for i, e in enumerate(
                page.evaluate("() => S.queue.map(q => q.start_s)"))
                if e > short_dur]
            pastinfo = {}
            if not past:
                f8b.append("no queue item starts past the end of the short "
                           "video - the fixture does not exercise the case")
            else:
                i = past[-1]
                page.evaluate("(i) => activate(i)", i)
                page.wait_for_timeout(400)
                pastinfo = page.evaluate("""(i) => ({
                    i: i, id: S.queue[i].id, start_s: S.queue[i].start_s,
                    end_s: S.queue[i].end_s, loop: S.loop,
                    currentTime: vid.currentTime, duration: vid.duration,
                    seekable: vid.seekable.length ? vid.seekable.end(0) : null
                })""", i)
                page.keyboard.press("1")
                page.wait_for_timeout(300)
                after = page.evaluate(
                    "(id) => ({dec: S.dec[id] || null,"
                    " total: Object.keys(S.dec).length, n: S.queue.length})",
                    pastinfo["id"])
                pastinfo["decision"] = after["dec"]
                pastinfo["decidedTotal"] = after["total"]
                if not after["dec"]:
                    f8b.append(f"item {i} (start {pastinfo['start_s']:.2f} s, "
                               f"past the {short_dur:.2f} s end) could not be "
                               f"decided")
                if pastinfo["loop"]["start"] < 0 or \
                        pastinfo["loop"]["end"] > short_dur + 0.01:
                    f8b.append(f"playback span {pastinfo['loop']} escapes "
                               f"[0, {short_dur}]")
                if not (0 <= pastinfo["currentTime"] <= short_dur + 0.01):
                    f8b.append(f"currentTime {pastinfo['currentTime']} outside "
                               f"[0, {short_dur}]")
                if after["n"] != n_rows:
                    f8b.append(f"queue length changed to {after['n']} after a "
                               f"decision on a past-the-end item")

            r.add(8, "FAIL" if f8b else "PASS",
                  "short video does not silently truncate the queue",
                  "\n".join(f8b) if f8b else
                  f"ctl-C: bout CSV on disk has {n_rows} rows; S.queue.length = "
                  f"{s8['n']}; queue list rendered {d8['qi']} .qi rows; counter "
                  f"reads {d8['qcount']!r}; the full-video control queued "
                  f"{ctlA_S['n']}. Nothing dropped.\n"
                  f"{len(past)} of {n_rows} intervals start after the video "
                  f"ends. The last of them (idx {pastinfo.get('i')}, "
                  f"{pastinfo.get('start_s'):.2f}-{pastinfo.get('end_s'):.2f} s) "
                  f"is still selectable: playback span clamped to "
                  f"{pastinfo.get('loop')}, currentTime "
                  f"{pastinfo.get('currentTime'):.4f} s, inside [0, "
                  f"{short_dur}].\n"
                  f"It was then decided from the keyboard and recorded: "
                  f"{json.dumps(pastinfo.get('decision'))[:160]}...\n"
                  f"decisions now {pastinfo.get('decidedTotal')}, queue still "
                  f"{s8['n']} items.")
            page.screenshot(path=os.path.join(ROOT, "phase3a_case8_short.png"))
            page.context.close()

        # ============================= CASE 9a =============================
        page = new_page(b)
        t0 = time.time()
        start_session(page, srv.base, video=BROKEN, bouts=BOUTS,
                      wait_video=False)
        wall_a = round((time.time() - t0) * 1000)
        pr = (wait_for_banner(page, 30) or page.evaluate("() => window.__probe")
              or {"ev": [], "bannerAt": None, "bannerText": None})
        d9 = page.evaluate(READ_JS)
        s9 = page.evaluate(S_JS)
        el_a = elapsed_ms(pr)
        evs_a = [(e["t"], e["at"]) for e in pr["ev"]]

        f9a = []
        if not d9["bannerOn"] or d9["bannerDisplay"] == "none" or \
                not d9["bannerVisible"]:
            f9a.append(f"no visible error banner: on={d9['bannerOn']} "
                       f"display={d9['bannerDisplay']} "
                       f"visible={d9['bannerVisible']}")
        # Match case-insensitively. The 2026-08-10 copy pass rewrote this
        # banner from "VIDEO FAILED TO LOAD" to sentence case; asserting on the
        # old literal made a passing tool look like a failure - the same
        # brittleness that already bit the "TIMED OUT" assertion at 9b, fixed
        # there in Phase 3c and missed here.
        if "video failed to load" not in (d9["bannerText"] or "").lower():
            f9a.append("banner does not say the video failed: "
                       + repr(d9["bannerText"]))
        if os.path.basename(BROKEN) not in d9["bannerText"]:
            f9a.append("banner does not name the file")
        if "video failed to load" not in (d9["vidMsg"] or "").lower():
            f9a.append(f"the video area carries no message (vidMsg="
                       f"{d9['vidMsg']!r}) - a silent black rectangle")
        if d9["vidError"] is None:
            f9a.append("the media element reports no error - the fixture was "
                       "not actually rejected, so this run proves nothing")
        if not s9["ok"] or s9["n"] != n_rows:
            f9a.append(f"session did not come up cleanly: {s9}")

        r.add(9, "FAIL" if f9a else "PASS",
              "undecodable video -> explicit error banner, not a black rectangle",
              "\n".join(f9a) + f"\nbanner={d9['bannerText']!r}" if f9a else
              f"fixture: {os.path.basename(BROKEN)} ({broken_bytes} bytes of "
              f"plain text under an .mp4 name).\n"
              f"#banner class={d9['bannerClass']!r} display="
              f"{d9['bannerDisplay']} visible={d9['bannerVisible']}\n"
              f"text: {d9['bannerText']!r}\n"
              f"#vidMsg = {d9['vidMsg']!r} (visible={d9['vidMsgVisible']}), so "
              f"the video area is labelled, not a silent black rectangle.\n"
              f"ctl-D: vid.error = {d9['vidError']} "
              f"({MEDIA_ERR.get((d9['vidError'] or {}).get('code'), '?')}), "
              f"networkState="
              f"{d9['vidNetworkState']}, readyState={d9['vidReadyState']} - the "
              f"browser genuinely refused the file, the banner is not cosmetic.\n"
              f"ctl-A: the same flow with the real video raised no banner at "
              f"all (bannerOn={ctlA['bannerOn']}).\n"
              f"the tool recovered: #app on={d9['appOn']}, queue "
              f"{s9['n']}/{n_rows} items, S.duration={s9['duration']}.\n"
              f"media events (ms from navigation): {evs_a}\n"
              f"banner appeared {el_a} ms after 'loadstart' (wall {wall_a} ms "
              f"for the whole start call) - i.e. via vid.onerror, far short of "
              f"the 15 s timer, which is the other branch tested below.")
        page.screenshot(path=os.path.join(ROOT, "phase3a_case9_broken.png"))
        page.context.close()

        # ============================= CASE 9b =============================
        # The 15 s timeout branch. See the module docstring for why the stall
        # must be injected below the tool: a File always reaches EOF and errors.
        page = new_page(b, stall_url=stall.url)
        t0 = time.time()
        start_session(page, srv.base, video=VIDEO, bouts=BOUTS,
                      wait_video=False)
        wall_b = round((time.time() - t0) * 1000)
        pr_b = (wait_for_banner(page, 40)
                or page.evaluate("() => window.__probe")
                or {"ev": [], "bannerAt": None, "bannerText": None})
        d9b = page.evaluate(READ_JS)
        s9b = page.evaluate(S_JS)
        el_b = elapsed_ms(pr_b)
        evs_b = [(e["t"], e["at"], e["readyState"], e["networkState"])
                 for e in pr_b["ev"]]
        at_banner = pr_b.get("atBanner")

        f9b = []
        if not d9b["stallUsed"]:
            f9b.append("the stall stub never ran - this run does not exercise "
                       "the timeout branch")
        if not d9b["bannerOn"] or not d9b["bannerVisible"]:
            f9b.append(f"no visible banner: on={d9b['bannerOn']} "
                       f"visible={d9b['bannerVisible']}")
        # Match case-insensitively. Phase 3c rewrote this banner from
        # "VIDEO METADATA TIMED OUT after 15 s." to sentence case; asserting on
        # the old literal made a passing tool look like a failure.
        if "timed out" not in (pr_b.get("bannerText") or "").lower():
            f9b.append("the 15 s timeout did not fire; first banner text was "
                       + repr(pr_b.get("bannerText")))
        if el_b is None or not (14000 <= el_b <= 22000):
            f9b.append(f"timeout fired at {el_b} ms after loadstart, not ~15000")
        fired = {e["t"] for e in pr_b["ev"]}
        if "loadedmetadata" in fired or "error" in fired:
            f9b.append(f"the media element settled on its own ({sorted(fired)}) "
                       "- the timer is not what ended the wait")
        if at_banner and at_banner["readyState"] != 0:
            f9b.append(f"readyState was {at_banner['readyState']} at banner "
                       "time - metadata had arrived after all")

        r.add(9, "FAIL" if f9b else "PASS",
              "stalled video source -> the 15 s metadata timeout fires",
              "\n".join(f9b) + f"\nprobe={json.dumps(pr_b)[:400]}" if f9b else
              f"fault injected BELOW the tool: URL.createObjectURL stubbed to "
              f"return {stall.url}, a socket server that sends video/mp4 "
              f"headers and then no bytes. The file handed to #fVideo is the "
              f"real, good {os.path.basename(VIDEO)}; the tool's own code is "
              f"unmodified. stub used = {d9b['stallUsed']}, stall server saw "
              f"{len(stall.log)} request(s): {stall.log[:3]}\n"
              f"banner text: {pr_b['bannerText']!r}\n"
              f"it appeared {el_b} ms after the video element's 'loadstart' "
              f"(wall {wall_b} ms for the whole start call) - the 15 s timer.\n"
              f"ctl-E: media events (t, ms, readyState, networkState): "
              f"{evs_b}\n"
              f"        at banner time: {json.dumps(at_banner)}\n"
              f"        no 'loadedmetadata' and no 'error' ever fired, "
              f"readyState 0 (HAVE_NOTHING) and networkState 2 "
              f"(NETWORK_LOADING): the element was still waiting, so only the "
              f"15 s timer could have released it. Without it the setup would "
              f"have hung forever.\n"
              f"ctl-A: the same flow WITHOUT the stub, same video, raised no "
              f"banner and reached S.duration={ctlA_S['duration']:.3f} s.\n"
              f"the tool then carried on: #app on={d9b['appOn']}, queue "
              f"{s9b['n']}/{n_rows}, S.duration={s9b['duration']}.\n"
              f"OBSERVATION (not a failure of this case): on the timeout branch "
              f"#vidMsg = {d9b['vidMsg']!r} - the setup code sets that label "
              f"only in the onerror branch, so the video area itself is blank "
              f"here and the banner is the sole notice. Also, the message "
              f"advises `python -m http.server`, which this project forbids "
              f"because it answers Range with 200 and breaks seeking.")
        page.screenshot(path=os.path.join(ROOT, "phase3a_case9_timeout.png"))
        page.context.close()
        b.close()

    r.save()
    return 1 if any(x["verdict"] == "FAIL" for x in r.rows) else 0


if __name__ == "__main__":
    sys.exit(main())
