"""Shared Playwright harness for Phase 3a browser verification of
bout_reviewer.html against ACCEPTANCE_CASES.md.

Runs in the ISOLATED venv only:
    C:\\Users\\labuser\\Documents\\dhiaa_dlc_tools\\pwenv\\Scripts\\python.exe
The `dlc` and `simba_env` conda envs are production and must never be touched.

Serving is via serve_reviewer.py (HTTP 206 on Range). `python -m http.server`
returns 200 and the whole file, which breaks video seeking and would produce
failures belonging to the server rather than the tool.
"""

import contextlib
import json
import os
import socket
import subprocess
import sys
import time

# Derived from __file__ (Phase 3a, 2026-08-12): tests/ is one level below
# the repo root. No hardcoded root remains to go stale.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DLC_PY = r"C:\Users\labuser\miniconda3\envs\dlc\python.exe"
BROWSERS = r"C:\Users\labuser\Documents\dhiaa_dlc_tools\pw-browsers"
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", BROWSERS)

VIDEO = os.path.join(ROOT, "data", "simba", "social_grooming",
                     "project_folder", "videos", "No108_Reunion.mp4")
BOUTS = os.path.join(ROOT, "out", "artifacts",
                     "reviewer_bouts_No108_Reunion_frac0.25.csv")
TRACE = os.path.join(ROOT, "out", "artifacts",
                     "reviewer_probtrace_No108_Reunion.csv")
PROTO = os.path.join(ROOT, "protocols", "blind_sampling_protocol.md")

# No108's frozen operating point, re-derived and cross-checked against
# phaseH_tau_vs_fraction.csv (dtau=0, dfrac=0) by make_reviewer_bouts.py.
TAU_NO108 = 0.00586345703125
# NO LONGER AN OPAQUE FIXTURE. This used to be any 64-hex string - specifically
# the SHA256 of the superseded 2026-08-06 draft - because the reviewer accepted
# anything that looked like a hash and nothing validated it against a file.
#
# As of 2026-08-10 blind mode pins EXPECTED_PROTOCOL_SHA256 and refuses a hash
# that does not match, so every blind-mode test must present the REAL frozen
# protocol hash. Kept in one place: tests import this rather than restating the
# literal, so an amended protocol is a one-line change here and not a hunt.
#
# Must equal bout_reviewer.html's EXPECTED_PROTOCOL_SHA256 and lab_config.yaml's
# blind_sampling.protocol_sha256. test_protocol_hash_constant.py asserts all
# three agree, so this drifting out of step fails loudly rather than silently
# refusing every session.
PROTO_SHA = "cf41cc766bacd6df8c04eb3147aede37292327383b149e893e2eb40f88f7b89a"

# A well-formed hash that is NOT the frozen protocol - for testing that the
# reviewer refuses it. Must never be a real protocol's hash.
WRONG_PROTO_SHA = "a9d428ceada9a2f1f2bc3d05ffd075353990d8ea08a93e46b2c719551d5c0e3b"


def free_port():
    with contextlib.closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """serve_reviewer.py on a free port. Range-capable; verified at startup."""

    def __init__(self, port=None):
        self.port = port or free_port()
        self.proc = None

    def __enter__(self):
        self.proc = subprocess.Popen(
            [DLC_PY, os.path.join(ROOT, "reviewer", "serve_reviewer.py"),
             "--port", str(self.port)],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(80):
            try:
                with contextlib.closing(socket.create_connection(
                        ("127.0.0.1", self.port), timeout=0.25)):
                    break
            except OSError:
                time.sleep(0.25)
        else:
            raise RuntimeError("serve_reviewer.py did not come up")
        return self

    @property
    def base(self):
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def start_session(page, base, *, mode="review", fps=15, reviewer="TEST",
                  bouts=BOUTS, video=VIDEO, trace=None, proto_hash=None,
                  tau=TAU_NO108, seed=20260806, ratio=1, strata=(0, 0, 0),
                  pad=1.5, pose=None, resume=None, expect_error=False,
                  wait_video=True):
    """Fill the setup form and start. Returns the setup error text (or "")."""
    page.goto(f"{base}/reviewer/bout_reviewer.html", wait_until="load")
    if mode == "blind":
        page.click("#mBlind")
    if video:
        page.set_input_files("#fVideo", video)
    if bouts:
        page.set_input_files("#fBouts", bouts)
    if trace:
        page.set_input_files("#fProb", trace)
    if pose:
        page.set_input_files("#fPose", pose)
    if resume:
        page.set_input_files("#fResume", resume)
    page.fill("#iFps", str(fps))
    page.fill("#iReviewer", reviewer)
    page.fill("#iPad", str(pad))
    if mode == "blind":
        if proto_hash:
            page.fill("#iProtoHash", proto_hash)
        page.fill("#iTau", str(tau))
        page.fill("#iSeed", str(seed))
        page.fill("#iRatio", str(ratio))
        page.fill("#iS1", str(strata[0]))
        page.fill("#iS2", str(strata[1]))
        page.fill("#iS3", str(strata[2]))
    page.click("#btnStart")

    if expect_error:
        page.wait_for_timeout(1200)
        return page.inner_text("#setupErr")

    page.wait_for_selector("#app", state="visible", timeout=30000)
    if wait_video and video:
        page.wait_for_function(
            "() => { const v = document.getElementById('vid');"
            "return v && v.readyState >= 1 && isFinite(v.duration) && v.duration > 0; }",
            timeout=45000)
    # `S` is a top-level `const` in a classic script: it is a global BINDING
    # but not a property of `window`, so `window.S` is undefined. Probe the
    # bare identifier instead.
    page.wait_for_function(
        "() => { try { return typeof S !== 'undefined' && !!S.queue; }"
        "catch (e) { return false; } }", timeout=15000)
    return ""


def state(page):
    return page.evaluate("""() => ({
        mode: S.mode, fps: S.fps, pad: S.pad, n: S.queue.length,
        duration: S.duration, idx: S.idx,
        sources: S.queue.map(q => q.source),
        ids: S.queue.map(q => q.id),
        starts: S.queue.map(q => q.start_s),
        decided: Object.keys(S.dec).length
    })""")


class Result:
    """Collects PASS / FAIL / NOT EXERCISED with evidence."""

    def __init__(self, path):
        self.path = path
        self.rows = []

    def add(self, case, verdict, title, evidence):
        assert verdict in ("PASS", "FAIL", "NOT EXERCISED")
        self.rows.append(dict(case=case, verdict=verdict, title=title,
                              evidence=evidence))
        print(f"  [{case:>2}] {verdict:<13} {title}")
        for line in str(evidence).splitlines():
            print(f"        {line}")
        sys.stdout.flush()

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.rows, f, indent=2)
        print(f"\nwrote {self.path}")
