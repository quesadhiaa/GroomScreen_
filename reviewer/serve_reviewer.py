"""Range-capable localhost server for browser-verifying bout_reviewer.html.

WHY NOT `python -m http.server`
-------------------------------
Measured 2026-08-07: `python -m http.server` answers a
`Range: bytes=0-1023` request with **HTTP 200 and the whole file**, not
HTTP 206 Partial Content. `SimpleHTTPRequestHandler` has never implemented
Range.

That matters here more than usual. HTML5 `<video>` seeking depends on 206.
Without it the browser must fetch the entire 94 MB MP4 before it can seek, and
`currentTime` assignment behaves inconsistently across browsers. Acceptance
cases 8-17 are largely about seeking landing on the right frame, so verifying
them behind a non-range server would produce failures that belong to the
server, not to the reviewer - the worst possible outcome for a verification
pass whose purpose is deciding whether the tool works.

USAGE
-----
    python serve_reviewer.py                 # port 8731, serves dhiaa_dlc\\
    python serve_reviewer.py --port 9000

Then open:
    http://127.0.0.1:8731/bout_reviewer.html

Load, in the setup form:
    bout table : reviewer_bouts_No108_Reunion_frac0.25.csv
    video      : dhiaa_simba/social_grooming/project_folder/videos/No108_Reunion.mp4
    fps        : 15

Ctrl-C to stop. Serves read-only over 127.0.0.1 only; it never binds a
routable interface and it refuses paths outside the served root.
"""

import argparse
import os
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

# Serve the REPO ROOT. This file moved into reviewer/ in the 2026-08-11
# consolidation; serving its own directory would hide review/ and the
# data the acceptance suite loads. The page URL is now
# /reviewer/bout_reviewer.html.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class RangeHandler(SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler + a correct single-range implementation."""

    protocol_version = "HTTP/1.1"

    def _send_common(self, ctype, length, extra=()):
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path) or not os.path.exists(path):
            return super().send_head()

        rng = self.headers.get("Range")
        if not rng:
            return super().send_head()

        m = RANGE_RE.fullmatch(rng.strip())
        if not m:
            self.send_error(400, "malformed Range header")
            return None

        size = os.path.getsize(path)
        start_s, end_s = m.group(1), m.group(2)
        if start_s == "":                      # suffix range: bytes=-N
            if end_s == "":
                self.send_error(400, "malformed Range header")
                return None
            length = min(int(end_s), size)
            start = size - length
            end = size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else size - 1
            end = min(end, size - 1)

        if start > end or start >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None

        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self._send_common(self.guess_type(path), end - start + 1,
                          extra=[("Content-Range", f"bytes {start}-{end}/{size}")])
        self._remaining = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        self._remaining = None
        while remaining > 0:
            chunk = source.read(min(64 * 1024, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)

    def log_message(self, fmt, *args):
        code = args[1] if len(args) > 1 else ""
        if str(code).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8731)
    a = ap.parse_args()

    os.chdir(ROOT)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), RangeHandler)
    print(f"serving {ROOT}")
    print(f"  http://127.0.0.1:{a.port}/bout_reviewer.html")
    print()
    print("  bout table : reviewer_bouts_No108_Reunion_frac0.25.csv")
    print("  video      : dhiaa_simba/social_grooming/project_folder/videos/"
          "No108_Reunion.mp4")
    print("  fps        : 15")
    print()
    print("Range requests answered with 206, which video seeking requires.")
    print("Ctrl-C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
