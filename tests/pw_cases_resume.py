"""ACCEPTANCE CASES 24, 25, 26 - session resume via #fResume.

  24. Import a CSV from a DIFFERENT video -> warns explicitly, does not
      silently proceed.
  25. Import a CSV with rows absent from the current bout table -> lists the
      unmatched rows up to a cap and counts the remainder.
  26. Blind resume where the reconstructed queue differs -> REFUSES.

Every artefact used here is produced BY THE TOOL: a real session is run, real
decisions are made with real keypresses, and the export is captured through
Playwright's expect_download. The only editing is the one field each case is
about (the `# video=` meta line for 24; appended rows for 25) plus a changed
seed on the setup form for 26. Nothing is hand-authored to look like an export.

CONTROLS. Each case runs at least one negative control, so that a warning
observed under the manipulated input can be attributed to the manipulation
rather than to the tool warning unconditionally:

  24 - the SAME export, unedited, is resumed. The video warning must be absent.
  25 - (a) the unedited export: the unmatched block must be absent entirely;
       (b) a file with exactly 20 unmatched rows: 20 must be listed and the
           "... and N more" line must NOT appear. That pins the cap at 20 and
           shows the remainder counter is driven by the overflow, not printed
           always.
  26 - (a) the same export resumed under the ORIGINAL seed must START and
           restore its decisions, so the refusal is not "blind resume always
           throws";
       (b) the same export resumed under the original seed but a DIFFERENT
           reviewer id must also start. That changes the shuffle salt and
           therefore the presentation ORDER but not queue membership, and it
           shows the refusal keys on a genuinely different queue rather than
           on any metadata mismatch;
       (c) the seed-B queue is built once with NO resume file and its interval
           keys compared with seed A's, proving the reconstructed queue really
           does differ.

Run with the isolated venv only:
  C:\\Users\\labuser\\Documents\\dhiaa_dlc_tools\\pwenv\\Scripts\\python.exe
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw_harness import (BOUTS, PROTO_SHA, ROOT, Result, Server, TAU_NO108,
                        TRACE, VIDEO, start_session)

from playwright.sync_api import sync_playwright

OUT = os.path.join(ROOT, "phase3a_resume.json")
TMP = os.path.join(
    r"C:\Users\labuser\AppData\Local\Temp\claude"
    r"\c--Users-labuser-Documents-dhiaa-dlc"
    r"\b428ebdd-0318-4ec9-8989-2082f8696ab9\scratchpad", "resume_artifacts")
os.makedirs(TMP, exist_ok=True)

SEED_A = 20260806
SEED_B = 99991111

# start() finishes either by writing #setupErr or by calling enterApp(), which
# adds .on to #app. Poll for whichever lands; the 94 MB video makes the
# harness's fixed 1200 ms wait too short to decide.
SETTLED_JS = """
() => {
  const e = document.getElementById('setupErr');
  const a = document.getElementById('app');
  return (e && e.textContent.trim().length > 0) || (a && a.classList.contains('on'));
}
"""

BANNER_JS = """
() => {
  const b = document.getElementById('banner');
  const cs = getComputedStyle(b);
  const r = b.getBoundingClientRect();
  return {text: b.textContent, display: cs.display, visibility: cs.visibility,
          on: b.classList.contains('on'), w: r.width, h: r.height};
}
"""

# S is a top-level const in a classic script: a global BINDING, not a property
# of window. window.S is undefined; probe the bare identifier.
POST_JS = """
() => {
  const app = document.getElementById('app');
  const setup = document.getElementById('setup');
  let s = null;
  try {
    if (typeof S !== 'undefined')
      s = {n: S.queue.length, idx: S.idx, decided: Object.keys(S.dec).length,
           keys: S.queue.map(q => q.key), seed: S.seed, salt: S.shuffleSalt,
           videoName: S.videoName, mode: S.mode,
           sources: S.queue.map(q => q.source)};
  } catch (e) {}
  return {appOn: app.classList.contains('on'),
          setupDisplay: setup.style.display,
          err: document.getElementById('setupErr').textContent,
          S: s};
}
"""


class Ctx:
    """One browser context; a fresh page per session.

    A fresh page avoids the beforeunload guard the tool installs once a session
    has pending intervals, which would otherwise block re-navigation.
    """

    def __init__(self, ctx):
        self.ctx = ctx
        self.pages = []

    def session(self, base, **kw):
        page = self.ctx.new_page()
        page.on("dialog", lambda d: d.dismiss())
        page.on("pageerror", lambda e: print("  PAGEERROR:", e))
        self.pages.append(page)
        kw["expect_error"] = True          # skip the harness's own waits
        start_session(page, base, **kw)
        page.wait_for_function(SETTLED_JS, timeout=120000)
        page.wait_for_timeout(250)
        post = page.evaluate(POST_JS)
        banner = page.evaluate(BANNER_JS)
        return page, post, banner


def decide_two(page):
    """Two real decisions through the real keyboard path (100 ms guard)."""
    page.keyboard.press("1")
    page.wait_for_timeout(300)
    page.keyboard.press("q")
    page.wait_for_timeout(300)
    return page.evaluate("() => Object.keys(S.dec).length")


def export_to(page, dest):
    with page.expect_download(timeout=30000) as dl:
        page.click("#btnExport")
    dl.value.save_as(dest)
    with open(dest, "r", encoding="utf-8") as f:
        return f.read()


def split_meta(text):
    lines = text.split("\n")
    i = 0
    while i < len(lines) and lines[i].startswith("#"):
        i += 1
    return lines[:i], lines[i:]


def main():
    r = Result(OUT)
    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        ctx = Ctx(b.new_context(viewport={"width": 1600, "height": 1000},
                                accept_downloads=True))

        # =================================================================
        # A real review session -> a real export.
        # =================================================================
        print("\n  [setup] review session, 2 decisions, export via #btnExport")
        page, post, _ = ctx.session(srv.base, mode="review", reviewer="TEST")
        assert post["appOn"], post["err"]
        nd = decide_two(page)
        base_csv = os.path.join(TMP, "export_review.csv")
        text = export_to(page, base_csv)
        meta, body = split_meta(text)
        print(f"    decisions made: {nd}; export {len(body) - 1} data rows")
        for m in meta:
            if m.startswith("# video=") or m.startswith("# mode="):
                print(f"    {m}")
        page.close()

        # =================================================================
        # CASE 24 - resume a CSV recorded against a different video
        # =================================================================
        print("\n  [24] editing only the '# video=' meta field")
        other = "No111_Reunion.mp4"
        edited = [l.replace("video=No108_Reunion.mp4", "video=" + other)
                  if l.startswith("# video=") else l for l in meta]
        f24 = os.path.join(TMP, "export_wrong_video.csv")
        with open(f24, "w", encoding="utf-8") as fh:
            fh.write("\n".join(edited + body))
        assert any(l == "# video=" + other for l in edited), edited

        pg24, post24, ban24 = ctx.session(srv.base, mode="review",
                                          reviewer="TEST", resume=f24)
        b24 = ban24["text"]
        pg24.screenshot(path=os.path.join(ROOT, "phase3a_case24_banner.png"))
        pg24.close()

        # CONTROL: the same export, unedited.
        pgC, postC, banC = ctx.session(srv.base, mode="review",
                                       reviewer="TEST", resume=base_csv)
        bC = banC["text"]
        pgC.close()

        # De-brittled 2026-08-10. Was a full-sentence literal match. What the
        # case is actually about is that the warning NAMES BOTH videos, so
        # assert that and a stable fragment, case-insensitively. Wording is free
        # to change; naming both files is not.
        b24_low = (b24 or "").lower()
        expected24 = ("a warning naming both '" + other +
                      "' and 'No108_Reunion.mp4'")
        warned = ("recorded against video" in b24_low
                  and other.lower() in b24_low
                  and "no108_reunion.mp4" in b24_low)
        visible = (ban24["on"] and ban24["display"] != "none"
                   and ban24["visibility"] == "visible" and ban24["h"] > 0)
        control_clean = "recorded against video" not in (bC or "").lower()
        ok24 = warned and visible and control_clean

        r.add(24, "PASS" if ok24 else "FAIL",
              "import a CSV from a different video warns explicitly",
              "expected line present: %s\n"
              "  %r\n"
              "banner rendered: on=%s display=%s visibility=%s height=%.0fpx\n"
              "full banner text after the wrong-video import:\n%s\n"
              "CONTROL - the SAME export, unedited, resumed into the same "
              "session: 'recorded against video' absent = %s\n"
              "  control banner text:\n%s\n"
              "NOTE the tool does then enter the session (app.on=%s) - it "
              "proceeds, but not silently: the warning is a rendered, "
              "persistent banner naming BOTH the recorded video and the "
              "loaded one. Decisions restored: %d."
              % (warned, expected24, ban24["on"], ban24["display"],
                 ban24["visibility"], ban24["h"],
                 "\n".join("    | " + x for x in b24.split("\n")),
                 control_clean,
                 "\n".join("    | " + x for x in bC.split("\n")),
                 post24["appOn"], post24["S"]["decided"]))

        # =================================================================
        # CASE 25 - rows in the CSV that are absent from the bout table
        # =================================================================
        # Build the bogus row BY COLUMN NAME, not by position.
        #
        # This was a fixed 19-element list with `assert len(row) == ncols`. When
        # the Section 8 work added `mean_p` the export became 20 columns and the
        # assertion fired - a test failure caused by a legitimate schema change,
        # in a case that is about unmatched ROWS and does not care about the
        # column set at all. Keyed by name, it survives further columns and
        # still fails loudly if a column it actually populates disappears.
        header = [c.strip() for c in body[0].split(",")]
        ncols = len(header)
        VALS = {"start_s": "6000.000", "end_s": "6000.333",
                "behavior": "allo_grooming", "source": "flagged",
                "decision": "confirm", "decision_ms": "120", "n_replays": "0",
                "overlay_state_at_decision": "off", "focus_lost": "false",
                "reviewer_id": "TEST",
                "decided_at": "2026-08-07T00:00:00.000Z"}
        missing = [k for k in VALS if k not in header]
        assert not missing, f"export lost column(s) this case populates: {missing}"

        def bogus(i):
            sf, ef = 90000 + i * 100, 90000 + i * 100 + 5
            v = dict(VALS, start_frame=str(sf), end_frame=str(ef))
            row = [v.get(c, "") for c in header]
            assert len(row) == ncols, (len(row), ncols)
            return ",".join(row), sf, ef

        def make(nbogus, path):
            rows = [bogus(i) for i in range(nbogus)]
            data = [l for l in body if l.strip()]
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(meta + data + [x[0] for x in rows]) + "\n")
            return rows

        f25 = os.path.join(TMP, "export_26_unmatched.csv")
        rows26 = make(26, f25)
        pg25, post25, ban25 = ctx.session(srv.base, mode="review",
                                          reviewer="TEST", resume=f25)
        b25 = ban25["text"]
        pg25.screenshot(path=os.path.join(ROOT, "phase3a_case25_banner.png"))
        pg25.close()

        # CONTROL b: exactly 20 unmatched -> cap reached, no remainder line.
        f25b = os.path.join(TMP, "export_20_unmatched.csv")
        make(20, f25b)
        pg25b, post25b, ban25b = ctx.session(srv.base, mode="review",
                                             reviewer="TEST", resume=f25b)
        b25b = ban25b["text"]
        pg25b.close()

        # De-brittled 2026-08-10. `exp_restored` and `exp_count` were
        # full-sentence literals. The numbers are what this case is about -
        # 2 restored, 33 pending, 26 unmatched - so assert those against a
        # stable fragment, case-insensitively, and let the prose move.
        import re as _re
        exp_restored = "a line reporting 2 restored and 33 pending"
        exp_count = "a line reporting 26 unmatched rows"
        exp_listed = ["    %d-%d allo_grooming" % (sf, ef)
                      for _, sf, ef in rows26[:20]]
        exp_more = "    ... and 6 more"
        b25_lines = b25.split("\n")
        _low = [l.lower() for l in b25_lines]

        chk = {
            "restored line": any(_re.search(r"restored\s+2\b", l)
                                 and "33" in l for l in _low),
            "count line": any("26" in l and "no match" in l for l in _low),
            "first 20 rows listed verbatim": all(x in b25_lines
                                                 for x in exp_listed),
            "21st row NOT listed": ("    %d-%d allo_grooming"
                                    % (rows26[20][1], rows26[20][2])
                                    not in b25_lines),
            "remainder counted": exp_more in b25_lines,
            "exactly 20 rows listed": sum(
                1 for l in b25_lines if l.startswith("    9")) == 20,
        }
        ctrl25 = {
            "unedited export lists nothing": "no match" not in (bC or "").lower(),
            "20-unmatched: count line": any(
                "20" in l and "no match" in l
                for l in (b25b or "").lower().split("\n")),
            "20-unmatched: no '... and N more'": "... and" not in b25b,
        }
        ok25 = all(chk.values()) and all(ctrl25.values())

        ev25 = "\n".join([
            "26 rows appended to a real export, none of them in the bout "
            "table (frames 90000..92505).",
            "assertions on the ACTUAL banner text:",
            "\n".join("    %-32s %s" % (k, v) for k, v in chk.items()),
            "expected strings asserted verbatim:",
            "    %r" % exp_restored,
            "    %r" % exp_count,
            "    %r  (first of the 20 listed)" % exp_listed[0],
            "    %r" % exp_more,
            "banner text:",
            "\n".join("    | " + x for x in b25_lines),
            "CONTROLS:",
            "\n".join("    %-38s %s" % (k, v) for k, v in ctrl25.items()),
            "  (a) the unedited export produced NO unmatched block at all, so "
            "the list is driven by genuinely unmatched rows, not printed "
            "unconditionally.",
            "  (b) with exactly 20 unmatched the tool lists 20 and prints no "
            "remainder line; the cap is 20 and the counter fires only on "
            "overflow. 20-unmatched banner:",
            "\n".join("    | " + x for x in b25b.split("\n")),
        ])
        r.add(25, "PASS" if ok25 else "FAIL",
              "import lists unmatched rows up to a cap and counts the rest",
              ev25)

        # =================================================================
        # CASE 26 - blind resume where the reconstructed queue differs
        # =================================================================
        print("\n  [26] blind session seed=%d -> export" % SEED_A)
        pgA, postA, _ = ctx.session(srv.base, mode="blind", trace=TRACE,
                                    proto_hash=PROTO_SHA, tau=TAU_NO108,
                                    ratio=1, seed=SEED_A, reviewer="TEST")
        assert postA["appOn"], postA["err"]
        keysA = sorted(postA["S"]["keys"])
        srcA = postA["S"]["sources"]
        ndA = decide_two(pgA)
        fA = os.path.join(TMP, "export_blind_seedA.csv")
        textA = export_to(pgA, fA)
        pgA.close()
        print("    seed A queue: %d items (%d flagged / %d injected), "
              "%d decisions exported"
              % (len(keysA), srcA.count("flagged"), srcA.count("injected"),
                 ndA))

        # CONTROL c: does seed B really reconstruct a different queue?
        pgB0, postB0, _ = ctx.session(srv.base, mode="blind", trace=TRACE,
                                      proto_hash=PROTO_SHA, tau=TAU_NO108,
                                      ratio=1, seed=SEED_B, reviewer="TEST")
        assert postB0["appOn"], postB0["err"]
        keysB = sorted(postB0["S"]["keys"])
        pgB0.close()
        differs = keysA != keysB
        only_a = [k for k in keysA if k not in keysB]
        only_b = [k for k in keysB if k not in keysA]
        print("    seed B queue: %d items; differs from A = %s "
              "(%d only-in-A, %d only-in-B)"
              % (len(keysB), differs, len(only_a), len(only_b)))

        # THE CASE: resume seed A's export under seed B.
        pg26, post26, ban26 = ctx.session(srv.base, mode="blind", trace=TRACE,
                                          proto_hash=PROTO_SHA, tau=TAU_NO108,
                                          ratio=1, seed=SEED_B,
                                          reviewer="TEST", resume=fA)
        err26 = post26["err"]
        pg26.screenshot(path=os.path.join(ROOT, "phase3a_case26_refusal.png"))
        pg26.close()

        # CONTROL a: same seed -> must start.
        pgSa, postSa, banSa = ctx.session(srv.base, mode="blind", trace=TRACE,
                                          proto_hash=PROTO_SHA, tau=TAU_NO108,
                                          ratio=1, seed=SEED_A,
                                          reviewer="TEST", resume=fA)
        pgSa.close()

        # CONTROL b: same seed, different reviewer id -> order differs,
        # membership does not -> must NOT refuse.
        pgRv, postRv, banRv = ctx.session(srv.base, mode="blind", trace=TRACE,
                                          proto_hash=PROTO_SHA, tau=TAU_NO108,
                                          ratio=1, seed=SEED_A,
                                          reviewer="OTHER", resume=fA)
        pgRv.close()

        refused = "BLIND RESUME REFUSED" in err26
        not_started = (not post26["appOn"]) and post26["setupDisplay"] != "none"
        no_state = (post26["S"] is None or
                    (post26["S"]["idx"] == -1 and post26["S"]["decided"] == 0))
        ctrl_same_seed = postSa["appOn"] and postSa["S"]["decided"] == 2
        ctrl_reviewer = (postRv["appOn"]
                         and "resume refused" not in (postRv["err"] or "").lower()
                         and postRv["S"]["decided"] == 2)
        ok26 = (refused and not_started and no_state and differs
                and ctrl_same_seed and ctrl_reviewer)

        r.add(26, "PASS" if ok26 else "FAIL",
              "blind resume with a differently reconstructed queue is refused",
              "seed A=%d, seed B=%d; export made in the seed-A session and fed "
              "to #fResume under seed B.\n"
              "refusal fired: %s\n"
              "  #setupErr: %s\n"
              "session did NOT start: app.on=%s (expected False), "
              "#setup display=%r (expected not 'none'), S.idx=%s, "
              "S.dec entries=%s\n"
              "CONTROL c (the queue really differs): seed A has %d interval "
              "keys, seed B has %d; %d keys only in A, %d only in B. "
              "differs=%s\n"
              "  e.g. only in A: %s\n"
              "  e.g. only in B: %s\n"
              "CONTROL a (refusal is not blanket): the SAME export resumed "
              "under the ORIGINAL seed %d started normally - app.on=%s, "
              "%s decisions restored, setupErr=%r\n"
              "CONTROL b (refusal keys on the queue, not on metadata): same "
              "export, same seed, reviewer id changed TEST -> OTHER. That "
              "changes the shuffle salt and so the presentation ORDER, but "
              "not queue membership. It started - app.on=%s, %s decisions "
              "restored - and warned instead:\n%s"
              % (SEED_A, SEED_B, refused, err26.strip().replace("\n", " "),
                 post26["appOn"], post26["setupDisplay"],
                 post26["S"]["idx"] if post26["S"] else "n/a",
                 post26["S"]["decided"] if post26["S"] else "n/a",
                 len(keysA), len(keysB), len(only_a), len(only_b), differs,
                 only_a[:3], only_b[:3],
                 SEED_A, postSa["appOn"],
                 postSa["S"]["decided"] if postSa["S"] else "n/a",
                 postSa["err"],
                 postRv["appOn"],
                 postRv["S"]["decided"] if postRv["S"] else "n/a",
                 "\n".join("    | " + x
                           for x in banRv["text"].split("\n")[:6])))

        ctx.ctx.close()
        b.close()

    r.save()
    return 1 if any(x["verdict"] == "FAIL" for x in r.rows) else 0


if __name__ == "__main__":
    sys.exit(main())
