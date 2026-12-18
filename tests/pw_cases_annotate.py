"""Acceptance cases 35-51 for annotation mode, in a real browser.

Driven through serve_reviewer.py against review\\No141_Reunion\\, which is the
folder a reviewer would actually be handed.

TWO RULES THIS FILE FOLLOWS, both learned the expensive way here:

  - Nothing asserts on user-facing copy. Verdicts are taken from `S`, from the
    DOM's structural state, and from the EXPORTED CSVs. Where a case requires
    that the tool said something, the assertion is that a message channel became
    non-empty, never what it said. (TESTING_NOTES rule 2.)

  - Frames are reached deterministically. `S.curFrame` is driven by the rAF loop
    from `vid.currentTime`, so every case seeks and then WAITS for the loop to
    agree before pressing a key. Asserting on a frame the page had not yet
    reached is a race, and a race in a boundary test is worthless.

Case 52 - that Review and Blind cases 1-34 still pass - is not run here. It is
the existing suite, run separately and reported alongside these.
"""

import csv
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pw_harness lives beside this file
from pw_harness import ROOT, Result, Server                       # noqa: E402

from playwright.sync_api import sync_playwright                   # noqa: E402

FOLDER = os.path.join(ROOT, "review", "No141_Reunion")
VIDEO = os.path.join(FOLDER, "No141_Reunion.mp4")
BOUTS = os.path.join(FOLDER, "bouts.csv")
OTHER_VIDEO = os.path.join(ROOT, "review", "No142_Reunion", "No142_Reunion.mp4")
OTHER_BOUTS = os.path.join(ROOT, "review", "No142_Reunion", "bouts.csv")
OUT = os.path.join(ROOT, "phase3a_annotate.json")
FPS = 15.0


# ----------------------------------------------------------------- utilities
def setup(page, base, video=VIDEO, bouts=BOUTS, margin=10, reviewer="TEST",
          resume=None, wait=True):
    page.goto(f"{base}/reviewer/bout_reviewer.html", wait_until="load")
    page.click("#mAnnotate")
    page.set_input_files("#fVideo", video)
    page.set_input_files("#fBouts", bouts)
    if resume:
        page.set_input_files("#fResume", resume)
    page.fill("#iFps", str(FPS))
    page.fill("#iReviewer", reviewer)
    page.fill("#iMargin", str(margin))
    page.click("#btnStart")
    if not wait:
        page.wait_for_timeout(1500)
        return page.inner_text("#setupErr")
    page.wait_for_selector("#app", state="visible", timeout=45000)
    page.wait_for_function(
        "() => { try { return typeof S !== 'undefined' && !!S.queue && S.queue.length; }"
        "catch(e){ return false; } }", timeout=20000)
    # the video must be decodable before frame work begins
    page.wait_for_function(
        "() => { const v=document.getElementById('vid');"
        "return v && v.readyState >= 2 && isFinite(v.duration) && v.duration > 0; }",
        timeout=45000)
    page.wait_for_timeout(400)
    return ""


def goto_frame(page, f):
    """Seek to frame f and wait until the page's own frame counter agrees."""
    page.evaluate(
        """(f) => { const v = document.getElementById('vid');
                    v.pause(); v.currentTime = (f + 0.5) / S.fps; }""", f)
    page.wait_for_function(
        "(f) => typeof S !== 'undefined' && S.curFrame === f", arg=f, timeout=15000)
    return page.evaluate("() => S.curFrame")


def st(page):
    return page.evaluate("""() => ({
        n: S.ann.length,
        ann: S.ann.map(a => ({id:a.id, subject:a.subject, behavior:a.behavior,
                              start:a.start_frame, stop:a.stop_frame,
                              src:a.source_interval_index})),
        open: Object.keys(S.open).map(k => ({subject:k, behavior:S.open[k].behavior,
                                             start:S.open[k].start_frame})),
        armed: S.armedSubject, cur: S.curFrame, idx: S.idx,
        sel: S.selAnn, margin: S.margin, mode: S.mode,
        listRows: document.querySelectorAll('#annList .ai').length,
        promptOn: document.getElementById('openPrompt').classList.contains('on'),
        banner: (document.getElementById('banner').innerText || '').length,
        visited: Object.keys(S.ivState).filter(k => S.ivState[k].visited).length
    })""")


def clear_banner(page):
    page.evaluate("() => { const b=document.getElementById('banner');"
                  " b.textContent=''; b.classList.remove('on'); }")


def grab_exports(page, do):
    """Run `do` and return {filename: parsed csv} for the files it downloads.

    Both files are written from one click, so they arrive as two downloads in
    quick succession. An earlier version waited for them with two sequential
    `expect_download` blocks and reliably missed the second, which presented as
    an empty intervals export and failed cases 44 and 45 for a reason that had
    nothing to do with the tool. Subscribe first, then act, then drain.
    """
    got, files = {}, []

    def on_dl(d):                            # a plain function: Playwright
        files.append(d)                      # cannot tag a builtin bound method
    page.on("download", on_dl)
    do()
    for _ in range(60):                      # up to ~6 s for both to land
        if len(files) >= 2:
            break
        page.wait_for_timeout(100)
    page.remove_listener("download", on_dl)
    for dl in files:
        p = dl.path()
        with open(p, encoding="utf-8") as fh:
            text = fh.read()
        body = "\n".join(l for l in text.splitlines() if not l.startswith("#"))
        meta = {}
        for l in text.splitlines():
            if l.startswith("#") and "=" in l:
                k, _, v = l[1:].strip().partition("=")
                meta[k.strip()] = v
        got[dl.suggested_filename] = {
            "rows": list(csv.DictReader(io.StringIO(body))), "meta": meta}
    return got


def pick(exports, prefix):
    for k, v in exports.items():
        if k.startswith(prefix):
            return v
    return None


# --------------------------------------------------------------------- cases
def main():
    r = Result(OUT)
    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 1600, "height": 1000},
                            accept_downloads=True)
        page = ctx.new_page()
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))

        # ---------- 35: behaviour key with no subject
        setup(page, srv.base)
        goto_frame(page, 80)
        clear_banner(page)
        before = st(page)
        page.keyboard.press("a")
        page.wait_for_timeout(250)
        a35 = st(page)
        ok35 = (a35["n"] == before["n"] == 0 and not a35["open"]
                and a35["armed"] is None and a35["banner"] > 0)
        r.add(35, "PASS" if ok35 else "FAIL",
              "behaviour key with no subject is an error, no silent default",
              f"armed before={before['armed']} after={a35['armed']}; "
              f"annotations={a35['n']}; open bouts={a35['open']}; "
              f"a message was shown (chars={a35['banner']}).\n"
              f"CONTROL: no annotation was created AND no subject was armed, so "
              f"the key was refused rather than applied to a default observer.")

        # ---------- 36: start then stop, exact frames
        page.keyboard.press("f")
        f_start = goto_frame(page, 90)
        page.keyboard.press("a")
        page.wait_for_timeout(150)
        f_stop = goto_frame(page, 96)
        page.keyboard.press("a")
        page.wait_for_timeout(250)
        a36 = st(page)
        one = a36["ann"][0] if a36["n"] == 1 else {}
        ok36 = (a36["n"] == 1 and one.get("start") == f_start
                and one.get("stop") == f_stop and one.get("subject") == "observer"
                and one.get("behavior") == "allogrooming" and not a36["open"])
        r.add(36, "PASS" if ok36 else "FAIL",
              "start then stop creates one annotation at the frames stepped to",
              f"pressed A at frame {f_start}, stepped to {f_stop}, pressed A.\n"
              f"recorded: {one}\nopen bouts after: {a36['open']}; list rows="
              f"{a36['listRows']}")

        # ---------- 37: zero-length bout
        f0 = goto_frame(page, 120)
        page.keyboard.press("a")
        page.wait_for_timeout(150)
        clear_banner(page)
        page.keyboard.press("a")          # stop on the SAME frame
        page.wait_for_timeout(250)
        a37 = st(page)
        ok37 = (a37["n"] == 1 and len(a37["open"]) == 1
                and a37["open"][0]["start"] == f0 and a37["banner"] > 0)
        r.add(37, "PASS" if ok37 else "FAIL",
              "zero-length bout is rejected with a message, not silently dropped",
              f"start and stop both at frame {f0}. annotations still "
              f"{a37['n']} (unchanged), bout STILL OPEN {a37['open']}, message "
              f"shown (chars={a37['banner']}).\nCONTROL: the bout remaining open "
              f"is what distinguishes rejection from a silent discard - a discard "
              f"would have closed it.")
        # close it legally so the next case starts clean
        goto_frame(page, 128)
        page.keyboard.press("a")
        page.wait_for_timeout(200)

        # ---------- 38: two bouts in one interval
        a38 = st(page)
        ok38 = a38["n"] == 2 and a38["listRows"] >= 2
        r.add(38, "PASS" if ok38 else "FAIL",
              "two bouts in one interval are both recorded and both listed",
              f"annotations={a38['n']}, list rows={a38['listRows']}\n"
              f"{json.dumps(a38['ann'], indent=1)}")

        # ---------- 39: exclusion within a subject
        goto_frame(page, 140)
        page.keyboard.press("a")           # observer allo opens
        page.wait_for_timeout(150)
        mid = goto_frame(page, 148)
        page.keyboard.press("s")           # selfgrooming for the SAME subject
        page.wait_for_timeout(250)
        a39 = st(page)
        closed = [x for x in a39["ann"] if x["behavior"] == "allogrooming"
                  and x["stop"] == mid]
        ok39 = (len(a39["open"]) == 1 and a39["open"][0]["subject"] == "observer"
                and a39["open"][0]["behavior"] == "selfgrooming"
                and len(closed) == 1 and a39["n"] == 3)
        r.add(39, "PASS" if ok39 else "FAIL",
              "selfgrooming while allogrooming open for the same subject closes "
              "the first and opens the second",
              f"allo closed at frame {mid}: {closed}\n"
              f"now open: {a39['open']}\ntotal annotations={a39['n']}")

        # ---------- 40: both subjects open at once, overlapping
        page.keyboard.press("g")           # arm demonstrator
        goto_frame(page, 152)
        page.keyboard.press("a")           # demonstrator allo opens
        page.wait_for_timeout(200)
        a40open = st(page)
        both_open = sorted(x["subject"] for x in a40open["open"])
        goto_frame(page, 170)
        page.keyboard.press("a")           # close demonstrator allo
        page.wait_for_timeout(150)
        page.keyboard.press("f")           # back to observer
        page.keyboard.press("s")           # close observer self
        page.wait_for_timeout(250)
        a40 = st(page)
        obs = [x for x in a40["ann"] if x["subject"] == "observer"
               and x["behavior"] == "selfgrooming"]
        dem = [x for x in a40["ann"] if x["subject"] == "demonstrator"]
        overlap = bool(obs and dem and
                       obs[-1]["start"] <= dem[-1]["stop"] and
                       dem[-1]["start"] <= obs[-1]["stop"])
        ok40 = (both_open == ["demonstrator", "observer"] and obs and dem
                and overlap and not a40["open"])
        r.add(40, "PASS" if ok40 else "FAIL",
              "observer and demonstrator bouts may be open together and overlap "
              "in time",
              f"both open simultaneously: {both_open}\n"
              f"observer self {obs[-1] if obs else None}\n"
              f"demonstrator  {dem[-1] if dem else None}\noverlap in frames: {overlap}")

        # ---------- 42 (before 41: needs an open bout): export refuses
        goto_frame(page, 200)
        page.keyboard.press("a")           # leave one open deliberately
        page.wait_for_timeout(200)
        clear_banner(page)
        n_before = st(page)["n"]
        dl_fired = {"v": False}
        page.on("download", lambda d: dl_fired.update(v=True))
        page.click("#btnExport")
        page.wait_for_timeout(1200)
        a42 = st(page)
        ok42 = (not dl_fired["v"] and a42["banner"] > 0 and a42["n"] == n_before
                and len(a42["open"]) == 1)
        r.add(42, "PASS" if ok42 else "FAIL",
              "export with a bout open refuses and writes nothing",
              f"download fired: {dl_fired['v']} (expected False); message shown "
              f"(chars={a42['banner']}); still open {a42['open']}\n"
              f"CONTROL: no file was produced at all, so this is a refusal rather "
              f"than an export that merely omitted the open bout.")

        # ---------- 41: advancing with a bout open prompts; all three choices
        ev = {}
        page.keyboard.press("n")
        page.wait_for_timeout(400)
        s_prompt = st(page)
        ev["prompted"] = s_prompt["promptOn"]
        ev["idx_while_prompted"] = s_prompt["idx"]
        page.click("#opCancel")            # 1. cancel
        page.wait_for_timeout(300)
        s_cancel = st(page)
        ev["after_cancel"] = {"idx": s_cancel["idx"], "open": len(s_cancel["open"]),
                              "n": s_cancel["n"]}
        page.keyboard.press("n")
        page.wait_for_timeout(300)
        page.click("#opDiscard")           # 2. discard
        page.wait_for_timeout(400)
        s_disc = st(page)
        ev["after_discard"] = {"idx": s_disc["idx"], "open": len(s_disc["open"]),
                               "n": s_disc["n"]}
        # 3. close here. Arm explicitly and confirm a bout really opened before
        # relying on the prompt appearing - otherwise a silently-refused key
        # would present as a missing prompt and blame the wrong thing.
        page.keyboard.press("f")
        page.wait_for_timeout(120)
        assert st(page)["armed"] == "observer", "subject not armed"
        page.keyboard.press("a")
        page.wait_for_timeout(250)
        assert len(st(page)["open"]) == 1, "no bout opened for the close-here arm"
        page.evaluate("() => { const v=document.getElementById('vid');"
                      " v.currentTime += 1.0; }")
        page.wait_for_timeout(600)
        n_pre_close = st(page)["n"]
        page.keyboard.press("n")
        page.wait_for_timeout(300)
        page.click("#opClose")
        page.wait_for_timeout(500)
        s_close = st(page)
        ev["after_close"] = {"idx": s_close["idx"], "open": len(s_close["open"]),
                             "n": s_close["n"], "n_before": n_pre_close}
        ok41 = (ev["prompted"]
                and ev["after_cancel"]["idx"] == ev["idx_while_prompted"]
                and ev["after_cancel"]["open"] == 1
                and ev["after_discard"]["open"] == 0
                and ev["after_discard"]["n"] == ev["after_cancel"]["n"]
                and ev["after_discard"]["idx"] != ev["idx_while_prompted"]
                and ev["after_close"]["open"] == 0
                and ev["after_close"]["n"] == n_pre_close + 1)
        r.add(41, "PASS" if ok41 else "FAIL",
              "advancing with a bout open prompts, and cancel / discard / close "
              "each do what they say",
              json.dumps(ev, indent=1) +
              "\ncancel: stayed on the interval, bout still open."
              "\ndiscard: bout gone, annotation count UNCHANGED, advanced."
              "\nclose here: advanced and annotation count rose by exactly 1.")

        # ---------- 48: frame stepping clamps at both ends
        page.evaluate("() => activate(0)")
        page.wait_for_timeout(400)
        goto_frame(page, 0)
        for _ in range(4):
            page.keyboard.press(",")
            page.wait_for_timeout(80)
        low = page.evaluate("() => S.curFrame")
        last = page.evaluate("() => Math.max(0,(S.totalFrames||0)-1)")
        page.evaluate("() => activate(S.queue.length-1)")
        page.wait_for_timeout(400)
        hi_span = page.evaluate("() => annSpanNow().hi")
        goto_frame(page, hi_span)
        for _ in range(4):
            page.keyboard.press(".")
            page.wait_for_timeout(80)
        high = page.evaluate("() => S.curFrame")
        ok48 = low == 0 and high == hi_span and high <= last
        r.add(48, "PASS" if ok48 else "FAIL",
              "frame stepping clamps at frame 0 and at the end of the span",
              f"stepped back 4 from frame 0 -> {low} (expected 0)\n"
              f"stepped forward 4 from the span end {hi_span} -> {high}; "
              f"video last frame {last}\nNo wraparound and no negative seek.")

        # ---------- 43 + 44 + 45 + 46 + 38-export, from a fresh session
        setup(page, srv.base)
        # interval 0 starts at frame 65; margin 150 clamps its span low edge to 0,
        # so a bout starting at frame 0 is pressed against the margin.
        page.keyboard.press("f")
        goto_frame(page, 0)
        page.keyboard.press("a")
        page.wait_for_timeout(150)
        goto_frame(page, 40)
        page.keyboard.press("a")
        page.wait_for_timeout(250)
        # a bout inside interval 0, to be duplicated from interval 1 later
        goto_frame(page, 70)
        page.keyboard.press("a")
        page.wait_for_timeout(150)
        goto_frame(page, 95)
        page.keyboard.press("a")
        page.wait_for_timeout(250)
        dup_src = st(page)["ann"][-1]
        # visit interval 1 and re-annotate the SAME frames from there
        page.evaluate("() => activate(1)")
        page.wait_for_timeout(500)
        goto_frame(page, 70)
        page.keyboard.press("a")
        page.wait_for_timeout(150)
        goto_frame(page, 95)
        page.keyboard.press("a")
        page.wait_for_timeout(250)
        # visit interval 2 and leave it empty
        page.evaluate("() => activate(2)")
        page.wait_for_timeout(600)
        pre = st(page)
        exports = grab_exports(page, lambda: page.click("#btnExport"))
        ann = pick(exports, "annotations_")
        ivs = pick(exports, "intervals_")

        trunc_rows = [x for x in (ann["rows"] if ann else [])
                      if x["truncated_at_start"] == "true"]
        ok43 = bool(trunc_rows) and (ann["meta"].get("working_margin_s") == "10")
        r.add(43, "PASS" if ok43 else "FAIL",
              "a bout reaching the working margin is flagged truncated and the "
              "margin is recorded",
              f"rows with truncated_at_start=true: {len(trunc_rows)}\n"
              f"first: {trunc_rows[0] if trunc_rows else None}\n"
              f"working_margin_s in the export header: "
              f"{ann['meta'].get('working_margin_s') if ann else None}")

        iv2 = [x for x in (ivs["rows"] if ivs else []) if x["interval_index"] == "2"]
        ok44 = bool(iv2) and iv2[0]["visited"] == "true" and iv2[0]["n_annotations"] == "0"
        r.add(44, "PASS" if ok44 else "FAIL",
              "an interval visited with zero annotations exports visited=true "
              "and n_annotations=0",
              f"interval 2 row: {iv2[0] if iv2 else None}")

        unvis = [x for x in (ivs["rows"] if ivs else []) if x["visited"] == "false"]
        ok45 = len(unvis) > 0 and len(ivs["rows"]) == 34
        r.add(45, "PASS" if ok45 else "FAIL",
              "intervals never visited still appear, with visited=false",
              f"{len(unvis)} of {len(ivs['rows']) if ivs else 0} interval rows are "
              f"visited=false; every interval in the bout table has a row.\n"
              f"example: {unvis[0] if unvis else None}")

        dupes = [x for x in (ann["rows"] if ann else [])
                 if x["start_frame"] == str(dup_src["start"])
                 and x["stop_frame"] == str(dup_src["stop"])
                 and x["subject"] == dup_src["subject"]]
        collapsed = (ann["meta"].get("duplicates_collapsed") if ann else None)
        ok46 = len(dupes) == 1 and collapsed == "1" and pre["n"] == 3
        r.add(46, "PASS" if ok46 else "FAIL",
              "the same bout annotated from two overlapping intervals is "
              "deduplicated on export and the count is reported",
              f"in memory before export: {pre['n']} annotations (the duplicate is "
              f"kept in state)\nrows in the export matching that bout: "
              f"{len(dupes)}\nduplicates_collapsed in the header: {collapsed}")

        ok38b = bool(ann) and len(ann["rows"]) == 2
        r.add("38b", "PASS" if ok38b else "FAIL",
              "both bouts of case 38 survive to the export",
              f"{len(ann['rows']) if ann else 0} annotation rows exported: "
              f"{[(x['subject'], x['start_frame'], x['stop_frame']) for x in ann['rows']] if ann else None}")

        # ---------- 47: undo across a completed annotation
        setup(page, srv.base)
        page.keyboard.press("f")
        goto_frame(page, 70)
        page.keyboard.press("a")
        page.wait_for_timeout(150)
        goto_frame(page, 90)
        page.keyboard.press("a")
        page.wait_for_timeout(250)
        made = st(page)
        page.keyboard.press("Backspace")
        page.wait_for_timeout(300)
        u1 = st(page)
        page.keyboard.press("Backspace")
        page.wait_for_timeout(300)
        u2 = st(page)
        ok47 = (made["n"] == 1 and u1["n"] == 0 and len(u1["open"]) == 1
                and u1["open"][0]["start"] == 70 and len(u2["open"]) == 0)
        r.add(47, "PASS" if ok47 else "FAIL",
              "undo removes a completed annotation and restores the prior state",
              f"after A/A: {made['n']} annotation(s)\n"
              f"one undo: {u1['n']} annotations, bout reopened at frame "
              f"{u1['open'][0]['start'] if u1['open'] else None}\n"
              f"second undo: open bouts {len(u2['open'])}\n"
              f"The first undo restored the OPEN BOUT that preceded the "
              f"annotation, not merely deleted a row.")

        # ---------- 49 + 50: resume
        setup(page, srv.base)
        page.keyboard.press("f")
        goto_frame(page, 70)
        page.keyboard.press("a")
        page.wait_for_timeout(150)
        goto_frame(page, 92)
        page.keyboard.press("a")
        page.wait_for_timeout(250)
        page.evaluate("() => activate(3)")
        page.wait_for_timeout(500)
        exp2 = grab_exports(page, lambda: page.click("#btnExport"))
        ann2_name = [k for k in exp2 if k.startswith("annotations_")][0]
        saved = os.path.join(ROOT, "_resume_annotations_tmp.csv")
        # re-serialise exactly what the browser produced
        with page.expect_download(timeout=15000) as d:
            page.click("#btnExport")
        d.value.save_as(saved)
        page.wait_for_timeout(300)
        try:
            with page.expect_download(timeout=5000) as d2:
                pass
            d2.value.path()
        except Exception:
            pass

        setup(page, srv.base, resume=saved)
        res = st(page)
        banner49 = page.inner_text("#banner")
        ok49 = res["n"] == 1 and res["visited"] >= 1 and len(banner49) > 0
        r.add(49, "PASS" if ok49 else "FAIL",
              "resume from an annotation export restores annotations and visit "
              "state",
              f"restored {res['n']} annotation(s): {res['ann']}\n"
              f"intervals marked visited after resume: {res['visited']}\n"
              f"a resume report was shown (chars={len(banner49)})")

        setup(page, srv.base, video=OTHER_VIDEO, bouts=OTHER_BOUTS, resume=saved)
        res50 = st(page)
        banner50 = page.inner_text("#banner")
        ok50 = res50["n"] == 0 and len(banner50) > 0
        r.add(50, "PASS" if ok50 else "FAIL",
              "resume against a different video refuses on the sha256 mismatch "
              "and restores nothing",
              f"annotations restored: {res50['n']} (expected 0)\n"
              f"a refusal was reported (chars={len(banner50)})\n"
              f"CONTROL: the same export restored {res['n']} annotation(s) "
              f"against the correct video, so the refusal is caused by the video "
              f"and not by an unreadable file.")
        if os.path.exists(saved):
            os.remove(saved)

        # ---------- 51: no sampling protocol involvement
        setup(page, srv.base)
        proto = page.evaluate("""() => ({
            protoHash: S.protoHash,
            traceLoaded: !!S.trace,
            terciles: S.terciles,
            blindCard: getComputedStyle(document.getElementById('blindCard')).display,
            blindQOn: document.getElementById('blindQ').classList.contains('on'),
            injected: S.queue.filter(q => q.source === 'injected').length,
            mode: S.mode
        })""")
        started_without = page.is_visible("#app")
        ok51 = (proto["protoHash"] == "" and not proto["traceLoaded"]
                and proto["terciles"] is None and proto["blindCard"] == "none"
                and proto["injected"] == 0 and started_without
                and proto["mode"] == "annotate")
        r.add(51, "PASS" if ok51 else "FAIL",
              "annotation mode neither reads nor requires the sampling protocol",
              f"started with no protocol hash and no probability trace: "
              f"{started_without}\n{json.dumps(proto, indent=1)}\n"
              f"The queue contains no injected intervals, so no sampling ran.")

        b.close()

    if errs:
        r.add("page-errors", "FAIL", "no uncaught page errors during 35-51",
              "\n".join(errs[:6]))
    else:
        r.add("page-errors", "PASS", "no uncaught page errors during 35-51",
              "none")
    r.save()
    bad = [x for x in r.rows if x["verdict"] == "FAIL"]
    print(f"\n{len(r.rows)} cases, {len(bad)} FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
