"""ACCEPTANCE CASES 10-15 - Interaction (keyboard and navigation).

Driven in a real Chromium via Playwright against bout_reviewer.html served by
serve_reviewer.py (HTTP 206 on Range). Nothing here is verified by reading the
source: every verdict below is an observation of live browser state.

  10  rapid repeated keypresses      - hold a decision key; e.repeat ignored;
                                       100 ms guard active
  11  keys while focus is in a text input
  12  all intervals decided          - completion state, export prompt, no
                                       further auto-advance
  13  undo across an auto-advance    - correct interval, reason code + timing
                                       restored, repeated undo walks back
  14  frame step at frame 0 / final frame - clamps, no negative seek, no seek
                                       past duration
  15  frame step then play           - resumes from the stepped position

Key bindings, read out of the keydown handler before writing the test:
  decisions  1/y confirm | q,w,e,2,n reject | a,s,d,3,u uncertain
  navigate   ArrowLeft/Right, Space play/pause, , . step 1, < > step 10,
             - = rate, o overlay, [ ] corrected start/end, Backspace / Ctrl-Z undo

CONTROLS. Every negative observation ("nothing happened") is paired with a
positive control that would have made something happen, so that a passing
assertion cannot be an artefact of events never reaching the page:
  10  the held key's repeats are spread over ~1.4 s, far wider than the 100 ms
      guard, so only `e.repeat` can be suppressing them; and the same two keys
      that are swallowed when pressed 1-2 ms apart are re-sent 300 ms apart and
      DO both register.
  11  the identical keystrokes are re-sent with focus on <body> and do decide.
  13  S.idx is recorded immediately before the undo (it is 1, the auto-advanced
      item), so "returns to interval 0" cannot be "never left interval 0"; and
      the decision is overwritten with a different reason code before the undo,
      so "restored" cannot be "never changed".
  14  a mid-range step (frame 5000) is exercised in the same session, so
      "clamped at the ends" cannot be "stepping is dead".
  15  the loop is allowed to run to its end afterwards and observed to snap back
      to loop.start, so "did not jump to loop start" cannot be "looping is
      broken in this session".
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw_harness import BOUTS, ROOT, Result, Server, VIDEO, start_session, state

from playwright.sync_api import sync_playwright
from playwright.sync_api import TimeoutError as PWTimeout

OUT = os.path.join(ROOT, "phase3a_interaction.json")
SHOT = os.path.join(ROOT, "phase3a_interaction_done.png")
DL = os.path.join(ROOT, "phase3a_interaction_export.csv")

# ---------------------------------------------------------------- probes ----
# `S` and `vid` are top-level `const`s in a classic script: global BINDINGS but
# not properties of window. Use the bare identifiers.
# Registered in the BUBBLE phase at window, i.e. after the tool's own handler,
# so `defaultPrevented` reports whether the tool actually consumed the key.
LISTEN_JS = """() => {
  window.__ev = [];
  if (!window.__listening){
    window.addEventListener('keydown', e => window.__ev.push({
      key: e.key, repeat: e.repeat, t: performance.now(),
      tgt: e.target && e.target.tagName, def: e.defaultPrevented}), false);
    window.__listening = true;
  }
  return true;
}"""

SNAP_JS = """() => ({
  idx: S.idx, n: Object.keys(S.dec).length, hist: S.history.length,
  ids: S.queue.map(q => q.id),
  curId: S.queue[S.idx] ? S.queue[S.idx].id : null,
  dec: JSON.parse(JSON.stringify(S.dec)),
  doneOn: document.getElementById('done').classList.contains('on')
})"""

# Records every value assigned to vid.currentTime, by the app or by anything
# else. A negative seek or a seek past duration would be caught here even if the
# element silently clamped it, which reading vid.currentTime afterwards would
# not reveal.
INSTRUMENT_JS = """() => {
  if (!window.__instr){
    const d = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'currentTime');
    Object.defineProperty(vid, 'currentTime', {
      configurable: true,
      get(){ return d.get.call(this); },
      set(v){ window.__seeks.push(v); d.set.call(this, v); }
    });
    window.__instr = true;
  }
  window.__seeks = [];
  return true;
}"""

VID_JS = """() => ({
  paused: vid.paused, ct: vid.currentTime, cf: S.curFrame,
  dur: S.duration, vdur: vid.duration, totalFrames: S.totalFrames,
  loop: {start: S.loop.start, end: S.loop.end}, replays: S.replays,
  seeks: window.__seeks.slice()
})"""


def blur(page):
    page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); }")


def evlog(page, since=0):
    return page.evaluate("(i) => window.__ev.slice(i)", since)


def nev(page):
    return page.evaluate("() => window.__ev.length")


# =========================================================================
# 10 - rapid repeated keypresses
# =========================================================================
def case10(page, r):
    blur(page)
    page.evaluate(LISTEN_JS)
    s0 = page.evaluate(SNAP_JS)
    id_a = s0["ids"][s0["idx"]]
    f = []

    # ---- A. hold a decision key -----------------------------------------
    # Playwright sets repeat=true on every keydown after the first while the key
    # is still down, which is exactly what a held key produces. The repeats are
    # spread over ~1.4 s so that every one of them arrives MORE than 100 ms
    # after the decision: if e.repeat were not honoured, the 100 ms guard could
    # not save it and we would see ~13 decisions.
    m0 = nev(page)
    page.keyboard.down("y")
    for _ in range(4):                      # fast burst, like a real repeat
        page.keyboard.down("y")
    for _ in range(12):                     # slow spread, defeats the guard
        page.wait_for_timeout(120)
        page.keyboard.down("y")
    page.keyboard.up("y")
    page.wait_for_timeout(250)
    ev = evlog(page, m0)
    s1 = page.evaluate(SNAP_JS)
    reps = [e for e in ev if e["repeat"]]
    span = (ev[-1]["t"] - ev[0]["t"]) if len(ev) > 1 else 0
    new = s1["n"] - s0["n"]
    if new != 1:
        f.append(f"holding 'y' recorded {new} decisions, expected exactly 1")
    if s1["dec"].get(id_a, {}).get("decision") != "confirm":
        f.append(f"held key did not decide the active interval {id_a}: "
                 f"{s1['dec'].get(id_a)}")
    if len(reps) < 10:
        f.append(f"TEST ARTEFACT RISK: only {len(reps)} repeat events were "
                 f"delivered; the hold was not exercised")
    if span < 1000:
        f.append(f"TEST ARTEFACT RISK: repeats spanned only {span:.0f} ms, "
                 f"inside the 100 ms guard window")

    # ---- B. two DISTINCT decision keys < 100 ms apart --------------------
    idx_b = s1["idx"]
    id_b = s1["ids"][idx_b]
    id_c = s1["ids"][idx_b + 1]
    m1 = nev(page)
    page.keyboard.press("q")                # reject / contact_not_target
    page.keyboard.press("w")                # reject / different_behaviour
    page.wait_for_timeout(250)
    ev2 = evlog(page, m1)
    s2 = page.evaluate(SNAP_JS)
    dt = ev2[-1]["t"] - ev2[0]["t"] if len(ev2) > 1 else -1
    if dt < 0 or dt >= 100:
        f.append(f"TEST ARTEFACT RISK: the two keydowns were {dt:.1f} ms apart, "
                 f"not inside the 100 ms guard window")
    if s2["n"] - s1["n"] != 1:
        f.append(f"two decision keys {dt:.1f} ms apart recorded "
                 f"{s2['n'] - s1['n']} decisions, expected 1 (guard)")
    if s2["dec"].get(id_b, {}).get("reason_code") != "contact_not_target":
        f.append(f"the FIRST of the two keys should have won: {id_b} -> "
                 f"{s2['dec'].get(id_b)}")
    if id_c in s2["dec"]:
        f.append(f"the second key inside the guard window decided the "
                 f"NEXT interval {id_c}: {s2['dec'][id_c]} - skipped/double")

    # ---- C. CONTROL: same two keys, 300 ms apart -------------------------
    idx_c = s2["idx"]
    id_d = s2["ids"][idx_c]
    id_e = s2["ids"][idx_c + 1]
    page.wait_for_timeout(300)
    page.keyboard.press("q")
    page.wait_for_timeout(300)
    page.keyboard.press("w")
    page.wait_for_timeout(250)
    s3 = page.evaluate(SNAP_JS)
    ctrl_new = s3["n"] - s2["n"]
    if ctrl_new != 2:
        f.append(f"CONTROL FAILED: the same two keys 300 ms apart recorded "
                 f"{ctrl_new} decisions, expected 2 - the guard test above is "
                 f"not interpretable")

    ev_txt = ", ".join(f"{e['key']}{'*' if e['repeat'] else ''}"
                       f"@{e['t'] - ev[0]['t']:.0f}ms" for e in ev[:6])
    r.add(10, "FAIL" if f else "PASS",
          "rapid repeated keypresses: one decision per hold, 100 ms guard",
          "\n".join(f) if f else
          f"HOLD: 1 down + {len(ev) - 1} auto-repeat keydowns for 'y' "
          f"({len(reps)} with e.repeat=true) delivered to the window handler "
          f"over {span:.0f} ms; decisions recorded = {new} "
          f"(interval {id_a} -> confirm). Repeats seen: {ev_txt} ...\n"
          f"CONTROL a: the repeats span {span:.0f} ms, i.e. 12 of them land "
          f">100 ms after the decision, so the 100 ms guard alone cannot "
          f"explain the single decision - e.repeat is being honoured.\n"
          f"GUARD: 'q' then 'w' {dt:.1f} ms apart -> "
          f"{s2['n'] - s1['n']} decision ({id_b} reject/contact_not_target); "
          f"next interval {id_c} left undecided (no double, no skip).\n"
          f"CONTROL b: the identical pair re-sent 300 ms apart recorded "
          f"{ctrl_new} decisions ({id_d}, {id_e}), so both keys are live and "
          f"the only difference is the inter-key interval.\n"
          f"totals: {s3['n']} decisions from {s3['hist']} history entries.")
    return s3


# =========================================================================
# 11 - keys pressed while focus is in a text input
# =========================================================================
def case11_setup_screen(page, base, r_lines):
    """In-situ: the reviewer ID field, on the setup screen where it lives."""
    page.goto(f"{base}/reviewer/bout_reviewer.html", wait_until="load")
    page.click("#iReviewer")
    page.keyboard.type("yq1nasd")
    page.wait_for_timeout(150)
    out = page.evaluate("""() => ({
      val: document.getElementById('iReviewer').value,
      active: document.activeElement.id,
      dec: (typeof S !== 'undefined') ? Object.keys(S.dec).length : -1,
      setupVisible: document.getElementById('setup').style.display !== 'none'
    })""")
    r_lines.append(
        f"SETUP SCREEN (where the reviewer ID field actually lives): typed "
        f"'yq1nasd' into #iReviewer -> field value {out['val']!r}, "
        f"activeElement #{out['active']}, S.dec has {out['dec']} entries, "
        f"setup visible={out['setupVisible']}.")
    return out


def case11_in_app(page, r):
    f = []
    lines = []
    # The shipped app renders NO text input inside #app - every <input> is on
    # the setup screen, which is display:none once a session starts. To drive
    # the handler's INPUT guard in-app, a real text input is appended to #app as
    # test scaffolding. The guard under test is the tool's, not the probe's, and
    # the control below shows the identical keystrokes decide when focus leaves
    # it.
    inapp = page.evaluate("""() => [...document.querySelectorAll(
      '#app input, #app textarea, #app select, #app [contenteditable]')].length""")
    lines.append(f"the running app contains {inapp} text-entry element(s) of its "
                 f"own; the reviewer ID field is on the (now display:none) setup "
                 f"screen, so an <input> was appended to #app as scaffolding.")
    page.evaluate("""() => {
      const i = document.createElement('input');
      i.type = 'text'; i.id = '__probe';
      document.getElementById('app').appendChild(i);
      i.focus();
    }""")
    s0 = page.evaluate(SNAP_JS)
    m0 = nev(page)
    page.keyboard.type("yq1nasdu3we2", delay=60)   # every decision key
    page.wait_for_timeout(250)
    s1 = page.evaluate(SNAP_JS)
    probe = page.evaluate("() => document.getElementById('__probe').value")
    ev = evlog(page, m0)
    tgts = sorted({e["tgt"] for e in ev})
    if s1["n"] != s0["n"] or s1["idx"] != s0["idx"]:
        f.append(f"typing decision keys into a focused text input changed "
                 f"state: decisions {s0['n']} -> {s1['n']}, "
                 f"idx {s0['idx']} -> {s1['idx']}")
    if probe != "yq1nasdu3we2":
        f.append(f"TEST ARTEFACT RISK: the input received {probe!r}, so the "
                 f"keystrokes were not delivered as typed")
    if any(e["def"] for e in ev):
        f.append(f"the handler called preventDefault on a key typed into an "
                 f"input: {[e for e in ev if e['def']][:3]}")

    # CONTROL: identical keystrokes with focus on <body> must decide.
    page.evaluate("() => document.getElementById('__probe').remove()")
    blur(page)
    page.wait_for_timeout(200)
    page.keyboard.press("y")
    page.wait_for_timeout(250)
    s2 = page.evaluate(SNAP_JS)
    if s2["n"] != s1["n"] + 1:
        f.append(f"CONTROL FAILED: with focus on <body> the same key recorded "
                 f"{s2['n'] - s1['n']} decisions, expected 1 - the negative "
                 f"result above is not interpretable")

    r.add(11, "FAIL" if f else "PASS",
          "decision keys do not fire while focus is in a text input",
          "\n".join(f + lines) if f else
          "\n".join(lines) +
          f"\nIN-APP: 12 decision keystrokes ('yq1nasdu3we2', 60 ms apart) typed "
          f"into the focused input; e.target was {tgts} for all "
          f"{len(ev)} keydowns; decisions stayed at {s1['n']}, S.idx stayed at "
          f"{s1['idx']}, defaultPrevented=false throughout, and the input "
          f"received the text verbatim ({probe!r}).\n"
          f"CONTROL: input removed, focus on <body>, 'y' pressed once -> "
          f"decisions {s1['n']} -> {s2['n']}. The keys are live; only the focus "
          f"target differs.")


# =========================================================================
# 12 - all intervals decided
# =========================================================================
def case12(page, r):
    blur(page)
    page.evaluate(LISTEN_JS)
    s0 = page.evaluate(SNAP_JS)
    n = len(s0["ids"])
    f = []
    order = []
    for _ in range(n):
        order.append(page.evaluate("() => S.idx"))
        page.keyboard.press("1")
        page.wait_for_timeout(160)          # clear of the 100 ms guard
    page.wait_for_timeout(400)
    s1 = page.evaluate(SNAP_JS)
    ui = page.evaluate("""() => ({
      doneOn: document.getElementById('done').classList.contains('on'),
      doneVisible: document.getElementById('done').getBoundingClientRect().height > 0,
      doneMsg: document.getElementById('doneMsg').textContent,
      exportVisible: document.getElementById('btnExport2').getBoundingClientRect().height > 0,
      exportText: document.getElementById('btnExport2').textContent,
      sDecided: document.getElementById('sDecided').textContent,
      qcount: document.getElementById('qcount').textContent,
      pending: [...document.querySelectorAll('#queue .g.pending')].length
    })""")
    if s1["n"] != n:
        f.append(f"{n} presses of '1' recorded {s1['n']} decisions "
                 f"(expected {n}) - double-decision or skipped interval")
    undecided = [i for i in s1["ids"] if i not in s1["dec"]]
    if undecided:
        f.append(f"intervals never decided: {undecided[:8]}")
    if len(set(order)) != n:
        f.append(f"auto-advance visited only {len(set(order))} distinct "
                 f"intervals for {n} decisions: {order}")
    if not ui["doneOn"] or not ui["doneVisible"]:
        f.append(f"completion panel not shown: {ui}")
    if not ui["exportVisible"]:
        f.append("export prompt not visible on completion")
    if ui["sDecided"] != f"{n}/{n}" or ui["qcount"] != f"{n}/{n}":
        f.append(f"counters wrong: sDecided={ui['sDecided']} "
                 f"qcount={ui['qcount']}")
    if ui["pending"]:
        f.append(f"{ui['pending']} queue rows still render the pending glyph")

    # no further auto-advance
    idx_done = s1["idx"]
    page.wait_for_timeout(300)
    page.keyboard.press("1")
    page.wait_for_timeout(300)
    page.keyboard.press("3")
    page.wait_for_timeout(300)
    s2 = page.evaluate(SNAP_JS)
    if s2["idx"] != idx_done:
        f.append(f"further auto-advance after completion: idx {idx_done} -> "
                 f"{s2['idx']}")
    if s2["n"] != n:
        f.append(f"decision count changed after completion: {n} -> {s2['n']}")
    if not s2["doneOn"]:
        f.append("completion panel disappeared after a post-completion keypress")

    # the export prompt is functional, not just visible
    exp = ""
    try:
        with page.expect_download(timeout=8000) as dl:
            page.click("#btnExport2")
        d = dl.value
        d.save_as(DL)
        with open(DL, encoding="utf-8") as fh:
            txt = fh.read()
        rows = [l for l in txt.splitlines()
                if l and not l.startswith("#") and not l.startswith("start_frame")]
        pend = [l for l in rows if ",pending," in l]
        exp = (f"clicking it downloaded {d.suggested_filename} "
               f"({len(rows)} data rows, {len(pend)} still 'pending')")
        if len(rows) != n:
            f.append(f"export has {len(rows)} data rows for {n} intervals")
        if pend:
            f.append(f"export still contains {len(pend)} pending rows")
    except PWTimeout:
        exp = "no download event fired within 8 s when the button was clicked"
        f.append("export prompt button produced no download")

    page.screenshot(path=SHOT, full_page=False)
    r.add(12, "FAIL" if f else "PASS",
          "all intervals decided: completion state, export prompt, no further "
          "auto-advance",
          "\n".join(f) if f else
          f"{n} presses of '1' produced exactly {s1['n']} decisions across "
          f"{len(set(order))} distinct intervals (auto-advance order "
          f"{order[:6]}...{order[-3:]}); every id in the queue is decided.\n"
          f"completion: #done.on={ui['doneOn']}, visible={ui['doneVisible']}, "
          f"message {ui['doneMsg']!r}\n"
          f"counters: decided {ui['sDecided']}, queue {ui['qcount']}, "
          f"{ui['pending']} pending glyphs left.\n"
          f"export prompt: button {ui['exportText']!r} visible; {exp}.\n"
          f"NO FURTHER AUTO-ADVANCE: two more decision keys after completion "
          f"left S.idx at {idx_done} (unchanged), decisions at {s2['n']}, "
          f"panel still shown.")


# =========================================================================
# 13 - undo across an auto-advance
# =========================================================================
def case13(page, r):
    blur(page)
    f = []
    s0 = page.evaluate(SNAP_JS)
    id0, id1 = s0["ids"][0], s0["ids"][1]
    if s0["idx"] != 0 or s0["n"] != 0:
        f.append(f"unexpected start state idx={s0['idx']} decisions={s0['n']}")

    page.keyboard.press("d")                # uncertain / tracking_broken
    page.wait_for_timeout(300)
    sA = page.evaluate(SNAP_JS)
    decA = dict(sA["dec"].get(id0, {}))
    if sA["idx"] != 1:
        f.append(f"no auto-advance after the first decision: idx={sA['idx']}")

    page.keyboard.press("ArrowLeft")        # back to interval 0
    page.wait_for_timeout(250)
    sB = page.evaluate(SNAP_JS)
    if sB["idx"] != 0:
        f.append(f"ArrowLeft did not return to interval 0: idx={sB['idx']}")

    page.keyboard.press("q")                # reject / contact_not_target
    page.wait_for_timeout(300)
    sC = page.evaluate(SNAP_JS)
    decC = dict(sC["dec"].get(id0, {}))
    if decC.get("reason_code") != "contact_not_target":
        f.append(f"re-decision did not take: {decC}")
    if sC["idx"] != 1:
        f.append(f"re-decision did not auto-advance: idx={sC['idx']} "
                 f"(the undo below would then not be crossing an advance)")

    # ---- the undo, from the auto-advanced interval ----------------------
    page.keyboard.press("Backspace")
    page.wait_for_timeout(300)
    sD = page.evaluate(SNAP_JS)
    decD = dict(sD["dec"].get(id0, {}))
    if sD["idx"] != 0:
        f.append(f"undo landed on idx={sD['idx']}, expected 0 "
                 f"(it was on 1 when undo was pressed)")
    if decD != decA:
        diff = {k: (decA.get(k), decD.get(k))
                for k in set(decA) | set(decD) if decA.get(k) != decD.get(k)}
        f.append(f"prior state not restored; differing fields "
                 f"(before-redecide, after-undo): {diff}")
    if decD.get("reason_code") != "tracking_broken":
        f.append(f"reason code not restored: {decD.get('reason_code')!r}")
    if decD.get("decision_ms") != decA.get("decision_ms"):
        f.append(f"timing not restored: {decA.get('decision_ms')} -> "
                 f"{decD.get('decision_ms')}")
    if id1 in sD["dec"]:
        f.append(f"undo touched a different interval: {id1} -> {sD['dec'][id1]}")

    # ---- repeated undo walks back ---------------------------------------
    page.keyboard.press("Backspace")
    page.wait_for_timeout(300)
    sE = page.evaluate(SNAP_JS)
    if sE["n"] != 0 or id0 in sE["dec"]:
        f.append(f"second undo did not remove the original decision: "
                 f"{sE['n']} decisions left, dec={sE['dec']}")
    if sE["hist"] != 0:
        f.append(f"history not fully unwound: {sE['hist']} entries left")
    if sE["idx"] != 0:
        f.append(f"second undo landed on idx={sE['idx']}, expected 0")

    page.keyboard.press("Backspace")        # empty history: must be inert
    page.wait_for_timeout(250)
    sF = page.evaluate(SNAP_JS)
    if sF["n"] != 0 or sF["hist"] != 0:
        f.append(f"undo on empty history changed state: {sF}")

    r.add(13, "FAIL" if f else "PASS",
          "undo across an auto-advance restores interval, reason code, timing",
          "\n".join(f) if f else
          f"'d' on interval 0 -> uncertain/tracking_broken, decision_ms="
          f"{decA.get('decision_ms')}, decided_at={decA.get('decided_at')}; "
          f"auto-advanced to idx {sA['idx']}.\n"
          f"ArrowLeft back to idx 0, 'q' re-decides it -> "
          f"{decC.get('decision')}/{decC.get('reason_code')}, decision_ms="
          f"{decC.get('decision_ms')}, and auto-advances to idx {sC['idx']}.\n"
          f"CONTROL: S.idx was {sC['idx']} and the record read "
          f"{decC.get('decision')}/{decC.get('reason_code')} IMMEDIATELY "
          f"before the undo, so 'returned to 0' is not 'never left 0' and "
          f"'restored' is not 'never changed'.\n"
          f"Backspace -> idx {sD['idx']}, record restored byte-for-byte to "
          f"{decD.get('decision')}/{decD.get('reason_code')} decision_ms="
          f"{decD.get('decision_ms')} n_replays={decD.get('n_replays')} "
          f"decided_at={decD.get('decided_at')}; interval {id1} untouched.\n"
          f"WALK BACK: second Backspace removed the original decision "
          f"({sE['n']} decisions, {sE['hist']} history entries, idx "
          f"{sE['idx']}); a third on empty history was inert "
          f"(no page error, state unchanged).")


# =========================================================================
# 14 - frame step at frame 0 and at the final frame
# =========================================================================
def seek_to_frame(page, frame, fps=15):
    page.evaluate("(t) => { vid.pause(); vid.currentTime = t; }",
                  (frame + 0.5) / fps)
    page.wait_for_function("(f) => S.curFrame === f", arg=frame, timeout=15000)


def case14(page, r):
    blur(page)
    page.evaluate(INSTRUMENT_JS)
    v = page.evaluate(VID_JS)
    maxF = v["totalFrames"] - 1
    dur = v["dur"]
    f = []
    FRAME0_SEEK = 0.5 / 15          # seekTimeForFrame(0, 15), the clamped target

    # ---- the low end -----------------------------------------------------
    # This file's earliest presentable position is 0.066667 s: Chromium answers
    # ANY seek target <= 0.066667 with exactly that time (measured separately),
    # so S.curFrame, which is derived from vid.currentTime, cannot settle on 0.
    # The clamp is therefore exercised from the lowest reachable position with
    # steps of -1 and -10, whose UNCLAMPED targets are frames -1 .. -9, i.e.
    # seek times down to -0.5667 s.
    floor_probe = []
    for t in (0, 0.02, FRAME0_SEEK, 0.05, 0.1):
        page.evaluate("(t) => { vid.pause(); vid.currentTime = t; }", t)
        page.wait_for_function("() => vid.paused && !vid.seeking", timeout=15000)
        page.wait_for_timeout(220)
        floor_probe.append((t, page.evaluate(
            "() => [+vid.currentTime.toFixed(6), S.curFrame]")))
    page.evaluate("() => { vid.pause(); vid.currentTime = 0; }")
    page.wait_for_function("() => vid.paused && !vid.seeking", timeout=15000)
    page.wait_for_timeout(300)
    low = page.evaluate(VID_JS)
    page.evaluate("() => { window.__seeks = []; }")
    frames_seen = [low["cf"]]
    for k in (",", ",", ",", "<", "<"):
        page.keyboard.press(k)
        page.wait_for_timeout(120)
        frames_seen.append(page.evaluate("() => S.curFrame"))
    page.wait_for_timeout(200)
    v0 = page.evaluate(VID_JS)
    neg = [s for s in v0["seeks"] if s < 0]
    if neg:
        f.append(f"negative seek(s) requested at the low end: {neg}")
    if v0["ct"] < 0 or min(frames_seen) < 0:
        f.append(f"went negative: currentTime={v0['ct']} frames={frames_seen}")
    unclamped = [s for s in v0["seeks"] if abs(s - FRAME0_SEEK) > 1e-6]
    if unclamped:
        f.append(f"back-steps did not clamp to frame 0 "
                 f"({FRAME0_SEEK:.6f} s): {unclamped}")
    if not v0["seeks"]:
        f.append("TEST ARTEFACT RISK: the back-steps requested no seek at all")
    if v0["cf"] != low["cf"]:
        f.append(f"back-stepping from the lowest reachable frame "
                 f"{low['cf']} moved to {v0['cf']}")

    # ---- CONTROL: stepping is alive in the middle ------------------------
    seek_to_frame(page, 5000)
    page.evaluate("() => { window.__seeks = []; }")
    ctrl = []
    for k, want in ((".", 5001), (".", 5002), (",", 5001), (">", 5011), ("<", 5001)):
        page.keyboard.press(k)
        page.wait_for_timeout(120)
        got = page.evaluate("() => S.curFrame")
        ctrl.append((k, got, want))
        if got != want:
            f.append(f"CONTROL FAILED: '{k}' at mid-video gave frame {got}, "
                     f"expected {want} - clamping results are not interpretable")

    # ---- final frame -----------------------------------------------------
    seek_to_frame(page, maxF)
    page.evaluate("() => { window.__seeks = []; }")
    for k in (".", ".", ".", ">", ">"):
        page.keyboard.press(k)
        page.wait_for_timeout(90)
    page.wait_for_timeout(200)
    v1 = page.evaluate(VID_JS)
    if v1["cf"] != maxF:
        f.append(f"stepping forward from the final frame left "
                 f"S.curFrame={v1['cf']}, expected {maxF}")
    past = [s for s in v1["seeks"] if s > dur]
    if past:
        f.append(f"seek(s) past duration {dur}: {past}")
    if v1["ct"] > dur:
        f.append(f"currentTime {v1['ct']} exceeds duration {dur}")
    if v1["ct"] > v1["vdur"]:
        f.append(f"currentTime {v1['ct']} exceeds video duration {v1['vdur']}")
    if not v1["seeks"]:
        f.append("TEST ARTEFACT RISK: the forward steps requested no seek")

    r.add(14, "FAIL" if f else "PASS",
          "frame step clamps at the low end and at the final frame",
          "\n".join(f) if f else
          f"duration {dur} s, fps 15, S.totalFrames {v1['totalFrames']} "
          f"(final frame {maxF}).\n"
          f"LOW END: this mp4's earliest presentable position is "
          f"{low['ct']:.6f} s - measured here by seeking to "
          f"{[p[0] for p in floor_probe]} and reading back "
          f"(currentTime, S.curFrame) = {[p[1] for p in floor_probe]} - so the "
          f"lowest frame the tool can stand on "
          f"is {low['cf']}, and 'standing on frame 0' is not establishable with "
          f"this file. Five back-steps (',',',',',','<','<' = -1,-1,-1,-10,-10) "
          f"from there have unclamped targets of frames -1..-9, i.e. seek times "
          f"down to {(-9 + 0.5) / 15:.6f} s. The currentTime setter hook "
          f"recorded what was actually requested: "
          f"{[round(s, 6) for s in v0['seeks']]} - every one is "
          f"{FRAME0_SEEK:.6f} s = seekTimeForFrame(0), i.e. clamped to frame 0, "
          f"and none is negative. S.curFrame stayed {frames_seen} throughout "
          f"(never < 0) and currentTime is {v0['ct']:.6f}.\n"
          f"FINAL FRAME: standing on frame {maxF} exactly, five forward steps "
          f"('.','.','.','>','>' = +1,+1,+1,+10,+10) left S.curFrame={v1['cf']} "
          f"(= final frame) and currentTime={v1['ct']:.6f}. Seeks requested: "
          f"{[round(s, 6) for s in v1['seeks']]} - max "
          f"{max(v1['seeks']) if v1['seeks'] else 0:.6f} < duration {dur}, "
          f"so nothing was requested past the end.\n"
          f"CONTROL: the same keys at frame 5000 moved by exactly the "
          f"advertised amounts {ctrl}, so the clamping above is clamping and "
          f"not a dead handler.")


# =========================================================================
# 15 - frame step then play
# =========================================================================
def case15(page, r):
    blur(page)
    f = []
    page.keyboard.press("ArrowRight")       # activate() -> seek + play
    page.wait_for_timeout(400)
    try:
        page.wait_for_function(
            "() => !vid.paused && vid.currentTime > S.loop.start + 0.2",
            timeout=15000)
    except PWTimeout:
        v = page.evaluate(VID_JS)
        r.add(15, "NOT EXERCISED", "frame step then play resumes from the "
              "stepped position",
              f"the video never played in this browser, so the case cannot be "
              f"driven: {v}")
        return
    page.evaluate("() => { window.__seeks = []; }")
    for k in (">", ">", ".", "."):           # +22 frames, ~1.47 s
        page.keyboard.press(k)
        page.wait_for_timeout(120)
    page.wait_for_timeout(250)
    stepped = page.evaluate(VID_JS)
    pos, loop = stepped["ct"], stepped["loop"]
    ahead = pos - loop["start"]
    if not stepped["paused"]:
        f.append("frame stepping did not pause playback")
    if ahead < 0.5:
        f.append(f"TEST ARTEFACT RISK: stepped position is only {ahead:.3f} s "
                 f"past loop.start; the two hypotheses are not separable")

    page.evaluate("() => { window.__seeks = []; }")
    page.keyboard.press(" ")
    page.wait_for_timeout(700)
    played = page.evaluate(VID_JS)
    if played["paused"]:
        f.append("Space did not resume playback")
    if played["ct"] < pos:
        f.append(f"playback resumed BEFORE the stepped position: "
                 f"{played['ct']:.4f} < {pos:.4f} (loop.start "
                 f"{loop['start']:.4f})")
    if abs(played["ct"] - loop["start"]) < abs(played["ct"] - pos):
        f.append(f"resumed nearer loop.start ({loop['start']:.4f}) than the "
                 f"stepped position ({pos:.4f}): {played['ct']:.4f}")
    if played["ct"] - pos > 1.6:
        f.append(f"playback jumped {played['ct'] - pos:.3f} s past the stepped "
                 f"position in 700 ms")
    jump = [s for s in played["seeks"] if abs(s - loop["start"]) < 1e-3]
    if jump:
        f.append(f"a seek back to loop.start was requested on play: {jump}")
    if played["replays"] != stepped["replays"]:
        f.append(f"the loop counter advanced on play: {stepped['replays']} -> "
                 f"{played['replays']}")

    # ---- CONTROL: the loop IS live in this session -----------------------
    ctrl = ""
    try:
        page.wait_for_function("(r0) => S.replays > r0", arg=played["replays"],
                               timeout=20000)
        page.wait_for_timeout(120)
        lv = page.evaluate(VID_JS)
        ctrl = (f"left playing to loop.end ({loop['end']:.3f} s): S.replays "
                f"{played['replays']} -> {lv['replays']} and currentTime "
                f"snapped back to {lv['ct']:.4f} (loop.start "
                f"{loop['start']:.4f}); seek log {[round(s, 4) for s in lv['seeks']]}")
        if abs(lv["ct"] - loop["start"]) > 0.6:
            f.append(f"CONTROL ODD: loop restart landed at {lv['ct']:.4f}, not "
                     f"loop.start {loop['start']:.4f}")
    except PWTimeout:
        ctrl = "loop never restarted within 20 s"
        f.append("CONTROL FAILED: the loop never fired, so 'did not jump to "
                 "loop start' is not interpretable")

    r.add(15, "FAIL" if f else "PASS",
          "frame step then play resumes from the stepped position",
          "\n".join(f) if f else
          f"interval loop {loop['start']:.4f}-{loop['end']:.4f} s. Stepped "
          f"+22 frames while playing ('>','>','.','.') -> paused at "
          f"{pos:.4f} s, {ahead:.3f} s past loop.start.\n"
          f"Space -> playing again at {played['ct']:.4f} s after 700 ms: "
          f"{played['ct'] - pos:+.4f} s from the stepped position and "
          f"{played['ct'] - loop['start']:+.4f} s from loop.start. Restarting "
          f"at loop.start would have put it near "
          f"{loop['start'] + 0.7:.4f} s.\n"
          f"the currentTime setter hook recorded "
          f"{[round(s, 4) for s in played['seeks']]} between the step and the "
          f"measurement - no seek back to loop.start; S.replays unchanged at "
          f"{played['replays']}.\n"
          f"CONTROL: {ctrl}. The tool does snap back to loop.start when the "
          f"loop end is reached, so the absence of a snap-back after the frame "
          f"step is a real behaviour, not a broken loop.")


def main():
    r = Result(OUT)
    errors = []
    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()

        # ---------- session A: cases 10 and 11 ---------------------------
        page = b.new_page(viewport={"width": 1600, "height": 1000})
        page.on("pageerror", lambda e: (errors.append(str(e)),
                                        print("  PAGEERROR:", e)))
        lines11 = []
        case11_setup_screen(page, srv.base, lines11)
        start_session(page, srv.base)
        st = state(page)
        print(f"\n  session A: {st['n']} intervals, mode={st['mode']}, "
              f"fps={st['fps']}, duration={st['duration']:.3f}s\n")
        page.evaluate(LISTEN_JS)
        case10(page, r)
        for l in lines11:
            print("        " + l)
        case11_in_app(page, r)
        page.close()

        # ---------- session B: case 12 -----------------------------------
        page = b.new_page(viewport={"width": 1600, "height": 1000})
        page.on("pageerror", lambda e: (errors.append(str(e)),
                                        print("  PAGEERROR:", e)))
        start_session(page, srv.base)
        print(f"\n  session B: fresh, {state(page)['n']} intervals\n")
        case12(page, r)
        page.close()

        # ---------- session C: cases 13, 14, 15 --------------------------
        page = b.new_page(viewport={"width": 1600, "height": 1000})
        page.on("pageerror", lambda e: (errors.append(str(e)),
                                        print("  PAGEERROR:", e)))
        start_session(page, srv.base)
        print(f"\n  session C: fresh, {state(page)['n']} intervals\n")
        case13(page, r)
        case14(page, r)
        case15(page, r)
        page.close()
        b.close()

    if errors:
        print("\n  uncaught page errors during the run:")
        for e in errors:
            print("   ", e)
    r.save()
    return 1 if any(x["verdict"] == "FAIL" for x in r.rows) else 0


if __name__ == "__main__":
    sys.exit(main())
