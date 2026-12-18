"""ACCEPTANCE CASES 16 and 17 - blind mode must REFUSE to start when a
blinding-critical artifact is missing.

  16. No probability trace supplied
      Refuses to start with a blocking error naming what is missing.
  17. No sampling protocol hash supplied
      Refuses to start with a blocking error.

Both are driven in a real Chromium against bout_reviewer.html served by
serve_reviewer.py (HTTP 206 on Range). Nothing here is verified by reading the
source; every verdict below rests on observed DOM state after a real click on
#btnStart.

WHAT "REFUSES" MEANS HERE. Four independent observations, all required:
  (a) #setupErr renders non-empty text,
  (b) that text names the SPECIFIC missing artifact (and does not name the one
      that WAS supplied - a blanket "something is missing" is not "naming what
      is missing"),
  (c) #app never becomes visible and #setup stays up, checked immediately and
      again after a 4 s settle so a late async enterApp() cannot slip through,
  (d) the session state object S is untouched: mode still the default "review",
      empty queue, idx -1. A refusal that still armed the session would be a
      cosmetic error message, not a block.
Plus: clicking Start a SECOND time is still refused, so this is a block and not
a warn-once-then-proceed.

CONTROLS. A refusal test fails open: a broken selector, a dead server, a
mis-typed form field or a video that will not load would make EVERY start
attempt refuse, and cases 16/17 would "pass" for reasons that have nothing to
do with blinding. Three controls separate the genuine behaviour from that
artifact:

  C1 POSITIVE. The identical form, with BOTH the trace and the hash supplied,
     must START (app visible, queue built). If C1 starts, the refusals in 16
     and 17 are attributable to the one artifact that was removed.
  C2 BOTH-MISSING. Blind with neither artifact must emit BOTH messages. This is
     what licenses the specificity claim in (b): it proves each message CAN be
     rendered, so its absence in the other case means the item was accepted,
     not that the tool never says that sentence.
  C3 MODE. Review mode with neither trace nor hash must start. This proves the
     two file/text inputs are not generically required by the form, i.e. the
     requirement is a property of blind mode specifically.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw_harness import (BOUTS, PROTO_SHA, ROOT, Result, Server, TAU_NO108,
                        TRACE, VIDEO, start_session, state)

from playwright.sync_api import sync_playwright

OUT = os.path.join(ROOT, "phase3a_blindrefusal.json")

# Everything observable about "did it refuse", read in one shot.
PROBE_JS = """
() => {
  const app = document.getElementById('app');
  const setup = document.getElementById('setup');
  const errEl = document.getElementById('setupErr');
  const warnEl = document.getElementById('setupWarn');
  const ac = getComputedStyle(app), sc = getComputedStyle(setup);
  const ec = getComputedStyle(errEl);
  const er = errEl.getBoundingClientRect();
  let sess = null;
  try {
    if (typeof S !== 'undefined')
      sess = {mode: S.mode, queueLen: S.queue.length, idx: S.idx,
              boutsLen: S.bouts.length, protoHash: S.protoHash,
              traceSet: S.trace !== null, videoName: S.videoName,
              decided: Object.keys(S.dec).length};
  } catch (e) { sess = {probeError: String(e)}; }
  return {
    appClass: app.className,
    appDisplay: ac.display,
    appVisible: ac.display !== 'none' && ac.visibility !== 'hidden',
    setupDisplay: sc.display,
    setupVisible: sc.display !== 'none',
    errText: errEl.textContent,
    errDisplay: ec.display,
    errColor: ec.color,
    errBox: {w: Math.round(er.width), h: Math.round(er.height)},
    warnText: warnEl.textContent,
    S: sess
  };
}
"""

TRACE_TOKENS = ["probability trace"]
HASH_TOKENS = ["sampling protocol hash"]


def probe(page):
    return page.evaluate(PROBE_JS)


def click_start_again(page):
    """A block must stay blocked. Returns the probe after a second Start."""
    page.click("#btnStart")
    page.wait_for_timeout(1500)
    return probe(page)


def fmt_S(s):
    if not s:
        return "S unreachable"
    return (f"mode={s.get('mode')!r} queueLen={s.get('queueLen')} "
            f"idx={s.get('idx')} bouts={s.get('boutsLen')} "
            f"decided={s.get('decided')} videoName={s.get('videoName')!r}")


def evaluate_refusal(case, title, pr, pr_settled, pr_again,
                     must_name, must_not_name, errs, controls):
    """Assemble the verdict for one refusal case from observed state."""
    txt = (pr["errText"] or "")
    low = txt.lower()
    checks = []

    ok_nonempty = bool(txt.strip())
    checks.append(("error text is non-empty", ok_nonempty,
                   f"#setupErr = {txt!r}"))

    named = [t for t in must_name if t in low]
    ok_named = len(named) == len(must_name)
    checks.append((f"error names the missing artifact {must_name}", ok_named,
                   f"found {named}"))

    leaked = [t for t in must_not_name if t in low]
    ok_specific = not leaked
    checks.append((f"error does NOT name the supplied artifact "
                   f"{must_not_name}", ok_specific,
                   f"unexpectedly present: {leaked}" if leaked
                   else "absent, as required"))

    ok_rendered = (pr["errDisplay"] != "none" and pr["errBox"]["h"] > 0
                   and pr["errBox"]["w"] > 0)
    checks.append(("error is actually rendered (visible box)", ok_rendered,
                   f"display={pr['errDisplay']} box={pr['errBox']} "
                   f"color={pr['errColor']}"))

    ok_hidden = not pr["appVisible"] and pr["setupVisible"]
    checks.append(("#app did not become visible; #setup still up", ok_hidden,
                   f"app.display={pr['appDisplay']} app.class="
                   f"{pr['appClass']!r} setup.display={pr['setupDisplay']}"))

    ok_settled = not pr_settled["appVisible"] and pr_settled["setupVisible"]
    checks.append(("#app still hidden after a 4 s settle (no late enterApp)",
                   ok_settled,
                   f"app.display={pr_settled['appDisplay']} "
                   f"setup.display={pr_settled['setupDisplay']}"))

    s = pr_settled["S"] or {}
    ok_state = (s.get("mode") == "review" and s.get("queueLen") == 0
                and s.get("idx") == -1 and s.get("decided") == 0)
    checks.append(("session state S untouched (mode default, empty queue, "
                   "idx -1)", ok_state, fmt_S(s)))

    ok_again = (not pr_again["appVisible"]) and bool(
        (pr_again["errText"] or "").strip())
    checks.append(("second click on Start is still refused (blocking, not "
                   "warn-once)", ok_again,
                   f"app.display={pr_again['appDisplay']} "
                   f"#setupErr={pr_again['errText']!r}"))

    ok_noerr = not errs
    checks.append(("no uncaught page error", ok_noerr,
                   str(errs) if errs else "none"))

    passed = all(c[1] for c in checks)
    lines = [f"{'OK ' if ok else 'BAD'}  {name}\n        -> {ev}"
             for name, ok, ev in checks]
    lines.append("")
    lines.append("FULL #setupErr TEXT AS RENDERED:")
    for ln in txt.splitlines():
        lines.append(f"      | {ln}")
    lines.append("")
    lines.extend(controls)
    return ("PASS" if passed else "FAIL"), title, "\n".join(lines)


def main():
    r = Result(OUT)
    errs = []
    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1600, "height": 1000})
        page.on("pageerror", lambda e: (errs.append(str(e)),
                                        print("  PAGEERROR:", e)))

        # ================= CONTROL C1 (positive) =========================
        print("\n  CONTROL C1: blind with BOTH artifacts supplied -> must "
              "START.")
        c1_ok, c1_ev = False, ""
        try:
            start_session(page, srv.base, mode="blind", trace=TRACE,
                          proto_hash=PROTO_SHA, tau=TAU_NO108, ratio=1)
            st = state(page)
            pr = probe(page)
            c1_ok = pr["appVisible"] and st["n"] > 0 and st["mode"] == "blind"
            c1_ev = (f"app.display={pr['appDisplay']} mode={st['mode']!r} "
                     f"queue={st['n']} items "
                     f"({st['sources'].count('flagged')} flagged / "
                     f"{st['sources'].count('injected')} injected), "
                     f"duration={st['duration']:.2f}s, "
                     f"#setupErr={pr['errText']!r}")
        except Exception as e:
            c1_ev = f"start FAILED: {type(e).__name__}: {e}"
        print(f"    C1 {'STARTED' if c1_ok else 'DID NOT START'}: {c1_ev}")
        errs.clear()   # C1's console is not case 16/17's console

        # ================= CONTROL C3 (mode) =============================
        print("\n  CONTROL C3: review mode with NEITHER artifact -> must "
              "START.")
        c3_ok, c3_ev = False, ""
        try:
            start_session(page, srv.base, mode="review", trace=None,
                          proto_hash=None)
            st = state(page)
            pr = probe(page)
            c3_ok = pr["appVisible"] and st["n"] > 0
            c3_ev = (f"app.display={pr['appDisplay']} mode={st['mode']!r} "
                     f"queue={st['n']} items, #setupErr={pr['errText']!r}")
        except Exception as e:
            c3_ev = f"start FAILED: {type(e).__name__}: {e}"
        print(f"    C3 {'STARTED' if c3_ok else 'DID NOT START'}: {c3_ev}")
        errs.clear()

        # ================= CONTROL C2 (both missing) =====================
        print("\n  CONTROL C2: blind with NEITHER artifact -> both messages.")
        e2 = start_session(page, srv.base, mode="blind", trace=None,
                           proto_hash=None, expect_error=True)
        pr2 = probe(page)
        c2_low = (e2 or "").lower()
        c2_ok = (all(t in c2_low for t in TRACE_TOKENS)
                 and all(t in c2_low for t in HASH_TOKENS)
                 and not pr2["appVisible"])
        print(f"    C2 {'BOTH NAMED' if c2_ok else 'NOT BOTH NAMED'}: "
              f"app.display={pr2['appDisplay']}")
        for ln in (e2 or "").splitlines():
            print(f"      | {ln}")
        errs.clear()

        controls = [
            "CONTROLS (these are what make the two PASSes meaningful):",
            f"  C1 POSITIVE  blind + trace + hash -> "
            f"{'STARTED' if c1_ok else 'DID NOT START'}",
            f"      {c1_ev}",
            "      => the harness, server, selectors, video and bout table all "
            "work; a refusal below is caused by the artifact that was removed, "
            "not by a broken test.",
            f"  C3 MODE      review + neither -> "
            f"{'STARTED' if c3_ok else 'DID NOT START'}",
            f"      {c3_ev}",
            "      => the trace/hash inputs are not generically required by the "
            "form; the requirement belongs to blind mode.",
            f"  C2 BOTH-MISSING blind + neither -> "
            f"{'both messages emitted' if c2_ok else 'NOT both'}; "
            f"app.display={pr2['appDisplay']}",
        ]
        for ln in (e2 or "").splitlines():
            controls.append(f"      | {ln}")
        controls.append("      => each message CAN be rendered, so its absence "
                        "in the single-missing cases means that artifact was "
                        "accepted, not that the sentence never appears.")

        if not (c1_ok and c3_ok):
            note = ("CONTROL C1/C3 did not start a session, so a refusal "
                    "cannot be attributed to the missing artifact.")
            for case, title in ((16, "blind mode with no probability trace "
                                     "refuses to start"),
                                (17, "blind mode with no sampling protocol "
                                     "hash refuses to start")):
                r.add(case, "NOT EXERCISED", title,
                      note + "\n" + "\n".join(controls))
            r.save()
            b.close()
            return 2

        # ================= CASE 16 =======================================
        print("\n  CASE 16: blind, NO probability trace, hash supplied.")
        errs.clear()
        e16 = start_session(page, srv.base, mode="blind", trace=None,
                            proto_hash=PROTO_SHA, expect_error=True)
        pr16 = probe(page)
        page.wait_for_timeout(4000)
        pr16s = probe(page)
        pr16a = click_start_again(page)
        v, t, ev = evaluate_refusal(
            16, "blind mode with no probability trace refuses to start",
            pr16, pr16s, pr16a, TRACE_TOKENS, HASH_TOKENS, list(errs), controls)
        r.add(16, v, t, ev)
        page.screenshot(path=os.path.join(ROOT,
                        "phase3a_blindrefusal_case16.png"))

        # ================= CASE 17 =======================================
        print("\n  CASE 17: blind, trace supplied, NO protocol hash.")
        errs.clear()
        e17 = start_session(page, srv.base, mode="blind", trace=TRACE,
                            proto_hash=None, expect_error=True)
        pr17 = probe(page)
        page.wait_for_timeout(4000)
        pr17s = probe(page)
        pr17a = click_start_again(page)
        v, t, ev = evaluate_refusal(
            17, "blind mode with no sampling protocol hash refuses to start",
            pr17, pr17s, pr17a, HASH_TOKENS, TRACE_TOKENS, list(errs), controls)
        r.add(17, v, t, ev)
        page.screenshot(path=os.path.join(ROOT,
                        "phase3a_blindrefusal_case17.png"))

        b.close()

    r.save()
    return 1 if any(x["verdict"] == "FAIL" for x in r.rows) else 0


if __name__ == "__main__":
    sys.exit(main())
