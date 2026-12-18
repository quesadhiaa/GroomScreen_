"""Blind mode must refuse a protocol hash that is not the frozen one.

Four arms:
    correct hash             starts
    well-formed but WRONG    refuses, and says which hash it got and wanted
    not 64 hex               refuses
    empty                    refuses (pre-existing behaviour, kept)

The middle arm is the one that did not exist before 2026-08-10: any 64 hex
characters were accepted, so a stale or mistyped hash started a session and was
then written into the export as the protocol that session ran under.

Assertions are on behaviour and on hashes, not on copy (TESTING_NOTES rule 2).
The hex strings are data - the whole point is that the operator can see which
hash was rejected and what was expected - so requiring them in the message is a
contract, not a copy assertion. The prose around them is never asserted.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pw_harness lives beside this file
from pw_harness import (BOUTS, PROTO_SHA, ROOT, Server, TAU_NO108,  # noqa: E402
                        TRACE, VIDEO, WRONG_PROTO_SHA, start_session)

from playwright.sync_api import sync_playwright                    # noqa: E402

OUT = os.path.join(ROOT, "pw_case_hash_pin.txt")
NOT_HEX = "not-a-sha-256"


def arm(page, base, h, expect_error):
    err = start_session(page, base, mode="blind", trace=TRACE, bouts=BOUTS,
                        video=VIDEO, proto_hash=h, tau=TAU_NO108,
                        strata=(10, 10, 10), expect_error=expect_error)
    started = page.is_visible("#app")
    return {"setup_error": err, "app_visible": started}


def main():
    res, fails = {}, []
    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_context(viewport={"width": 1500, "height": 950}).new_page()

        res["wrong"] = arm(page, srv.base, WRONG_PROTO_SHA, True)
        res["not_hex"] = arm(page, srv.base, NOT_HEX, True)
        res["empty"] = arm(page, srv.base, None, True)
        res["correct"] = arm(page, srv.base, PROTO_SHA, False)
        if res["correct"]["app_visible"]:
            res["correct"]["recorded_hash"] = page.evaluate("() => S.protoHash")
            res["correct"]["queue"] = page.evaluate("() => S.queue.length")
        b.close()

    w, nh, em, ok = (res["wrong"], res["not_hex"], res["empty"], res["correct"])

    if w["app_visible"]:
        fails.append("a WRONG protocol hash started a session - the pin does "
                     "nothing")
    if WRONG_PROTO_SHA not in w["setup_error"].lower():
        fails.append("the refusal does not name the hash it was given, so an "
                     "operator cannot see what was wrong")
    if PROTO_SHA not in w["setup_error"].lower():
        fails.append("the refusal does not name the expected hash, so an "
                     "operator cannot tell what to supply instead")
    if nh["app_visible"]:
        fails.append("a non-hex string started a session")
    if em["app_visible"]:
        fails.append("an empty hash started a session")
    # The empty case must still fail for missingness, not be swallowed by the
    # constant comparison - otherwise case 17's guarantee quietly changes.
    if not em["setup_error"].strip():
        fails.append("empty hash produced no message at all")
    if not ok["app_visible"]:
        fails.append(f"the CORRECT protocol hash was refused: "
                     f"{ok['setup_error'][:300]}")
    elif ok.get("recorded_hash", "").lower() != PROTO_SHA:
        fails.append(f"session recorded protocol hash "
                     f"{ok.get('recorded_hash')!r}, expected {PROTO_SHA}")

    verdict = "FAIL" if fails else "PASS"
    lines = [f"[hash pin] {verdict}  blind mode validates the protocol hash "
             f"against a pinned constant", "",
             f"  correct   -> started={ok['app_visible']} "
             f"queue={ok.get('queue')} recorded={ok.get('recorded_hash','')[:16]}...",
             f"  wrong     -> started={w['app_visible']}  "
             f"names both hashes={WRONG_PROTO_SHA in w['setup_error'].lower() and PROTO_SHA in w['setup_error'].lower()}",
             f"  not hex   -> started={nh['app_visible']}",
             f"  empty     -> started={em['app_visible']}", "",
             "  refusal message for the wrong hash:"]
    lines += ["    | " + ln for ln in w["setup_error"].splitlines()]
    lines += [""] + ["  - " + f for f in fails]
    txt = "\n".join(lines)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n\n" + json.dumps(res, indent=1) + "\n")
    print(txt)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
