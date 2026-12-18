"""The frozen protocol hash is written down in four places. They must agree.

    blind_sampling_protocol.md                 the file itself
    bout_reviewer.html   EXPECTED_PROTOCOL_SHA256
    lab_config.yaml      blind_sampling.protocol_sha256
    pw_harness.py        PROTO_SHA

Before 2026-08-10 the reviewer accepted any 64 hex characters, so these could
drift apart and nothing would notice - the test harness had in fact been sitting
on the SHA of a superseded draft for days, and every blind-mode test passed.

Now that blind mode REFUSES a hash it does not recognise, drift stops being
harmless and starts refusing real sessions. This test is the thing that says
which of the four moved, instead of leaving someone to discover it from a
reviewer that will not start.

It also re-hashes the protocol file, so amending the protocol without updating
the constants fails here rather than at a reviewer's desk.
"""

import hashlib
import os
import re
import sys

import yaml

# repo root: one level up from tests/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    found, fails = {}, []

    proto = os.path.join(ROOT, "protocols", "blind_sampling_protocol.md")
    found["blind_sampling_protocol.md (actual bytes)"] = sha256_file(proto)

    html = open(os.path.join(ROOT, "reviewer", "bout_reviewer.html"),
                encoding="utf-8").read()
    m = re.search(r'EXPECTED_PROTOCOL_SHA256\s*=\s*\n?\s*"([0-9a-fA-F]{64})"', html)
    if not m:
        fails.append("bout_reviewer.html: EXPECTED_PROTOCOL_SHA256 not found. "
                     "The pin was removed or renamed - blind mode may be back "
                     "to accepting any 64 hex characters.")
    else:
        found["bout_reviewer.html EXPECTED_PROTOCOL_SHA256"] = m.group(1).lower()

    cfg = yaml.safe_load(open(os.path.join(ROOT, "lab_config.yaml"),
                              encoding="utf-8"))
    found["lab_config.yaml blind_sampling.protocol_sha256"] = \
        str(cfg["blind_sampling"]["protocol_sha256"]).lower()

    sys.path.insert(0, ROOT)
    from pw_harness import PROTO_SHA, WRONG_PROTO_SHA
    found["pw_harness.py PROTO_SHA"] = PROTO_SHA.lower()

    vals = set(found.values())
    if len(vals) != 1:
        fails.append("the four values DISAGREE")

    # The decoy must not accidentally become valid.
    if WRONG_PROTO_SHA.lower() in vals:
        fails.append("pw_harness.WRONG_PROTO_SHA equals the real protocol hash. "
                     "The refusal test it feeds would silently stop testing "
                     "anything.")
    if not re.fullmatch(r"[0-9a-f]{64}", WRONG_PROTO_SHA.lower()):
        fails.append("WRONG_PROTO_SHA is not 64 hex - it would be rejected for "
                     "the wrong reason, so the test would pass without "
                     "exercising the constant comparison.")

    print("protocol hash, as recorded in each place:\n")
    for k, v in found.items():
        mark = " " if len(vals) == 1 else ("  <-- differs" if v != sorted(vals)[0] else "")
        print(f"  {v}  {k}{mark}")
    print(f"\n  decoy WRONG_PROTO_SHA: {WRONG_PROTO_SHA.lower()}")

    print()
    if fails:
        for f in fails:
            print("FAIL: " + f)
        return 1
    print("PASS  all four agree, and the decoy is well-formed and distinct.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
