"""Verify every review folder's copies against their sources by sha256.

Motivated by two defects found together on 2026-08-13 (HIERARCHY_REPORT.md,
gates section): review/No108_Reunion/bouts.csv sat stale for days - a copy
diverging from its source with nothing checking - and pilot-built READMEs
record the sha of the pipeline's *staging* bout table rather than the
installed file. Same failure class: a copy and its record drifting apart
silently. This check makes both loud.

Per folder, three copies are checked against their CANONICAL sources:

    bouts.csv        == out/bouts_<stem>_allo_grooming.csv        (corpus)
                     == archive/newrig/reports/bouts_<stem>_frac0.25.csv
                                                                  (141/142)
    pose.json        == out/pose_<stem>.json
    orientation.csv  == out/orientation_<stem>.csv

and the view copy plus README records are checked folder-locally:

    <stem>.mp4       == the view-copy sha the README records (the view is a
                        re-encode; build() asserted frame equality once, the
                        sha pins it since)
    README shas      == the installed files (bouts.csv, pose.json)

Verdicts per item:
    OK             copy == canonical source (and record agrees)
    RECORD_STALE   copy == canonical source, but the README's recorded sha
                   is something else (the known staging-sha defect; the
                   installed copy itself is sound)
    DRIFT          copy != canonical source, or view mp4 != recorded sha -
                   the folder shows a reviewer something its source does not
                   say. FATAL.

Exit 0 iff no DRIFT anywhere. Read-only; writes nothing.
"""

import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REVIEW = os.path.join(ROOT, "review")
NEWRIG_REPORTS = os.path.join(ROOT, "archive", "newrig", "reports")


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def canonical_bouts(stem):
    if stem in ("No141_Reunion", "No142_Reunion"):
        return os.path.join(NEWRIG_REPORTS, f"bouts_{stem}_frac0.25.csv")
    return os.path.join(ROOT, "out", f"bouts_{stem}_allo_grooming.csv")


def parse_readme(path):
    txt = open(path, encoding="utf-8").read()
    rec = {}
    m = re.search(r"view copy  sha256 ([0-9a-f]{64})", txt)
    if m:
        rec["view"] = m.group(1)
    for name in ("bouts.csv", "pose.json"):
        m = re.search(re.escape(name) + r"  from (.+?)\s*\n\s+sha256 ([0-9a-f]{64})", txt)
        if m:
            rec[name] = dict(src=m.group(1).strip(), sha=m.group(2))
    return rec


def main():
    stems = sorted(d for d in os.listdir(REVIEW)
                   if os.path.isdir(os.path.join(REVIEW, d)))
    drift, record_stale, ok_items = [], [], 0
    print(f"checking {len(stems)} review folders under {REVIEW}\n")
    for stem in stems:
        folder = os.path.join(REVIEW, stem)
        rec = parse_readme(os.path.join(folder, "README.txt"))
        findings = []

        # the three data copies vs canonical sources
        for name, canon in (("bouts.csv", canonical_bouts(stem)),
                            ("pose.json",
                             os.path.join(ROOT, "out", f"pose_{stem}.json")),
                            ("orientation.csv",
                             os.path.join(ROOT, "out", f"orientation_{stem}.csv"))):
            copy = os.path.join(folder, name)
            if not os.path.exists(copy):
                findings.append(("DRIFT", name, "copy missing from folder"))
                continue
            if not os.path.exists(canon):
                findings.append(("DRIFT", name, f"canonical source missing: {canon}"))
                continue
            actual, want = sha256(copy), sha256(canon)
            if actual != want:
                findings.append(("DRIFT", name,
                                 f"copy {actual[:12]} != source {want[:12]} "
                                 f"({os.path.relpath(canon, ROOT)})"))
                continue
            recorded = rec.get(name, {}).get("sha")
            if recorded is not None and recorded != actual:
                findings.append(("RECORD_STALE", name,
                                 f"README records {recorded[:12]} "
                                 f"(from {rec[name]['src']}), installed+source "
                                 f"agree at {actual[:12]}"))
            else:
                ok_items += 1

        # the view copy vs its recorded sha
        mp4 = os.path.join(folder, f"{stem}.mp4")
        if "view" not in rec:
            findings.append(("DRIFT", f"{stem}.mp4", "README records no view sha"))
        elif not os.path.exists(mp4):
            findings.append(("DRIFT", f"{stem}.mp4", "view copy missing"))
        elif sha256(mp4) != rec["view"]:
            findings.append(("DRIFT", f"{stem}.mp4",
                             f"view {sha256(mp4)[:12]} != README {rec['view'][:12]}"))
        else:
            ok_items += 1

        for kind, name, msg in findings:
            (drift if kind == "DRIFT" else record_stale).append((stem, name, msg))
        tag = ("DRIFT" if any(k == "DRIFT" for k, _, _ in findings)
               else "record-stale" if findings else "ok")
        print(f"  {stem:15s} {tag}")
        for kind, name, msg in findings:
            print(f"      {kind:12s} {name}: {msg}")

    print(f"\n{ok_items} items verified clean; "
          f"{len(record_stale)} stale README records; {len(drift)} drifted")
    if drift:
        print("\nDRIFT means a reviewer opening that folder sees data its "
              "canonical source does not contain. Fix the folder, then rerun.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
