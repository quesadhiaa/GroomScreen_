"""
Protocol Section 8 export fields, exercised in a browser.

The export block touches Blob, URL.createObjectURL and a synthetic click, none
of which exist in the headless node harness. So this drives the real page with
Playwright, clicks the real export button, and reads the file that lands.

Checks, against a blind session on No108 allo at the frozen operating point:

  every Section 8 field present and non-empty
  tool_sha256   == sha256(bout_reviewer.html on disk)
  trace_sha256  == sha256(reviewer_probtrace_No108_Reunion.csv on disk)
  tercile_q33/q67 exactly equal to the values the JS/Python comparison produced
  mean_p present on injected rows, blank on flagged rows
  achieved_flagged_fraction measured from the bout table, not asserted
  floor_shortfall true, because No108 cannot reach 0.25 (Section 4.1)

The hash checks are the point. A field that merely exists proves nothing; these
two are the ones that make an export identify the bytes it was produced from,
and both are computed inside the browser by code that cannot see this file.
"""

import csv
import hashlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pw_harness lives beside this file
from pw_harness import ROOT, Server, start_session                 # noqa: E402

from playwright.sync_api import sync_playwright                    # noqa: E402

BOUTS = os.path.join(ROOT, "out", "artifacts",
                     "reviewer_bouts_No108_Reunion_frac0.25.csv")
TRACE = os.path.join(ROOT, "out", "artifacts",
                     "reviewer_probtrace_No108_Reunion.csv")
VIDEO = os.path.join(ROOT, "data", "simba", "social_grooming", "project_folder",
                     "videos", "No108_Reunion.mp4")
HTML = os.path.join(ROOT, "reviewer", "bout_reviewer.html")
# Imported from pw_harness, the single place the frozen hash lives on the test
# side - two copies of a constant that must agree is how they stop agreeing.
from pw_harness import PROTO_SHA                                  # noqa: E402
TAU = 0.00586345703125
OUT = os.path.join(ROOT, "pw_case_section8_export.txt")

REQUIRED = [
    "tool", "tool_sha256", "mode", "video", "fps", "n_frames", "reviewer_id",
    "seed", "shuffle_salt", "tau", "trace_id", "trace_sha256",
    "target_flagged_fraction", "achieved_flagged_fraction", "floor_shortfall",
    "stratum_rule", "tercile_q33", "tercile_q67", "eligible_frame_size",
    "quantile_method", "tie_rule", "mean_p_method", "strata_requested",
    "strata_pool_sizes", "sampling_protocol_sha256",
]

L = []


def w(s=""):
    L.append(str(s))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    expected = {r["animal"]: r for r in json.load(
        open(os.path.join(ROOT, "out", "artifacts", "compare_python_result.json"),
             encoding="utf-8"))
        if r["behaviour"] == "allo_grooming"}["No108_Reunion"]

    dest = os.path.join(ROOT, "_section8_export.csv")
    with Server() as srv, sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_context(accept_downloads=True).new_page()
        err = start_session(page, srv.base, mode="blind", trace=TRACE,
                            bouts=BOUTS, video=VIDEO, proto_hash=PROTO_SHA,
                            tau=TAU, seed=20260806, strata=(10, 10, 10),
                            reviewer="DAA")
        if err:
            raise SystemExit("setup refused: " + err)
        # tool_sha256 is computed asynchronously at load; wait for it rather
        # than racing it and recording "not computed yet" as a pass.
        page.wait_for_function(
            "() => typeof TOOL_SHA !== 'undefined' && TOOL_SHA !== 'not computed yet'",
            timeout=15000)
        with page.expect_download(timeout=30000) as dl:
            page.click("#btnExport")
        dl.value.save_as(dest)
        b.close()

    raw = open(dest, encoding="utf-8").read()
    meta, body = {}, []
    for line in raw.splitlines():
        if line.startswith("#"):
            k, _, v = line[1:].strip().partition("=")
            meta[k.strip()] = v
        else:
            body.append(line)
    rows = list(csv.DictReader(io.StringIO("\n".join(body))))

    checks = []

    def C(name, ok, detail=""):
        checks.append((bool(ok), name, detail))

    missing = [k for k in REQUIRED if not meta.get(k, "").strip()]
    C("every Section 8 field present and non-empty", not missing,
      "missing/blank: " + ", ".join(missing) if missing else "")

    html_sha = sha256_file(HTML)
    C("tool_sha256 == sha256(bout_reviewer.html)",
      meta.get("tool_sha256") == html_sha,
      f"export={meta.get('tool_sha256')} disk={html_sha}")

    trace_sha = sha256_file(TRACE)
    C("trace_sha256 == sha256(probability trace on disk)",
      meta.get("trace_sha256") == trace_sha,
      f"export={meta.get('trace_sha256')} disk={trace_sha}")
    C("trace_id names the trace file",
      meta.get("trace_id") == os.path.basename(TRACE), meta.get("trace_id", ""))

    # Compare as doubles, not as strings. Both sides emit a shortest
    # round-tripping decimal, but the notation thresholds differ: JavaScript
    # switches to exponential below 1e-6, Python's repr below 1e-4, so No108's
    # q33 is "0.00001739130434782609" in the export and "1.739130434782609e-05"
    # here. Identical bits, different text. What Section 8 requires is that no
    # precision be lost, which .hex() equality tests exactly.
    def exact(field, want):
        got = meta.get(field, "")
        try:
            return float(got).hex() == float(want).hex()
        except ValueError:
            return False

    C("tercile_q33 exact to the bit", exact("tercile_q33", expected["q33"]),
      f"export={meta.get('tercile_q33')} expected={expected['q33']!r}")
    C("tercile_q67 exact to the bit", exact("tercile_q67", expected["q67"]),
      f"export={meta.get('tercile_q67')} expected={expected['q67']!r}")
    C("eligible_frame_size matches the exact enumeration",
      meta.get("eligible_frame_size") == str(expected["frame_size"]),
      f"export={meta.get('eligible_frame_size')} expected={expected['frame_size']}")
    C("strata_pool_sizes match",
      meta.get("strata_pool_sizes") ==
      f"S1:{expected['pool']['S1']} S2:{expected['pool']['S2']} "
      f"S3:{expected['pool']['S3']}", meta.get("strata_pool_sizes", ""))

    C("stratum_rule names the rule", meta.get("stratum_rule") == "tercile_v1",
      meta.get("stratum_rule", ""))
    C("quantile_method recorded", meta.get("quantile_method") == "linear",
      meta.get("quantile_method", ""))
    C("tie_rule recorded and states the direction",
      meta.get("tie_rule", "").startswith("down"), meta.get("tie_rule", ""))
    C("mean_p_method recorded",
      meta.get("mean_p_method") == "left_to_right_window_sum / window_length",
      meta.get("mean_p_method", ""))

    # achieved fraction, measured independently from the bout table
    ivs = []
    with open(BOUTS, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ivs.append((int(r["start_frame"]), int(r["end_frame"])))
    ivs.sort()
    merged = []
    for s, e in ivs:
        if merged and s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    occ = sum(e - s + 1 for s, e in merged)
    nf = int(meta["n_frames"])
    want_frac = occ / nf
    C("n_frames is the full grid", nf == 13500, str(nf))
    C("achieved_flagged_fraction measured, not asserted",
      abs(float(meta["achieved_flagged_fraction"]) - want_frac) < 1e-12,
      f"export={meta.get('achieved_flagged_fraction')} recomputed={want_frac!r}")
    C("target_flagged_fraction recorded",
      float(meta["target_flagged_fraction"]) == 0.25,
      meta.get("target_flagged_fraction", ""))
    C("floor_shortfall true - No108 cannot reach 0.25 (Section 4.1)",
      meta.get("floor_shortfall") == "true",
      f"{meta.get('floor_shortfall')} at achieved {want_frac:.4f}")

    inj = [r for r in rows if r["source"] == "injected"]
    flg = [r for r in rows if r["source"] == "flagged"]
    C("30 injected, 10 per stratum", len(inj) == 30 and all(
        sum(1 for r in inj if r["stratum"] == s) == 10 for s in ("S1", "S2", "S3")),
      f"n={len(inj)} " + str({s: sum(1 for r in inj if r['stratum'] == s)
                              for s in ('S1', 'S2', 'S3')}))
    C("mean_p present on every injected row",
      all(r["mean_p"].strip() for r in inj),
      f"{sum(1 for r in inj if not r['mean_p'].strip())} blank")
    C("mean_p blank on flagged rows (not eligible-frame members)",
      all(not r["mean_p"].strip() for r in flg),
      f"{sum(1 for r in flg if r['mean_p'].strip())} populated")

    # the tie rule must be checkable from the row itself
    q33, q67 = float(meta["tercile_q33"]), float(meta["tercile_q67"])
    bad = [r for r in inj
           if r["stratum"] != ("S3" if float(r["mean_p"]) <= q33
                               else ("S2" if float(r["mean_p"]) <= q67 else "S1"))]
    C("every injected row's stratum is reproducible from mean_p and the "
      "boundaries", not bad, f"{len(bad)} rows disagree")

    os.remove(dest)

    w("=" * 96)
    w("PROTOCOL SECTION 8 EXPORT FIELDS - verified in a browser")
    w("=" * 96)
    w(f"  bout_reviewer.html  v{meta.get('tool','?').split()[-1]}  "
      f"sha256 {html_sha}")
    w(f"  protocol            {PROTO_SHA}")
    w(f"  session             No108 allo, blind, seed 20260806, strata 10/10/10")
    w()
    for ok, name, detail in checks:
        w(f"  {'PASS' if ok else 'FAIL'}  {name}")
        if detail and not ok:
            w(f"        {detail}")
    nf_ = sum(1 for ok, _, _ in checks if not ok)
    w()
    w(f"  {len(checks)-nf_}/{len(checks)} passed")
    w()
    w("  EXPORTED HEADER")
    for k in REQUIRED:
        w(f"    {k:28s} {meta.get(k,'')}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 1 if nf_ else 0


if __name__ == "__main__":
    sys.exit(main())
