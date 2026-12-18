"""
Does the SHIPPED JavaScript sampler agree with the Python one that
produced blind_feasibility_terciles.txt?

Six corpus animals, both behaviours, same seed, same frozen fractions.
Compared per arm: q33, q67, eligible-frame size, pool sizes, inclusion
probabilities, and the SELECTED INTERVALS IN ORDER - not merely the count, and
not a sorted set. Selection is a greedy pass over a deterministically shuffled
pool, so order is part of the result and comparing sorted sets would hide a
divergence in draw order.

CANONICAL mean_p, decided by measurement before either side was written:

    the left-to-right sum over the window, divided by its length

which is what the shipped meanPOver() has always done. The
alternative - cumsum differences, which the first Python implementation used for
the tercile BOUNDARIES while classifying pool candidates with numpy's pairwise
mean - reclassified up to 9 pool candidates per animal on allo-grooming, where
q33 sits near 1e-5 and a 1e-14 absolute difference is enormous relative to it.
Section 4.2 fixes the tie rule but never fixed the summation, so it was
underdetermined. Per the standing rule the shipped JS is authoritative, so the
Python side is regenerated to match it rather than the reverse.

Left-to-right accumulation is reproduced exactly under numpy by accumulating
one offset at a time across all start positions:

    acc = zeros(n_starts);  for k in range(d): acc += trace[k : k + n_starts]

which performs the same additions in the same order for every window at once.

Writes compare_fixtures.json (input to the node side), then
compare_js_python_sampler.txt after the node run.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import guard_status as gs                                          # noqa: E402
import predictions_io as pio                                       # noqa: E402
from bout_convert import derive_parameters                         # noqa: E402
from blind_feasibility_selfgrooming import (                       # noqa: E402
    merge_spans, overlaps_any, mulberry32, shuffle_in_place, solve_tau)
# ONE definition of the canonical mean, imported rather than restated. A
# numerical definition duplicated across two files is how the summation
# ambiguity this run exists to settle got in.
from blind_feasibility_terciles import (                           # noqa: E402
    window_means_ltr, mean_ltr)

sys.path.insert(0, os.path.join(ROOT, "src"))
import lab_config as _lc
CFG = _lc.load(os.path.join(ROOT, "lab_config.yaml"))   # anchored (3b): paths in the yaml are relative to the yaml
N = CFG["corpus"]["n_frames"]
FPS = CFG["corpus"]["fps"]
ANIMALS = CFG["corpus"]["animals"]
LAB = dict(CFG["corpus"]["stem_to_label"])
TARGETS = CFG["paths"]["simba_targets_inserted"]
GUARD_DIR = CFG["paths"]["guard_review"]
BS = CFG["blind_sampling"]
WANT = dict(BS["strata"])
SEED = BS["seed"]
POOL_ATTEMPTS = BS["pool_attempts"]
ARMS = (("allo_grooming", 0.25), ("self_grooming", 0.50))

ELECTRON = r"C:\Users\labuser\AppData\Local\Programs\Microsoft VS Code\Code.exe"
FIXTURES = os.path.join(ROOT, "compare_fixtures.json")
JS_RESULT = os.path.join(ROOT, "compare_js_result.json")
OUT = os.path.join(ROOT, "compare_js_python_sampler.txt")

L = []


def w(s=""):
    L.append(str(s))


# ---------------------------------------------------------------- canonical mean

def eligible_frame_ltr(trace, occupied, durations):
    """Exact multiplicity-weighted eligible frame, canonical summation."""
    blocked = np.zeros(N, dtype=bool)
    for s, e in occupied:
        blocked[s:e + 1] = True
    cb = np.concatenate([[0], np.cumsum(blocked.astype(np.int64))])
    chunks = []
    for d in durations:                       # multiplicity preserved
        if d <= 0 or d > N:
            continue
        st = np.arange(0, N - d + 1)
        free = (cb[st + d] - cb[st]) == 0
        m = window_means_ltr(trace, d)
        chunks.append(m[free])
    return np.concatenate(chunks) if chunks else np.empty(0)


def terciles(means):
    return (float(np.quantile(means, 1.0 / 3.0, method="linear")),
            float(np.quantile(means, 2.0 / 3.0, method="linear")))


def sample_python(trace, occupied, durations, q33, q67):
    """The Python side of the comparison. Same algorithm, same seed."""
    rnd = mulberry32(SEED)
    pool = {"S1": [], "S2": [], "S3": []}
    for _ in range(POOL_ATTEMPTS):
        d = durations[int(rnd() * len(durations))]
        if d > N:
            continue
        a = int(rnd() * (N - d + 1))
        b = a + d - 1
        if b >= N:
            continue
        if overlaps_any(a, b, occupied):
            continue
        mp = mean_ltr(trace, a, b)
        st = "S3" if mp <= q33 else ("S2" if mp <= q67 else "S1")
        pool[st].append((a, b, mp))

    sizes = {k: len(v) for k, v in pool.items()}
    picked, incl, spans, chosen, notes = {}, {}, [], [], []
    for st in ("S1", "S2", "S3"):
        avail = list(pool[st])
        n = WANT.get(st, 0)
        if n > 0 and not avail:
            picked[st], incl[st] = 0, 0.0
            notes.append(f"stratum {st}: 0 eligible candidates, requested {n}"
                         f" - UNDER-SAMPLED, not silently")
            continue
        shuffle_in_place(avail, rnd)
        k = 0
        for a, b, mp in avail:
            if k >= n:
                break
            if overlaps_any(a, b, spans):
                continue
            spans.append([a, b])
            chosen.append((st, a, b, mp))
            k += 1
        picked[st] = k
        incl[st] = (k / len(avail)) if avail else 0.0
        if k < n:
            notes.append(f"stratum {st}: requested {n}, selected {k} (pool "
                         f"{len(avail)}, limited by non-overlap) "
                         f"- UNDER-SAMPLED, not silently")
    return sizes, picked, incl, chosen, notes


# ---------------------------------------------------------------------- build

def build():
    full, sha = pio.read_predictions("D3_full")
    arms, py = [], []
    for beh, target in ARMS:
        for a in ANIMALS:
            trace = full[(full.behavior == beh) & (full.masked == False) &  # noqa: E712
                         (full.held_out == a)].sort_values(
                             "frame_idx")["p"].to_numpy().astype(np.float64)
            train = [pd.read_csv(os.path.join(TARGETS, f"{x}.csv"),
                                 usecols=[beh])[beh].to_numpy().astype(int)
                     for x in ANIMALS if x != a]
            params = derive_parameters(train, FPS, beh)
            scored = gs.scored_mask(a, N, GUARD_DIR)[0]
            tau, frac, conv = solve_tau(trace, scored, params, target)
            # start order, as the flagged rows reach the tool
            ivs = sorted((int(s), int(e)) for s, e in conv.intervals)
            durations = [e - s + 1 for s, e in ivs]
            occupied = merge_spans([[s, e] for s, e in ivs])

            means = eligible_frame_ltr(trace, occupied, durations)
            q33, q67 = terciles(means)
            sizes, picked, incl, chosen, notes = sample_python(
                trace, occupied, durations, q33, q67)

            arms.append(dict(behaviour=beh, animal=a, tau=tau,
                             flagged=[[s, e] for s, e in ivs],
                             trace=[float(x) for x in trace]))
            py.append(dict(behaviour=beh, animal=a, label=LAB.get(a, a.split("_")[0]),
                           tau=tau, achieved=frac, q33=q33, q67=q67,
                           frame_size=int(means.size), pool=sizes, picked=picked,
                           inclusion_prob=incl, notes=notes,
                           selected=[[st, s, e, mp] for st, s, e, mp in chosen]))
    with open(FIXTURES, "w", encoding="utf-8") as fh:
        json.dump(dict(n_frames=N, fps=FPS, seed=SEED, want=WANT, arms=arms), fh)
    return py, sha


def run_node():
    env = dict(os.environ, ELECTRON_RUN_AS_NODE="1")
    p = subprocess.run([ELECTRON, os.path.join(ROOT, "compare_js_python_sampler.js")],
                       env=env, capture_output=True, text=True, timeout=1800)
    if not os.path.exists(JS_RESULT):
        raise SystemExit(f"node produced no result file.\n"
                         f"stdout: {p.stdout}\nstderr: {p.stderr}")
    return json.load(open(JS_RESULT, encoding="utf-8"))


def main():
    py, sha = build()
    js = run_node()
    jsm = {(r["behaviour"], r["animal"]): r for r in js["arms"]}

    w("=" * 104)
    w("SHIPPED JAVASCRIPT vs PYTHON - blind sampler, protocol Section 4.2")
    w("=" * 104)
    w(f"  protocol   blind_sampling_protocol.md  "
      f"SHA256 {BS['protocol_sha256']}")
    w(f"  reviewer   bout_reviewer.html          SHA256 {js['html_sha256']}")
    w(f"  runtime    node {js['node']} via ELECTRON_RUN_AS_NODE")
    for line in pio.input_header(["D3_full"], indent="  "):
        w(line)
    w(f"  seed {SEED}   pool attempts {POOL_ATTEMPTS}   "
      f"want S1={WANT['S1']} S2={WANT['S2']} S3={WANT['S3']}")
    w()
    w("  The JS core is sliced from bout_reviewer.html by marker and evaluated")
    w("  verbatim. It is the shipped source, not a transcription of it.")
    w()

    hdr = (f"  {'arm':22s} {'q33':>10s} {'q67':>10s} {'frame':>9s} "
           f"{'pool S1/S2/S3':>18s} {'picked':>9s} {'intervals':>11s} "
           f"{'incl':>7s} | verdict")
    w(hdr)
    nbad = 0
    detail = []
    for p in py:
        j = jsm[(p["behaviour"], p["animal"])]
        diffs = []
        if p["q33"] != j["q33"]:
            diffs.append(f"q33 py={p['q33']!r} js={j['q33']!r}")
        if p["q67"] != j["q67"]:
            diffs.append(f"q67 py={p['q67']!r} js={j['q67']!r}")
        if p["frame_size"] != j["frame_size"]:
            diffs.append(f"frame {p['frame_size']} vs {j['frame_size']}")
        for s in ("S1", "S2", "S3"):
            if p["pool"][s] != j["pool"][s]:
                diffs.append(f"pool {s} {p['pool'][s]} vs {j['pool'][s]}")
            if p["picked"][s] != j["picked"][s]:
                diffs.append(f"picked {s} {p['picked'][s]} vs {j['picked'][s]}")
            if abs(p["inclusion_prob"][s] - j["inclusion_prob"][s]) > 0:
                diffs.append(f"incl {s} {p['inclusion_prob'][s]} vs "
                             f"{j['inclusion_prob'][s]}")
        # exact interval sets, IN ORDER
        ps = [(x[0], x[1], x[2]) for x in p["selected"]]
        jss = [(x[0], x[1], x[2]) for x in j["selected"]]
        if ps != jss:
            same_set = sorted(ps) == sorted(jss)
            diffs.append("SELECTED INTERVALS DIFFER"
                         + (" (same set, different ORDER)" if same_set
                            else " (different SET)"))
            for i, (x, y) in enumerate(zip(ps, jss)):
                if x != y:
                    diffs.append(f"    first divergence at index {i}: "
                                 f"py={x} js={y}")
                    break
            if len(ps) != len(jss):
                diffs.append(f"    lengths {len(ps)} vs {len(jss)}")
        if not j["overlap_ok"]:
            diffs.append("assertNoOverlap FAILED in JS: " + j["overlap_err"])

        lbl = f"{p['behaviour'][:4]} {p['label']}"
        v = "IDENTICAL" if not diffs else "*** DIFFERS ***"
        if diffs:
            nbad += 1
            detail.append((lbl, diffs))
        w(f"  {lbl:22s} {p['q33']:10.6g} {p['q67']:10.6g} {p['frame_size']:9d} "
          f"{p['pool']['S1']:5d}/{p['pool']['S2']:5d}/{p['pool']['S3']:5d} "
          f"{p['picked']['S1']:3d}/{p['picked']['S2']:2d}/{p['picked']['S3']:2d} "
          f"{len(p['selected']):11d} {p['inclusion_prob']['S1']:7.4f} | {v}")

    w()
    if detail:
        w("  DIVERGENCES")
        for lbl, ds in detail:
            w(f"    {lbl}")
            for d in ds:
                w(f"      {d}")
        w()
    w("=" * 104)
    w(f"  {len(py) - nbad}/{len(py)} arms IDENTICAL "
      f"(q33, q67, frame size, pool, picked, inclusion probability, and the")
    w("  full selected-interval list in selection order)")
    if nbad:
        w()
        w("  The shipped JS is authoritative for what reviewers will see.")
        w("  Regenerate the Python artifact, not the JS.")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "compare_python_result.json"), "w",
              encoding="utf-8") as fh:
        json.dump(py, fh, indent=1)
    os.remove(FIXTURES)          # 12 x 13500 floats; regenerate on demand
    print("\n".join(L))
    return 1 if nbad else 0


if __name__ == "__main__":
    sys.exit(main())
