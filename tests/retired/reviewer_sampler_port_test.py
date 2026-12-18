"""
RETIRED 2026-08-08. DO NOT EXTEND. DO NOT TREAT ITS PASSES AS EVIDENCE.

This file tests the tau-relative bands - S1 [0.5t,t), S2 [0.1t,0.5t), S3 <0.1t -
which protocol Section 4.2 REPLACED with terciles on 2026-08-07 (amendment log,
protocol SHA256 cf41cc76...). Its `stratum_of` and its test "stratum boundaries
follow the spec" assert a rule that no longer exists anywhere. They still pass,
which is the problem: a green test for a deleted rule reads as reassurance.

Both of its premises also expired:

  1. "No JS runtime is available on this machine." False since 2026-08-06.
     run_reviewer_selftests.js executes the shipped source under VS Code's
     bundled Electron with ELECTRON_RUN_AS_NODE=1 (node 24.18.0).
  2. "A port can diverge from the original." Correct, and now unnecessary to
     accept: compare_js_python_sampler.py runs the SHIPPED JavaScript, sliced
     verbatim from bout_reviewer.html, against the Python implementation on all
     six corpus animals and both behaviours, comparing q33/q67 bit-for-bit and
     the selected intervals in selection order.

Superseded by, in order of authority:
  compare_js_python_sampler.py   shipped JS vs Python, real corpus data
  run_reviewer_selftests.js      the shipped suite, executed
  blind_feasibility_terciles.py  feasibility under the amended Section 4.2

Kept, unrun, because the padding and shuffle-salt tests below documented real
decisions and the file is cited in PHASE2_PHASE3A_REPORT_2026-08-07.md. Deleting
it would falsify that citation the way a rename falsifies a pinned hash.

Executing it now exits non-zero and prints this notice instead of running.
"""

import math
import sys

if __name__ == "__main__":
    print(__doc__)
    sys.exit(3)

MIN_SPAN_S = 1.0


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def padded_span(start_s, end_s, pad_s, duration):
    a, b = start_s - pad_s, end_s + pad_s
    if b - a < MIN_SPAN_S:
        c = (a + b) / 2.0
        a, b = c - MIN_SPAN_S / 2.0, c + MIN_SPAN_S / 2.0
    if a < 0:
        b += -a
        a = 0.0
    if b > duration:
        a -= (b - duration)
        b = duration
    a, b = clamp(a, 0, duration), clamp(b, 0, duration)
    if b <= a:
        b = min(duration, a + 1 / 60.0)
    return a, b


def _u32(x):
    return x & 0xFFFFFFFF


def _imul(a, b):
    r = _u32(a) * _u32(b) & 0xFFFFFFFF
    return r - 0x100000000 if r >= 0x80000000 else r


def mulberry32(seed):
    state = {"a": _u32(seed)}

    def rnd():
        state["a"] = _u32(state["a"] + 0x6D2B79F5)
        t = state["a"]
        t = _u32(_imul(t ^ (t >> 15), 1 | t))
        t = _u32((_u32(t + _u32(_imul(t ^ (t >> 7), 61 | t)))) ^ t)
        return _u32(t ^ (t >> 14)) / 4294967296.0
    return rnd


def shuffle_in_place(arr, rnd):
    for i in range(len(arr) - 1, 0, -1):
        j = int(rnd() * (i + 1))
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def hash32(s):
    """FNV-1a 32-bit, ported from bout_reviewer.html."""
    h = 0x811C9DC5
    for ch in s:
        h ^= ord(ch)
        h = _u32(_imul(h, 0x01000193))
    return _u32(h)


def shuffle_salt_for(seed, reviewer_id):
    return _u32(_u32(seed) ^ hash32(str(reviewer_id or "")))


def merge_spans(spans):
    if not spans:
        return []
    s = sorted([list(x) for x in spans], key=lambda x: x[0])
    out = [list(s[0])]
    for cur in s[1:]:
        last = out[-1]
        if cur[0] <= last[1] + 1:
            last[1] = max(last[1], cur[1])
        else:
            out.append(list(cur))
    return out


def overlaps_any(a, b, spans):
    return any(a <= sp[1] and b >= sp[0] for sp in spans)


def stratum_of(mean_p, tau):
    if mean_p is None or not math.isfinite(mean_p):
        return None
    if mean_p >= tau:
        return None
    if mean_p >= 0.5 * tau:
        return "S1"
    if mean_p >= 0.1 * tau:
        return "S2"
    return "S3"


def mean_p_over(trace, a, b):
    if trace is None:
        return None
    s, n = 0.0, 0
    for f in range(a, b + 1):
        if f < len(trace) and trace[f] is not None and math.isfinite(trace[f]):
            s += trace[f]
            n += 1
    return s / n if n else None


def sample_injected(flagged, total_frames, tau, want, trace, fps, seed,
                    behavior, pool_attempts=6000):
    rnd = mulberry32(seed)
    occupied = merge_spans([[b["start_frame"], b["end_frame"]] for b in flagged])
    durations = [b["end_frame"] - b["start_frame"] + 1 for b in flagged]
    durations = [d for d in durations if d > 0]
    notes = []
    if not durations:
        return [], {"S1": 0, "S2": 0, "S3": 0}, ["no flagged intervals"]

    pool = {"S1": [], "S2": [], "S3": []}
    for _ in range(pool_attempts):
        d = durations[int(rnd() * len(durations))]
        if d > total_frames:
            continue
        a = int(rnd() * (total_frames - d + 1))
        b = a + d - 1
        if b >= total_frames:
            continue
        if overlaps_any(a, b, occupied):
            continue
        mp = mean_p_over(trace, a, b)
        st = stratum_of(mp, tau)
        if not st:
            continue
        pool[st].append({"a": a, "b": b, "meanP": mp, "stratum": st})

    chosen, chosen_spans = [], []
    pool_sizes = {k: len(v) for k, v in pool.items()}
    for st in ("S1", "S2", "S3"):
        avail = list(pool[st])
        n = want.get(st, 0)
        if n > 0 and not avail:
            notes.append("stratum %s: 0 eligible candidates, requested %d - UNDER-SAMPLED" % (st, n))
            continue
        shuffle_in_place(avail, rnd)
        picked = 0
        for c in avail:
            if picked >= n:
                break
            if overlaps_any(c["a"], c["b"], chosen_spans):
                continue
            chosen_spans.append([c["a"], c["b"]])
            chosen.append(c)
            picked += 1
        if picked < n:
            notes.append("stratum %s: requested %d, selected %d - UNDER-SAMPLED" % (st, n, picked))
        for c in chosen:
            if c["stratum"] == st:
                c["inclusion_prob"] = (picked / len(avail)) if avail else 0.0

    injected = [{"start_frame": c["a"], "end_frame": c["b"], "stratum": c["stratum"],
                 "inclusion_prob": c.get("inclusion_prob"), "behavior": behavior}
                for c in chosen]
    return injected, pool_sizes, notes


def assert_no_overlap(injected, flagged):
    occ = merge_spans([[b["start_frame"], b["end_frame"]] for b in flagged])
    for i, x in enumerate(injected):
        if overlaps_any(x["start_frame"], x["end_frame"], occ):
            raise AssertionError("injected overlaps flagged: %s" % x)
        for y in injected[i + 1:]:
            if x["start_frame"] <= y["end_frame"] and x["end_frame"] >= y["start_frame"]:
                raise AssertionError("injected intervals overlap each other")
    return True


# ------------------------------------------------------------------ tests
FLAGGED = [
    {"start_frame": 0, "end_frame": 20},
    {"start_frame": 500, "end_frame": 560},
    {"start_frame": 540, "end_frame": 600},
    {"start_frame": 800, "end_frame": 800},
    {"start_frame": 1200, "end_frame": 1240},
    {"start_frame": 13470, "end_frame": 13499},
]
TOTAL = 13500
TRACE = [(f % 997) / 997.0 * 0.05 for f in range(TOTAL)]

results = []


def T(name, fn):
    try:
        r = fn()
        results.append(("PASS" if r is True else "FAIL", name, "" if r is True else str(r)))
    except Exception as e:  # noqa: BLE001
        results.append(("FAIL", name, "%s: %s" % (type(e).__name__, e)))


T("19 injected never overlaps flagged or each other", lambda: (
    assert_no_overlap(*(lambda r: (r[0], FLAGGED))(
        sample_injected(FLAGGED, TOTAL, 0.04, {"S1": 6, "S2": 6, "S3": 6},
                        TRACE, 15, 42, "allo_grooming")))))

T("19b holds across 200 seeds", lambda: all(
    assert_no_overlap(sample_injected(FLAGGED, TOTAL, 0.04,
                                      {"S1": 5, "S2": 5, "S3": 5}, TRACE, 15, s,
                                      "allo_grooming")[0], FLAGGED)
    for s in range(200)))


def _det():
    o = (FLAGGED, TOTAL, 0.04, {"S1": 4, "S2": 4, "S3": 4}, TRACE, 15, 123, "allo_grooming")
    a = [x["start_frame"] for x in sample_injected(*o)[0]]
    b = [x["start_frame"] for x in sample_injected(*o)[0]]
    return a == b and len(a) > 0 or "a=%s b=%s" % (a[:5], b[:5])


T("determinism under a fixed seed", _det)


def _diff_seed():
    o = lambda s: [x["start_frame"] for x in sample_injected(  # noqa: E731
        FLAGGED, TOTAL, 0.04, {"S1": 4, "S2": 4, "S3": 4}, TRACE, 15, s, "allo_grooming")[0]]
    return o(1) != o(2) or "different seeds produced identical samples"


T("different seeds produce different samples", _diff_seed)


def _empty_stratum():
    flat = [0.0001] * TOTAL          # everything lands in S3
    _, _, notes = sample_injected(FLAGGED, TOTAL, 0.04, {"S1": 5, "S2": 5, "S3": 5},
                                  flat, 15, 7, "allo_grooming")
    return any("S1" in n for n in notes) and any("S2" in n for n in notes) or "notes=%s" % notes


T("18 empty stratum reported, not silently under-sampled", _empty_stratum)


def _strata_assign():
    tau = 0.04
    # tau=0.04 -> S1 [0.020,0.040), S2 [0.004,0.020), S3 <0.004.
    # 0.0039 is BELOW 0.1*tau and is therefore S3, not S2. Note 0.1*0.04
    # evaluates to 0.004000000000000001 in binary floating point, so a value of
    # exactly 0.004 also lands in S3; boundaries are probed clear of that.
    checks = {0.030: "S1", 0.020: "S1", 0.010: "S2", 0.005: "S2",
              0.0039: "S3", 0.001: "S3", 0.05: None}
    bad = {v: (stratum_of(v, tau), want) for v, want in checks.items()
           if stratum_of(v, tau) != want}
    return True if not bad else "got/want %s" % bad


T("stratum boundaries follow the spec", _strata_assign)


def _incl():
    inj, pool, _ = sample_injected(FLAGGED, TOTAL, 0.04, {"S1": 5, "S2": 5, "S3": 5},
                                   TRACE, 15, 99, "allo_grooming")
    for x in inj:
        p = x["inclusion_prob"]
        if p is None or not (0.0 < p <= 1.0):
            return "bad inclusion_prob %s" % p
    return True


T("inclusion_prob recorded and in (0,1] for every injected interval", _incl)


def _durations():
    inj, _, _ = sample_injected(FLAGGED, TOTAL, 0.04, {"S1": 8, "S2": 8, "S3": 8},
                                TRACE, 15, 5, "allo_grooming")
    fl = set(b["end_frame"] - b["start_frame"] + 1 for b in FLAGGED)
    got = set(x["end_frame"] - x["start_frame"] + 1 for x in inj)
    return got.issubset(fl) or "durations not bootstrapped from flagged: %s vs %s" % (got, fl)


T("injected durations bootstrapped from the flagged distribution", _durations)

# ---------------------------------------------- protocol Section 2: the salt
def _salt_same_sample():
    """The load-bearing half. Two reviewers must score the SAME intervals, or
    inter-rater reliability is measuring two different samples."""
    o = (FLAGGED, TOTAL, 0.04, {"S1": 4, "S2": 4, "S3": 4}, TRACE, 15, 2026,
         "allo_grooming")
    a = sorted((x["start_frame"], x["end_frame"]) for x in sample_injected(*o)[0])
    b = sorted((x["start_frame"], x["end_frame"]) for x in sample_injected(*o)[0])
    return a == b and len(a) > 0 or "the sample itself moved between reviewers"


def _salt_diff_order():
    items = list(range(40))
    a = shuffle_in_place(items[:], mulberry32(shuffle_salt_for(2026, "DAA")))
    b = shuffle_in_place(items[:], mulberry32(shuffle_salt_for(2026, "RB")))
    return a != b or "DAA and MK saw an identical order - salt not applied"


def _salt_reproducible():
    items = list(range(40))
    a = shuffle_in_place(items[:], mulberry32(shuffle_salt_for(2026, "DAA")))
    b = shuffle_in_place(items[:], mulberry32(shuffle_salt_for(2026, "DAA")))
    return a == b or "same reviewer got two orders - resume would re-order"


def _salt_permutation():
    out = shuffle_in_place(list(range(40)), mulberry32(shuffle_salt_for(7, "RB")))
    return (len(out) == 40 and sorted(out) == list(range(40))) or "not a permutation"


def _salt_blank_id():
    """A blank reviewer id must NOT silently collide with a set one."""
    items = list(range(40))
    blank = shuffle_in_place(items[:], mulberry32(shuffle_salt_for(2026, "")))
    unspec = shuffle_in_place(items[:], mulberry32(shuffle_salt_for(2026, "unspecified")))
    return blank != unspec or "blank and 'unspecified' produced the same order"


def _salt_distinct():
    """Realistic ids must not collide on the 32-bit hash."""
    ids = ["DAA", "RB", "Dhiaa", "ReviewerB", "dhiaa", "reviewerb", "D", "M", "", "unspecified"]
    salts = {shuffle_salt_for(2026, i) for i in ids}
    return len(salts) == len(ids) or f"salt collision among {ids}"


T("SALT same seed, different reviewers -> same interval SET", _salt_same_sample)
T("SALT different reviewers -> different presentation order", _salt_diff_order)
T("SALT same reviewer -> reproducible order (resume stable)", _salt_reproducible)
T("SALT order is a permutation, nothing lost or duplicated", _salt_permutation)
T("SALT blank id does not collide with 'unspecified'", _salt_blank_id)
T("SALT no collisions across realistic reviewer ids", _salt_distinct)

T("1 padding clamps at frame 0, no negative seek",
  lambda: padded_span(0.0, 21 / 15, 1.5, 900)[0] >= 0 or "negative start")
T("2 padding clamps at the final frame",
  lambda: padded_span(13470 / 15, 13500 / 15, 1.5, 900)[1] <= 900 or "past duration")
T("4 single-frame interval expands to a watchable span",
  lambda: (padded_span(800 / 15, 801 / 15, 0, 900)[1] -
           padded_span(800 / 15, 801 / 15, 0, 900)[0]) >= MIN_SPAN_S - 1e-9 or "too short")
T("padding never inverts the span on a very short video",
  lambda: padded_span(0.0, 0.05, 5.0, 0.5)[1] > padded_span(0.0, 0.05, 5.0, 0.5)[0] or "inverted")

print("=" * 78)
print("SAMPLER ALGORITHM PORT TEST  (algorithm, not the shipped JS)")
print("=" * 78)
for st, name, msg in results:
    print("  %-4s %s%s" % (st, name, ("  -> " + msg) if msg else ""))
n_fail = sum(1 for r in results if r[0] == "FAIL")
print("\n  %d/%d passed" % (len(results) - n_fail, len(results)))
