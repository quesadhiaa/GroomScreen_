"""
Guard tests for predictions_io, exercised against the real module and the
real files; the tree is left exactly as found.

Writes predictions_io_test.txt.
"""

import os
import sys

import pandas as pd

# tests/ is one level below the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import predictions_io as pio                                       # noqa: E402

OUT = os.path.join(ROOT, "predictions_io_test.txt")
R = []


def T(name, fn):
    try:
        r = fn()
        R.append(("PASS" if r is True else "FAIL", name,
                  "" if r is True else str(r)))
    except Exception as e:                                          # noqa: BLE001
        R.append(("FAIL", name, f"{type(e).__name__}: {e}"))


# -- the exact failure that motivated the module ----------------------------
def _refuses():
    """loao_train.py re-run must not be able to clobber model A's file."""
    before = pio.sha256(pio.path_for("A"))
    df = pd.DataFrame({"behavior": ["x"], "held_out": ["y"],
                       "frame_idx": [0], "y": [0], "p": [0.5]})
    try:
        pio.write_predictions("A", df, produced_by="predictions_io_test.py")
    except pio.PredictionWriteRefused:
        after = pio.sha256(pio.path_for("A"))
        return before == after or "file changed despite refusal"
    return "WRITE SUCCEEDED - the guard did not fire"


def _msg():
    df = pd.DataFrame({"p": [0.5]})
    try:
        pio.write_predictions("A", df, produced_by="t")
    except pio.PredictionWriteRefused as e:
        return str(e)
    return ""


def _keyerr():
    try:
        pio.path_for("NOPE")
    except KeyError:
        return True
    return "unknown id did not raise"


T("write to an existing model id is refused", _refuses)

T("the refusal message names the fix", lambda: (
    "new model id" in _msg() and "replaces=" in _msg()
    or f"unhelpful message: {_msg()[:120]}"))


# -- legacy paths fail loudly, with the replacement named -------------------
def _legacy(old, expect):
    try:
        pio.resolve(old)
    except FileNotFoundError as e:
        return expect in str(e) or f"message lacks {expect!r}: {str(e)[:100]}"
    return f"{old} resolved silently - a stale read would go unnoticed"


T("legacy loao_predictions.csv raises and names predictions_A.csv",
  lambda: _legacy("loao_predictions.csv", "predictions_A.csv"))
T("legacy phaseD3_predictions.csv raises and names predictions_D3.csv",
  lambda: _legacy("phaseD3_predictions.csv", "predictions_D3.csv"))
T("historical .pre_poseFix raises as a backup, not a model",
  lambda: _legacy("loao_predictions.csv.pre_poseFix", "historical backup"))
T("an absolute path outside the registry still resolves",
  lambda: pio.resolve(os.path.join(ROOT, "loao_folds.csv")).endswith("loao_folds.csv")
  or "non-prediction path broke")
T("an unknown model id raises KeyError, not a silent path", _keyerr)

# -- sidecars agree with the bytes -----------------------------------------
ABSENT = [m for m in pio.MODELS if not os.path.exists(pio.path_for(m))]


def _sidecars():
    """A registered model whose file does not exist yet is not a guard failure -
    it is a declared-but-unproduced model, reported separately below."""
    bad = []
    for mid in pio.MODELS:
        p = pio.path_for(mid)
        if not os.path.exists(p):
            continue
        side = p + ".sha256"
        if not os.path.exists(side):
            bad.append(f"{mid} has no .sha256")
            continue
        rec = open(side, encoding="utf-8").read().strip()
        if rec != pio.sha256(p):
            bad.append(f"{mid} sidecar disagrees with the file")
        if not os.path.exists(p + ".provenance.json"):
            bad.append(f"{mid} has no provenance")
    return True if not bad else "; ".join(bad)


T("every PRODUCED model has a matching .sha256 and provenance", _sidecars)

T("read_predictions returns the same hash the sidecar records", lambda: (
    pio.read_predictions("D3")[1]
    == open(pio.path_for("D3") + ".sha256", encoding="utf-8").read().strip()
    or "hash mismatch"))

T("filters are applied on read", lambda: (
    set(pio.read_predictions("A", behavior="allo_grooming",
                             masked=False)[0]["behavior"].unique())
    == {"allo_grooming"} or "filter did not apply"))

T("input_header prints one line per input plus a title", lambda: (
    len(pio.input_header(["D3", "A"])) == 3 or "wrong line count"))

T("no two model ids share a filename", lambda: (
    len({m["file"] for m in pio.MODELS.values()}) == len(pio.MODELS)
    or "filename collision in the registry"))

lines = ["=" * 78, "predictions_io GUARD TESTS", "=" * 78, ""]
for st, name, msg in R:
    lines.append(f"  {st:4s} {name}" + (f"  -> {msg}" if msg else ""))
nf = sum(1 for r in R if r[0] == "FAIL")
lines += ["", f"  {len(R)-nf}/{len(R)} passed"]
if nf:
    lines.append("  THE GUARD IS NOT WORKING. Do not rely on it.")
if ABSENT:
    lines += ["",
              "  Registered but not yet produced (not a failure - the id is "
              "declared, the file is pending):",
              "    " + ", ".join(ABSENT)]
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
