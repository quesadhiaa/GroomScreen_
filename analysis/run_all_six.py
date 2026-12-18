"""5c - run all six corpus animals end to end and compare each bout table
against make_reviewer_bouts.py's output for the same animal.

make_reviewer_bouts.py has only ever been run for No110 and No108, so the four
remaining baselines are generated here first, from the same script, rather than
assumed.

Both paths must agree exactly. They reach the answer differently:
  make_reviewer_bouts.py  reads predictions_D3_full.csv (loao_train's output)
  run_pipeline.py         re-scores the features with the frozen LOAO model

so agreement is a real cross-check of the frozen models, not a tautology.
"""

import hashlib
import json
import os
import subprocess
import sys

import yaml

# repo root: this script lives in analysis/, one level below
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
CFG = os.path.join(ROOT, "lab_config.yaml")
sys.path.insert(0, os.path.join(ROOT, "src"))
import lab_config as _lc
cfg = _lc.load(CFG)   # anchored: paths in the yaml are relative to the yaml
ANIMALS = cfg["corpus"]["animals"]
BEH = cfg["operating_point"]["behaviour"]
FRAC = cfg["operating_point"]["target_flagged_fraction"]
VID = cfg["paths"]["videos"]
OUT = cfg["paths"]["output"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


print("=" * 90)
print("5c - ALL SIX CORPUS ANIMALS, END TO END")
print("=" * 90)

# ---- 1. baselines from make_reviewer_bouts.py -----------------------------
print("\n--- generating make_reviewer_bouts.py baselines ---")
base = {}
for a in ANIMALS:
    p = os.path.join(ROOT, "out", "artifacts", f"reviewer_bouts_{a}_frac{FRAC}.csv")
    if os.path.exists(p):
        print(f"  {a:16s} baseline exists")
    else:
        r = subprocess.run([PY, os.path.join(ROOT, "make_reviewer_bouts.py"), a],
                           capture_output=True, text=True, timeout=7200)
        if not os.path.exists(p):
            print(f"  {a:16s} BASELINE FAILED: {r.stderr[-300:]}")
            continue
        print(f"  {a:16s} baseline generated")
    base[a] = p

# ---- 2. pipeline runs ------------------------------------------------------
print("\n--- run_pipeline.py ---")
runs = {}
for a in ANIMALS:
    v = os.path.join(VID, f"{a}.mp4")
    if not os.path.exists(v):
        print(f"  {a:16s} VIDEO MISSING: {v}")
        continue
    r = subprocess.run([PY, os.path.join(ROOT, "run_pipeline.py"),
                        "--video", v, "--config", CFG],
                       capture_output=True, text=True, timeout=14400)
    t = os.path.join(OUT, f"bouts_{a}_{BEH}.csv")
    d = os.path.join(OUT, f"diagnostics_{a}_{BEH}.json")
    ok = os.path.exists(t)
    diag = json.load(open(d, encoding="utf-8")) if os.path.exists(d) else {}
    runs[a] = dict(table=t if ok else None, diag=diag, rc=r.returncode,
                   err=r.stderr[-300:] if not ok else "")
    print(f"  {a:16s} exit={r.returncode} result={diag.get('result')} "
          f"{'table ok' if ok else 'NO TABLE'}")

# ---- 3. comparison ---------------------------------------------------------
print("\n" + "=" * 90)
print("COMPARISON: run_pipeline.py vs make_reviewer_bouts.py")
print("=" * 90)
print(f"{'animal':16s} {'intervals':>9s} {'tau':>16s} {'flagged':>8s} "
      f"{'shortfall':>9s} {'BYTE-IDENTICAL':>15s}")
allmatch = True
rows = []
for a in ANIMALS:
    r = runs.get(a) or {}
    b = base.get(a)
    if not r.get("table") or not b:
        print(f"{a:16s} {'-':>9s} {'-':>16s} {'-':>8s} {'-':>9s} {'NOT COMPARED':>15s}")
        allmatch = False
        continue
    op = r["diag"].get("operating_point", {})
    same = sha256(r["table"]) == sha256(b)
    allmatch &= same
    n = r["diag"].get("bout_table", {}).get("n_intervals")
    print(f"{a:16s} {n:>9} {op.get('tau', float('nan')):>16.12g} "
          f"{op.get('achieved_flagged_fraction', float('nan')):>8.4f} "
          f"{str(op.get('floor_shortfall')):>9s} {str(same):>15s}")
    rows.append(dict(animal=a, intervals=n, tau=op.get("tau"),
                     achieved=op.get("achieved_flagged_fraction"),
                     floor_shortfall=op.get("floor_shortfall"),
                     byte_identical=same,
                     review_required=r["diag"].get("review_required"),
                     review_reasons=r["diag"].get("review_reasons"),
                     result=r["diag"].get("result")))

print()
print(f"ALL SIX BYTE-IDENTICAL: {allmatch}")
print()
print("--- review flags per animal ---")
for x in rows:
    print(f"  {x['animal']:16s} {x['result']}")
    for rr in (x["review_reasons"] or []):
        print(f"      - {rr[:110]}")

with open(os.path.join(ROOT, "run_all_six.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)
print(f"\nwrote {os.path.join(ROOT, 'run_all_six.json')}")
sys.exit(0 if allmatch else 1)
