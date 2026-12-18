"""Exercise run_pipeline.py's refusal and review paths.

Each case below mutates a copy of lab_config.yaml, so the shipped config is
never touched, and asserts the runner refuses or flags rather than producing
confident output.

Run with the dlc env:
  python test_pipeline_guards.py
"""

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

import yaml

# repo root: one level up from tests/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
CFG = os.path.join(ROOT, "lab_config.yaml")
VIDEO = os.path.join(ROOT, "data", "simba", "social_grooming", "project_folder",
                     "videos", "No108_Reunion.mp4")

sys.path.insert(0, os.path.join(ROOT, "src"))
import lab_config
# Anchored (3b). BASE carries absolute paths after load, so the mutated
# copies this file writes into temp directories keep working from anywhere.
BASE = lab_config.load(CFG)


def run(cfg_dict, extra=(), outdir=None):
    d = outdir or tempfile.mkdtemp(prefix="pguard_")
    p = os.path.join(d, "cfg.yaml")
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_dict, f, sort_keys=False)
    r = subprocess.run([PY, os.path.join(ROOT, "run_pipeline.py"),
                        "--video", VIDEO, "--config", p, "--out", d, *extra],
                       capture_output=True, text=True, timeout=3600)
    diag = None
    for fn in os.listdir(d):
        if fn.startswith("diagnostics_"):
            diag = json.load(open(os.path.join(d, fn), encoding="utf-8"))
    if outdir is None:
        # everything a case asserts on is already in memory; leaving the dir
        # behind accumulated 136 of them / 0.74 GB
        shutil.rmtree(d, ignore_errors=True)
    return r.returncode, (r.stdout + r.stderr), diag, d


results = []


def case(name, ok, detail):
    results.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    for line in str(detail).splitlines()[:4]:
        print(f"        {line}")


print("=" * 78)
print("PIPELINE GUARD TESTS")
print("=" * 78)

# --- 1. unmapped behaviour code must be fatal, not silently dropped ---------
c = copy.deepcopy(BASE)
del c["behaviours"]["event_map"]["allogrooming"]
rc, out, diag, _ = run(c)
bc = (diag or {}).get("behaviour_codes", {})
ok = (rc != 0 and "allogrooming" in bc.get("unmapped", [])
      and bc.get("rows_that_would_be_dropped", 0) > 0
      and any("event_map" in m for m in (diag or {}).get("fatal", [])))
case("unmapped behaviour code is fatal, and the dropped-row count is named",
     ok, f"exit={rc} unmapped={bc.get('unmapped')} "
         f"rows_that_would_be_dropped={bc.get('rows_that_would_be_dropped')}")

# --- 2. a newer workbook than the pinned one must be flagged ---------------
c = copy.deepcopy(BASE)
c["annotation_source"]["filename"] = "consolation_annotator_05262026.xlsx"
c["annotation_source"]["on_hash_mismatch"] = "flag"
c["annotation_source"]["expected_sha256"] = None
rc, out, diag, _ = run(c)
w = (diag or {}).get("annotation_workbook", {})
ok = w.get("newer_available") == "consolation_annotator_06102026.xlsx" and \
    any("newer annotation workbook" in r for r in (diag or {}).get("review_reasons", []))
case("pinning an older workbook raises a staleness flag naming the newer one",
     ok, f"pinned={w.get('filename')} newer_available={w.get('newer_available')}")

# --- 3. workbook hash mismatch must be fatal by default --------------------
c = copy.deepcopy(BASE)
c["annotation_source"]["expected_sha256"] = "0" * 64
rc, out, diag, _ = run(c)
ok = rc != 0 and any("hash differs" in m for m in (diag or {}).get("fatal", []))
case("workbook hash mismatch is fatal under on_hash_mismatch: error",
     ok, f"exit={rc} fatal={(diag or {}).get('fatal')}")

# --- 4. preflight refuses out-of-scope geometry ----------------------------
c = copy.deepcopy(BASE)
c["preflight"]["video"]["width"] = {"equals": 1920}
rc, out, diag, _ = run(c)
ok = rc == 2 and (diag or {}).get("result") == "REFUSED" and \
    any("width" in f for f in (diag or {}).get("preflight_failures", []))
case("preflight refuses a video outside validated geometry, naming the check",
     ok, f"exit={rc} result={(diag or {}).get('result')} "
         f"failures={(diag or {}).get('preflight_failures')}")

# --- 5. preflight refuses over-saturated footage (the new rig) -------------
c = copy.deepcopy(BASE)
c["preflight"]["saturated_fraction"] = {"max": 0.0000001}
rc, out, diag, _ = run(c)
ok = rc == 2 and any("saturated_fraction" in f
                     for f in (diag or {}).get("preflight_failures", []))
case("preflight refuses over-saturated footage", ok,
     f"exit={rc} failures={(diag or {}).get('preflight_failures')}")

# --- 6. scoring a corpus animal with the production model must be flagged --
rc, out, diag, _ = run(copy.deepcopy(BASE), extra=("--force-production",))
ok = (diag or {}).get("model", {}).get("kind") == "production" and \
    any("training corpus" in r for r in (diag or {}).get("review_reasons", []))
case("production model on a corpus animal is flagged as not held-out", ok,
     f"kind={(diag or {}).get('model',{}).get('kind')} "
     f"reasons={[r[:60] for r in (diag or {}).get('review_reasons', [])]}")

# --- 7. floor_shortfall fires and the target is not reported as met --------
c = copy.deepcopy(BASE)
c["operating_point"]["target_flagged_fraction"] = 0.25
rc, out, diag, _ = run(c)
o = (diag or {}).get("operating_point", {})
ok = o.get("floor_shortfall") is True and \
    abs(o.get("achieved_flagged_fraction", 0) - 0.222) < 1e-3 and \
    any("floor_shortfall" in r for r in (diag or {}).get("review_reasons", []))
case("floor_shortfall fires on an unreachable target; achieved value reported",
     ok, f"target={o.get('target_flagged_fraction')} "
         f"achieved={o.get('achieved_flagged_fraction')} "
         f"floor_shortfall={o.get('floor_shortfall')}")

# --- 8. a reachable target must not raise floor_shortfall (negative control)
# 0.20 was the first choice and it FAILED - No108 achieves only 0.1810 there.
# That was the test being wrong, not the runner: phaseH_tau_vs_fraction.csv
# records No108 at frozen_fraction 0.20 reaching exactly 0.18103703703703702.
# No108's bout structure is coarse enough that several targets are unreachable.
# 0.15 is reachable (phaseH: 0.14933), so it is the honest negative control.
c = copy.deepcopy(BASE)
c["operating_point"]["target_flagged_fraction"] = 0.15
rc, out, diag, _ = run(c)
o = (diag or {}).get("operating_point", {})
ok = o.get("floor_shortfall") is False
case("NEGATIVE CONTROL: a reachable target (0.15) does not raise floor_shortfall",
     ok, f"target=0.15 achieved={o.get('achieved_flagged_fraction')} "
         f"floor_shortfall={o.get('floor_shortfall')}")

print()
print("=" * 78)
n_ok = sum(1 for _, k, _ in results if k)
print(f"{n_ok}/{len(results)} guard tests passed")
print("=" * 78)
sys.exit(0 if n_ok == len(results) else 1)
