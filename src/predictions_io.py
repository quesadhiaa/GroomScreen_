"""
Versioned prediction artifacts. One model, one identifier, one file.

WHY THIS EXISTS
---------------
On 2026-08-06 `loao_train.py` was re-run without the frame index and overwrote
`loao_predictions.csv` in place. `phaseB2_full_controls.csv`, written 27 minutes
earlier from the previous contents, then cited numbers that could no longer be
reproduced from the path it named - and nothing anywhere said so. The report was
correct when written; the file underneath it changed.

Three rules close that hole, and this module enforces all three so they cannot
be forgotten at a call site:

  1. THE FILENAME CARRIES THE MODEL IDENTIFIER. Two configurations can never
     land on the same path, so a new model cannot silently replace an old one.
  2. WRITES DO NOT OVERWRITE. `write_predictions` refuses if the target exists.
     To replace a model's predictions you must pass an explicit reason, and the
     previous bytes are moved aside first, never discarded.
  3. EVERY FILE CARRIES ITS OWN HASH. A `.sha256` sidecar and a
     `.provenance.json` are written next to the CSV, and consumers call
     `input_header()` to print the hash of every input they read.

Rule 3 is what makes a stale citation visible: a report whose header hash no
longer matches the file is provably reading different bytes than it claims.

MODEL IDENTIFIERS
-----------------
The ids match the ones used throughout the Phase B / D / E reports and in
protocol Section 6.1. `describe()` renders the registry; `predictions_MANIFEST.md`
is the human-readable copy.
"""

import hashlib
import json
import os
import shutil

import pandas as pd

# repo root: one level up from src/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------- registry
# Each entry is a CONFIGURATION, not a run. Change any field of `config` and you
# owe the result a new id, because the old id's file describes different bytes.
MODELS = {
    "A0": dict(
        file="predictions_A0.csv",
        desc="arm A, un-normalised, frame index KEPT",
        config=dict(mask="none for allo", normalise=None, frame_index=True),
        note="Superseded by A. Retained because phaseB2's 2026-08-06 08:48 run "
             "read these bytes, and that report must stay reproducible.",
        legacy="loao_predictions.csv.pre_noindex"),
    "A": dict(
        file="predictions_A.csv",
        desc="arm A, un-normalised, frame index REMOVED",
        config=dict(mask="none for allo", normalise=None, frame_index=False),
        note="Canonical loao_train.py output before d_ref normalisation.",
        legacy="loao_predictions.csv"),
    "D": dict(
        file="predictions_D.csv",
        desc="arm D, train on mask-valid frames, test on the full grid",
        config=dict(mask="train-only", normalise=None, frame_index=True),
        note="The fourth arm. Registered prediction was that the mask hurts.",
        legacy="loao_arm4_predictions.csv"),
    "D2": dict(
        file="predictions_D2.csv",
        desc="d_ref-normalised, frame index KEPT",
        config=dict(mask="none for allo", normalise="d_ref", frame_index=True),
        note="Phase D.2.",
        legacy="phaseD2_predictions.csv"),
    "D3_full": dict(
        file="predictions_D3_full.csv",
        desc="d_ref-normalised, frame index REMOVED, both behaviours and both "
             "mask arms - the canonical loao_train.py output",
        config=dict(mask="both arms reported", normalise="d_ref",
                    frame_index=False, behaviours="allo + self"),
        note="Its (allo_grooming, masked=False) slice must equal model D3. "
             "Kept as a separate id because the schema differs: this file "
             "carries a `masked` column and self_grooming rows, D3 does not.",
        legacy=None),
    "D3": dict(
        file="predictions_D3.csv",
        desc="d_ref-normalised, frame index REMOVED",
        config=dict(mask="none for allo", normalise="d_ref", frame_index=False),
        note="THE SHIPPED CONFIGURATION. phaseE_final_numbers and the reviewer "
             "tool's operating threshold both derive from these probabilities.",
        legacy="phaseD3_predictions.csv"),
}

# Paths that used to hold predictions and no longer do. Reading one of these is
# a mistake worth a loud, specific error rather than FileNotFoundError.
LEGACY = {m["legacy"]: k for k, m in MODELS.items() if m.get("legacy")}
LEGACY_HISTORICAL = {
    "loao_predictions.csv.pre_frameidx":
        "2026-07-31, before frame_idx was added to the output. Predates the "
        "pose correction. Not a current model; do not use for new analysis.",
    "loao_predictions.csv.pre_poseFix":
        "2026-08-03, before the mask/pose glob fix. Not a current model.",
}


class PredictionWriteRefused(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def path_for(model_id):
    if model_id not in MODELS:
        raise KeyError(f"unknown model id {model_id!r}; known: {sorted(MODELS)}")
    return os.path.join(ROOT, "data", "predictions", MODELS[model_id]["file"])


def resolve(name):
    """Accept a model id OR a path. Legacy prediction paths raise with the fix."""
    if name in MODELS:
        return path_for(name)
    base = os.path.basename(name)
    if base in LEGACY:
        raise FileNotFoundError(
            f"{base!r} was renamed to {MODELS[LEGACY[base]]['file']!r} "
            f"(model {LEGACY[base]}) on 2026-08-06 so that prediction files "
            f"carry a model identifier. Use predictions_io.read_predictions"
            f"({LEGACY[base]!r}). See predictions_MANIFEST.md.")
    if base in LEGACY_HISTORICAL:
        raise FileNotFoundError(
            f"{base!r} is a historical backup, not a current model: "
            f"{LEGACY_HISTORICAL[base]}")
    return name if os.path.isabs(name) else os.path.join(ROOT, "data", "predictions", name)


def read_predictions(model_id, **filters):
    """Return (dataframe, sha256). Filters are applied as equality on columns.

    Raises if a filter selects zero rows. Added 2026-08-07 (codebase review F6).
    This module exists to make a wrong read VISIBLE, and an empty result was the
    one path where a wrong read was silent: `behavior="allo-grooming"` (hyphen)
    or a `masked` column parsed as string rather than bool would return an empty
    frame and a perfectly valid hash. The caller then either crashed far from
    the cause, after the header had already printed a reassuring SHA256, or
    computed statistics over nothing.

    An unknown COLUMN name already raised KeyError from pandas; only the value
    case was silent.
    """
    p = resolve(model_id)
    df = pd.read_csv(p)
    for k, v in filters.items():
        if k not in df.columns:
            raise KeyError(
                f"{MODELS[model_id]['file'] if model_id in MODELS else p}: "
                f"no column {k!r}. Columns: {list(df.columns)}")
        before = len(df)
        df = df[df[k] == v]
        if len(df) == 0:
            present = sorted(pd.read_csv(p, usecols=[k])[k].unique().tolist())
            raise ValueError(
                f"filter {k}={v!r} selected 0 of {before} rows from "
                f"{os.path.basename(p)}. Values present in column {k!r}: "
                f"{present[:20]}{' ...' if len(present) > 20 else ''}. "
                f"Refusing to return an empty frame - a silent empty read is "
                f"the failure this module exists to prevent.")
    return df, sha256(p)


def write_predictions(model_id, df, *, produced_by, replaces=None):
    """Write predictions for `model_id`.

    Refuses if the file already exists unless `replaces` gives a reason, in
    which case the existing file is MOVED to <file>.superseded_<n> first. The
    old bytes are never destroyed - that is the whole point.
    """
    p = path_for(model_id)
    if os.path.exists(p):
        if not replaces:
            raise PredictionWriteRefused(
                f"{MODELS[model_id]['file']} already exists (SHA256 "
                f"{sha256(p)}).\n"
                f"Refusing to overwrite. Other artifacts may cite these bytes.\n"
                f"  - If the configuration CHANGED, give it a new model id in "
                f"predictions_io.MODELS. Two configurations must not share a "
                f"filename.\n"
                f"  - If you are deliberately regenerating the SAME "
                f"configuration, pass replaces='<reason>'. The existing file "
                f"will be moved aside, not deleted.")
        n = 0
        while os.path.exists(f"{p}.superseded_{n}"):
            n += 1
        shutil.move(p, f"{p}.superseded_{n}")

    df.to_csv(p, index=False)
    h = sha256(p)
    with open(p + ".sha256", "w", encoding="utf-8") as fh:
        fh.write(h + "\n")
    prov = dict(model_id=model_id, file=MODELS[model_id]["file"], sha256=h,
                description=MODELS[model_id]["desc"],
                config=MODELS[model_id]["config"],
                produced_by=produced_by, rows=int(len(df)),
                columns=list(df.columns), replaces=replaces)
    with open(p + ".provenance.json", "w", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=2)
    return h


def input_header(items, indent="  "):
    """Header lines recording every input's SHA256. `items` are ids or paths."""
    out = [f"{indent}INPUTS AND THEIR SHA256:"]
    for it in items:
        p = resolve(it)
        label = MODELS[it]["file"] if it in MODELS else os.path.basename(p)
        tag = f"[{it}] " if it in MODELS else ""
        out.append(f"{indent}  {tag}{label:36s} {sha256(p)}")
    return out


def describe():
    lines = ["| id | file | description | config |", "|---|---|---|---|"]
    for k, m in MODELS.items():
        cfg = ", ".join(f"{a}={b}" for a, b in m["config"].items())
        lines.append(f"| {k} | `{m['file']}` | {m['desc']} | {cfg} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
    print()
    for k in MODELS:
        p = path_for(k)
        print(f"{k:3s} {'OK ' if os.path.exists(p) else 'MISSING'} "
              f"{MODELS[k]['file']:22s} "
              f"{sha256(p) if os.path.exists(p) else ''}")
