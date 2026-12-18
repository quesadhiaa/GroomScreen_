"""Freeze the shipped classifier into a versioned, hashed artifact.

WHY THIS EXISTS
---------------
Phase 4 lists "frozen classifier" as a pipeline stage, but no such artifact was
on disk. What existed was:

  * dhiaa_simba/.../generated_models/allo_grooming.sav - SimBA-trained, dated
    2026-07-27, i.e. BEFORE the pose-file fix (07-30), the d_ref normalisation
    and the frame-index removal. Stale; must not be used.
  * loao_train.py, which trains six leave-one-animal-out folds in memory and
    keeps none of them.

So the runner had nothing to load. This builds it, under the same discipline
predictions_io enforces for prediction files: the filename carries the model
identifier, writes do not silently overwrite, and every artifact carries its
own SHA256 plus a provenance record.

TWO KINDS OF MODEL, AND WHY BOTH
--------------------------------
production   trained on ALL six animals. For a genuinely new animal.
loao_<stem>  trained on the other five. For reproducing or auditing one of the
             six animals that are already in the corpus.

This distinction is load-bearing. Every video in the corpus is a different
animal pair, so a held-out video is a held-out animal (project rule: animal-
level splits only, never a random frame split). Scoring No108 with the
production model would be scoring an animal the model trained on, and the
resulting flagged fraction and bout table would be optimistic in a way nothing
downstream could detect. run_pipeline.py therefore refuses to use `production`
on a corpus animal unless explicitly forced, and records the choice.

CONFIGURATION comes from lab_config.yaml. No paths or hyperparameters here.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

# repo root: one level up from src/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_config(path):
    # Anchored (3b): relative paths resolve against the config file itself.
    import lab_config
    return lab_config.load(path)


def build_features(cfg, verbose=True):
    """One feature matrix per animal, d_ref-normalised. Mirrors loao_train.load().

    Deliberately imports loao_train's own helpers rather than reimplementing the
    normalisation: two copies of a d_ref rule is exactly the drift this project
    keeps getting bitten by.
    """
    from validity_mask import resolve_corrected
    import loao_train as lt

    tgt_dir = cfg["paths"]["simba_targets_inserted"]
    beh_all = cfg["behaviours"]["internal"]
    data = {}
    for stem in cfg["corpus"]["animals"]:
        f = os.path.join(tgt_dir, f"{stem}.csv")
        if not os.path.exists(f):
            raise SystemExit(f"missing target file for {stem}: {f}")
        d = pd.read_csv(f)
        missing = [b for b in beh_all if b not in d.columns]
        if missing:
            raise SystemExit(f"{stem}: target file lacks {missing}")
        if len(d) != cfg["corpus"]["n_frames"]:
            raise SystemExit(f"{stem}: {len(d)} frames, expected "
                             f"{cfg['corpus']['n_frames']}")

        X = d.drop(columns=[b for b in beh_all if b in d.columns])
        X = X.select_dtypes(include=[np.number])
        drop_idx = [c for c in X.columns
                    if str(c).startswith("Unnamed") or str(c).strip() == ""]
        if drop_idx:
            X = X.drop(columns=drop_idx)

        alias = stem.split("_")[0]
        dref = lt.dref_canonical(resolve_corrected(alias))
        M = X.to_numpy(dtype=np.float32)
        sc = [i for i, c in enumerate(X.columns)
              if lt.LEN_PAT.search(str(c)) and not lt.NOSCALE_PAT.search(str(c))]
        M[:, sc] /= np.float32(dref)
        X = pd.DataFrame(M, columns=X.columns)

        data[stem] = {"X": X, "y": {b: d[b].to_numpy().astype(int) for b in beh_all},
                      "d_ref": dref, "n_scaled": len(sc)}
        if verbose:
            print(f"  {stem:16s} {X.shape[1]} features, {len(sc)} d_ref-scaled, "
                  f"d_ref={dref:.4f}")

    ref = list(next(iter(data.values()))["X"].columns)
    for stem, dd in data.items():
        if list(dd["X"].columns) != ref:
            raise SystemExit(f"{stem}: feature column order differs. Refusing - "
                             f"a model is only reproducible against a fixed "
                             f"column order.")
    return data, ref


def train_one(data, stems, behaviour, cfg):
    from sklearn.ensemble import RandomForestClassifier
    m = cfg["classifier"]
    X = pd.concat([data[s]["X"] for s in stems], ignore_index=True)
    y = np.concatenate([data[s]["y"][behaviour] for s in stems])
    if y.sum() < m["min_positive_frames"]:
        raise SystemExit(f"only {int(y.sum())} positive frames for {behaviour} "
                         f"across {stems}; minimum is {m['min_positive_frames']}")
    clf = RandomForestClassifier(n_estimators=m["n_estimators"],
                                 class_weight=m["class_weight"],
                                 n_jobs=m["n_jobs"],
                                 random_state=m["random_state"])
    clf.fit(X, y)
    return clf, int(y.sum()), len(y)


def write_model(obj, path, meta, replaces=None):
    import joblib
    if os.path.exists(path) and not replaces:
        raise SystemExit(
            f"{os.path.basename(path)} already exists (SHA256 {sha256(path)}).\n"
            f"Refusing to overwrite - the runner's diagnostics cite this hash.\n"
            f"Pass --replace '<reason>' to supersede it; the existing bytes are "
            f"moved aside, never deleted.")
    if os.path.exists(path):
        n = 0
        while os.path.exists(f"{path}.superseded_{n}"):
            n += 1
        os.rename(path, f"{path}.superseded_{n}")
    joblib.dump(obj, path, compress=3)
    h = sha256(path)
    meta = dict(meta, sha256=h, file=os.path.basename(path), replaces=replaces)
    with open(path + ".provenance.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "lab_config.yaml"))
    ap.add_argument("--replace", default=None,
                    help="reason for superseding an existing model")
    a = ap.parse_args()

    cfg = load_config(a.config)
    cfg_sha = sha256(a.config)
    beh = cfg["operating_point"]["behaviour"]
    outdir = cfg["paths"]["models"]
    os.makedirs(outdir, exist_ok=True)

    print("=" * 78)
    print("FREEZE CLASSIFIER")
    print("=" * 78)
    print(f"config      : {a.config}")
    print(f"config sha  : {cfg_sha}")
    print(f"behaviour   : {beh}")
    print(f"animals     : {cfg['corpus']['animals']}")
    print()
    print("building features:")
    data, cols = build_features(cfg)
    print(f"\n{len(cols)} features, identical order across all animals\n")

    stamp = datetime.now().isoformat(timespec="seconds")
    common = dict(generated=stamp, behaviour=beh, config_sha256=cfg_sha,
                  n_features=len(cols), feature_columns=cols,
                  classifier=cfg["classifier"],
                  d_ref_per_animal={s: data[s]["d_ref"] for s in data},
                  normalisation="d_ref, canonical (median implant-to-own-head)")

    animals = list(cfg["corpus"]["animals"])
    written = []

    clf, npos, ntot = train_one(data, animals, beh, cfg)
    p = os.path.join(outdir, f"model_production_{beh}.joblib")
    h = write_model({"model": clf, "columns": cols, "behaviour": beh},
                    p, dict(common, kind="production", trained_on=animals,
                            n_rows=ntot, n_positive=npos), a.replace)
    written.append((os.path.basename(p), h))
    print(f"production      trained on {len(animals)} animals, "
          f"{ntot} rows, {npos} positive -> {h[:16]}")

    for held in animals:
        tr = [s for s in animals if s != held]
        clf, npos, ntot = train_one(data, tr, beh, cfg)
        p = os.path.join(outdir, f"model_loao_{held}_{beh}.joblib")
        h = write_model({"model": clf, "columns": cols, "behaviour": beh},
                        p, dict(common, kind="loao", held_out=held,
                                trained_on=tr, n_rows=ntot, n_positive=npos),
                        a.replace)
        written.append((os.path.basename(p), h))
        print(f"loao {held:16s} trained on {len(tr)}, {ntot} rows, "
              f"{npos} positive -> {h[:16]}")

    idx = os.path.join(outdir, "MODELS.json")
    with open(idx, "w", encoding="utf-8") as f:
        json.dump({"generated": stamp, "config_sha256": cfg_sha,
                   "behaviour": beh,
                   "models": {n: s for n, s in written}}, f, indent=2)
    print(f"\nwrote {idx}")
    print("=" * 78)


if __name__ == "__main__":
    main()
