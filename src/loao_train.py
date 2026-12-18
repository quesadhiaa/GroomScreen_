"""
Leave-one-animal-out cross-validation across all six videos.

WHY NOT SIMBA'S TRAINER
-----------------------
SimBA splits by frame or by bout, pooled across videos. Neither gives an
animal-level held-out estimate. Every video here is a different observer mouse
paired with a different demonstrator, so holding out a whole video IS holding
out an animal pair. That is the number that says whether the classifier
generalizes to a mouse it has never seen.

WHAT THIS REPORTS
-----------------
Per fold and pooled:
  AUC                 threshold-independent ranking quality, 0.5 = chance
  average precision   compared against that fold's base rate
  precision / recall / F1 at a swept threshold
  bout-level recall   what fraction of annotated bouts got ANY detection,
                      which is what a behavioural scorer actually cares about

Also runs the same folds on VALIDITY-FILTERED frames, so you can see whether
performance differs on pose the mask trusts.

d_ref NORMALISATION (wired in 2026-08-06)
-----------------------------------------
Every length-like feature is divided by that video's own `d_ref`, the median
implant-to-own-head distance, before training. d_ref is a per-animal length
scale read off the pose itself, so dividing by it expresses distances in
body-lengths rather than pixels and makes the feature space comparable across
recordings at different camera heights. It was the one lever in Phase D that
helped, and until now it lived only in phaseD2/phaseB2 - meaning the canonical
pipeline was NOT the recommended configuration. It is now.

Arithmetic is done in float32, and the scale divisor is cast to float32 before
the division, deliberately matching phaseB2_full_controls.py operation for
operation. sklearn casts tree inputs to float32 anyway; doing the division in
float64 first would round differently in the last bit and could move a split.
Matching exactly is what lets the shipped model be verified rather than assumed.

(Prior two-video results are omitted from this public copy.)

READ ONLY. Prints and writes two CSVs.
"""

import glob
import os
import re
import sys
import numpy as np
import pandas as pd
# repo root: one level up from src/
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))
import predictions_io as pio                                    # noqa: E402
from validity_mask import resolve_corrected, IMP_CONF, load as vm_load  # noqa: E402
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_fscore_support)

TARGETS = os.path.join(_ROOT, "data", "simba", "social_grooming",
                       "project_folder", "csv", "targets_inserted")
MASK_DIR = os.path.join(_ROOT, "data", "masks")
OUT_FOLDS = os.path.join(_ROOT, "out", "artifacts", "loao_folds.csv")

# Predictions are written through predictions_io, which puts the model
# identifier in the filename and REFUSES to overwrite an existing file. This
# script previously wrote loao_predictions.csv unconditionally and on
# 2026-08-06 silently replaced the bytes that phaseB2_full_controls.csv had
# been computed from. MODEL_ID must change whenever the configuration below
# changes - a new configuration writing to an old id is the bug, not the fix.
MODEL_ID = "D3_full"    # d_ref-normalised, frame index removed, both behaviours
                        # and both mask arms. Its (allo_grooming, masked=False)
                        # slice is model D3, the shipped configuration.

# Which columns are lengths, and therefore scale with d_ref. Copied verbatim
# from phaseB2_full_controls.py so the two cannot drift apart: coordinates and
# distances scale, likelihoods and probabilities do not.
LEN_PAT = re.compile(r"(euclidean_distance|all_bp_movements|_\d+_[xy]$)", re.I)
NOSCALE_PAT = re.compile(r"(_\d+_p$|probabilities|low_prob|unnamed)", re.I)

BEHAVIORS = ["allo_grooming", "self_grooming"]
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
N_TREES = 500
MIN_POS = 20          # a fold needs this many positive frames to be evaluated

# All six animals now carry a mask. 107/114 (NoXXX/NoYYY) were masked for the
# first time on 2026-08-04, once their corrected pose arrived from the Mac.
# Note the asymmetry: the four Dell animals were masked from guard-applied pose
# (_IDFIXED_GUARDED_el.h5), 107/114 from corrector-only pose (_IDFIXED_2E_el.h5),
# because no region-guard pass has ever been run on those two.
MASK_ALIASES = {"No108_Reunion": "No108", "No110_Reunion": "No110",
                "No111_Reunion": "No111", "No128_Reunion": "No128",
                "NoXXX_Reunion": "NoXXX", "NoYYY_Reunion": "NoYYY"}


def dref_canonical(path):
    """Median implant-to-own-head distance, over frames the implant is confident
    in. Identical to phaseD1/phaseD2/phaseB2 - the one d_ref definition that
    survived Phase D.1; the other candidate is not used anywhere."""
    d = vm_load(path)
    inds = list(dict.fromkeys(d.columns.get_level_values(0)))
    s = []
    for ind in inds:
        t, h = d[ind]["implant"], d[ind]["head"]
        ok = t["likelihood"].to_numpy() > IMP_CONF
        s.append(np.hypot(t["x"].to_numpy()[ok] - h["x"].to_numpy()[ok],
                          t["y"].to_numpy()[ok] - h["y"].to_numpy()[ok]))
    return float(np.nanmedian(np.concatenate(s)))


def load():
    data = {}
    for f in sorted(glob.glob(os.path.join(TARGETS, "*.csv"))):
        stem = os.path.basename(f).replace(".csv", "")
        d = pd.read_csv(f)
        missing = [b for b in BEHAVIORS if b not in d.columns]
        if missing:
            print(f"  {stem}: missing {missing}, skipping")
            continue
        X = d.drop(columns=[c for c in BEHAVIORS if c in d.columns])
        X = X.select_dtypes(include=[np.number])
        # Drop the CSV row index. SimBA writes it as an unnamed first column and
        # it is an identical 0..13499 counter in every file, i.e. a within-video
        # timestamp. It was ranked the single most important feature of 1453 by
        # Gini importance (2026-08-04), which is largely the known bias toward
        # high-cardinality continuous variables - ablating it cost 0.013 median
        # AUC and one bout. It is not behavioural and does not belong in the
        # feature set regardless of how much it contributes.
        drop_idx = [c for c in X.columns
                    if str(c).startswith("Unnamed") or str(c).strip() == ""]
        if drop_idx:
            X = X.drop(columns=drop_idx)
        y = {b: d[b].to_numpy().astype(int) for b in BEHAVIORS}

        alias = MASK_ALIASES.get(stem)
        if alias is None:
            raise SystemExit(f"{stem} has no MASK_ALIASES entry, so its d_ref "
                             f"cannot be resolved. Refusing to train an "
                             f"un-normalised animal into a normalised model.")
        dref = dref_canonical(resolve_corrected(alias))
        M = X.to_numpy(dtype=np.float32)
        sc = [i for i, c in enumerate(X.columns)
              if LEN_PAT.search(str(c)) and not NOSCALE_PAT.search(str(c))]
        M[:, sc] /= np.float32(dref)
        X = pd.DataFrame(M, columns=X.columns)

        # 2026-08-07 (codebase review F7). A length mismatch means the mask and
        # the target file describe different videos; there is no correct
        # behaviour, so it raises rather than falling through to `valid = None`.
        # A MISSING mask still yields None here - that is a legitimate state for
        # the unmasked arm - but run(use_mask=True) now refuses to proceed on it
        # rather than substituting all-True and tagging the rows masked=True.
        valid = None
        if alias:
            mp = os.path.join(MASK_DIR, f"{alias}_validity.csv")
            if os.path.exists(mp):
                m = pd.read_csv(mp)
                if len(m) != len(d):
                    raise SystemExit(
                        f"{stem}: validity mask {os.path.basename(mp)} has "
                        f"{len(m)} rows but the target file has {len(d)}. These "
                        f"describe different videos. Refusing to continue - "
                        f"silently dropping the mask would produce a 'masked' "
                        f"arm containing an unmasked animal.")
                valid = m["valid"].to_numpy().astype(bool)

        data[stem] = {"X": X, "y": y, "valid": valid, "n": len(d),
                      "d_ref": dref, "n_scaled": len(sc)}
        vtxt = f"{int(valid.sum())} valid" if valid is not None else "no mask"
        print(f"  {stem}: {len(d)} frames, {X.shape[1]} features "
              f"({len(sc)} scaled by d_ref={dref:.3f}), "
              f"allo={y['allo_grooming'].sum()} self={y['self_grooming'].sum()}, {vtxt}")

    # The column set must be identical across animals, not merely overlapping.
    # phaseB2 fixed its column ORDER from the first animal; run() below takes a
    # per-fold intersection. Those agree only if every animal carries the same
    # columns in the same order, so it is checked rather than hoped for.
    ref = list(next(iter(data.values()))["X"].columns)
    for stem, dd in data.items():
        if list(dd["X"].columns) != ref:
            raise SystemExit(f"{stem} has a different feature column order; "
                             f"reproduction against model D3 would be invalid.")
    return data


def bouts(y):
    """Contiguous runs of 1s as (start, end) pairs."""
    out, i, n = [], 0, len(y)
    while i < n:
        if y[i]:
            j = i
            while j + 1 < n and y[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def evaluate(y_true, p, thr):
    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0)
    bs = bouts(y_true)
    hit = sum(1 for a, b in bs if pred[a:b + 1].any())
    return pr, rc, f1, hit, len(bs)


def run(data, use_mask):
    animals = sorted(data)
    rows, preds = [], []
    tag = "VALID FRAMES ONLY" if use_mask else "ALL FRAMES"

    for beh in BEHAVIORS:
        print("\n" + "=" * 78)
        print(f"{beh}   leave-one-animal-out   [{tag}]")
        print("=" * 78)

        for held in animals:
            tr = [a for a in animals if a != held]
            cols = list(data[held]["X"].columns)
            for a in tr:
                cols = [c for c in cols if c in data[a]["X"].columns]

            Xtr = pd.concat([data[a]["X"][cols] for a in tr], ignore_index=True)
            ytr = np.concatenate([data[a]["y"][beh] for a in tr])
            Xte = data[held]["X"][cols]
            yte = data[held]["y"][beh]
            # original frame number of every test row. The mask arm drops rows,
            # so row order alone does not recover it and bouts cannot be read
            # off the prediction file without this.
            idx_te = np.arange(data[held]["n"])

            if use_mask:
                # 2026-08-07 (codebase review F7). Previously an animal with no
                # validity mask was given an all-True mask here, and its rows
                # were still written with masked=True. That produced an arm
                # labelled "VALID FRAMES ONLY" that could contain unmasked
                # animals - a mislabeled comparison. Refuse instead.
                unmasked = [a for a in tr + [held] if data[a]["valid"] is None]
                if unmasked:
                    raise SystemExit(
                        f"masked arm requested but no validity mask for: "
                        f"{unmasked}. Substituting an all-True mask would tag "
                        f"these rows masked=True while they are unmasked. "
                        f"Build the mask with validity_mask.py, or run the "
                        f"unmasked arm only.")
                vtr = np.concatenate([data[a]["valid"] for a in tr])
                Xtr, ytr = Xtr[vtr], ytr[vtr]
                vte = data[held]["valid"]
                Xte, yte, idx_te = Xte[vte], yte[vte], idx_te[vte]

            if yte.sum() < MIN_POS or ytr.sum() < MIN_POS:
                print(f"  hold out {held:14s}  skipped "
                      f"(train pos {ytr.sum()}, test pos {yte.sum()})")
                continue

            m = RandomForestClassifier(n_estimators=N_TREES,
                                       class_weight="balanced",
                                       n_jobs=-1, random_state=0)
            m.fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1]

            auc = roc_auc_score(yte, p)
            ap = average_precision_score(yte, p)
            base = yte.mean()

            best = max(((evaluate(yte, p, t), t) for t in THRESHOLDS),
                       key=lambda z: z[0][2])
            (pr, rc, f1, hit, nb), thr = best

            print(f"  hold out {held:14s}  AUC {auc:.3f}  AP {ap:.3f} "
                  f"(base {base:.3f}, lift {ap/max(base,1e-9):.1f}x)")
            print(f"       best F1 {f1:.3f} at thr {thr:.2f}  "
                  f"P {pr:.3f} R {rc:.3f}   bouts detected {hit}/{nb}")

            # COLUMN NAMING, 2026-08-07 (codebase review F1).
            # `thr` above was chosen by maximising F1 against yte - the HELD-OUT
            # animal's own annotations. Every quantity derived from that choice
            # is therefore oracle-selected and optimistically biased. The
            # _TESTSELECTED suffix is load-bearing: it makes the leak visible in
            # the CSV header, so no consumer can read these columns without
            # seeing it. They are retained, not deleted - they are part of the
            # record of what was run.
            #
            # AUC, AP, base_rate and lift are threshold-free and are NOT
            # affected. bouts_total is a count of annotated bouts and involves
            # no threshold. Those keep their plain names.
            rows.append({"behavior": beh, "held_out": held, "masked": use_mask,
                         "AUC": round(auc, 3), "AP": round(ap, 3),
                         "base_rate": round(base, 4),
                         "lift": round(ap / max(base, 1e-9), 2),
                         "best_thr_TESTSELECTED": thr,
                         "precision_TESTSELECTED": round(pr, 3),
                         "recall_TESTSELECTED": round(rc, 3),
                         "F1_TESTSELECTED": round(f1, 3),
                         "bouts_detected_TESTSELECTED": hit,
                         "bouts_total": nb,
                         "test_frames": len(yte), "test_pos": int(yte.sum())})
            preds.append(pd.DataFrame({"behavior": beh, "held_out": held,
                                       "masked": use_mask, "frame_idx": idx_te,
                                       "y": yte, "p": p}))

        sub = [r for r in rows if r["behavior"] == beh and r["masked"] == use_mask]
        if sub:
            a = [r["AUC"] for r in sub]
            f = [r["F1_TESTSELECTED"] for r in sub]
            bd = sum(r["bouts_detected_TESTSELECTED"] for r in sub)
            bt = sum(r["bouts_total"] for r in sub)
            print(f"\n  {len(a)} folds   AUC median {np.median(a):.3f} "
                  f"mean {np.mean(a):.3f} sd {np.std(a):.3f} "
                  f"range {min(a):.3f}-{max(a):.3f}")
            print(f"                F1  median {np.median(f):.3f} "
                  f"range {min(f):.3f}-{max(f):.3f}   [TEST-SELECTED THRESHOLD]")
            print(f"  bout-level recall pooled: {bd}/{bt} "
                  f"({100*bd/max(bt,1):.1f}%)   [TEST-SELECTED THRESHOLD]")
    return rows, preds


def main():
    print("loading target files:")
    data = load()
    if len(data) < 3:
        raise SystemExit("need at least 3 videos")
    print(f"\n{len(data)} videos, {len(data)} folds per behavior")
    print("Every video is a different animal pair, so a held-out video is a")
    print("held-out animal. This is cross-animal generalization.\n")

    rows, preds = run(data, use_mask=False)
    have_masks = any(d["valid"] is not None for d in data.values())
    if have_masks:
        r2, p2 = run(data, use_mask=True)
        rows += r2
        preds += p2
    else:
        print("\nno validity masks found, skipping the filtered comparison")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_FOLDS, index=False)
    pred_sha = pio.write_predictions(MODEL_ID, pd.concat(preds),
                                     produced_by="loao_train.py")

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(df.to_string(index=False))

    print("\nPRIOR two-video results: omitted from this public copy.")
    print("\nWhat changed: those were single train/test pairs. These are")
    print("leave-one-animal-out folds with a spread, which is reportable.")
    print(f"\n  -> {OUT_FOLDS}")
    print(f"  -> [{MODEL_ID}] {pio.MODELS[MODEL_ID]['file']}  SHA256 {pred_sha}")


if __name__ == "__main__":
    main()
