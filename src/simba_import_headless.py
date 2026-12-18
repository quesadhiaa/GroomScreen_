"""Headless maDLC h5 -> SimBA input_csv import.

WHY THIS EXISTS
---------------
`MADLCImporterH5.run()` cannot be scripted for a multi-animal project. For
`animal_cnt > 1` it calls:

    self.initialize_multi_animal_ui(...)
    self.multianimal_identification()

an interactive OpenCV/Tk window in which a human clicks each animal on a frame
to assign DLC individuals to SimBA animals. Headless, it blocks forever - the
run measured here sat 15 minutes at 1.3 s of CPU, writing nothing, until it was
killed.

THE BYPASS, AND WHY IT IS LEGITIMATE HERE
-----------------------------------------
That UI exists to resolve an ambiguity this project has already resolved. The
pose handed to SimBA is `_IDFIXED_GUARDED_el.h5` - the output of
identity_correction.py - so `observer` and `demonstrator` are already in a
known, corrected order. The mapping the human would enter is the identity
mapping.

So this takes the single-animal code path (`insert_multi_idx_columns`) on the
already-ordered frame, which is what `multianimal_identification()` reduces to
when no reassignment is needed.

THAT ASSUMPTION IS NOT ASSERTED, IT IS TESTED. `--verify <stem>` regenerates an
existing corpus animal and compares byte-for-byte against the input_csv SimBA's
own GUI import produced. If it does not match, this module is wrong and says so
rather than writing anything.

Runs in simba_env.
"""

import argparse
import hashlib
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def build(importer, h5_path):
    """Replicate MADLCImporterH5.run()'s per-video work, minus the UI."""
    from simba.utils.read_write import write_df
    df = pd.read_hdf(h5_path).replace([np.inf, -np.inf], np.nan).fillna(0)
    if len(df.columns) != len(importer.bp_headers):
        raise SystemExit(
            f"body-part count mismatch: h5 has {len(df.columns)//3}, SimBA "
            f"project expects {len(importer.bp_headers)//3}")
    df.columns = importer.bp_headers
    out = importer.insert_multi_idx_columns(df=df.fillna(0))
    return out, write_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="SimBA project_config.ini")
    ap.add_argument("--h5", required=True, help="corrected/guarded _el.h5")
    ap.add_argument("--stem", required=True, help="output stem, e.g. No115_Reunion")
    ap.add_argument("--verify", default=None,
                    help="compare against this existing input_csv instead of writing")
    a = ap.parse_args()

    from simba.pose_importers.madlc_importer import MADLCImporterH5
    imp = MADLCImporterH5(config_path=a.config,
                          data_folder=os.path.dirname(a.h5),
                          file_type="ellipse",
                          id_lst=["observer", "demonstrator"],
                          interpolation_settings=None, smoothing_settings=None)
    out, write_df = build(imp, a.h5)

    dest_dir = imp.input_csv_dir
    if a.verify:
        tmp = os.path.join(dest_dir, f"__verify_{a.stem}.csv")
        write_df(df=out, file_type=imp.file_type, save_path=tmp, multi_idx_header=True)
        h_new, h_ref = sha256(tmp), sha256(a.verify)
        same = h_new == h_ref
        print(f"regenerated : {h_new}")
        print(f"reference   : {h_ref}")
        print(f"BYTE-IDENTICAL: {same}")
        if not same:
            A, B = pd.read_csv(tmp, header=[0, 1, 2]), pd.read_csv(a.verify, header=[0, 1, 2])
            print(f"  shape {A.shape} vs {B.shape}")
            print(f"  columns equal: {list(A.columns) == list(B.columns)}")
            if A.shape == B.shape:
                an, bn = A.to_numpy(float), B.to_numpy(float)
                d = np.abs(np.nan_to_num(an) - np.nan_to_num(bn))
                print(f"  max abs diff: {d.max()}  cells differing: {int((d>0).sum())}")
        os.remove(tmp)
        sys.exit(0 if same else 1)

    save = os.path.join(dest_dir, f"{a.stem}.{imp.file_type}")
    if os.path.exists(save):
        print(f"REFUSING: {save} already exists")
        sys.exit(2)
    write_df(df=out, file_type=imp.file_type, save_path=save, multi_idx_header=True)
    print(f"wrote {save}  sha256 {sha256(save)}")


if __name__ == "__main__":
    main()
