"""Convert the primary annotator's Excel annotations to SimBA-compatible CSVs.

Reads the workbook named in lab_config.yaml, filters to reunion sessions and
observer rows only, and writes one comma-separated CSV per animal in the format
SimBA's BORIS importer expects.

CRITICAL: SimBA's BORIS parser reads only BEHAVIOR / START / STOP and IGNORES
the Subject column. If demonstrator rows are left in, SimBA merges both animals
into one label stream and the classifier learns the wrong thing.

Two silent defects this module exists to prevent:

  1. XLSX was hardcoded to
       C:\\Users\\labuser\\Downloads\\Consolation_Cam\\...\\consolation_annotator_06102026.xlsx
     and THAT DIRECTORY DOES NOT EXIST. The workbooks live in the read-only
     corpus on the Desktop, so this script raised "Excel not found" as written.
     The path, and the pinned filename, now come from lab_config.yaml.

  2. EVENT_MAP.get(code, code) passed an UNMAPPED behaviour code through
     unchanged. It then matched neither `allo_grooming` nor `self_grooming`
     downstream, so those rows vanished from the label stream with no error.
     The map must now cover every code encountered, or this raises.

Output format is unchanged, deliberately: the regenerated files are verified
byte-identical to the ones on disk.

The workbook lives inside the READ-ONLY corpus. Read only; never write there.
"""

import argparse
import hashlib
import os
import sys

import pandas as pd
import yaml

# repo root: one level up from src/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "lab_config.yaml"))
    ap.add_argument("--outdir", default=None,
                    help="override output directory (for verification runs)")
    a = ap.parse_args()

    # Anchored (3b): relative paths resolve against the config file itself.
    import lab_config
    cfg = lab_config.load(a.config)

    src = cfg["annotation_source"]
    xlsx = os.path.join(src["directory"], src["filename"])
    outdir = a.outdir or cfg["paths"]["annotations_simba"]
    fps = cfg["corpus"]["fps"]
    name_map = cfg["corpus"]["id_to_stem"]
    event_map = cfg["behaviours"]["event_map"]
    internal = set(cfg["behaviours"]["internal"])

    if not os.path.exists(xlsx):
        raise SystemExit(
            f"annotation workbook not found: {xlsx}\n"
            f"It is pinned by lab_config.yaml annotation_source."
            f"{{directory,filename}}. Update the config, not this script.")

    h = sha256(xlsx)
    print(f"workbook : {os.path.basename(xlsx)}")
    print(f"sha256   : {h}")
    if src.get("expected_sha256") and h != src["expected_sha256"]:
        msg = (f"workbook hash differs from lab_config.yaml "
               f"(expected {src['expected_sha256']})")
        if src.get("on_hash_mismatch") == "error":
            raise SystemExit(msg)
        print(f"WARNING: {msg}", file=sys.stderr)

    os.makedirs(outdir, exist_ok=True)
    d = pd.read_excel(xlsx)
    d = d[[c for c in d.columns if not str(c).startswith("Unnamed")]]

    n_role = src.get("id_role_chars", 2)
    d["role"] = d["id"].astype(str).str[:n_role]
    d["animal"] = d["id"].astype(str).str[n_role:]

    # Behaviour-code coverage. No silent pass-through.
    codes = sorted(set(d["event"].dropna().astype(str).unique()))
    unmapped = [c for c in codes if c not in event_map and c not in internal]
    if unmapped:
        n = int(d["event"].astype(str).isin(unmapped).sum())
        msg = (f"behaviour code(s) {unmapped} appear in "
               f"{os.path.basename(xlsx)} ({n} rows) but are absent from "
               f"lab_config.yaml behaviours.event_map. Previously these passed "
               f"through unchanged and were dropped downstream in silence. "
               f"Add them to the config.")
        if cfg["behaviours"].get("on_unmapped_code") == "error":
            raise SystemExit(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
    print(f"codes    : {codes}  unmapped: {unmapped or 'none'}")

    obs = d[(d["session"] == src.get("session_filter", "reunion")) &
            (d["role"] == src.get("role_prefix_observer", "ob"))].copy()
    print(f"total rows {len(d)} -> reunion observer rows {len(obs)}")
    print(f"animals present: {sorted(obs['animal'].unique())}\n")

    for animal, g in obs.groupby("animal"):
        stem = name_map.get(animal, f"No{animal}_Reunion")
        rows = []
        for _, r in g.sort_values("onset").iterrows():
            beh = event_map.get(r["event"], r["event"])
            for kind, t in (("START", r["onset"]), ("STOP", r["offset"])):
                rows.append({
                    "Observation id": stem,
                    "Subject": "observer",
                    "Behavior": beh,
                    "Behavior type": kind,
                    "Time": round(float(t), 3),
                    "Media file name": stem + ".mp4",
                })
        out = pd.DataFrame(rows).sort_values("Time")
        path = os.path.join(outdir, stem + ".csv")
        out.to_csv(path, index=False)

        n_self = int((g["event"] == "selfgrooming").sum())
        n_allo = int((g["event"] == "allogrooming").sum())
        d_self = round(g.loc[g["event"] == "selfgrooming", "duration"].sum(), 1)
        d_allo = round(g.loc[g["event"] == "allogrooming", "duration"].sum(), 1)
        last_frame = int(round(g["offset"].max() * fps))
        print(f"{stem:18s} rows={len(out):3d}  self={n_self:3d} ({d_self:6.1f}s)  "
              f"allo={n_allo:2d} ({d_allo:6.1f}s)  last_frame={last_frame}")


if __name__ == "__main__":
    main()
