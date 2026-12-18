"""Phase 0.3 - verify the backup by hash, file by file, both sides.

robocopy reporting success is a claim about its own operation. This is the
evidence: every file in every source tree is hashed, its counterpart in the
backup is hashed, and the two are compared.

Reports: files hashed, mismatches with every path, files present in the source
and absent from the copy, and total bytes.

Extras in the backup that are not in the source are reported too. They are not a
hard stop - they mean the backup holds more than the source, not less - but an
unexplained one is worth seeing.
"""

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

SRC_ROOT = r"C:\Users\labuser\Documents"
DEST = r"C:\backup_2026-08-11"
TREES = ["dhiaa_dlc", "dhiaa_dlc_newrig", "dhiaa_dlc_identity", "dhiaa_dlc_rerun"]
OUT = os.path.join(DEST, "backup_verification.json")


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def walk(root):
    """Relative path -> size, for every file under root."""
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for n in files:
            p = os.path.join(dirpath, n)
            try:
                out[os.path.relpath(p, root)] = os.path.getsize(p)
            except OSError as e:                                  # noqa: PERF203
                out[os.path.relpath(p, root)] = -1
                print(f"  UNREADABLE size: {p}: {e}", flush=True)
    return out


def main():
    report = {"trees": {}, "totals": {}}
    grand = {"files": 0, "bytes": 0, "mismatch": 0, "missing": 0, "extra": 0,
             "unreadable": 0}

    for tree in TREES:
        s_root = os.path.join(SRC_ROOT, tree)
        d_root = os.path.join(DEST, tree)
        print(f"\n=== {tree} ===", flush=True)
        if not os.path.isdir(s_root):
            report["trees"][tree] = {"error": "source missing"}
            continue
        src = walk(s_root)
        dst = walk(d_root) if os.path.isdir(d_root) else {}
        print(f"  source {len(src):,} files, backup {len(dst):,} files", flush=True)

        missing = sorted(set(src) - set(dst))
        extra = sorted(set(dst) - set(src))
        common = sorted(set(src) & set(dst))

        mism, unreadable = [], []

        def check(rel):
            sp, dp = os.path.join(s_root, rel), os.path.join(d_root, rel)
            try:
                a, b = sha256(sp), sha256(dp)
            except OSError as e:                                  # noqa: BLE001
                return ("unreadable", rel, str(e))
            return ("ok", rel, None) if a == b else ("mismatch", rel, (a, b))

        n_bytes = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, (kind, rel, info) in enumerate(ex.map(check, common), 1):
                if kind == "mismatch":
                    mism.append({"path": rel, "src_sha256": info[0],
                                 "dst_sha256": info[1]})
                elif kind == "unreadable":
                    unreadable.append({"path": rel, "error": info})
                if i % 2000 == 0:
                    print(f"    {i:,}/{len(common):,} hashed", flush=True)
        n_bytes = sum(v for v in src.values() if v > 0)

        report["trees"][tree] = {
            "source_files": len(src), "backup_files": len(dst),
            "hashed": len(common), "bytes": n_bytes,
            "mismatches": mism, "missing_from_backup": missing,
            "extra_in_backup": extra, "unreadable": unreadable,
        }
        grand["files"] += len(common); grand["bytes"] += n_bytes
        grand["mismatch"] += len(mism); grand["missing"] += len(missing)
        grand["extra"] += len(extra); grand["unreadable"] += len(unreadable)
        print(f"  hashed {len(common):,}  mismatches {len(mism)}  "
              f"missing {len(missing)}  extra {len(extra)}  "
              f"unreadable {len(unreadable)}", flush=True)
        for m in missing[:10]:
            print(f"    MISSING: {m}", flush=True)
        for m in mism[:10]:
            print(f"    MISMATCH: {m['path']}", flush=True)

    report["totals"] = grand
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)

    clean = (grand["mismatch"] == 0 and grand["missing"] == 0
             and grand["unreadable"] == 0)
    print("\n" + "=" * 70)
    print(f"files hashed  {grand['files']:,}")
    print(f"total bytes   {grand['bytes']:,} ({grand['bytes']/1e9:.2f} GB)")
    print(f"mismatches    {grand['mismatch']}")
    print(f"missing       {grand['missing']}")
    print(f"extra         {grand['extra']}")
    print(f"unreadable    {grand['unreadable']}")
    print(f"\nPHASE 0.3: {'CLEAN' if clean else '*** NOT CLEAN - HARD STOP ***'}")
    print("=" * 70)
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
