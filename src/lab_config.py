"""Load lab_config.yaml with paths anchored to the CONFIG'S OWN LOCATION.

Contract: a relative path in the config resolves against the directory the
config file sits in, never against the caller's working directory. An absolute
path passes through untouched, which is how external locations - the conda
interpreters, the DLC project under Downloads, the read-only corpus on the
Desktop - keep working.

Anchored keys: every string under `paths:`, and `annotation_source.directory`,
and `project.root`. Nothing else in the config is a filesystem path; anchoring
by value-shape instead of by key would eventually rewrite a string that merely
looks like a path.

Phase 3b, 2026-08-12. Until now every consumer did yaml.safe_load and used the
values raw, so the config had to carry absolute paths (Phase 2, E-11) - a
tree that could not be moved without editing its config. Loading through here
removes that: the config carries relative paths and moves with the tree.
"""

import os

import yaml


def load(path):
    """Parsed lab_config with relative paths made absolute against the file."""
    path = os.path.abspath(path)
    base = os.path.dirname(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    def anchor(v):
        if not isinstance(v, str) or not v.strip():
            return v
        return v if os.path.isabs(v) else os.path.normpath(os.path.join(base, v))

    for k, v in (cfg.get("paths") or {}).items():
        cfg["paths"][k] = anchor(v)
    proj = cfg.get("project")
    if isinstance(proj, dict) and "root" in proj:
        proj["root"] = anchor(proj["root"])
    ann = cfg.get("annotation_source")
    if isinstance(ann, dict) and "directory" in ann:
        ann["directory"] = anchor(ann["directory"])
    return cfg
