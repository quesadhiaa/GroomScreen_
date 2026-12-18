"""Guard-region status for one animal, and the scored mask derived from it.

THE SILENT FAILURE THIS MODULE KILLS
------------------------------------
Call sites used to build the scored mask like this:

    g = np.zeros(N, bool)
    for f in glob.glob(os.path.join(GUARD_DIR, f"{prefix}_region_*.csv")):
        m = re.match(r"\\w+?_region_(\\d+)_(\\d+)\\.csv$", os.path.basename(f))
        g[int(m.group(1)):int(m.group(2)) + 1] = True
    SC[a] = ~g

Zero matches produced an all-True scored mask with no signal whatsoever. That
made two very different situations indistinguishable:

  * region_guard.py RAN on this animal and flagged nothing   -> genuinely clean
  * region_guard.py NEVER RAN on this animal                 -> unknown, not clean

On disk the two ARE distinguishable, and no code checked:

    No108   _windows.csv present, 0 region files   -> guard ran, found nothing
    No110   _windows.csv present, 11 region files  -> guard ran, flagged
    No111   _windows.csv present, 1 region file    -> guard ran, flagged
    No128   _windows.csv present, 4 region files   -> guard ran, flagged
    NoXXX   NO _windows.csv, no region files       -> GUARD NEVER RAN
    NoYYY   NO _windows.csv, no region files       -> GUARD NEVER RAN

`region_guard.py` writes `<prefix>_windows.csv` for every animal it scans,
whether or not it flags anything. That file is therefore the receipt that the
guard ran, and its absence is the signal that it did not.

loao_train.py:86-90 and phase1b_excluded_sets.txt:47 both record that 107/114
were never guarded, so the current treatment is deliberate and the shipped
numbers are not wrong. What was missing is that nothing in code enforced or
even surfaced it. A seventh animal whose guard pass was forgotten would have
entered the pool silently as fully scored.

BEHAVIOUR
---------
This module FLAGS rather than raises, because 107/114 legitimately have no
guard pass and raising would stop every one of the fourteen scripts from
running today. `status` is returned so the caller must handle it, and
`banner()` renders a line that is meant to appear in the report output.

Callers that require a guard pass should test `status != GUARDED_NEVER_RAN`
themselves and refuse. The pipeline runner (W4.1) is the intended first such
caller, where this becomes abstention at video scale.

READ ONLY with respect to project artifacts.
"""

import os
import re
import sys

import numpy as np

# repo root: one level up from src/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUARD_DIR = os.path.join(ROOT, "data", "guard")

GUARDED_FLAGGED = "guarded_flagged"
GUARDED_CLEAN = "guarded_clean"
GUARDED_NEVER_RAN = "GUARD_NEVER_RAN"

_REGION_RE = re.compile(r"\w+?_region_(\d+)_(\d+)\.csv$")


def prefix_for(animal):
    """`No110_Reunion` -> `No110`. Accepts a bare prefix unchanged."""
    return str(animal).split("_")[0]


def guard_regions(animal, guard_dir=GUARD_DIR):
    """Inclusive (start, end) frame pairs flagged by the guard, sorted."""
    p = prefix_for(animal)
    out = []
    if not os.path.isdir(guard_dir):
        return out
    for name in sorted(os.listdir(guard_dir)):
        if not name.startswith(p + "_region_"):
            continue
        m = _REGION_RE.match(name)
        if not m:
            continue
        out.append((int(m.group(1)), int(m.group(2))))
    return sorted(out)


def guard_ran(animal, guard_dir=GUARD_DIR):
    """True if region_guard.py left its receipt (<prefix>_windows.csv)."""
    p = prefix_for(animal)
    return os.path.exists(os.path.join(guard_dir, f"{p}_windows.csv"))


def guard_status(animal, guard_dir=GUARD_DIR):
    """(status, regions). status is one of the three module constants."""
    regions = guard_regions(animal, guard_dir)
    if not guard_ran(animal, guard_dir):
        return GUARDED_NEVER_RAN, regions
    return (GUARDED_FLAGGED if regions else GUARDED_CLEAN), regions


_WARNED = set()


def _warn_if_never_ran(animal, guard_dir):
    if guard_status(animal, guard_dir)[0] != GUARDED_NEVER_RAN:
        return
    key = (prefix_for(animal), guard_dir)
    if key in _WARNED:
        return
    _WARNED.add(key)
    print(f"WARNING [guard_status] {prefix_for(animal)}: {GUARDED_NEVER_RAN} - "
          f"no {prefix_for(animal)}_windows.csv receipt from region_guard.py. "
          f"Treated as fully scored, but its empty excluded set means nothing "
          f"looked, not that nothing was found.", file=sys.stderr)


def regions_checked(animal, guard_dir=GUARD_DIR):
    """guard_regions(), but flags on stderr when the guard never ran.

    This is the drop-in for the fourteen hand-rolled glob loops: it yields the
    same (start, end) intervals those loops parsed out of the filenames, so the
    resulting mask is identical, while making the never-ran case impossible to
    pass over silently.
    """
    _warn_if_never_ran(animal, guard_dir)
    return guard_regions(animal, guard_dir)


def scored_mask(animal, n_frames, guard_dir=GUARD_DIR):
    """(scored, status, regions).

    `scored` is the boolean full-frame-grid mask with guard regions removed.
    For GUARD_NEVER_RAN it is all-True - identical to the previous behaviour,
    so no number moves - but `status` now says so and the caller can act.

    An unguarded animal emits a warning to STDERR the first time it is seen.
    That is deliberate: it guarantees the flag appears at every call site
    without each of the fourteen having to remember to print it, and stderr
    keeps it out of the report files whose bytes must not change.
    """
    _warn_if_never_ran(animal, guard_dir)
    status, regions = guard_status(animal, guard_dir)
    g = np.zeros(n_frames, dtype=bool)
    for s, e in regions:
        if s < 0 or e >= n_frames:
            raise SystemExit(
                f"guard region {s}-{e} for {animal} lies outside the "
                f"{n_frames}-frame grid. The region files and the frame count "
                f"disagree; refusing to guess which is right.")
        g[s:e + 1] = True
    return ~g, status, regions


def banner(animal, n_frames, guard_dir=GUARD_DIR):
    """One line for a report header. Loud when the guard never ran."""
    scored, status, regions = scored_mask(animal, n_frames, guard_dir)
    excl = int((~scored).sum())
    if status == GUARDED_NEVER_RAN:
        return (f"  {prefix_for(animal):>8}  *** {status} *** - no "
                f"{prefix_for(animal)}_windows.csv receipt. Treated as fully "
                f"scored ({n_frames} frames), but this is UNVERIFIED, not clean.")
    return (f"  {prefix_for(animal):>8}  {status:16s} regions={len(regions):<3d} "
            f"excluded={excl:<6d} scored={int(scored.sum())}")


def summary(animals, n_frames, guard_dir=GUARD_DIR):
    """Header block for every animal, plus a count of ungoverned ones."""
    lines = ["  GUARD STATUS (review F3: absence of a guard pass is not cleanliness)"]
    never = []
    for a in animals:
        lines.append(banner(a, n_frames, guard_dir))
        if guard_status(a, guard_dir)[0] == GUARDED_NEVER_RAN:
            never.append(prefix_for(a))
    if never:
        lines.append(f"  -> {len(never)} animal(s) NEVER GUARDED: {never}. "
                     f"Their excluded set is empty because nothing looked, not "
                     f"because nothing was found.")
    return lines


if __name__ == "__main__":
    ANIMALS = ["No108_Reunion", "No110_Reunion", "No111_Reunion",
               "No128_Reunion", "NoXXX_Reunion", "NoYYY_Reunion"]
    for line in summary(ANIMALS, 13500):
        print(line)
