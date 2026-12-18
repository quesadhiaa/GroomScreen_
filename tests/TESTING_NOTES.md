# Testing notes — standing rules

Short, and each one is here because it was learned the expensive way.

---

## 1. After ANY export-schema change, run the FULL suite

Not just the case that motivated the change.

**What happened.** The Section 8 work added a `mean_p` column to the reviewer
export, taking it from 19 columns to 20. That change was verified with
`run_reviewer_selftests.js` and the new `pw_case_section8_export.py`, both of
which passed.

It also broke `pw_cases_resume.py` case 25, which built a synthetic CSV row as a
fixed 19-element list guarded by `assert len(row) == ncols`. Nothing in the
resume case is about column counts — it is about unmatched rows — so the failure
was pure collateral.

**It went unnoticed for two sessions**, and surfaced only during an unrelated
copy pass. A schema change touches every consumer of the schema, and the
consumers are not all in the obvious file.

```
# the full suite
for f in pw_cases_blindrefusal.py pw_cases_data.py pw_cases_interaction.py \
         pw_cases_pose.py pw_cases_resume.py pw_case20.py \
         pw_case_section8_export.py; do
    "<pwenv>/python.exe" "$f"
done
# plus the node self-tests
ELECTRON_RUN_AS_NODE=1 "<Code.exe>" run_reviewer_selftests.js
```

**Fixtures should be built by column NAME, not by position.** `pw_cases_resume`
now derives its synthetic row from the exported header, so a new column cannot
break it — while a *missing* column it actually populates still fails loudly.

## 2. Never assert on a literal user-facing string

Assert a **case-insensitive substring of a stable fragment**, or better, the
behaviour underneath.

**This has now bitten three times:**

| when | assertion | broken by |
|---|---|---|
| Phase 3 | `"TIMED OUT"` | Phase 3c rewrote the banner to sentence case |
| 2026-08-10 | `"VIDEO FAILED TO LOAD"` | the copy pass, ten lines from the case fixed above |
| 2026-08-10 | `/Reviewer ID is unspecified/` (static check) | the same copy pass |

Each time the tool was working and the test said otherwise. A test that fails
when the wording changes is measuring the wording, not the tool.

**The rule:** if a test must reference copy, reference the shortest fragment that
identifies the condition, lowercased on both sides. If the condition is
checkable without copy at all — a class, a count, a DOM state — check that
instead.

**Negative assertions are the dangerous ones.** `"X" not in text` silently starts
passing when the copy changes, so a broken guard looks like a healthy one. The
2026-08-10 sweep found one (`"BLIND RESUME REFUSED" not in err`) and fixed it.

## 3. A source-text regex is a proxy, not a test

`run_reviewer_selftests.js` has static checks that regex the `<script>` body,
because those regions cannot execute headlessly. They are useful, and they are
proxies: they break on refactors that change nothing observable.

Pin them to the **assignment and the source of the value**, not to an exact
expression. When a real browser test covers the same ground, say so in a comment
so the next person knows which one is authoritative.

## 4. What is deliberately NOT a test's business

Do not assert on: numeric formats, the fixed question under the video (protocol
text, Section 7), reason-code label wording, or export column *values* that are
timestamps or hashes. Column *names* are contract and should be asserted.

## 5. A claim you did not measure is not a fact, even in a docstring

**What happened.** The review folder was built on the premise that no browser
decodes H.264 High 4:4:4 Predictive, so the lossless master shows as a silent
black rectangle. That premise came from the task brief. It was never measured
here — and it was written, as settled fact and in confident prose, into
`review_folder.py`'s docstring, `run_pipeline.py`'s docstring, and a runtime
diagnostics note.

It is false on this machine. `probe_h264_444_decode.py` loads the master, seeks,
draws it into a canvas and reads the pixels: Playwright Chromium, Google Chrome
and Microsoft Edge all decode it, and the frame matches the view copy's
(`H264_444_DECODE_PROBE.md`). The view copy is still worth having — size,
hardware decode, untested engines — but not for the reason three files gave.

**Two rules out of it.**

*Measure before you document.* Inherited claims are the ones least likely to be
checked, because they arrive already sounding authoritative. A brief is a
statement of intent, not a measurement. If a claim is load-bearing enough to
justify a pipeline stage, it is load-bearing enough to test — and if it turns out
to be wrong, correct it where it was written, not only where it was found.

*For media, assert on PIXELS, not on metadata.* `readyState`, `duration` and
`videoWidth` are all satisfied by a video that paints nothing; that is exactly
the failure mode being guarded against, so those assertions cannot see it.
`drawImage` into a canvas and take the luminance stdev — 0 means a blank frame.
Compare against a known-good encode of the same source at the same timestamp, so
"decoded" means "the right image" and not merely "an image".

**A control that fails is the control doing its job.** The master arm existed to
show the view copy was necessary. It showed the opposite. `pw_case_review_folder.py`
now asserts the measured behaviour in both directions, so a genuine future decode
failure fails the test instead of quietly confirming the original story.

## 6. A bug that only appears on one class of input

The new-rig masters (`No141`, `No142`) carry **sample aspect ratio 1288:1287**,
not 1:1. Corpus video is 1:1. Consequence:

```
                    coded size   SAR         videoWidth reported by a browser
corpus              800x448      1:1         800
new-rig transform   800x448      1288:1287   801      <- 800 * 1288/1287 = 800.62
```

`videoWidth` is the SAR-corrected intrinsic width, not the coded width. **Any
code that compares `videoWidth` against the pose grid's width is off by one on
new-rig input and exactly right on corpus input.** It would pass every test
written against the six corpus animals and fail silently on the videos the whole
new-rig effort exists to process.

Harmless *today* only by accident of how the overlay is written: it scales x by
`clientWidth/pose.width` and y by `clientHeight/pose.height` independently, and
the element box already carries the SAR-corrected aspect, so both axes land
right. Nothing in `bout_reviewer.html` reads `videoWidth` at all. That is a
property of the current code, not a guarantee.

**The general rule.** When a test fixture is drawn from one class of input, ask
what is *uniform* about that class and therefore invisible. Here every corpus
video is 1:1, so no corpus-derived test can see a SAR assumption. The first run
of `pw_case_review_folder.py` asserted `videoWidth == 800` and failed — and the
assertion, not the code, was what was wrong. It now accepts 800 or 801 with the
reason stated inline, so the next person does not "fix" it back.

Prefer asserting against the *source of truth* (`pose.width`, ffprobe's coded
`width`) over a browser's derived view of it.

## 7. Deleting an output does not force a tool to recompute it

**What happened.** Verifying that the pipeline runs from video alone meant hiding
No111's pose and letting stage 1 re-infer it. Hiding the `_el.h5` was not enough.

**DeepLabCut decides a video is already analysed from its OWN `.pickle`
intermediates, not from the `_el.h5` the pipeline consumes.** With
`_full.pickle`, `_el.pickle`, `_assemblies.pickle` and `_meta.pickle` still on
disk, `analyze_videos` printed

    Video ... already analyzed at ..._full.pickle!

returned immediately, never ran `auto_track`, and wrote no `_el.h5`. Inference
had silently no-opped. The stage then failed on a missing `_el.h5` — a true
statement about a cause four steps upstream of it.

**The general shape.** *The artifact a tool skips work on is not always the
artifact it hands you.* Deleting a tool's output to force recomputation only
works when the tool's freshness check reads that same output. Here it reads a
different file entirely, so the delete produced a no-op that looked like a run.

Before writing a test that regenerates something, find out what the tool's
freshness check actually reads — and if the answer is "an intermediate", hide
those too. `verify_from_video_alone.py` now hides every `.pickle` for the animal
alongside the pose files.

**How it was caught, and how it would have been missed.** It was caught because
the run FAILED. Had DLC instead returned a stale `_el.h5` from cache, the
verification would have "passed" while testing nothing — a from-video-alone test
that never re-inferred. A regeneration test should assert that the artifact was
actually rewritten, not merely that the final answer matched.

Stage 1 now lists the stale intermediates by name and says what to do. It does
**not** delete them: they are the expensive part of the computation, and a stage
that destroys artifacts to make itself work will eventually destroy the wrong
one.

## 8. A verification that checks only its output can pass over a corrupted input

**What happened.** `verify_from_video_alone.py` hides an animal's upstream
artifacts, runs the pipeline, and compares the bout table. On 2026-08-11 it was
extended to hide the three SimBA artifacts as well, so that stage 4b staging
would actually be exercised.

Those three files are

    csv\input_csv\No111_Reunion.csv
    csv\outlier_corrected_movement_location\No111_Reunion.csv
    csv\features_extracted\No111_Reunion.csv

**Three different directories, one basename.** The holding directory was keyed on
`os.path.basename`, so each move overwrote the last. Two originals were
destroyed, and the restore put the 274 MB feature matrix back into `input_csv`,
where a 12 MB pose import belonged.

**The bout table was byte-identical anyway.** That comparison is the strongest
check in this project — it is what D1 rests on, what the Batch 1 trace
regeneration is gated on, and what every "reproduces exactly" claim here means.
It did not see this, and could not have: `input_csv` is an *upstream intermediate*
that stage 5 never reads once `outlier_corrected` exists. The output was right
because the output did not depend on the file that was wrecked.

Only the restore's own sha256 check caught it, and only because it verifies
rather than assumes.

**The rule.** *An output check validates the path from input to output. It says
nothing about anything off that path.* A test that moves, copies or rewrites
files is doing two jobs — exercising the code, and leaving the tree as it found
it — and the second needs its own assertion. Verify the restore, do not infer it
from a passing result.

**Two specific habits out of it.**

*Never key a temporary holding directory on basename.* Prefix with an index or
mirror the source tree. `verify_from_video_alone.py` now writes `NN__<name>` and
refuses outright if the same source path appears twice.

*When a check is described as the strongest one available, ask what it is blind
to.* Here the honest statement is narrower than it sounds: a byte-identical bout
table proves the classifier's input was correct, not that the project tree is
intact.

## 9. A test that takes an isolation argument is only isolated for the paths that honour it

**What happened (2026-08-13).** `test_pipeline_guards.py` passes
`--out <tempdir>` to `run_pipeline.py` for every case, and its docstring
promises the shipped tree is never touched. But the runner's stage 9
hard-coded the review root to the live `review/` tree — `--out` redirected
diagnostics, bout tables and pose JSONs, and stage 9 ignored it. Every suite
run therefore rebuilt `review/No108_Reunion/` with the LAST case's mutated
bout table (target flagged fraction 0.15, 26 intervals) while the suite
printed 8/8 PASS. **The test was green and the production data was wrong**,
on every run, for as long as the test existed. It was caught only when
`analysis/check_review_integrity.py` compared the folder's copies against
their canonical sources by sha256 (E-30).

**The rule.** Passing an isolation argument is a *request*, not a property.
The isolation you actually have is the intersection of what the argument
promises and what every write path in the code under test honours. Before
trusting a test's "never touches the tree" claim, enumerate the writes and
check each against the argument — and after the test runs, *assert* the tree
is unchanged (snapshot shas before, compare after) rather than inferring it
from a passing result. Rule 8's lesson, one level up: a green suite validates
its assertions, not the absence of side effects nobody asserted on.

**Audit of every runner write against `--out` (2026-08-14).** Derived from
`--out` and isolated: bout table, pose JSON, orientation CSV, diagnostics,
review folder + its copies (stage 9 fixed under E-30; stage 11 now verifies
the copies by sha at the point of use). NOT derived from `--out`, by design —
shared caches written only when absent, skipped when present:

  - stage 1 DLC inference -> the config's pose dir (writes only when no raw
    pose exists, or under --force-reinference)
  - identity correction -> corrected `_IDFIXED_GUARDED_el.h5` beside it
    (same skip-if-present rule)
  - stage 4b SimBA staging -> `video_info.csv` registration and pose import
    inside the shared SimBA project (fires only for unregistered videos;
    keeps a `.pre_stage4b` backup)
  - stage 5 SimBA features -> `csv/features_extracted/` in the shared
    project (reused when present)

Consequence for tests: a test may only exercise the runner on a video whose
pose, registration and features already exist — on any other input the run
would mutate the shared caches regardless of `--out`. `test_pipeline_guards`
satisfies this (No108_Reunion, fully cached); any future test on a new video
must copy the caches into a scratch config first. Logged as E-31 with the
rejected alternative (a full-sandbox mode) and why.
