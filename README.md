# GroomScreen

A screening pipeline for social grooming in top-down video of mouse pairs.
It takes a raw video and returns a table of time intervals for a human
reviewer to check, plus a browser tool for reviewing them blind. It is built
to support a human scorer, not to replace one.

I built it during a Summer 2026 research internship (Stanford BioE REU) in
the Lee Lab at Stanford.

> **Code only.** This repository holds the pipeline code, configuration and
> tests. I can't discuss or publish the project's results here because they
> are confidential to the lab. Video, pose files, annotations, trained
> models, protocols and reports are not included, so the pipeline cannot be
> run end to end from this repository.

## Pipeline

One command, video in, bout table out:

    python run_pipeline.py --video <path.mp4> --config lab_config.yaml

| stage | what happens |
|---|---|
| 0 preflight | checks resolution, frame rate, duration and pixel saturation; refuses footage outside the validated range |
| 1 pose | multi-animal DeepLabCut, 11 keypoints per mouse |
| 2 identity correction | fixes swaps between the two tracks using the one physical asymmetry available: only one animal of the pair wears a cranial implant |
| 3-4 region guard | marks stretches where identity cannot be decided and keeps them out of scoring |
| 5 features | SimBA features per frame, with length features scaled by a per-video reference distance |
| 6 classifier | frozen random forest, evaluated leave-one-animal-out |
| 7 bout conversion | threshold, merge and minimum-duration rules read from a fixed evaluation protocol |
| 8-9 review bundle | pose overlay and a folder the reviewer tool opens directly |

`reviewer/bout_reviewer.html` is a single-file browser tool with three modes:
review, blind review under a pinned sampling protocol, and annotation.

## Design choices

- **Refuse rather than guess.** Footage outside the validated geometry, a
  missing or mismatched pixel calibration, an annotation workbook whose hash
  does not match, and an unmapped behavior code all stop the run with a named
  reason.
- **Flag, don't block, after the door.** After each stage the runner compares
  its diagnostics with the range seen in the reference animals and raises
  `REVIEW_REQUIRED` with named reasons when one falls outside.
- **Abstain at three scales:** single frames (validity mask), regions (guard)
  and whole videos (preflight and postflight).
- **Reuse is recorded, never silent.** An artifact already on disk is reused
  and its SHA-256 written to the run's diagnostics; recomputing is an explicit
  flag and never a fallback.
- **Pinned protocol.** The reviewer refuses a blind session unless the
  sampling protocol it is given matches a pinned SHA-256.
- **Animal-level splits only.** Every video is a different pair, so a held-out
  video is a held-out animal; the runner refuses to score a training animal
  with the production model unless forced.
- **No hardcoded paths in pipeline logic.** Every path, threshold and
  parameter lives in `lab_config.yaml`.

## Repository layout

| path | contents |
|---|---|
| `run_pipeline.py` | the runner |
| `src/` | pipeline modules: identity correction, region guard, validity mask, bout conversion and evaluation, orientation, model freezing |
| `reviewer/` | the browser review tool, its range-capable local server, and its acceptance cases |
| `tests/` | reviewer self-tests, orientation tests, pipeline guard tests, Playwright browser cases |
| `analysis/` | verification and probe scripts (for example, regenerating a bout table from the video alone and comparing it byte for byte) |
| `lab_config.yaml`, `lab_config_pre.yaml` | configuration; absolute paths are placeholders in this copy |
| `Analyse video.bat` | drag-and-drop launcher for Windows |

Comments in the code refer to reports, protocols and commit ids that live in
the lab's private repository.

## Running the tests

These run from a clean clone with Python 3, `numpy`, `pandas` and Node.js:

    cd tests
    python test_orientation.py        # orientation geometry, 24 checks
    node run_reviewer_selftests.js    # reviewer logic

Both passed on this copy on 2026-12-18. The remaining tests need files that
are not published (lab video, bout tables, prediction files, the protocol
document) and will not pass without them.

The full pipeline uses three separate environments (DeepLabCut, SimBA, and a
small one for Playwright), because DeepLabCut and SimBA require incompatible
scikit-learn versions. Exact package versions were not captured in this copy.

## What is not here

- Results, methods write-ups, registered predictions, the decision log and
  the protocols. They are confidential to the lab.
- Video, pose, annotations, feature matrices, trained models and pipeline
  outputs.
- The scripts that compute the study's results. Only verification and probe
  scripts are kept under `analysis/`.
- The private repository's commit history. This copy starts from one commit.
- Colleagues' names, which are replaced with role labels.

## Authorship and AI use

The ideas and the design are mine. I chose the methods, including the fix for
identity swaps between the two animals and the use of velocity vectors,
decided how the pipeline should handle every discrepancy it met, and set each
direction the project pursued. I also labeled keypoints for the pose model
and hand-scored behavior.

The implementation was written with an AI coding agent (Claude Code) working
under my direction, and this README was drafted with AI assistance.

## Credit and license

The data, the experimental paradigm and the scientific direction are the Lee
Lab's. No license has been chosen yet; until one is added, all rights are
reserved.
