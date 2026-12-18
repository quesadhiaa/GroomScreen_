# Bout Reviewer — Acceptance Cases

Cases 1–26 originate in build spec v2, 27–34 in v3 (self-grooming mode). This
file is the authoritative list; the specs are not on disk in full.

**Reporting rule.** Each case is PASS, FAIL, or NOT EXERCISED. A case verified
by reading the code is NOT EXERCISED. Report the result of every case including
the ones that were not run.

**Serving.** Use `serve_reviewer.py`, which answers Range requests with HTTP 206.
`python -m http.server` returns 200 and the whole file, which breaks video
seeking and would produce failures belonging to the server rather than the tool.

---

## Data handling

**1. Interval starting at frame 0**
Padding clamps to 0. No negative seek. PASS if playback starts at 0.000 s.

**2. Interval ending at the final frame**
Padding clamps to duration. No seek past the end.

**3. Overlapping or adjacent intervals**
Each remains independently decidable. Deciding one does not decide the other.

**4. Single-frame interval (`start_frame == end_frame`)**
Still loops watchably. `MIN_SPAN_S` enforced. Does not produce a zero-length
loop.

**5. Bout table with zero rows**
Clear empty state. No crash, no infinite loop, no undefined rendering.

**6. Bout table with exactly one row**
Navigation does not wrap into itself pathologically. Next and previous both
resolve sanely.

**7. `confidence` missing or NaN**
Renders blank. Never displays the string `NaN`, `null`, or `undefined`.

**8. Video shorter than the bout table implies**
Detected and flagged on load with a specific message naming the mismatch. Does
not silently truncate the queue.

**9. Video fails to load**
Explicit error banner. Not a silent black rectangle. The 15 s timeout fires.

---

## Interaction

**10. Rapid repeated keypresses**
No double-decisions, no skipped intervals. Hold a decision key down and confirm
exactly one decision is recorded. `e.repeat` ignored, 100 ms guard active.

**11. Keys pressed while focus is in a text input**
Decision keys must not fire while typing in reviewer ID or any other field.

**12. All intervals decided**
Clear completion state. Export prompt appears. No further auto-advance.

**13. Undo across an auto-advance**
Returns to the correct interval with its prior state restored, including reason
code and timing. Repeated undo walks back through history.

**14. Frame step at frame 0 and at the final frame**
Clamps at both ends. Does not seek negative or past duration.

**15. Frame step then play**
Playback resumes from the stepped position, not from the loop start.

---

## Blind mode

**16. No probability trace supplied**
Refuses to start with a blocking error naming what is missing.

**17. No sampling protocol hash supplied**
Refuses to start with a blocking error.

**20. Timeline strip does not reveal flag status**
The priority case. A leak here is silent and would invalidate a batch.

*Verify structurally, not visually.* Start the session and **decide nothing**,
so every item sits in the same decision state. That removes the one permitted
source of variation, and any property still correlating with `source` is
unambiguously a leak.

**The queue renders on two surfaces. Both must be checked.**

**(a) Queue list — real DOM.** For every rendered item assert that no DOM
attribute, class name, `data-` attribute, inline style, computed style, title,
`aria-label`, or element ordering differs between `source=flagged` and
`source=injected`. Enumerate *every* computed style property rather than a
chosen few (487 of them at time of writing), on the item and on each child.

**(b) Timeline strip — an HTML canvas.** `drawTimeline()` paints bars into a
`<canvas>`. **There are no per-item DOM nodes at all**, so the check in (a)
cannot see this surface and would pass vacuously on it. Corrected 2026-08-07:
the original text specified only DOM inspection, which a future run could have
satisfied without testing the timeline at all.

*Record the draw instructions, not the pixels.* Intercept `fillRect` and
`strokeRect` for one `drawTimeline()` call and capture the style in force at
each. Assert that every per-item bar is drawn with the same `fillStyle`,
`globalAlpha` and compositing mode regardless of source, and that the
current-item `strokeRect` occurs once, not once per source group.

Reading back pixels is *not* sufficient on its own: a bar narrower than a
device pixel is alpha-blended with the background, so two bars drawn with an
identical style differ by a few LSBs purely from sub-pixel width and x-offset.
Pixels measure the rasteriser as much as the renderer.

Also confirm: the confidence column is blank throughout, the padded region is
not visually distinguished, and queue order is shuffled rather than temporal.

**Test strength.** A disjointness test ("are the value sets disjoint across
sources") is too weak — it only catches a total partition. Use "does any single
value occur under exactly one source", since an observer seeing such a value
learns the source with certainty.

**Four artifacts that a strict test will surface. Do not re-litigate these;
each was run down in the 2026-08-07 pass and killed by a control.**

1. `background-color` and `box-shadow` exclusive to one source — the
   **current-item highlight**. `S.idx` starts at 0, so whichever source item 0
   happens to be looks singled out. *Control:* move the selection onto an item
   of the other source and re-capture; the exclusivity moves with it.
   Note the highlight has since moved to `border-left-color` (Phase 3b), so the
   control must **discover** the suspect properties and re-test each, never
   name them in advance.
2. Two canvas bars a few LSBs darker, all `injected` — **sub-pixel bar width**
   (2.42 px, 2.52 px). *Control:* the draw-call test shows identical style; bar
   width is duration, and duration is printed openly in the queue list, so it
   is not secret.
3. A pixel sampled "below the bar" exclusive to one source — the sample landed
   in the **60-second ruler tick band**. Bars occupy y=8..30 and ticks y=37..46.
   *Control:* sample at y=34, between the two; it becomes uniform.
4. Any property that is constant across all items carries no information and
   must not be reported at all.

---

## Pose overlay

**21. Pose JSON absent entirely**
Overlay toggle disabled with an explanation. No crash on pressing `O`.

**22. Frames missing from the pose JSON**
Renders nothing for those frames. No error, no stale overlay from a previous
frame.

**23. Video displayed at a size other than 800×448**
Keypoints scale correctly. Resize the window and confirm alignment holds.

---

## Session resume

**24. Import a CSV from a different video**
Warns explicitly. Does not silently proceed.

**25. Import a CSV with rows absent from the current bout table**
Lists the unmatched rows, up to a cap, and counts the remainder.

**26. Blind resume where the reconstructed queue differs**
Refuses. A silently different queue would invalidate the sample.

---

## Self-grooming mode (v3)

**27. Behaviour locked at setup**
The disabled tab is genuinely inert, not merely styled as disabled. Clicking it,
and any keyboard route to it, does nothing.

**28. Two sessions on one video, one per behaviour**
Produce two distinct export files with no shared state.

**29. Self-grooming blind session with a thin stratum**
Shortfall reported. No silent reallocation to another stratum.

**30. `floor_shortfall` fires correctly**
When the target flagged fraction cannot be achieved, the achieved value is
reported and the flag is raised.

*Both directions.* No111 could not be driven **below** 19.6%. No108's table
achieved 0.222 against a 0.250 target, which is a ceiling rather than a floor.
The flag and the runner's handling must cover unreachable-low and
unreachable-high alike.

**31. Undo isolation**
Undo in one behaviour's session does not touch any other session's history.

**32. No cross-behaviour metric anywhere**
Verify by inspecting every rendered number. No combined progress, no pooled
decision count, no mean decision time across modes.

**33. Reason code `R` (wrong animal)**
Records and exports correctly in both modes.

**34. Session-order fields**
`session_order_position` and `other_behaviour_reviewed_first` are recorded and
appear in the export.

---

## Cases already exercised

1–7, 18, 19 and the four salt tests passed under Electron/V8 on
`bout_reviewer.html` v2.1.0, sha256 `459394bd…`, via marker extraction of the
core logic block. That result stands for the hash it was run against and must be
re-run after any edit to the file.

18 (empty stratum reported) and 19 (injected never overlaps flagged) are
algorithm-level and were covered by the Python port plus 200-seed testing.
