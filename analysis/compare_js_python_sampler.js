/* Run the SHIPPED sampler from bout_reviewer.html against real corpus fixtures.
 *
 * The core-logic block is sliced out of the .html verbatim by marker and
 * evaluated - never retyped. A retyped port is what reviewer_sampler_port_test.py
 * was, and a port can agree with itself while diverging from the file that ships.
 *
 * Input : compare_fixtures.json, written by compare_js_python_sampler.py
 * Output: compare_js_result.json
 *
 * Runtime: VS Code's bundled Electron with ELECTRON_RUN_AS_NODE=1. There is no
 * standalone node on this machine. Electron detaches stdout when launched this
 * way, so everything goes to a file.
 */
"use strict";
const fs = require("fs");
const path = require("path");

// derived from this file's own location: analysis/ -> repo root
const ROOT = path.join(__dirname, "..");
const HTML = fs.readFileSync(path.join(ROOT, "bout_reviewer.html"), "utf8");

function slice(from, to, label) {
  const a = HTML.indexOf(from);
  if (a < 0) throw new Error("marker not found: " + label);
  const b = HTML.indexOf(to, a + from.length);
  if (b < 0) throw new Error("end marker not found: " + label);
  return HTML.slice(a + from.length, b);
}

const core = slice(
  "==== CORE LOGIC (pure functions; no DOM) ================================",
  "/* ==== END CORE LOGIC", "core").replace(/^\s*=*\s*\*\/\s*$/m, "");

const vm = require("vm");
const ctx = { console: console, module: {}, exports: {} };
vm.createContext(ctx);
new vm.Script(core + "\n;this.__api = {sampleInjected, eligibleTerciles, " +
  "stratumOfTercile, quantileSortedLinear, meanPOver, mergeSpans, " +
  "overlapsAny, mulberry32, shuffleInPlace, assertNoOverlap};",
  { filename: "bout_reviewer.html:CORE" }).runInContext(ctx);
const API = ctx.__api;

const fx = JSON.parse(fs.readFileSync(path.join(ROOT, "compare_fixtures.json"), "utf8"));
const out = [];

fx.arms.forEach(function (arm) {
  const flagged = arm.flagged.map(function (iv) {
    return { start_frame: iv[0], end_frame: iv[1], behavior: arm.behaviour };
  });
  const r = API.sampleInjected({
    flagged: flagged,
    totalFrames: fx.n_frames,
    tau: arm.tau,
    want: fx.want,
    trace: arm.trace,
    fps: fx.fps,
    seed: fx.seed,
    behavior: arm.behaviour
  });
  // the invariant the tool asserts at session build time
  let overlapOK = true, overlapErr = "";
  try { API.assertNoOverlap(r.injected, flagged); }
  catch (e) { overlapOK = false; overlapErr = e.message; }

  const byStratum = { S1: [], S2: [], S3: [] };
  r.injected.forEach(function (it) {
    byStratum[it.stratum].push([it.start_frame, it.end_frame]);
  });
  const incl = {};
  ["S1", "S2", "S3"].forEach(function (s) {
    const one = r.injected.filter(function (it) { return it.stratum === s; })[0];
    incl[s] = one ? one.inclusion_prob : 0;
  });

  out.push({
    behaviour: arm.behaviour,
    animal: arm.animal,
    q33: r.terciles.q33,
    q67: r.terciles.q67,
    frame_size: r.terciles.frameSize,
    pool: r.pool,
    picked: { S1: byStratum.S1.length, S2: byStratum.S2.length, S3: byStratum.S3.length },
    inclusion_prob: incl,
    // ORDER PRESERVED. Section 4.2's selection is a greedy pass over a
    // deterministically shuffled pool, so the ORDER is part of the result, not
    // just the set. Comparing sorted sets would hide a divergence in draw order.
    selected: r.injected.map(function (it) {
      return [it.stratum, it.start_frame, it.end_frame, it.meanP];
    }),
    notes: r.notes,
    overlap_ok: overlapOK,
    overlap_err: overlapErr
  });
});

fs.writeFileSync(path.join(ROOT, "compare_js_result.json"),
  JSON.stringify({
    node: process.versions.node,
    html_sha256: require("crypto").createHash("sha256")
      .update(fs.readFileSync(path.join(ROOT, "bout_reviewer.html"))).digest("hex"),
    arms: out
  }, null, 1), "utf8");
