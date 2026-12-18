/* Execute bout_reviewer.html's OWN self-test suite in Node.
 *
 * Every previous check of this tool ran against reviewer_sampler_port_test.py,
 * a hand-written Python port. A port can agree with itself and still diverge
 * from the file that ships. This runs the shipped source text: the CORE LOGIC
 * block and the acceptance-test block are sliced out of the .html verbatim by
 * marker, never retyped, and evaluated.
 *
 * Runtime: VS Code's bundled Electron with ELECTRON_RUN_AS_NODE=1 (node 24).
 * There is no standalone node/deno/bun on this machine.
 *
 * WHAT THIS CANNOT DO: the page's DOM, <video> playback, seeking, overlay
 * rendering, timeline drawing, keyboard handling and focus tracking are not
 * present here. Acceptance cases that depend on them are NOT exercised by this
 * run and are listed as such rather than assumed to pass.
 */
"use strict";
const fs = require("fs");
const path = require("path");

// Derived from this file's own location: tests/ is one level below the
// repo root. No hardcoded root remains to go stale.
const ROOT = path.join(__dirname, "..");
const HTML = fs.readFileSync(path.join(ROOT, "reviewer", "bout_reviewer.html"), "utf8");

function slice(from, to, label) {
  const a = HTML.indexOf(from);
  if (a < 0) throw new Error("marker not found: " + label + " (" + from + ")");
  const b = HTML.indexOf(to, a + from.length);
  if (b < 0) throw new Error("end marker not found: " + label + " (" + to + ")");
  return HTML.slice(a + from.length, b);
}

// 1. the pure-function core, verbatim between its delimiters
const core = slice(
  "==== CORE LOGIC (pure functions; no DOM) ================================",
  "/* ==== END CORE LOGIC", "core");

// 2. the synthetic bout table the tests are built on.
// NOTE the anchor: `if (SELFTEST){` also appears earlier as a one-liner in the
// DOM setup path, so both markers here must be the suite's own opening lines
// or the slice silently swallows several hundred lines of DOM code.
const SUITE_OPEN = 'if (SELFTEST){\n  SYNTH.objs = synthTable("main");';
const synth = slice("function synthTable(kind){", SUITE_OPEN, "synth");

// 3. the acceptance-test block, up to where it starts touching the DOM
let tests = slice(SUITE_OPEN, "\n  box.innerHTML =", "tests");
// the only DOM line inside it
const domLine = tests.match(/^\s*const box = .*$/m);
if (!domLine) throw new Error("expected the DOM handle line inside the test block");
tests = tests.replace(domLine[0], "  // [DOM handle removed for headless run]");

const src = [
  "const SYNTH = { objs: [] };",
  core.replace(/^\s*=*\s*\*\/\s*$/m, ""),
  "function synthTable(kind){" + synth,
  'SYNTH.objs = synthTable("main");',   // consumed by the suite-open marker
  tests,
  "module.exports = { res };"
].join("\n");

// VERSION lives just outside the CORE LOGIC delimiters, so read it directly.
const VERSION = (HTML.match(/const VERSION = "([^"]+)"/) || [, "unknown"])[1];

const outPath = path.join(ROOT, "reviewer_selftest_extracted.js");
fs.writeFileSync(outPath, src, "utf8");

let mod;
try {
  mod = require(outPath);
} catch (e) {
  console.log("EXTRACTION OR EXECUTION FAILED");
  console.log(e.stack);
  process.exit(1);
}

const res = mod.res;
const L = [];
const w = s => L.push(s === undefined ? "" : String(s));

/* The extracted suite only reaches the pure core. The 2.1.0 salt work also
   edited buildQueue, applyResume and exportCSV, which touch the DOM and cannot
   run here - but a syntax error in them would ship silently, because the page
   would simply fail to execute its <script> and the setup form would sit there
   looking normal. Parse the WHOLE script block to rule that out. */
const vm = require("vm");
const scriptBody = slice("<script>", "</script>", "script tag");
let parseOK = true, parseErr = "";
try {
  new vm.Script(scriptBody, { filename: "bout_reviewer.html:<script>" });
} catch (e) {
  parseOK = false;
  parseErr = e.message;
}

/* Static checks on the edited-but-unexecutable regions. */
const statics = [
  /* Guards that the field reaches the export and is not hardcoded. Was pinned
     to the exact expression `(S.mode === "blind" ? S.shuffleSalt : "")` and
     broke on 2026-08-08 when the blind-mode test was hoisted into a local `B`
     - the field was still written, the pattern had simply gone stale. Matching
     the assignment and the source of its value keeps the guard while letting
     the surrounding expression change.
     The authoritative check is now pw_case_section8_export.py, which reads the
     bytes of a real export rather than the source text that produces them. */
  ["shuffle_salt is written into the export header",
   /"shuffle_salt=" \+ [^\n]*S\.shuffleSalt/.test(scriptBody)],
  ["the queue is shuffled with the salt, not a fixed constant",
   /shuffleInPlace\(all, mulberry32\(S\.shuffleSalt\)\)/.test(scriptBody)
   && !/0x9e3779b9/.test(scriptBody)],
  ["sampleInjected is NOT given the salt (reviewers share the sample)",
   !/sampleInjected\(\{[^}]*shuffleSalt/.test(scriptBody)],
  /* Was pinned to the literal sentence "Reviewer ID is unspecified". The
     2026-08-10 copy pass rewrote that wording and the guard reported a failure
     on a tool that still warns correctly - the same brittleness that broke the
     "TIMED OUT" assertion in Phase 3. Tie the check to the BEHAVIOUR instead:
     the blank-id branch must exist and must push a warning that names the
     reviewer ID. Wording is free to change; the warning is not. */
  ["a blank reviewer id warns in blind mode",
   /\(!S\.reviewerId \|\| S\.reviewerId === "unspecified"\)[\s\S]{0,200}warn\.push\([\s\S]{0,200}reviewer ID/i
     .test(scriptBody)],
  ["resume warns when the reviewer id changed",
   /shuffle salt is derived from the reviewer ID/.test(scriptBody)],
  ["page is self-contained (no external script/style/font refs)",
   !/src="https?:|href="https?:|integrity=/.test(HTML)],
];

w("=".repeat(86));
w("bout_reviewer.html SELF-TESTS, EXECUTED  (the shipped source, not a port)");
w("=".repeat(86));
w("  runtime : node " + process.versions.node + " via ELECTRON_RUN_AS_NODE");
w("  file    : bout_reviewer.html  v" + VERSION);
w("  sha256  : " + require("crypto").createHash("sha256")
    .update(fs.readFileSync(path.join(ROOT, "reviewer", "bout_reviewer.html"))).digest("hex"));
w("");
res.forEach(r => w("  " + r));
const fail = res.filter(r => r.indexOf("FAIL") === 0);
w("");
w("  " + (res.length - fail.length) + "/" + res.length + " passed");

w("");
w("  WHOLE-SCRIPT SYNTAX (covers buildQueue / applyResume / exportCSV, which");
w("  the extracted suite cannot execute):");
w("    " + (parseOK ? "PASS  the entire <script> block parses as valid JavaScript"
                    : "FAIL  " + parseErr));
w("");
w("  STATIC CHECKS on the edited DOM-facing regions:");
statics.forEach(([name, ok]) => w("    " + (ok ? "PASS  " : "FAIL  ") + name));
const staticFail = statics.filter(s => !s[1]).length;

// which numbered acceptance cases did this actually touch?
const nums = new Set();
res.forEach(r => { const m = r.match(/\[(\d+)\]/); if (m && m[1] !== "0") nums.add(+m[1]); });
const exercised = [...nums].sort((a, b) => a - b);
const all = Array.from({ length: 26 }, (_, i) => i + 1);
const notExercised = all.filter(n => !nums.has(n));
w("");
w("  NUMBERED ACCEPTANCE CASES");
w("    exercised by this run : " + exercised.join(", "));
w("    NOT exercised         : " + notExercised.join(", "));
w("");
w("  The not-exercised cases are the ones whose subject is the DOM, the video");
w("  element, seeking, overlay drawing, the timeline, keyboard handling or");
w("  focus tracking. None of that exists in a headless node context. They are");
w("  reported here as UNEXERCISED, not as passing. Confirming them needs the");
w("  page opened in a browser with a video loaded.");
w("");
w("  Unnumbered checks in the suite (shown as [0]) are invariants added");
w("  alongside the spec's list: sampling determinism, CSV parsing, the column");
w("  contract, frame/time round-tripping, and the four shuffle-salt tests.");

w("");
w("  STILL UNVERIFIED, and only a browser can settle it: that the page renders,");
w("  that the setup form accepts a video and a bout table, that seeking lands on");
w("  the right frame, and that the blind-mode blinding actually hides what");
w("  Section 7 requires on screen. Syntax and logic are checked; behaviour in a");
w("  document is not.");

if (fail.length || !parseOK || staticFail) {
  w("");
  w("  FAILURES ABOVE ARE REAL. Do not ship on the strength of the passes.");
}

const txt = L.join("\n") + "\n";
fs.writeFileSync(path.join(ROOT, "reviewer_selftest_run.txt"), txt, "utf8");
fs.unlinkSync(outPath);
console.log(txt);
process.exit((fail.length || !parseOK || staticFail) ? 1 : 0);
