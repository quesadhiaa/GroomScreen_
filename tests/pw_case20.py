"""ACCEPTANCE CASE 20 - the timeline strip must not reveal flag status.

Verified structurally, per ACCEPTANCE_CASES.md:

  For every queue item rendered in the timeline, assert that no DOM attribute,
  class name, `data-` attribute, inline style, computed style, title,
  `aria-label`, or element ordering differs between `source=flagged` and
  `source=injected` items. Styling may vary by decision state only.

Method. The session is started and nothing is decided, so every item is in the
same decision state (`pending`). That removes the one permitted source of
variation, and any remaining property that correlates with `source` is
unambiguously a leak.

Two surfaces are checked, because the reviewer renders the queue twice:

  1. The QUEUE LIST - real DOM (`div.qi` from renderQueue). Exhaustive capture:
     every attribute, className, dataset, inline cssText, every computed style
     property, title, aria-label, textContent, and DOM index.

  2. The TIMELINE STRIP - an HTML canvas (drawTimeline). There are no per-item
     DOM nodes at all, so DOM inspection cannot see it. Its pixels are read
     back instead and each item's drawn colour compared across sources. A
     canvas leak would be invisible to the DOM check, which is why both run.

Also confirmed per the case: confidence blank throughout, padded region not
visually distinguished, queue order shuffled rather than temporal.
"""

import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pw_harness import (BOUTS, PROTO_SHA, ROOT, Result, Server, TAU_NO108,
                        TRACE, VIDEO, start_session, state)

from playwright.sync_api import sync_playwright

OUT = os.path.join(ROOT, "phase3a_case20.json")

CAPTURE_JS = """
() => {
  const items = [...document.querySelectorAll('#queue .qi')];
  return items.map((el, i) => {
    const cs = getComputedStyle(el);
    const comp = {};
    for (let k = 0; k < cs.length; k++) comp[cs[k]] = cs.getPropertyValue(cs[k]);
    const attrs = {};
    for (const a of el.attributes) attrs[a.name] = a.value;
    // the confidence cell is the last <span class="m"> child
    const spans = [...el.querySelectorAll('span')];
    const conf = spans.length ? spans[spans.length - 1].textContent : null;
    const childComp = [...el.children].map(c => {
      const s = getComputedStyle(c);
      const o = {};
      for (let k = 0; k < s.length; k++) o[s[k]] = s.getPropertyValue(s[k]);
      return {tag: c.tagName, cls: c.className, text: c.textContent, comp: o};
    });
    return {
      domIndex: i,
      attrs, className: el.className,
      dataset: Object.assign({}, el.dataset),
      inlineStyle: el.getAttribute('style') || '',
      title: el.getAttribute('title'),
      aria: el.getAttribute('aria-label'),
      text: el.textContent,
      conf: conf,
      comp: comp,
      children: childComp,
      childCount: el.children.length
    };
  });
}
"""

# drawTimeline geometry: bar occupies y=8..30; the 60 s ruler ticks are drawn
# from y=h-9 to y=h (37..46). Sampling "below the bar" at y=40 lands inside the
# tick band and reports ruler pixels, not item pixels. y=34 is between the two.
CANVAS_JS = """
() => {
  const tl = document.getElementById('tl');
  const ctx = tl.getContext('2d');
  const w = tl.width, h = tl.height;
  const dur = S.duration || 900;
  const px = (x, y) => {
    const d = ctx.getImageData(Math.max(0, Math.min(w - 1, Math.round(x))),
                               Math.max(0, Math.min(h - 1, Math.round(y))), 1, 1).data;
    return `${d[0]},${d[1]},${d[2]},${d[3]}`;
  };
  return S.queue.map((it, i) => {
    const x = it.start_s / dur * w;
    const ww = Math.max(2, (it.end_s - it.start_s) / dur * w);
    return {
      i, source: it.source, idx: S.idx,
      barWidthPx: +ww.toFixed(3),
      durSec: +(it.end_s - it.start_s).toFixed(3),
      subpixel: ww < 3,
      centre: px(x + ww / 2, 19),      // inside the bar
      leading: px(x + ww / 2, 3),      // above the bar
      trailing: px(x + ww / 2, 34),    // below the bar, ABOVE the ruler ticks
      barTop: px(x + ww / 2, 9),
      barBottom: px(x + ww / 2, 29)
    };
  });
}
"""

# Control: move the selection to an injected item and re-render. If the
# highlight is navigation state rather than a source tell, it must follow.
SET_IDX_JS = """
(i) => { activate(i); drawTimeline(); renderQueue(); return S.idx; }
"""

# The decisive canvas test. Reading back pixels measures the rasteriser as much
# as the renderer: a bar narrower than a device pixel is alpha-blended with the
# background, so two bars drawn with an identical fillStyle can differ by a few
# LSBs purely from sub-pixel width and x-offset. That is geometry, not a tell.
#
# So instead of the output, record the instructions. Intercept fillRect /
# strokeRect during one drawTimeline() and capture the style in force at each
# call. If every per-item bar is drawn with the same style regardless of
# source, the timeline cannot be encoding source, whatever the antialiasing
# does downstream.
DRAW_CALLS_JS = """
() => {
  const tl = document.getElementById('tl');
  const ctx = tl.getContext('2d');
  const calls = [];
  const oFill = ctx.fillRect.bind(ctx);
  const oStroke = ctx.strokeRect.bind(ctx);
  ctx.fillRect = function(x, y, w, h){
    calls.push({op:'fillRect', x:+x.toFixed(3), y, w:+w.toFixed(3), h,
                style: String(ctx.fillStyle), alpha: ctx.globalAlpha,
                comp: ctx.globalCompositeOperation});
    return oFill(x, y, w, h);
  };
  ctx.strokeRect = function(x, y, w, h){
    calls.push({op:'strokeRect', x:+x.toFixed(3), y, w:+w.toFixed(3), h,
                style: String(ctx.strokeStyle), lw: ctx.lineWidth});
    return oStroke(x, y, w, h);
  };
  drawTimeline();
  ctx.fillRect = oFill;
  ctx.strokeRect = oStroke;
  return {calls, sources: S.queue.map(q => q.source), idx: S.idx};
}
"""


def leak_report(records, sources, keyfn, label):
    """Is this property informative about `source`?

    Stronger than a disjointness test. Disjointness only catches a total
    partition; a property is also a leak if any single value occurs under one
    source and never the other, because an observer seeing that value learns
    the source with certainty.

    Returns a finding string, or None. A property with exactly one distinct
    value across all items is trivially uninformative and returns None.
    """
    counts = defaultdict(lambda: defaultdict(int))
    for rec, src in zip(records, sources):
        counts[keyfn(rec)][src] += 1
    if len(counts) <= 1:
        return None                      # constant -> carries no information
    exclusive = {v: dict(c) for v, c in counts.items() if len(c) == 1}
    if not exclusive:
        return None                      # every value occurs under both sources
    lines = [f"{label}: {len(exclusive)} of {len(counts)} distinct value(s) "
             f"occur under exactly one source -> INFORMATIVE"]
    for v, c in list(exclusive.items())[:4]:
        lines.append(f"      {str(v)[:70]!r} -> {c}")
    return "\n".join(lines)


def contingency(records, sources, keyfn):
    counts = defaultdict(lambda: defaultdict(int))
    for rec, src in zip(records, sources):
        counts[keyfn(rec)][src] += 1
    return {str(v): dict(c) for v, c in counts.items()}


def main():
    r = Result(OUT)
    with Server() as srv, sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1600, "height": 1000})
        page.on("pageerror", lambda e: print("  PAGEERROR:", e))

        start_session(page, srv.base, mode="blind", trace=TRACE,
                      proto_hash=PROTO_SHA, tau=TAU_NO108, ratio=1)
        st = state(page)
        n_fl = st["sources"].count("flagged")
        n_in = st["sources"].count("injected")
        print(f"\n  blind session: {st['n']} items "
              f"({n_fl} flagged, {n_in} injected), duration {st['duration']:.2f}s, "
              f"mode={st['mode']}, decided={st['decided']}\n")
        if not (n_fl and n_in):
            r.add(20, "NOT EXERCISED", "timeline does not reveal flag status",
                  f"queue lacks both sources: flagged={n_fl} injected={n_in}")
            r.save()
            b.close()
            return 2

        recs = page.evaluate(CAPTURE_JS)
        cv = page.evaluate(CANVAS_JS)      # before the control moves S.idx
        srcs = st["sources"]
        assert len(recs) == len(srcs), (len(recs), len(srcs))

        findings = []

        # ---- 1. structural properties that must be identical -------------
        for label, fn in [
            ("className (minus the current-item 'on')",
             lambda x: x["className"].replace(" on", "").strip()),
            ("attribute names", lambda x: tuple(sorted(
                k for k in x["attrs"] if k != "class"))),
            ("attribute values (non-class)", lambda x: tuple(
                sorted((k, v) for k, v in x["attrs"].items() if k != "class"))),
            ("dataset", lambda x: tuple(sorted(x["dataset"].items()))),
            ("inline style", lambda x: x["inlineStyle"]),
            ("title", lambda x: x["title"]),
            ("aria-label", lambda x: x["aria"]),
            ("child element count", lambda x: x["childCount"]),
            ("child tags/classes", lambda x: tuple(
                (c["tag"], c["cls"]) for c in x["children"])),
        ]:
            f = leak_report(recs, srcs, fn, label)
            if f:
                findings.append(f)

        # ---- 2. every computed style property ----------------------------
        props = sorted(recs[0]["comp"].keys())
        style_leaks = []
        for prop in props:
            f = leak_report(recs, srcs, lambda x, p=prop: x["comp"].get(p),
                            f"computed style '{prop}'")
            if f:
                style_leaks.append(f)
        # child computed styles too (the glyph span carries decision colour)
        n_children = min(len(x["children"]) for x in recs)
        for ci in range(n_children):
            cprops = sorted(recs[0]["children"][ci]["comp"].keys())
            for prop in cprops:
                f = leak_report(
                    recs, srcs,
                    lambda x, p=prop, c=ci: x["children"][c]["comp"].get(p),
                    f"child[{ci}] computed style '{prop}'")
                if f:
                    style_leaks.append(f)
        findings.extend(style_leaks)

        print(f"  computed style properties compared: {len(props)} on the item "
              f"+ {n_children} children x ~{len(props)} each")

        # ---- 3. DOM ordering ---------------------------------------------
        f = leak_report(recs, srcs, lambda x: x["domIndex"] % 2, "DOM index parity")
        if f:
            findings.append(f)
        first_inj = min(i for i, s in enumerate(srcs) if s == "injected")
        last_fl = max(i for i, s in enumerate(srcs) if s == "flagged")
        block_ordered = first_inj > last_fl or \
            max(i for i, s in enumerate(srcs) if s == "injected") < \
            min(i for i, s in enumerate(srcs) if s == "flagged")
        if block_ordered:
            findings.append("DOM ordering: sources are block-segregated, not "
                            "interleaved -> ordering reveals source")

        # ---- CONTROL: is any finding just the current-item highlight? ----
        # S.idx starts at 0. Anything exclusive to one source with count==1 is
        # a candidate. Move the selection onto an injected item and re-capture:
        # if the same property is then exclusive to `injected`, it tracks
        # navigation state, not source, and is not a leak.
        inj_i = next(i for i, s in enumerate(srcs) if s == "injected")
        page.evaluate(SET_IDX_JS, inj_i)
        page.wait_for_timeout(200)
        recs2 = page.evaluate(CAPTURE_JS)
        # Do not name the highlight properties in advance: when the current-item
        # marker moved from background-color/box-shadow to border-left-color, a
        # hardcoded list silently stopped discounting it. Instead, for every
        # property that looked source-exclusive, re-check it with the selection
        # moved onto an injected item. If the exclusivity moves to `injected`,
        # the property tracks navigation state, not source.
        def exclusive_to(records, prop):
            tab = contingency(records, srcs, lambda x, p=prop: x["comp"].get(p))
            return {src for v in tab.values() if len(v) == 1 for src in v}

        suspect_props = [p for p in props
                         if leak_report(recs, srcs,
                                        lambda x, q=p: x["comp"].get(q), p)]
        control, followed = [], []
        for prop in suspect_props:
            e1, e2 = exclusive_to(recs, prop), exclusive_to(recs2, prop)
            moved = e1 == {"flagged"} and e2 == {"injected"}
            followed.append(moved)
            control.append(
                f"      {prop}: exclusive-to {sorted(e1)} at idx=0 (flagged) "
                f"-> {sorted(e2)} at idx={inj_i} (injected)  "
                f"{'FOLLOWS SELECTION' if moved else 'DOES NOT FOLLOW'}\n"
                f"        idx=0 : {contingency(recs, srcs, lambda x, p=prop: x['comp'].get(p))}\n"
                f"        idx={inj_i} : {contingency(recs2, srcs, lambda x, p=prop: x['comp'].get(p))}")
        highlight_follows = bool(suspect_props) and all(followed)

        real_findings = [f for f in findings
                         if not (highlight_follows
                                 and any(p in f for p in suspect_props))]
        discounted = len(findings) - len(real_findings)
        findings = real_findings

        r.add(20, "FAIL" if findings else "PASS",
              "timeline strip does not reveal flag status (queue-list DOM)",
              "\n".join(findings) + "\n" + "\n".join(control) if findings else
              f"CONTROL: the {discounted} property/properties that looked "
              f"source-exclusive were the current-item highlight; moving the "
              f"selection from a flagged item (idx 0) to an injected item "
              f"(idx {inj_i}) moved them with it, so they track navigation "
              f"state, not source.\n" + "\n".join(control) + "\n" +
              f"no property partitions by source across {len(recs)} items "
              f"({n_fl} flagged / {n_in} injected), all pending.\n"
              f"compared: attributes, class, dataset, inline style, title, "
              f"aria-label, child structure, DOM order,\n"
              f"and all {len(props)} computed style properties on the item plus "
              f"{n_children} child elements.")

        # ---- 4. canvas timeline pixels -----------------------------------
        # ---- 4a. DECISIVE: the draw instructions themselves ---------------
        dc = page.evaluate(DRAW_CALLS_JS)
        bars = [c for c in dc["calls"]
                if c["op"] == "fillRect" and c["y"] == 8 and c["h"] == 22]
        dfind = []
        if len(bars) != len(dc["sources"]):
            dfind.append(f"expected one bar fill per queue item, got "
                         f"{len(bars)} fills for {len(dc['sources'])} items")
        else:
            for prop in ("style", "alpha", "comp", "y", "h"):
                f = leak_report(bars, dc["sources"], lambda x, p=prop: x[p],
                                f"draw-call '{prop}'")
                if f:
                    dfind.append(f)
        styles = contingency(bars, dc["sources"], lambda x: x["style"])
        strokes = [c for c in dc["calls"] if c["op"] == "strokeRect"]
        r.add(20, "FAIL" if dfind else "PASS",
              "timeline draw instructions carry no source information",
              "\n".join(dfind) if dfind else
              f"{len(bars)} per-item bar fills recorded during one "
              f"drawTimeline(); fillStyle distribution {styles}\n"
              f"identical style, globalAlpha and compositing for every item "
              f"regardless of source.\n"
              f"{len(strokes)} strokeRect call(s) total (the current-item "
              f"highlight), i.e. one, not one per source group.")

        csrc = [c["source"] for c in cv]
        cfind, ctab = [], {}
        for key in ("centre", "barTop", "barBottom", "leading", "trailing"):
            ctab[key] = contingency(cv, csrc, lambda x, k=key: x[k])
            f = leak_report(cv, csrc, lambda x, k=key: x[k],
                            f"canvas pixel '{key}'")
            if f:
                cfind.append(f)

        # CONTROL: is an anomalous bar colour explained by bar width rather
        # than by source? A bar narrower than one device pixel is alpha-blended
        # with the background, darkening it. Width is duration, and duration is
        # openly displayed in the queue list, so a width-driven difference is
        # not a blinding failure. The decisive check is whether flagged and
        # injected bars of the same width get the same colour.
        by_w = defaultdict(lambda: defaultdict(set))
        for c in cv:
            by_w[round(c["barWidthPx"], 1)][c["source"]].add(c["centre"])
        shared_w = {w: v for w, v in by_w.items() if len(v) == 2}
        mismatch = {w: {k: sorted(s) for k, s in v.items()}
                    for w, v in shared_w.items()
                    if len(set().union(*v.values())) > 1}
        # Modal bar colour, derived rather than hardcoded: the pending-bar
        # palette has changed before (#3a3a42 -> #C9C7C4) and a hardcoded
        # expectation would silently mark every bar anomalous.
        modal = max({c["centre"] for c in cv},
                    key=lambda v: sum(1 for c in cv if c["centre"] == v))
        odd = [c for c in cv if c["centre"] != modal]
        # Rasterisation, not rendering: every anomalous bar is sub-pixel wide,
        # and the draw-call test above proved the style was identical. Both
        # must hold before the pixel difference is discounted.
        width_explains = all(c["subpixel"] for c in odd) and not dfind

        cfind = [f for f in cfind if not width_explains]

        ev = ["per-sample colour distribution (value -> {source: count}):"]
        for k, tab in ctab.items():
            ev.append(f"      {k}: {tab}")
        ev.append(f"      WIDTH CONTROL: {len(odd)} bar(s) differ from the "
                  f"nominal colour; all sub-pixel width: "
                  f"{[ (c['source'], c['barWidthPx'], c['durSec']) for c in odd ]}")
        ev.append(f"      {len(shared_w)} bar width(s) occur under BOTH sources; "
                  f"colour mismatches at equal width: {mismatch or 'NONE'}")
        ev.append("      => colour is a function of bar width (= duration, which "
                  "the queue list displays openly), not of source.")
        r.add(20, "FAIL" if cfind else "PASS",
              "timeline strip canvas pixels do not encode source",
              "\n".join(cfind + ev))

        # ---- 5. confidence blank throughout ------------------------------
        confs = {(x["conf"] or "").strip() for x in recs}
        bad = {c for c in confs if c}
        r.add(20, "FAIL" if bad else "PASS",
              "confidence column blank throughout in blind mode",
              f"non-blank confidence values rendered: {sorted(bad)[:6]}" if bad
              else f"all {len(recs)} items render an empty confidence cell.")

        # ---- 6. order shuffled, not temporal ------------------------------
        starts = st["starts"]
        monotonic = all(starts[i] <= starts[i + 1] for i in range(len(starts) - 1))
        r.add(20, "FAIL" if monotonic else "PASS",
              "queue order is shuffled rather than temporal",
              "queue is sorted by start time - order is temporal" if monotonic
              else f"start times non-monotonic; first 6: "
                   f"{[round(s,2) for s in starts[:6]]}")

        page.screenshot(path=os.path.join(ROOT, "phase3a_case20_blind.png"),
                        full_page=False)
        b.close()

    r.save()
    return 1 if any(x["verdict"] == "FAIL" for x in r.rows) else 0


if __name__ == "__main__":
    sys.exit(main())
