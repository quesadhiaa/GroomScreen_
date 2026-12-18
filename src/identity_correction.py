import numpy as np
import pandas as pd


DEFAULT_FPS = 15.0                            # recording rate the frame-count defaults were calibrated at
MIN_SEGMENT_SEC = 10.0 / DEFAULT_FPS          # 0.6667 s  (= 10 frames at 15 fps)
MAX_BRIDGE_LENGTH_SEC = 60.0 / DEFAULT_FPS    # 4.0 s     (= 60 frames at 15 fps)
CONTINUITY_THRESHOLD_PX = 25.0                # pixel displacement, calibrated for 800x448 (see continuity_mode)


def _video_fps(h5_path):
    """Best-effort frame rate of the video behind a DLC pose file; None if unavailable.

    DLC names pose files <videostem>DLC_..., so the video stem is the text before 'DLC'.
    Looks next to the .h5, one level up, and a sibling videos/ folder. cv2 is imported
    lazily so this module still imports where OpenCV is absent (callers then fall back to
    the fps argument or DEFAULT_FPS). No absolute paths are hardcoded."""
    try:
        import os, cv2
    except Exception:
        return None
    base = os.path.basename(h5_path)
    stem = base.split("DLC")[0]
    if not stem:
        return None
    d = os.path.dirname(os.path.abspath(h5_path))
    cands = [os.path.join(d, stem + e) for e in (".mp4", ".avi", ".mov", ".MP4")]
    cands += [os.path.join(d, "..", stem + ".mp4"),
              os.path.join(d, "..", "videos", stem + ".mp4"),
              os.path.join(d, "videos", stem + ".mp4")]
    for c in cands:
        if os.path.exists(c):
            try:
                cap = cv2.VideoCapture(c); f = cap.get(cv2.CAP_PROP_FPS); cap.release()
                if f and f > 0:
                    return float(f)
            except Exception:
                pass
    return None


def _bridge_gaps(df, segs, d_ref, obs, dem, implant_bp, head_bp, implant_conf,
                 max_bridge_length, continuity_threshold, anat_tol, exchange_ratio_min,
                 head_sep_min, bc_bp="body_center", bc_conf=0.6, head_conf=0.6):
    """Absorb short observer-column implant runs ("holes") that interrupt a swap.

    Enumerates every gap between consecutive applied body-swap segments and decides
    KEEP (genuine correct window) vs BRIDGE (implant misfile inside one continuous
    swap). Three independent criteria, all logged; likelihood is never used (every
    observed hole had observer-column implant L ~ 1.00).

    ANATOMICAL implant-to-own-head, ASYMMETRIC:
      - FAR (implant > anat_tol*d_ref from this track's own head) is strong at ANY
        separation - nothing but a misfile puts an implant far from its own head.
      - NEAR is WEAK: contact produces it too. If the implant sits at distance a from
        head A and the heads are separated by S, its distance to head B lies in
        [|S-a|, S+a]; with a ~ d_ref a near reading only excludes head B when S-d_ref
        is comfortably above d_ref. So NEAR forces KEEP only when head-to-head
        separation is CONFIRMED above head_sep_min (default 3*d_ref, giving a lower
        bound of at least 2*d_ref). If the other head is missing or S < head_sep_min,
        the anatomical test ABSTAINS and falls through - it does not force KEEP.

    EXCHANGE, abstaining: the power is the RATIO cross/same (not a difference); when
    the animals travel far relative to their separation the two converge and carry no
    information. Forces KEEP only when same/cross >= exchange_ratio_min AND body_center
    is detected for both tracks at the IMMEDIATE gap edges; otherwise ABSTAIN.

    IMPLANT ABSOLUTE-CONTINUITY: follow the implant in absolute (x,y) ignoring which
    column stores it. A physical implant cannot teleport. If the trajectory is
    continuous across both gap edges while the storing column flips, the column
    carries no identity information there and the gap is a misfile (BRIDGE support).
    If it jumps by ~ the head-to-head separation at an edge, that edge is a real
    transition (KEEP).

    Decision order (KEEP guards first, then POSITIVE BRIDGE evidence, then abstention):
    EDGE length -> anatomical-NEAR-decisive -> exchange EXCHANGE -> implant JUMP ->
    anatomical FAR => BRIDGE -> implant CONTINUOUS => BRIDGE -> (no positive evidence
    and track not continuous => UNCLEAR) -> else UNCLEAR. EDGE gaps are never bridged.
    Anatomical-FAR and implant absolute-continuity are evaluated BEFORE the track-
    continuity abstention because neither requires observer body_center; a discontinuous
    body_center therefore no longer gates out decisive implant/anatomical evidence.
    Returns (merged_segments, log).
    """
    def AR(i, b, c): return df[i][b][c].to_numpy()
    oIx, oIy, oIL = AR(obs, implant_bp, "x"), AR(obs, implant_bp, "y"), AR(obs, implant_bp, "likelihood")
    dIx, dIy, dIL = AR(dem, implant_bp, "x"), AR(dem, implant_bp, "y"), AR(dem, implant_bp, "likelihood")
    oHx, oHy, oHL = AR(obs, head_bp, "x"), AR(obs, head_bp, "y"), AR(obs, head_bp, "likelihood")
    dHx, dHy, dHL = AR(dem, head_bp, "x"), AR(dem, head_bp, "y"), AR(dem, head_bp, "likelihood")
    oBx, oBy, oBL = AR(obs, bc_bp, "x"), AR(obs, bc_bp, "y"), AR(obs, bc_bp, "likelihood")
    dBx, dBy, dBL = AR(dem, bc_bp, "x"), AR(dem, bc_bp, "y"), AR(dem, bc_bp, "likelihood")
    N = len(df)
    def ok(bx, bl, f): return 0 <= f < N and bl[f] > bc_conf and np.isfinite(bx[f])
    def odisp(f): return float(np.hypot(oBx[f]-oBx[f-1], oBy[f]-oBy[f-1])) if ok(oBx, oBL, f) and ok(oBx, oBL, f-1) else np.nan
    def head_sep(f):
        if oHL[f] > head_conf and dHL[f] > head_conf and np.isfinite(oHx[f]) and np.isfinite(dHx[f]):
            return float(np.hypot(oHx[f]-dHx[f], oHy[f]-dHy[f]))
        return np.nan
    def implant_pos(f):                          # follow the physical implant, ignoring column
        o = oIL[f] > implant_conf and np.isfinite(oIx[f]); dd = dIL[f] > implant_conf and np.isfinite(dIx[f])
        if o and dd: return (oIx[f], oIy[f]) if oIL[f] >= dIL[f] else (dIx[f], dIy[f])
        if o: return (oIx[f], oIy[f])
        if dd: return (dIx[f], dIy[f])
        return None
    def imp_disp(f):
        p1, p0 = implant_pos(f), implant_pos(f-1)
        return float(np.hypot(p1[0]-p0[0], p1[1]-p0[1])) if (p1 is not None and p0 is not None) else np.nan

    segs = sorted(tuple(s) for s in segs)
    log = []
    if len(segs) < 2:
        return segs, log
    result = [segs[0]]
    for nxt in segs[1:]:
        prev = result[-1]
        gs, ge = prev[1] + 1, nxt[0] - 1
        if gs > ge:
            result.append(nxt); continue
        L = ge - gs + 1

        # --- anatomical (asymmetric) ---
        an = [np.hypot(oIx[f]-oHx[f], oIy[f]-oHy[f]) for f in range(gs, ge+1)
              if oIL[f] > implant_conf and oHL[f] > head_conf and np.isfinite(oIx[f]) and np.isfinite(oHx[f])]
        anmed = float(np.median(an)) if an else None
        gap_seps = [head_sep(f) for f in range(gs, ge+1)]
        gap_seps = [s for s in gap_seps if not np.isnan(s)]
        hsep = float(np.median(gap_seps)) if gap_seps else None
        if anmed is None:
            anat = "no-implant"
        elif anmed > anat_tol * d_ref:
            anat = "FAR"
        elif hsep is not None and hsep > head_sep_min:
            anat = "NEAR-decisive"
        else:
            anat = "NEAR-abstain"

        # --- exchange (immediate edges only; abstains) ---
        b0, a0 = gs - 1, ge + 1
        b_ok = 0 <= b0 < N and ok(oBx, oBL, b0) and ok(dBx, dBL, b0)
        a_ok = 0 <= a0 < N and ok(oBx, oBL, a0) and ok(dBx, dBL, a0)
        same = cross = ratio = None
        exch_verdict = "abstain"; exch_reason = "immediate edge not both-detected"
        if b_ok and a_ok:
            ob, dbb = np.array([oBx[b0], oBy[b0]]), np.array([dBx[b0], dBy[b0]])
            oa, da = np.array([oBx[a0], oBy[a0]]), np.array([dBx[a0], dBy[a0]])
            same = float(np.hypot(*(ob-oa)) + np.hypot(*(dbb-da)))
            cross = float(np.hypot(*(ob-da)) + np.hypot(*(dbb-oa)))
            if cross > 0 and same / cross >= exchange_ratio_min:
                exch_verdict, ratio, exch_reason = "EXCHANGE", same/cross, f"same/cross={same/cross:.2f} >= {exchange_ratio_min}"
            elif same > 0 and cross / same >= exchange_ratio_min:
                exch_verdict, ratio, exch_reason = "no-exchange", cross/same, f"cross/same={cross/same:.2f} >= {exchange_ratio_min}"
            else:
                ratio = (same/cross) if cross else None
                exch_reason = f"ratio {same/cross:.2f} within [1/{exchange_ratio_min},{exchange_ratio_min}] -> not discriminative"

        # --- implant absolute-continuity ---
        imp_ent, imp_ext = imp_disp(gs), imp_disp(ge + 1)
        span = [imp_disp(f) for f in range(prev[0]+1, nxt[1]+1)]
        span = [s for s in span if not np.isnan(s)]
        imp_med = float(np.median(span)) if span else None
        win_seps = [head_sep(f) for f in range(max(0, gs-5), min(N, ge+6))]
        win_seps = [s for s in win_seps if not np.isnan(s)]
        win_hsep = float(np.median(win_seps)) if win_seps else None
        if np.isnan(imp_ent) or np.isnan(imp_ext):
            imp_verdict = "abstain"
        elif imp_ent < continuity_threshold and imp_ext < continuity_threshold:
            imp_verdict = "continuous"
        else:
            imp_verdict = "jump"

        # --- track (observer body_center) continuity ---
        ent, ext = odisp(gs), odisp(ge + 1)
        track_cont = (not np.isnan(ent)) and (not np.isnan(ext)) and ent < continuity_threshold and ext < continuity_threshold

        # --- decision ---
        # KEEP guards first (EDGE must never bridge; then confirmed correct-window /
        # real-swap-boundary evidence). Then POSITIVE BRIDGE evidence, evaluated BEFORE the
        # track-continuity abstention: anatomical-FAR and implant absolute-continuity are both
        # defined without observer body_center (the implant is the identity marker), so a
        # discontinuous body_center must not gate them out (fix F4). `not track_cont` is the
        # fallthrough only when no positive evidence exists.
        if L > max_bridge_length:
            dec, why = "KEEP", f"EDGE: len {L} > max_bridge_length {max_bridge_length}"
        elif anat == "NEAR-decisive":
            dec, why = "KEEP", f"anatomical NEAR {anmed:.1f}px AND heads confirmed far (sep {hsep:.1f} > {head_sep_min:.1f}) -> correct window"
        elif exch_verdict == "EXCHANGE":
            dec, why = "KEEP", f"exchange confirmed ({exch_reason}) -> real swap boundary"
        elif imp_verdict == "jump":
            dec, why = "KEEP", f"implant jumps at edge (enter {imp_ent:.1f} exit {imp_ext:.1f}px vs sep {win_hsep}) -> real transition"
        elif anat == "FAR":
            dec, why = "BRIDGE", f"anatomical FAR {anmed:.1f}px >> d_ref (misfile), interior (body_center-independent)"
        elif imp_verdict == "continuous":
            dec, why = "BRIDGE", (f"anatomical NEAR-abstain (sep {hsep} not > {head_sep_min:.1f})" if anat == "NEAR-abstain"
                                  else "no observer-own implant") + f" + implant continuous across edges (enter {imp_ent:.1f} exit {imp_ext:.1f}px, column carries no identity) -> misfile"
        elif not track_cont:
            dec, why = "UNCLEAR", "no positive bridge evidence (anat/implant) and observer body_center not continuous/computable at edges -> abstain"
        else:
            dec, why = "UNCLEAR", f"no positive bridge evidence (anat {anat}, implant {imp_verdict})"

        log.append(dict(gap=(gs, ge), length=L, anat_dist=anmed, anat=anat, head_sep=hsep,
                        exch_offsets=(b0, a0), exch_edges_detected=(b_ok, a_ok),
                        same=same, cross=cross, ratio=ratio, exch_verdict=exch_verdict, exch_reason=exch_reason,
                        imp_enter=imp_ent, imp_exit=imp_ext, imp_median=imp_med, win_hsep=win_hsep,
                        imp_verdict=imp_verdict, track_cont=track_cont, between=(prev, nxt), decision=dec, why=why))
        if dec == "BRIDGE":
            result[-1] = (prev[0], nxt[1])
        else:
            result.append(nxt)
    return result, log


def correct_identity(h5_path, out_path=None, implant_conf=0.8, min_segment=None,
                     plausible_tol=2.5, observer_name=None, demonstrator_name=None,
                     implant_bp="implant", head_bp="head", write=True, verbose=True,
                     apply_segments=None, bridge=True, max_bridge_length=None,
                     continuity_threshold=CONTINUITY_THRESHOLD_PX, anat_tol=1.5,
                     exchange_ratio_min=2.0, head_sep_mult=3.0, fps=None,
                     min_segment_sec=None, max_bridge_length_sec=None,
                     continuity_mode="absolute"):
    """Correct sustained observer/demonstrator identity swaps in a DeepLabCut _el.h5.

    The observer is the only animal wearing an implant, so the confident implant
    keypoint is a reliable identity marker. Per frame, if exactly one track carries
    a confident implant that track is the true observer; disagreements with the
    current labels are flagged and bridged through implant-less gaps by continuity.
    Each sustained flagged segment is classified from the implant-to-head geometry:

      body-swap    implant sits on the demonstrator-track's OWN head -> the whole
                   track is a mislabeled observer. CORRECTED (keypoints exchanged).
      contact-steal implant sits on the OBSERVER track's head -> bodies are correctly
                   labeled, only the implant keypoint was stolen into the other
                   column during contact. NOT corrected.
      phantom      implant sits near neither head (hallucination). NOT corrected.

    Thresholds are general, not clip-specific: the "near a head" scale is derived
    from the data (median implant-to-skull distance, following the implant so it is
    swap-invariant), and only confidence / min-length / tolerance are parameters.

    Frame-rate denomination (F13): min_segment and max_bridge_length are DURATIONS, set
    in seconds (min_segment_sec default 10/15 = 0.6667 s; max_bridge_length_sec default
    60/15 = 4.0 s) and converted to frames via `fps`. fps is read from the sibling video
    when not given, else DEFAULT_FPS (15). This keeps their meaning at any frame rate (at
    60 fps they resolve to 40 and 240 frames). The frame-count arguments min_segment /
    max_bridge_length remain accepted as a deprecated path: if passed (not None) they are
    used verbatim, bypassing the seconds->frames conversion.

    continuity_threshold is a PIXEL displacement and does NOT scale with resolution.
    continuity_mode="absolute" (default) uses it as-is (calibrated for 800x448);
    continuity_mode="d_ref" reinterprets it as a multiple of d_ref for data at a different
    resolution (pass ~1.56 = 25/16 to reproduce the calibrated value). The d_ref-scaled
    multipliers (plausible_tol, anat_tol, head_sep_mult) already adapt to resolution because
    d_ref is data-derived.

    Returns a dict with out_path, observer/demonstrator names, d_ref, the full segment log,
    the applied segments, frames_swapped, and the resolved fps / min_segment /
    max_bridge_length (frames) / continuity_px used.
    """
    full = pd.read_hdf(h5_path)
    scorer = full.columns.get_level_values(0)[0]
    df = full[scorer]
    inds = list(dict.fromkeys(df.columns.get_level_values(0)))
    bps = list(dict.fromkeys(df.columns.get_level_values(1)))
    coords = ["x", "y", "likelihood"]

    if implant_bp not in bps:
        raise ValueError(f"no '{implant_bp}' bodypart in {h5_path}; bodyparts={bps}")
    if head_bp not in bps:
        raise ValueError(f"no '{head_bp}' bodypart in {h5_path}; bodyparts={bps}")
    obs = observer_name or next((i for i in inds if "observer" in str(i).lower()), None)
    if obs is None:
        obs = inds[0]
    dem = demonstrator_name or next((i for i in inds if i != obs), None)
    if dem is None:
        raise ValueError(f"need two individuals; found {inds}")
    N = len(df)

    # Resolve fps-denominated durations (F13). Seconds -> frames via the video fps; the
    # frame-count arguments, if supplied, are honoured verbatim (deprecated path).
    fps = float(fps) if fps is not None else (_video_fps(h5_path) or DEFAULT_FPS)
    if min_segment is None:
        min_segment = int(round((MIN_SEGMENT_SEC if min_segment_sec is None else min_segment_sec) * fps))
    if max_bridge_length is None:
        max_bridge_length = int(round((MAX_BRIDGE_LENGTH_SEC if max_bridge_length_sec is None else max_bridge_length_sec) * fps))

    def arr(ind, bp, c): return df[ind][bp][c].to_numpy()
    def xy(ind, bp): return np.stack([arr(ind, bp, "x"), arr(ind, bp, "y")], 1)
    def dist(a, b): return np.hypot(a[:, 0]-b[:, 0], a[:, 1]-b[:, 1])

    oL, dL = arr(obs, implant_bp, "likelihood"), arr(dem, implant_bp, "likelihood")
    oi, di = xy(obs, implant_bp), xy(dem, implant_bp)
    oh, dh = xy(obs, head_bp), xy(dem, head_bp)
    o_conf, d_conf = oL > implant_conf, dL > implant_conf

    d_ref_samples = np.concatenate([dist(oi[o_conf], oh[o_conf]),
                                    dist(di[d_conf], dh[d_conf])])
    d_ref = float(np.nanmedian(d_ref_samples)) if d_ref_samples.size else np.nan

    decision = np.full(N, -1)
    decision[o_conf & ~d_conf] = 0
    decision[d_conf & ~o_conf] = 1

    needs = np.zeros(N, bool)
    last = None
    lead_undecided = 0
    for f in range(N):
        if decision[f] != -1:
            last = decision[f]
            needs[f] = bool(last)
        elif last is None:
            lead_undecided += 1
        else:
            needs[f] = bool(last)

    segments, i = [], 0
    while i < N:
        if needs[i]:
            j = i
            while j < N and needs[j]:
                j += 1
            segments.append((i, j-1))
            i = j
        else:
            i += 1

    imp2dem, imp2obs = dist(di, dh), dist(di, oh)
    log, applied_segs, frames_swapped = [], [], 0
    for s, e in segments:
        m = np.arange(s, e+1)
        conf = d_conf[m]
        dd = float(np.nanmedian(imp2dem[m][conf])) if conf.any() else np.nan
        do = float(np.nanmedian(imp2obs[m][conf])) if conf.any() else np.nan
        near_dem = (not np.isnan(dd)) and (not np.isnan(d_ref)) and dd <= plausible_tol * d_ref
        near_obs = (not np.isnan(do)) and (not np.isnan(d_ref)) and do <= plausible_tol * d_ref
        if not near_dem and not near_obs:
            cls = "phantom"
        elif np.isnan(do) or dd <= do:
            cls = "body-swap"
        else:
            cls = "contact-steal"
        length = e - s + 1
        applied = cls == "body-swap" and length >= min_segment
        if applied:
            applied_segs.append((s, e))
            frames_swapped += length
        log.append(dict(start=int(s), end=int(e), length=int(length), cls=cls,
                        implant_to_dem_head=None if np.isnan(dd) else round(dd, 1),
                        implant_to_obs_head=None if np.isnan(do) else round(do, 1),
                        applied=applied))

    if apply_segments is not None:
        want = set((int(s), int(e)) for s, e in apply_segments)
        detected = set((L["start"], L["end"]) for L in log)
        applied_segs = sorted(want)          # trust the reviewed override as given
        missing = sorted(want - detected)    # informational: reviewed segments not auto-detected as one piece
        frames_swapped = sum(e - s + 1 for s, e in applied_segs)
        for L in log:
            L["applied"] = (L["start"], L["end"]) in want
    else:
        missing = []

    # continuity_threshold is a pixel displacement (F13): absolute px by default (calibrated
    # for 800x448), or a multiple of d_ref when continuity_mode="d_ref" (for other resolutions).
    continuity_px = (continuity_threshold * d_ref) if continuity_mode == "d_ref" else continuity_threshold

    bridge_log = []
    if bridge and len(applied_segs) > 1 and not np.isnan(d_ref):
        applied_segs, bridge_log = _bridge_gaps(
            df, applied_segs, d_ref, obs, dem, implant_bp, head_bp, implant_conf,
            max_bridge_length, continuity_px, anat_tol, exchange_ratio_min,
            head_sep_mult * d_ref)
        frames_swapped = sum(e - s + 1 for s, e in applied_segs)

    corrected = full.copy()
    for s, e in applied_segs:
        r = slice(s, e+1)
        for bp in bps:
            for c in coords:
                oc, mc = (scorer, obs, bp, c), (scorer, dem, bp, c)
                if oc not in corrected.columns or mc not in corrected.columns:
                    continue
                oidx, midx = corrected.columns.get_loc(oc), corrected.columns.get_loc(mc)
                tmp = corrected.iloc[r, oidx].copy()
                corrected.iloc[r, oidx] = corrected.iloc[r, midx].values
                corrected.iloc[r, midx] = tmp.values

    if out_path is None:
        out_path = (h5_path[:-3] + "_IDFIXED.h5") if h5_path.endswith(".h5") else h5_path + "_IDFIXED.h5"
    if write:
        with pd.HDFStore(h5_path, "r") as st:
            key = st.keys()[0].lstrip("/")
        corrected.to_hdf(out_path, key=key, mode="w", format="table")

    result = dict(out_path=out_path, observer=obs, demonstrator=dem, n_frames=N,
                  d_ref=d_ref, plausible_scale=None if np.isnan(d_ref) else round(plausible_tol*d_ref, 1),
                  lead_undecided=lead_undecided, segments=log,
                  applied_segments=applied_segs, frames_swapped=frames_swapped,
                  corrected_df=corrected, bridge_log=bridge_log,
                  fps=fps, min_segment=min_segment, max_bridge_length=max_bridge_length,
                  continuity_px=continuity_px)

    if verbose:
        print(f"file            : {h5_path.split('/')[-1]}")
        print(f"observer/demons.: {obs} / {dem}   frames={N}")
        print(f"implant_conf={implant_conf}  min_segment={min_segment}fr ({min_segment/fps:.4f}s @ {fps:.3f}fps)  max_bridge_length={max_bridge_length}fr  plausible_tol={plausible_tol}")
        print(f"d_ref (implant-to-skull, data-derived): {d_ref:.1f} px  -> 'near head' if <= {plausible_tol*d_ref:.1f} px")
        print(f"leading-undecided before first decision: {lead_undecided}\n")
        print(f"{'segment':>14} {'len':>5} {'class':>13} {'imp->demHd':>11} {'imp->obsHd':>11}  applied")
        for L in log:
            seg = f"[{L['start']},{L['end']}]"
            dh_s = "-" if L['implant_to_dem_head'] is None else f"{L['implant_to_dem_head']:.1f}"
            oh_s = "-" if L['implant_to_obs_head'] is None else f"{L['implant_to_obs_head']:.1f}"
            print(f"{seg:>14} {L['length']:5d} {L['cls']:>13} {dh_s:>11} {oh_s:>11}  {'YES' if L['applied'] else 'no'}")
        if apply_segments is not None:
            print(f"\n(apply_segments override: applying the reviewed set as given)")
            if missing:
                print(f"  note: reviewed segments not auto-detected as one piece (applied anyway): {missing}")
        if bridge_log:
            print(f"\nbridging (max_bridge_length={max_bridge_length}fr continuity_px={continuity_px:.1f}({continuity_mode}) "
                  f"anat_tol={anat_tol} exchange_ratio_min={exchange_ratio_min} head_sep_min={head_sep_mult}*d_ref={head_sep_mult*d_ref:.1f}):")
            for B in bridge_log:
                gs, ge = B['gap']
                ad = '-' if B['anat_dist'] is None else f"{B['anat_dist']:.1f}"; hs = '-' if B['head_sep'] is None else f"{B['head_sep']:.1f}"
                sm = '-' if B['same'] is None else f"{B['same']:.0f}"; cr = '-' if B['cross'] is None else f"{B['cross']:.0f}"
                ie = '-' if np.isnan(B['imp_enter']) else f"{B['imp_enter']:.1f}"; ix = '-' if np.isnan(B['imp_exit']) else f"{B['imp_exit']:.1f}"
                wh = '-' if B['win_hsep'] is None else f"{B['win_hsep']:.0f}"
                print(f"  [{gs},{ge}] len{B['length']:>4}")
                print(f"      anat: dist={ad} sep={hs} -> {B['anat']}")
                print(f"      exch@{B['exch_offsets']} det{B['exch_edges_detected']} same={sm} cross={cr} -> {B['exch_verdict']} ({B['exch_reason']})")
                print(f"      implant: enter={ie} exit={ix} median={B['imp_median']} head_sep={wh} -> {B['imp_verdict']};  track_cont={B['track_cont']}")
                print(f"      => {B['decision']}  {B['why']}")
        print(f"\napplied body-swap segments: {applied_segs}   frames swapped: {frames_swapped}")
        if write:
            print(f"wrote: {out_path}")
    return result


def suppress_phantom_implants(full_df, d_ref, out_path=None, implant_conf=0.8,
                              head_conf=0.6, far_mult=3.0, observer_name=None,
                              demonstrator_name=None, implant_bp="implant",
                              head_bp="head", write=False, verbose=True):
    """Suppress fabricated (phantom) implant detections on the demonstrator track.

    Run this AFTER correct_identity, on the identity-corrected tracks, so "demonstrator"
    really is the non-implanted animal. The demonstrator has no implant, so any confident
    implant on its track is wrong in one of two ways:

      phantom       implant is farther than far_mult*d_ref from EVERY confidently-detected
                    head -> fabricated. SUPPRESSED: coords set to NaN, likelihood to 0.0
                    (the same representation the _el.h5 already uses for a missing keypoint).
      contact-steal implant is within far_mult*d_ref of the observer's head -> it is the
                    observer's real implant filed in the wrong column. NOT suppressed, only
                    counted. (Open option, NOT implemented: move it to the observer column
                    instead of leaving it.)

    Guard against suppressing on missing evidence: if NO head is confidently detected
    (likelihood > head_conf) in a frame, plausibility cannot be judged, so the implant is
    left untouched. A missing head never causes suppression.

    Threshold is derived from the data, not hardcoded: far_thresh = far_mult * d_ref.
    far_mult defaults to 3.0 (a real implant sits ~1x d_ref from its own head, so 3x means
    clearly fabricated). Raise far_mult to suppress less (more conservative), lower it to
    suppress more. Only the demonstrator implant is ever modified; the observer implant and
    all other keypoints are untouched.

    Returns a dict with suppressed_df, the per-frame log, segment rollup, counts, and the
    resolved far_thresh. Writes only if write=True.
    """
    scorer = full_df.columns.get_level_values(0)[0]
    df = full_df[scorer]
    inds = list(dict.fromkeys(df.columns.get_level_values(0)))
    obs = observer_name or next((i for i in inds if "observer" in str(i).lower()), inds[0])
    dem = demonstrator_name or next((i for i in inds if i != obs), None)
    if dem is None:
        raise ValueError(f"need two individuals; found {inds}")
    if d_ref is None or (isinstance(d_ref, float) and np.isnan(d_ref)):
        raise ValueError("suppress_phantom_implants needs a valid d_ref")
    N = len(df)
    far_thresh = far_mult * d_ref

    def A(ind, bp, c): return df[ind][bp][c].to_numpy()
    dem_iL = A(dem, implant_bp, "likelihood")
    dem_ix, dem_iy = A(dem, implant_bp, "x"), A(dem, implant_bp, "y")
    oh_x, oh_y, oh_L = A(obs, head_bp, "x"), A(obs, head_bp, "y"), A(obs, head_bp, "likelihood")
    dh_x, dh_y, dh_L = A(dem, head_bp, "x"), A(dem, head_bp, "y"), A(dem, head_bp, "likelihood")

    rows = []
    for f in range(N):
        if not (dem_iL[f] > implant_conf) or not np.isfinite(dem_ix[f]):
            continue
        oh_ok = bool(oh_L[f] > head_conf and np.isfinite(oh_x[f]))
        dh_ok = bool(dh_L[f] > head_conf and np.isfinite(dh_x[f]))
        d_obs = float(np.hypot(dem_ix[f]-oh_x[f], dem_iy[f]-oh_y[f])) if oh_ok else np.nan
        d_dem = float(np.hypot(dem_ix[f]-dh_x[f], dem_iy[f]-dh_y[f])) if dh_ok else np.nan
        if not oh_ok and not dh_ok:
            action = "skip-no-head-guard"
        else:
            near = [d for d in (d_obs, d_dem) if not np.isnan(d) and d <= far_thresh]
            if not near:
                action = "SUPPRESS-phantom"
            elif oh_ok and not np.isnan(d_obs) and d_obs <= far_thresh and (np.isnan(d_dem) or d_obs <= d_dem):
                action = "keep-contact-steal"
            else:
                action = "keep-near-demonstrator-head"
        rows.append(dict(frame=int(f), action=action,
                         d_obs=None if np.isnan(d_obs) else round(d_obs, 1),
                         d_dem=None if np.isnan(d_dem) else round(d_dem, 1),
                         obs_head=oh_ok, dem_head=dh_ok))

    sup_frames = [r["frame"] for r in rows if r["action"] == "SUPPRESS-phantom"]
    suppressed = full_df.copy()
    for c, val in (("x", np.nan), ("y", np.nan), ("likelihood", 0.0)):
        idx = suppressed.columns.get_loc((scorer, dem, implant_bp, c))
        if sup_frames:
            suppressed.iloc[sup_frames, idx] = val

    seg, i = [], 0
    while i < len(sup_frames):
        j = i
        while j+1 < len(sup_frames) and sup_frames[j+1] == sup_frames[j]+1:
            j += 1
        seg.append((sup_frames[i], sup_frames[j]))
        i = j+1

    n_contact = sum(r["action"] == "keep-contact-steal" for r in rows)
    n_neardem = sum(r["action"] == "keep-near-demonstrator-head" for r in rows)
    n_skip = sum(r["action"] == "skip-no-head-guard" for r in rows)

    if out_path is None and write:
        out_path = "phantom_suppressed.h5"
    if write:
        suppressed.to_hdf(out_path, key="df_with_missing", mode="w", format="table")

    if verbose:
        print("=== phantom-implant suppression (demonstrator track, post identity-correction) ===")
        print(f"observer/demons.: {obs} / {dem}")
        print(f"d_ref={d_ref:.1f}  far_mult={far_mult}  far_thresh={far_thresh:.1f}px "
              f"(suppress only if implant > far_thresh from EVERY detected head)")
        print(f"implant_conf={implant_conf}  head_conf={head_conf}")
        print(f"demonstrator-implant frames evaluated: {len(rows)}")
        print(f"  SUPPRESS (phantom)               : {len(sup_frames)} frames, {len(seg)} segment(s)")
        print(f"  keep (contact-steal, near OBS head): {n_contact} frames  [open option: move to observer column, NOT implemented]")
        print(f"  keep (near demonstrator head)     : {n_neardem} frames")
        print(f"  skip (no confident head, guard)   : {n_skip} frames")
        if seg:
            print("\nphantom segments to suppress:")
            print(f"{'segment':>16} {'n':>4} {'medImp->obsHd':>13} {'medImp->demHd':>13} {'obsHd det':>10} {'demHd det':>10}")
            for s, e in seg:
                sub = [r for r in rows if s <= r["frame"] <= e and r["action"] == "SUPPRESS-phantom"]
                mo = np.nanmedian([r["d_obs"] for r in sub if r["d_obs"] is not None]) if any(r["d_obs"] is not None for r in sub) else np.nan
                md = np.nanmedian([r["d_dem"] for r in sub if r["d_dem"] is not None]) if any(r["d_dem"] is not None for r in sub) else np.nan
                no = sum(r["obs_head"] for r in sub); nd = sum(r["dem_head"] for r in sub)
                mo_s = "-" if np.isnan(mo) else f"{mo:.1f}"; md_s = "-" if np.isnan(md) else f"{md:.1f}"
                print(f"{f'[{s},{e}]':>16} {e-s+1:4d} {mo_s:>13} {md_s:>13} {f'{no}/{e-s+1}':>10} {f'{nd}/{e-s+1}':>10}")
        if write:
            print(f"\nwrote: {out_path}")
        else:
            print("\nwrite=False: nothing written.")

    return dict(suppressed_df=suppressed, log=rows, suppress_segments=seg,
                n_suppressed=len(sup_frames), n_contact_steal=n_contact,
                n_near_dem=n_neardem, n_skip_no_head=n_skip,
                far_thresh=far_thresh, d_ref=d_ref, out_path=out_path if write else None)


if __name__ == "__main__":
    BASE = "/Users/dhiaa/Desktop/Dhiaa_Video"
    TEST = f"{BASE}/NoZZZ_test90DLC_Resnet50_SocialGroomingJul1shuffle1_snapshot_best-100_el.h5"
    MANUAL = f"{BASE}/NoZZZ_test90DLC_Resnet50_SocialGroomingJul1shuffle1_snapshot_best-100_el_IDFIXED.h5"
    AUTO = f"{BASE}/NoZZZ_test90DLC_Resnet50_SocialGroomingJul1shuffle1_snapshot_best-100_el_IDFIXED_auto.h5"

    res = correct_identity(TEST, out_path=AUTO)

    print("\n=== reproduction check vs manual result ===")
    ok_seg = res["applied_segments"] == [(0, 700)]
    print(f"applied segments == [(0,700)] : {ok_seg}")
    a = pd.read_hdf(AUTO)
    b = pd.read_hdf(MANUAL)
    ok_ident = a.equals(b)
    print(f"auto output byte-identical to manual IDFIXED.h5 : {ok_ident}")

    print("\n=== phantom-suppression regression (test clip) ===")
    sup = suppress_phantom_implants(res["corrected_df"], d_ref=res["d_ref"],
                                    far_mult=3.0, write=False, verbose=False)
    ok_phantom = sup["suppress_segments"] == [(50, 50)]
    print(f"suppresses exactly frame 50 (the clip's one two-implant phantom) : {ok_phantom}")
    print(f"  (segments={sup['suppress_segments']}  n={sup['n_suppressed']})")

    print(f"\nOVERALL: {'PASS' if ok_seg and ok_ident and ok_phantom else 'FAIL'}")
