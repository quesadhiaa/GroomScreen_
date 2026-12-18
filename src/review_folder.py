"""One folder per video holding everything the reviewer needs.

    review\\<stem>\\
        <stem>.mp4     browser-playable view copy
        bouts.csv      the bout table
        pose.json      overlay data
        README.txt     what to load

Flat names inside: the folder is the identifier.

THE VIEW COPY IS FOR REVIEW ONLY AND MUST NEVER FEED THE PIPELINE. It is lossy
(libx264 -profile:v high -pix_fmt yuv420p -crf 18); the lossless master stays
the pipeline input, and nothing here moves or rewrites the master.

Why the copy exists: the master is encoded -crf 0, which forces profile
High 4:4:4 Predictive. Browsers decode that profile; Windows Media Foundation
(Explorer thumbnails and preview, Movies & TV, double-click) CANNOT, and the
copy is also 1.5-6x smaller and hardware-decodable. Measured with a
same-source control - evidence in BLACK_SCREEN_CAUSE.md, history in
docs/DESIGN_NOTES.md. Firefox and Safari are untested. Corpus masters are
profile Main and decode everywhere; the copy is still produced for every
animal so the folder's contents never depend on the video's provenance.

The corpus masters are already lossy (Main, ~0.83 Mbps); crf 18 on them is a
second lossy generation. Fine for viewing - which is why the master, not the
copy, is the pipeline input.

SAR warning: the No141/No142 masters carry sample aspect ratio 1288:1287, so a
browser reports videoWidth 801 for the 800-wide video; corpus video is 1:1 and
reports 800. The reviewer is unaffected (it scales each axis from the pose
grid, never reading videoWidth), but code comparing videoWidth to the pose
grid's width is off by one on new-rig video only.

Width, height, frame rate and FRAME COUNT are asserted equal to the source
before the copy is kept: a copy one frame short puts every bout-table index
silently off by one from that point on.
"""

import hashlib
import json
import os
import shutil
import subprocess

FFMPEG = r"C:\Users\labuser\Documents\Repository\ffmpeg\bin\ffmpeg.exe"
FFPROBE = r"C:\Users\labuser\Documents\Repository\ffmpeg\bin\ffprobe.exe"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def probe(path, count_frames=True):
    args = [FFPROBE, "-v", "error", "-select_streams", "v:0"]
    if count_frames:
        args.append("-count_frames")
    args += ["-show_entries",
             "stream=width,height,r_frame_rate,avg_frame_rate,codec_name,"
             "profile,pix_fmt,nb_frames,nb_read_frames",
             "-of", "json", path]
    st = json.loads(subprocess.run(args, capture_output=True, text=True,
                                   timeout=3600).stdout)["streams"][0]
    n = st.get("nb_read_frames") or st.get("nb_frames") or 0
    return dict(width=int(st["width"]), height=int(st["height"]),
                r_frame_rate=st["r_frame_rate"], codec=st.get("codec_name"),
                profile=st.get("profile"), pix_fmt=st.get("pix_fmt"),
                n_frames=int(n))


class ViewCopyMismatch(RuntimeError):
    pass


def verify_copies(folder, pairs):
    """sha256-compare installed copies against their sources.

    pairs: iterable of (name_in_folder, source_path). Returns a list of
    failure strings, empty when every copy is byte-identical to its source.

    Exists because a review folder drifted from its sources once with nothing
    checking - a green test suite rewrote review/No108_Reunion on every run
    (E-30). The runner calls this at the point of use, after installing the
    copies; analysis/check_review_integrity.py calls it corpus-wide.
    """
    fails = []
    for name, src in pairs:
        dst = os.path.join(folder, name)
        if not os.path.exists(dst):
            fails.append(f"{name}: missing from {folder}")
            continue
        if not src or not os.path.exists(src):
            fails.append(f"{name}: source missing: {src}")
            continue
        got, want = sha256(dst), sha256(src)
        if got != want:
            fails.append(f"{name}: installed {got[:12]} != source "
                         f"{want[:12]} ({src})")
    return fails


def make_view_copy(src, dst, crf=18):
    """Browser-playable re-encode. Refuses to keep a copy that differs."""
    s = probe(src)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    cmd = [FFMPEG, "-v", "error", "-y", "-i", src,
           "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-crf", str(crf), "-preset", "medium",
           "-fps_mode", "passthrough", "-an", dst]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
    if r.returncode != 0:
        if os.path.exists(dst) and os.path.getsize(dst) == 0:
            os.remove(dst)
        raise RuntimeError(f"view-copy encode failed:\n{r.stderr[-3000:]}")
    d = probe(dst)
    bad = []
    for k in ("width", "height", "r_frame_rate", "n_frames"):
        if s[k] != d[k]:
            bad.append(f"{k}: source {s[k]} != view copy {d[k]}")
    if bad:
        os.remove(dst)
        raise ViewCopyMismatch(
            "view copy differs from the source and was deleted:\n  "
            + "\n  ".join(bad)
            + "\nA view copy with a different frame count would put every "
              "bout-table index silently off.")
    return dict(source=s, view=d, path=dst, sha256=sha256(dst))


def build(stem, video, bouts_csv, pose_json, review_root, fps=None,
          n_intervals=None, flagged_fraction=None, crf=18):
    """Create review/<stem>/ and return a summary dict."""
    folder = os.path.join(review_root, stem)
    os.makedirs(folder, exist_ok=True)

    vc = make_view_copy(video, os.path.join(folder, f"{stem}.mp4"), crf=crf)

    b_dst = os.path.join(folder, "bouts.csv")
    shutil.copyfile(bouts_csv, b_dst)
    p_dst = None
    if pose_json and os.path.exists(pose_json):
        p_dst = os.path.join(folder, "pose.json")
        shutil.copyfile(pose_json, p_dst)

    if fps is None:
        num, _, den = vc["view"]["r_frame_rate"].partition("/")
        fps = float(num) / float(den or 1)
    if n_intervals is None:
        with open(b_dst, encoding="utf-8") as fh:
            n_intervals = max(0, sum(1 for _ in fh) - 1)
    frac = ("%.1f%%" % (100 * flagged_fraction)) if flagged_fraction is not None \
        else "n/a"

    # Four loading lines, then a provenance block: every copy traceable to its
    # source by sha256.
    lines = [
        f"Video:        {stem}.mp4",
        f"Bout table:   bouts.csv",
        f"Pose overlay: pose.json  (optional, press O)"
        if p_dst else "Pose overlay: (none)",
        f"fps: {fps:g}   intervals: {n_intervals}   flagged: {frac}",
        "",
        "-- provenance ------------------------------------------------------",
        f"{stem}.mp4 is a LOSSY VIEW COPY for review only. Never feed it to the",
        "pipeline. The lossless master is the pipeline input and is unchanged:",
        f"  master     {video}",
        f"             sha256 {sha256(video)}",
        f"             {vc['source']['profile']}, {vc['source']['n_frames']} frames",
        f"  view copy  sha256 {vc['sha256']}",
        f"             {vc['view']['profile']}, {vc['view']['n_frames']} frames, crf {crf}",
        f"  bouts.csv  from {bouts_csv}",
        f"             sha256 {sha256(bouts_csv)}",
    ]
    if p_dst:
        lines += [f"  pose.json  from {pose_json}",
                  f"             sha256 {sha256(pose_json)}"]
    lines += ["",
              "width, height, frame rate and frame count were asserted equal",
              "between master and view copy before this folder was written."]
    with open(os.path.join(folder, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    return dict(folder=folder, video=vc["path"], view_sha256=vc["sha256"],
                master_profile=vc["source"]["profile"],
                view_profile=vc["view"]["profile"],
                n_frames=vc["view"]["n_frames"],
                bouts=b_dst, pose=p_dst, n_intervals=n_intervals)
