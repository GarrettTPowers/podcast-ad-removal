#!/usr/bin/env python3
"""
adfind.py - find and strip repeated ad segments from a podcast archive.

No transcription, no LLM. Ads are detected by the fact that the same audio
appears in more than one episode: dynamically-inserted spots and prerecorded
host reads are byte-for-byte the same waveform every time they run, while
actual show content never repeats.

Method
------
1. Decode each episode to mono 11025 Hz.
2. Hash every 46 ms frame with a Haitsma-Kalker style robust fingerprint
   (sign of the second-order difference of 33 log-spaced band energies).
   Stable under re-encoding, unique to the waveform.
3. Build a global sorted index hash -> (episode, frame).
4. For each episode, vote on (reference_episode, time_offset) pairs. A
   repeated segment shows up as a dense cluster at one constant offset.
5. Split clusters into contiguous runs; keep long ones seen in >= N episodes.
6. Snap cut points to the nearest local RMS minimum.
7. Cut losslessly with ffmpeg -c copy.

Requires: numpy, and ffmpeg + ffprobe on PATH.

Usage
-----
    python adfind.py index  ~/podcasts/showname
    python adfind.py find   ~/podcasts/showname
    python adfind.py review ~/podcasts/showname
    # edit ads.json: set "keep": true on anything you want to preserve
    # (the theme music will show up here -- it repeats too)
    python adfind.py cut    ~/podcasts/showname -o ~/podcasts/showname/clean

Tuning knobs that matter:
    --min-dur   minimum ad length in seconds (default 12)
    --min-eps   how many other episodes must contain it (default 2)
    --min-hits  fraction of frames that must hash-match (default 0.15)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- constants

SR = 11025
NFFT = 2048                      # 186 ms analysis window
HOP = 512                        # 46 ms hop -> 4x overlap, shift tolerant
FPS = SR / HOP                   # 21.53 frames per second
NBANDS = 33                      # -> 32 bits per frame
FMIN, FMAX = 200.0, 4000.0
SILENCE_RMS = 10 ** (-55 / 20)   # frames quieter than this are dropped
QUERY_SHIFTS = (0, HOP // 4, HOP // 2, 3 * HOP // 4)
MAX_HASH_REPEAT = 500            # drop hashes this common (room tone, silence)
DELTA_TOL = 2                    # frames of slop when clustering offsets
GAP_TOL = 1.0                    # seconds of unmatched audio inside one run

CACHE = ".adfind"
ADS_JSON = "ads.json"
AUDIO_EXT = {".mp3", ".m4a", ".mp4", ".aac", ".ogg", ".opus", ".flac", ".wav"}


# ------------------------------------------------------------------ helpers

def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def need_tools() -> None:
    for t in ("ffmpeg", "ffprobe"):
        if shutil.which(t) is None:
            die(f"{t} not found on PATH")


def episodes(root: Path) -> list[Path]:
    files = sorted(p for p in root.iterdir()
                   if p.is_file() and p.suffix.lower() in AUDIO_EXT)
    if not files:
        die(f"no audio files in {root}")
    return files


def probe(path: Path, field: str) -> str:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", f"format={field}",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True)
    return out.stdout.strip()


def duration(path: Path) -> float:
    try:
        return float(probe(path, "duration"))
    except ValueError:
        die(f"could not read duration of {path.name}")


def bitrate(path: Path) -> int:
    try:
        return max(64000, min(320000, int(probe(path, "bit_rate"))))
    except ValueError:
        return 128000


def decode(path: Path) -> np.ndarray:
    """Decode first audio stream to mono int16 at SR."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
           "-map", "0:a:0", "-ac", "1", "-ar", str(SR),
           "-f", "s16le", "-acodec", "pcm_s16le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        die(f"ffmpeg failed on {path.name}: "
            f"{proc.stderr.decode(errors='replace')[:300]}")
    return np.frombuffer(proc.stdout, dtype="<i2")


# -------------------------------------------------------------- fingerprint

_BAND_BINS = np.unique(
    np.round(np.geomspace(FMIN, FMAX, NBANDS + 1) * NFFT / SR).astype(int))
if len(_BAND_BINS) != NBANDS + 1:
    _BAND_BINS = np.linspace(
        round(FMIN * NFFT / SR), round(FMAX * NFFT / SR), NBANDS + 1
    ).round().astype(int)
_WIN = np.hanning(NFFT).astype(np.float32)


def fingerprint(x: np.ndarray, block: int = 1024):
    """int16 samples -> (uint32 hashes, float32 rms envelope), aligned per frame.

    Frame i of the output covers samples [i*HOP, i*HOP + NFFT); the hash
    encodes the change between frame i and frame i+1.
    """
    n = 1 + (len(x) - NFFT) // HOP
    if n < 2:
        return np.zeros(0, np.uint32), np.zeros(0, np.float32)

    energy = np.empty((n, NBANDS), np.float32)
    rms = np.empty(n, np.float32)
    offs = np.arange(NFFT)

    for s in range(0, n, block):
        e = min(n, s + block)
        idx = offs[None, :] + HOP * np.arange(s, e)[:, None]
        fr = x[idx].astype(np.float32) / 32768.0
        rms[s:e] = np.sqrt(np.maximum((fr * fr).mean(axis=1), 0.0))
        spec = np.fft.rfft(fr * _WIN, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        cum = np.concatenate(
            [np.zeros((e - s, 1), np.float32), np.cumsum(power, axis=1)], axis=1)
        energy[s:e] = cum[:, _BAND_BINS[1:]] - cum[:, _BAND_BINS[:-1]]

    log_e = np.log(energy + 1e-9)
    dband = log_e[:, :-1] - log_e[:, 1:]        # (n, 32)
    bits = (dband[1:] - dband[:-1]) > 0         # (n-1, 32)

    h = np.zeros(bits.shape[0], np.uint32)
    for i in range(32):
        h |= bits[:, i].astype(np.uint32) << np.uint32(i)

    return h, rms[:-1].copy()


# -------------------------------------------------------------------- index

def cmd_index(args) -> None:
    root = Path(args.dir).expanduser().resolve()
    cache = root / CACHE
    cache.mkdir(exist_ok=True)
    files = episodes(root)

    for k, path in enumerate(files, 1):
        dest = cache / (path.stem + ".npz")
        if dest.exists() and not args.force:
            print(f"[{k}/{len(files)}] cached  {path.name}")
            continue
        print(f"[{k}/{len(files)}] hashing {path.name}", flush=True)
        h, rms = fingerprint(decode(path))
        np.savez_compressed(dest, hashes=h, rms=rms.astype(np.float32),
                            duration=np.float32(duration(path)))
    print(f"indexed {len(files)} episodes into {cache}")


def load_index(root: Path, files: list[Path]):
    cache = root / CACHE
    per_ep, dur = [], []
    for path in files:
        f = cache / (path.stem + ".npz")
        if not f.exists():
            die(f"missing fingerprint for {path.name} - run 'index' first")
        z = np.load(f)
        per_ep.append((z["hashes"], z["rms"]))
        dur.append(float(z["duration"]))
    return per_ep, dur


def build_table(per_ep):
    """Sorted global hash table, with silent and over-common hashes removed."""
    hs, eps, ts = [], [], []
    for i, (h, rms) in enumerate(per_ep):
        keep = np.flatnonzero(rms >= SILENCE_RMS)
        hs.append(h[keep])
        eps.append(np.full(keep.size, i, np.int32))
        ts.append(keep.astype(np.int32))

    H = np.concatenate(hs)
    E = np.concatenate(eps)
    T = np.concatenate(ts)

    order = np.argsort(H, kind="stable")
    H, E, T = H[order], E[order], T[order]

    uniq, start, count = np.unique(H, return_index=True, return_counts=True)
    hot = uniq[count > MAX_HASH_REPEAT]
    if hot.size:
        drop = np.zeros(H.size, bool)
        for s, c in zip(start[count > MAX_HASH_REPEAT],
                        count[count > MAX_HASH_REPEAT]):
            drop[s:s + c] = True
        H, E, T = H[~drop], E[~drop], T[~drop]
        print(f"  dropped {hot.size} over-common hashes "
              f"({int(drop.sum()):,} entries)")
    return H, E, T


def expand(lo, hi):
    """Turn per-query [lo, hi) index ranges into a flat array of positions."""
    counts = (hi - lo).astype(np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, np.int64), counts
    starts = np.repeat(lo.astype(np.int64), counts)
    base = np.repeat(np.cumsum(counts) - counts, counts)
    return starts + (np.arange(total) - base), counts


def runs_from(frames: np.ndarray, gap: int, min_len: int):
    """Split sorted frame numbers into contiguous runs."""
    if frames.size == 0:
        return []
    frames = np.unique(frames)
    brk = np.flatnonzero(np.diff(frames) > gap)
    out, lo = [], 0
    for b in list(brk) + [frames.size - 1]:
        hi = b if b != frames.size - 1 else frames.size - 1
        seg = frames[lo:hi + 1]
        if seg.size and (seg[-1] - seg[0]) >= min_len:
            out.append((int(seg[0]), int(seg[-1]), int(seg.size)))
        lo = hi + 1
    return out


def cmd_find(args) -> None:
    root = Path(args.dir).expanduser().resolve()
    files = episodes(root)
    if len(files) < 2:
        die("need at least 2 episodes - repetition is the whole signal here")

    per_ep, durs = load_index(root, files)
    print(f"building index over {len(files)} episodes...")
    H, E, T = build_table(per_ep)
    print(f"  {H.size:,} usable frames indexed")

    gap = int(GAP_TOL * FPS)
    min_span = int(args.min_dur * FPS)
    min_hits = max(8, int(args.min_dur * FPS * args.min_hits))

    result = {}
    for qi, path in enumerate(files):
        raw = decode(path)
        hits = {}  # (ref_ep, delta_frames) -> list of query frame numbers

        for shift in QUERY_SHIFTS:
            hq, rq = fingerprint(raw[shift:])
            keep = np.flatnonzero(rq >= SILENCE_RMS)
            if keep.size == 0:
                continue
            hq, tq = hq[keep], keep.astype(np.int64)

            lo = np.searchsorted(H, hq, "left")
            hi = np.searchsorted(H, hq, "right")
            pos, counts = expand(lo, hi)
            if pos.size == 0:
                continue

            ref_ep = E[pos]
            ref_t = T[pos].astype(np.int64)
            q_t = np.repeat(tq, counts)

            good = ref_ep != qi
            if not good.any():
                continue
            ref_ep, ref_t, q_t = ref_ep[good], ref_t[good], q_t[good]
            delta = q_t - ref_t

            for ep, d, qt in zip(ref_ep.tolist(), delta.tolist(), q_t.tolist()):
                hits.setdefault((ep, d), []).append(qt)

        # cluster (ref_ep, delta) bins that differ by only a frame or two
        segments = []
        keys = sorted(hits)
        i = 0
        while i < len(keys):
            j = i + 1
            frames = list(hits[keys[i]])
            while (j < len(keys) and keys[j][0] == keys[i][0]
                   and keys[j][1] - keys[j - 1][1] <= DELTA_TOL):
                frames.extend(hits[keys[j]])
                j += 1
            arr = np.asarray(frames, np.int64)
            if arr.size >= min_hits:
                ref = keys[i][0]
                for a, b, cnt in runs_from(arr, gap, min_span):
                    if cnt >= min_hits:
                        segments.append((a / FPS, b / FPS, ref))
            i = j

        merged = merge_segments(segments, args.min_eps, args.min_dur)
        dur = durs[qi]

        flagged = sum(s["end"] - s["start"] for s in merged if not s["keep"])
        if dur and flagged > 0.5 * dur:
            print(f"  ! {path.name}: {flagged/dur:.0%} flagged - "
                  f"check for duplicate uploads before cutting")

        result[path.name] = {"duration": round(dur, 3), "segments": merged}
        print(f"[{qi+1}/{len(files)}] {path.name}: "
              f"{len(merged)} repeated segment(s), "
              f"{flagged/60:.1f} min flagged as ads", flush=True)

    out = root / ADS_JSON
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")
    print("Review it (adfind.py review) and set \"keep\": true on anything "
          "you want to preserve before cutting.")


def merge_segments(segments, min_eps: int, min_dur: float):
    """Merge overlapping intervals, counting distinct reference episodes."""
    if not segments:
        return []
    segments = sorted(segments)
    groups = []
    cur_a, cur_b, refs = segments[0][0], segments[0][1], {segments[0][2]}
    for a, b, ref in segments[1:]:
        if a <= cur_b + 1.0:
            cur_b = max(cur_b, b)
            refs.add(ref)
        else:
            groups.append((cur_a, cur_b, refs))
            cur_a, cur_b, refs = a, b, {ref}
    groups.append((cur_a, cur_b, refs))

    return [{"start": round(a, 3), "end": round(b, 3),
             "episodes": len(r), "tag": "", "keep": False}
            for a, b, r in groups
            if len(r) >= min_eps and (b - a) >= min_dur]


# ------------------------------------------------------------------- review

def cmd_review(args) -> None:
    root = Path(args.dir).expanduser().resolve()
    data = json.loads((root / ADS_JSON).read_text())
    total = 0.0
    for name, info in data.items():
        segs = info["segments"]
        if not segs:
            continue
        print(f"\n{name}  ({info['duration']/60:.1f} min)")
        for s in segs:
            mark = "KEEP" if s.get("keep") else "cut "
            if not s.get("keep"):
                total += s["end"] - s["start"]
            print(f"  {mark} {fmt(s['start'])} - {fmt(s['end'])}  "
                  f"({s['end']-s['start']:5.1f}s, in {s['episodes']} other ep) "
                  f"{s['tag']}")
    print(f"\ntotal to remove: {total/60:.1f} minutes")


def fmt(t: float) -> str:
    return f"{int(t)//60:>3d}:{t % 60:05.2f}"


# ---------------------------------------------------------------------- cut

def snap(rms: np.ndarray, t: float, window: float = 0.5) -> float:
    """Move a cut point to the quietest frame within +/- window seconds."""
    if rms.size == 0:
        return t
    f = int(round(t * FPS))
    w = int(window * FPS)
    lo, hi = max(0, f - w), min(rms.size, f + w + 1)
    if hi <= lo:
        return t
    return (lo + int(np.argmin(rms[lo:hi]))) / FPS


def keep_ranges(cuts, dur: float, min_keep: float = 0.4):
    out, prev = [], 0.0
    for a, b in sorted(cuts):
        a, b = max(0.0, a), min(dur, b)
        if a - prev >= min_keep:
            out.append((prev, a))
        prev = max(prev, b)
    if dur - prev >= min_keep:
        out.append((prev, dur))
    return out


def cmd_cut(args) -> None:
    root = Path(args.dir).expanduser().resolve()
    outdir = Path(args.out).expanduser().resolve() if args.out else root / "clean"
    outdir.mkdir(parents=True, exist_ok=True)
    data = json.loads((root / ADS_JSON).read_text())
    cache = root / CACHE

    for name, info in data.items():
        src = root / name
        if not src.exists():
            print(f"skip (missing) {name}")
            continue

        npz = cache / (src.stem + ".npz")
        rms = np.load(npz)["rms"] if npz.exists() else np.zeros(0, np.float32)

        cuts = [(snap(rms, s["start"]) - args.pad, snap(rms, s["end"]) + args.pad)
                for s in info["segments"] if not s.get("keep")]
        dst = outdir / name
        if not cuts:
            shutil.copy2(src, dst)
            print(f"no cuts      {name}")
            continue

        segs = keep_ranges(cuts, info["duration"])
        if not segs:
            print(f"! everything flagged, skipping {name}")
            continue

        if args.dry_run:
            print(f"would cut {sum(b-a for a, b in cuts)/60:.1f} min "
                  f"from {name} ({len(segs)} pieces kept)")
            continue

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            parts = []
            for i, (a, b) in enumerate(segs):
                part = tmp / f"p{i:03d}{src.suffix}"
                cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y",
                       "-ss", f"{a:.3f}", "-t", f"{b-a:.3f}", "-i", str(src),
                       "-map", "0:a:0", "-map_metadata", "-1"]
                if args.reencode:
                    cmd += ["-c:a", "libmp3lame", "-b:a", str(bitrate(src))]
                else:
                    cmd += ["-c", "copy"]
                cmd += ["-write_xing", "0", str(part)]
                subprocess.run(cmd, check=True)
                parts.append(part)

            listing = tmp / "list.txt"
            listing.write_text(
                "".join(f"file '{p.as_posix()}'\n" for p in parts))
            subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-y",
                 "-f", "concat", "-safe", "0", "-i", str(listing),
                 "-i", str(src), "-map", "0:a:0", "-map_metadata", "1",
                 "-c", "copy", str(dst)], check=True)

        removed = sum(b - a for a, b in cuts)
        print(f"cut {removed/60:5.1f} min  {name}")

    print(f"\nclean files in {outdir}")


# --------------------------------------------------------------------- main

def main() -> None:
    need_tools()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("index", help="fingerprint every episode")
    a.add_argument("dir")
    a.add_argument("--force", action="store_true", help="re-hash cached files")
    a.set_defaults(func=cmd_index)

    b = sub.add_parser("find", help="locate repeated segments")
    b.add_argument("dir")
    b.add_argument("--min-dur", type=float, default=12.0,
                   help="shortest segment to report, seconds (default 12)")
    b.add_argument("--min-eps", type=int, default=2,
                   help="must appear in this many OTHER episodes (default 2)")
    b.add_argument("--min-hits", type=float, default=0.15,
                   help="fraction of frames that must hash-match (default .15)")
    b.set_defaults(func=cmd_find)

    c = sub.add_parser("review", help="print what would be cut")
    c.add_argument("dir")
    c.set_defaults(func=cmd_review)

    d = sub.add_parser("cut", help="write ad-free copies")
    d.add_argument("dir")
    d.add_argument("-o", "--out", default=None, help="output dir")
    d.add_argument("--pad", type=float, default=0.2,
                   help="widen each cut by this many seconds on both sides "
                        "so no ad residue survives (default 0.2)")
    d.add_argument("--reencode", action="store_true",
                   help="re-encode instead of stream copy")
    d.add_argument("--dry-run", action="store_true")
    d.set_defaults(func=cmd_cut)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()