# podcast-ad-removal

Quick vibe code to make my podcasts more enjoyable. When I looked for a tool to do this everyone was using wispr and an LLM to detect ads which did not seem very elegant. I get the need for heavy AI solutions with tight ad integration, but the majority of ads are spliced in and can be detected way more efficiently.

Find and strip repeated ad segments from a podcast archive.

No transcription, no LLM. Ads are detected by the fact that the same audio
appears in more than one episode: dynamically-inserted spots and prerecorded
host reads are byte-for-byte the same waveform every time they run, while
actual show content never repeats.

## Method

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

## Usage

```
python adfind.py index  ~/podcasts/showname
python adfind.py find   ~/podcasts/showname
python adfind.py review ~/podcasts/showname
# edit ads.json: set "keep": true on anything you want to preserve
# (the theme music will show up here -- it repeats too)
python adfind.py cut    ~/podcasts/showname -o ~/podcasts/showname/clean
```

Tuning knobs that matter:

- `--min-dur` minimum ad length in seconds (default 12)
- `--min-eps` how many other episodes must contain it (default 2)
- `--min-hits` fraction of frames that must hash-match (default 0.15)
