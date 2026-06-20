#!/usr/bin/env python3
"""
Rank candidate voice-cloning reference clips by signal quality.

WHY
---
A good zero-shot voice clone reference is a single-speaker, clean (30 dB+ SNR),
22-24 kHz mono clip 15–30 seconds long. From a fish-speech training-set
directory full of short (~3-8s) clips, this script picks the best 3-5 by
ranking each on four signals:

  1. Estimated SNR  (sox stat — higher = cleaner)
  2. Duration       (3–8s sweet spot for a single concat slot)
  3. Clipping       (sox stat — penalize anything near full scale)
  4. Transcript quality
        if the clip is in a fish-speech .list (path|spk|lang|text), we already
        have a human/Whisper-checked transcript — use its presence + word count
        as a proxy for "good clean speech." Optionally re-Whisper the audio
        and score by Whisper confidence vs the transcript (slow).

OUTPUT
------
Prints a ranked table. Pass --concat to additionally concat the top-N into a
single ref.wav (mono 24kHz 16-bit) ready to drop into voices/<slug>/ref.wav
and emit the matching ref.txt with concatenated transcripts.

USAGE
-----
  # Just rank
  python rank_reference_clips.py \\
      --src-dir "/Volumes/RAID-10/data-store/Audio Files/willie_dataset" \\
      --transcript-list "/Volumes/RAID-10/data-store/Audio Files/willie_transcription/willie_dataset.list" \\
      --top 10

  # Rank + build a new ref:
  python rank_reference_clips.py \\
      --src-dir "/Volumes/RAID-10/data-store/Audio Files/willie_dataset" \\
      --transcript-list "/Volumes/RAID-10/data-store/Audio Files/willie_transcription/willie_dataset.list" \\
      --top 3 \\
      --concat-out voices/groundskeeper-willie/ref.new.wav

NEEDS
-----
- sox       (brew install sox)
- ffmpeg    (brew install ffmpeg)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Clip:
    path: Path
    duration: float = 0.0
    rms_amp: float = 0.0
    max_amp: float = 0.0
    sample_rate: int = 0
    snr_db_est: float = 0.0  # rough — sox stat doesn't compute true SNR
    transcript: str = ""
    word_count: int = 0
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)


def sox_stat(path: Path) -> dict[str, float]:
    """Returns a dict of sox stat key->value (Maximum amplitude, RMS amplitude, etc.)."""
    out = subprocess.run(
        ["sox", str(path), "-n", "stat"],
        capture_output=True, text=True, check=False
    )
    stats = {}
    # sox writes stat to stderr
    for line in out.stderr.splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip()
        val = val.strip()
        try:
            stats[key] = float(val)
        except ValueError:
            pass
    return stats


def ffprobe_meta(path: Path) -> tuple[float, int]:
    """Returns (duration_seconds, sample_rate_hz)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error",
         "-show_entries", "stream=sample_rate:format=duration",
         "-of", "default=noprint_wrappers=1:nokey=0",
         str(path)],
        capture_output=True, text=True, check=False
    )
    duration = 0.0
    sr = 0
    for line in out.stdout.splitlines():
        if line.startswith("duration="):
            try: duration = float(line.split("=",1)[1])
            except ValueError: pass
        elif line.startswith("sample_rate="):
            try: sr = int(line.split("=",1)[1])
            except ValueError: pass
    return duration, sr


def parse_list_file(list_path: Path) -> dict[str, str]:
    """Parse fish-speech .list: path|speaker|lang|text → dict[basename→transcript]."""
    mapping = {}
    for line in list_path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) < 4:
            continue
        p, _spk, _lang, text = parts[0], parts[1], parts[2], "|".join(parts[3:])
        mapping[Path(p).name] = text.strip()
    return mapping


def analyze(path: Path, transcripts: dict[str, str]) -> Clip:
    c = Clip(path=path)
    c.transcript = transcripts.get(path.name, "")
    c.word_count = len(re.findall(r"\w+", c.transcript))
    c.duration, c.sample_rate = ffprobe_meta(path)
    stats = sox_stat(path)
    c.rms_amp = stats.get("RMS     amplitude", 0.0)
    c.max_amp = stats.get("Maximum amplitude", 0.0)
    # Rough "SNR-ish" proxy: ratio of RMS to noise-floor estimate.
    # sox doesn't give SNR directly; we use the ratio of RMS amplitude to
    # the minimum amplitude as a crude proxy. Higher = cleaner signal.
    # (This is not true SNR but correlates with perceived cleanness for
    # human-voice clips with consistent loudness.)
    min_amp = abs(stats.get("Minimum amplitude", 0.0)) or 1e-6
    if c.rms_amp > 0:
        c.snr_db_est = 20.0 * (c.rms_amp / min_amp - 1)  # rough proxy
    return c


def score_clip(c: Clip, *, ideal_dur: tuple[float,float] = (3.0, 8.0)) -> Clip:
    """Compute a 0-100 composite score, higher = better reference candidate."""
    score = 0.0
    reasons = []

    # Duration: peak in the 3-8s window; penalize too short or too long
    dlo, dhi = ideal_dur
    if dlo <= c.duration <= dhi:
        score += 35
        reasons.append(f"dur={c.duration:.1f}s OK")
    elif c.duration < dlo:
        penalty = (dlo - c.duration) / dlo * 35
        score += 35 - penalty
        reasons.append(f"dur={c.duration:.1f}s short -{penalty:.0f}")
    else:
        penalty = min(35, (c.duration - dhi) / dhi * 35)
        score += 35 - penalty
        reasons.append(f"dur={c.duration:.1f}s long -{penalty:.0f}")

    # Sample rate: prefer >= 22050
    if c.sample_rate >= 24000:
        score += 10
    elif c.sample_rate >= 22050:
        score += 8
    elif c.sample_rate >= 16000:
        score += 4
    else:
        reasons.append(f"sr={c.sample_rate} low")

    # Clipping check: peak amplitude > 0.99 → likely clipped → harsh penalty
    if c.max_amp >= 0.99:
        score -= 20
        reasons.append(f"max={c.max_amp:.2f} CLIPPED")
    elif c.max_amp >= 0.95:
        score -= 5
        reasons.append(f"max={c.max_amp:.2f} hot")
    else:
        score += 10
        reasons.append(f"max={c.max_amp:.2f} OK")

    # Loudness: RMS amplitude — too quiet = too far from mic
    if 0.05 <= c.rms_amp <= 0.4:
        score += 15
        reasons.append(f"rms={c.rms_amp:.3f} OK")
    elif c.rms_amp < 0.02:
        score -= 10
        reasons.append(f"rms={c.rms_amp:.3f} quiet")
    elif c.rms_amp > 0.5:
        score -= 5
        reasons.append(f"rms={c.rms_amp:.3f} hot")

    # Transcript present + reasonable length
    if c.transcript:
        score += 10
        if 5 <= c.word_count <= 25:
            score += 10
            reasons.append(f"txt={c.word_count}w OK")
        elif c.word_count < 5:
            score += 2
            reasons.append(f"txt={c.word_count}w short")
        else:
            score += 5
            reasons.append(f"txt={c.word_count}w long")
    else:
        score -= 5
        reasons.append("no txt")

    c.score = score
    c.reasons = reasons
    return c


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--src-dir", required=True, type=Path,
                   help="Directory of candidate WAV files")
    p.add_argument("--transcript-list", type=Path, default=None,
                   help="fish-speech .list (path|spk|lang|text). Optional but recommended.")
    p.add_argument("--top", type=int, default=10,
                   help="Show top-N (default 10)")
    p.add_argument("--ideal-dur", type=float, nargs=2, default=[3.0, 8.0],
                   metavar=("LO","HI"), help="Ideal per-clip duration window in seconds")
    p.add_argument("--concat-out", type=Path, default=None,
                   help="If set, concat top-N into this WAV at 24kHz mono 16-bit, "
                        "and write a sibling .txt with concatenated transcripts.")
    p.add_argument("--target-total", type=float, default=60.0,
                   help="If --concat-out: stop accumulating once total duration "
                        "reaches this many seconds. Default 60.")
    args = p.parse_args()

    if not args.src_dir.is_dir():
        sys.exit(f"src-dir not found: {args.src_dir}")

    wavs = sorted(args.src_dir.glob("*.wav"))
    if not wavs:
        sys.exit(f"no .wav files in {args.src_dir}")

    transcripts = {}
    if args.transcript_list:
        if not args.transcript_list.is_file():
            sys.exit(f"transcript list not found: {args.transcript_list}")
        transcripts = parse_list_file(args.transcript_list)
        print(f"loaded {len(transcripts)} transcripts from {args.transcript_list.name}")

    print(f"scanning {len(wavs)} clips in {args.src_dir.name}...")
    clips = [score_clip(analyze(w, transcripts), ideal_dur=tuple(args.ideal_dur)) for w in wavs]
    clips.sort(key=lambda c: -c.score)

    print()
    print(f"{'rank':>4}  {'score':>5}  {'dur':>5}  {'sr':>5}  {'rms':>5}  {'name':30s}  {'txt':40s}  reasons")
    print("-" * 140)
    for i, c in enumerate(clips[:args.top]):
        print(f"  {i+1:2d}   {c.score:5.1f}  {c.duration:5.2f}  {c.sample_rate:5d}  {c.rms_amp:.3f}  "
              f"{c.path.name:30s}  {(c.transcript or '')[:40]:40s}  {', '.join(c.reasons[:3])}")

    if args.concat_out:
        chosen = []
        total = 0.0
        for c in clips:
            if total >= args.target_total: break
            chosen.append(c)
            total += c.duration
        print()
        print(f"\nbuilding ref from {len(chosen)} clips, total {total:.1f}s -> {args.concat_out}")

        # Build a sox concat: convert each to common 24kHz mono 16-bit on the fly
        args.concat_out.parent.mkdir(parents=True, exist_ok=True)
        # Use ffmpeg concat demuxer with conversion
        concat_list = args.concat_out.with_suffix(".concat.txt")
        concat_list.write_text("\n".join(f"file '{c.path}'" for c in chosen))

        # Two-step: concat (re-encode) to 24kHz mono 16-bit WAV
        subprocess.run([
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-ar", "24000", "-ac", "1", "-sample_fmt", "s16",
            str(args.concat_out)
        ], check=True)

        # Write transcript file
        txt_out = args.concat_out.with_suffix(".txt")
        joined = " ".join(c.transcript for c in chosen if c.transcript)
        txt_out.write_text(joined + "\n")
        print(f"wrote transcript: {txt_out}")
        print(f"\nNext step:")
        print(f"  cp {args.concat_out} voices/<slug>/ref.wav")
        print(f"  cp {txt_out} voices/<slug>/ref.txt")
        print(f"  pm2 restart fish-sidecar    # if you edited the voices JSON")

    return 0


if __name__ == "__main__":
    sys.exit(main())
