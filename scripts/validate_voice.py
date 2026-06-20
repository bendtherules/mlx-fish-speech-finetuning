"""Objective validation of a (merged) Fish S2 Pro voice model — no audio playback.

Generates test sentences without any reference audio (the fine-tuned voice
should be baked in), writes WAVs, and reports:
  * duration / RMS / silence-ratio sanity per clip
  * MFCC-statistics cosine similarity against the training clips
    (crude speaker-similarity proxy; higher = closer to target voice)

Optionally generates the same sentences with the base model so the two
similarity scores can be compared directly.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

DEFAULT_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "A large size in stockings is hard to sell.",
    "The boy was there when the sun rose.",
    "A rod is used to catch pink salmon.",
    "The source of the huge river is the clear spring.",
]


def mfcc_signature(audio: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    if sr != 22050:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=22050)
        sr = 22050
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
    # Drop c0 (loudness) and summarize with mean+std over time
    mfcc = mfcc[1:]
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def training_centroid(list_file: str, max_clips: int = 40) -> np.ndarray:
    import librosa

    sigs = []
    with open(list_file, encoding="utf-8") as f:
        lines = [l.strip() for l in f if "|" in l]
    step = max(1, len(lines) // max_clips)
    for line in lines[::step][:max_clips]:
        path = line.split("|")[0]
        try:
            audio, sr = librosa.load(path, sr=22050, mono=True)
            sigs.append(mfcc_signature(audio, 22050))
        except Exception as e:
            print(f"  [centroid] skipping {path}: {e}")
    if not sigs:
        raise RuntimeError("No training clips could be loaded for the similarity centroid.")
    return np.mean(np.stack(sigs), axis=0)


def generate_set(model_path: str, sentences: list[str], out_dir: Path, tag: str,
                 temperature: float, seed: int) -> list[dict]:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    mx.random.seed(seed)
    print(f"[Validate] Loading model: {model_path}")
    model = load_model(model_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i, sentence in enumerate(sentences):
        try:
            segs = list(model.generate(
                text=sentence, temperature=temperature, top_p=0.7, top_k=30
            ))
            audio = np.concatenate([np.array(s.audio) for s in segs])
            wav_path = out_dir / f"{tag}_{i:02d}.wav"
            sf.write(str(wav_path), audio, model.sample_rate)

            dur = len(audio) / model.sample_rate
            rms = float(np.sqrt(np.mean(audio**2)))
            frame = 2048
            n_frames = max(1, len(audio) // frame)
            frames = audio[: n_frames * frame].reshape(n_frames, frame)
            silence_ratio = float(np.mean(np.sqrt(np.mean(frames**2, axis=1)) < 0.005))
            results.append({
                "sentence": sentence,
                "wav": str(wav_path),
                "duration_s": round(dur, 2),
                "rms": round(rms, 4),
                "silence_ratio": round(silence_ratio, 3),
                "sample_rate": model.sample_rate,
            })
            print(f"  [{tag} {i}] {dur:.2f}s rms={rms:.4f} silence={silence_ratio:.2f} :: {sentence[:50]}")
        except Exception as e:
            print(f"  [{tag} {i}] FAILED: {e}")
            results.append({"sentence": sentence, "error": str(e)})

    del model
    mx.clear_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description="Validate a merged Fish S2 Pro voice model objectively.")
    parser.add_argument("--model_path", required=True, help="Merged (fine-tuned) model directory.")
    parser.add_argument("--base_path", default="", help="Optional base model for comparison.")
    parser.add_argument("--list_file", default="", help="Training list file for MFCC similarity centroid.")
    parser.add_argument("--out_dir", default="validation_out", help="Where to write WAVs + report.")
    parser.add_argument("--sentences_file", default="", help="Optional newline-separated sentences file.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    sentences = DEFAULT_SENTENCES
    if args.sentences_file:
        sentences = [
            l.strip() for l in Path(args.sentences_file).read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]

    out_dir = Path(args.out_dir)
    report = {"model_path": args.model_path, "clips": {}}

    report["clips"]["finetuned"] = generate_set(
        args.model_path, sentences, out_dir, "finetuned", args.temperature, args.seed
    )
    if args.base_path:
        report["clips"]["base"] = generate_set(
            args.base_path, sentences, out_dir, "base", args.temperature, args.seed
        )

    if args.list_file:
        print("[Validate] Computing MFCC similarity to training clips...")
        centroid = training_centroid(args.list_file)
        for tag, clips in report["clips"].items():
            sims = []
            for clip in clips:
                if "wav" not in clip:
                    continue
                audio, sr = sf.read(clip["wav"])
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                sim = cosine(mfcc_signature(audio.astype(np.float32), sr), centroid)
                clip["mfcc_similarity"] = round(sim, 4)
                sims.append(sim)
            if sims:
                report[f"{tag}_mean_similarity"] = round(float(np.mean(sims)), 4)
                print(f"  {tag}: mean MFCC similarity = {np.mean(sims):.4f}")

    report_path = out_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Validate] Report written to {report_path}")


if __name__ == "__main__":
    main()
