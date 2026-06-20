# Fish Audio S2 Pro — Apple Silicon MLX Training System

A fully local fine-tuning, weight-merging, and validation system for the
**Fish Audio S2 Pro** voice-cloning text-to-speech model, running natively on
Apple Silicon (M-series) Macs via the **Apple MLX** framework. No CUDA, no cloud.

---

## Key Features

*   **Correct dual-AR training objective**: trains both the 36-layer slow
    transformer (semantic tokens — voice identity, prosody, timing) and the
    4-layer fast decoder (residual codebooks) with the same causal alignment the
    model uses at inference, mirroring the official fish-speech loss
    (`base_loss + semantic_loss`).
*   **Built-in validation split & best-checkpoint tracking**: every Nth sample is
    held out; the lowest-val-loss adapter set is saved to `best/` automatically.
*   **Hardware autotuning**: batch size and cache limits default from the host
    Mac's unified memory size.
*   **Active memory pressure management**: monitors macOS free pages (`vm_stat`)
    and shrinks the Metal cache before the system starts swapping.
*   **Shard-agnostic adapter merging**: tensors are located via
    `model.safetensors.index.json`, and `r`/`alpha` are read from the
    `adapter_config.json` written at training time.
*   **Objective voice validation**: `scripts/validate_voice.py` generates test
    WAVs (fine-tuned vs. base) and scores MFCC similarity against the training
    clips — no listening required to confirm a run learned the voice.

---

## 1-Minute Automated Setup

Verifies requirements, builds a virtual environment, resolves/downloads the base
model from `mlx-community/fish-audio-s2-pro-bf16` (~10 GB), and runs an
end-to-end dummy-data smoke test:

```bash
bash setup_mlx_training.sh
```

**Memory requirements**: 32 GB+ unified memory recommended. 16 GB works with
`--batch_size 1`. 8 GB Macs cannot realistically train the 4B-parameter model.

---

## CLI Usage

### Local LoRA Fine-Tuning

```bash
source .venv/bin/activate
PYTHONUNBUFFERED=1 python3 scripts/mlx_finetune.py \
  --list_file "/path/to/dataset.list" \
  --model_path "/path/to/mlx-community/fish-audio-s2-pro-bf16" \
  --epochs 40 \
  --save_path "checkpoints/my_character"
```

Dataset list format (one clip per line):
```text
/absolute/path/to/audio.wav|speaker_name|language|transcription text
```

### Merging Trained Adapters

```bash
python3 scripts/merge_mlx_lora.py \
  --base_path "/path/to/mlx-community/fish-audio-s2-pro-bf16" \
  --adapter_path "checkpoints/my_character/best/adapters.safetensors" \
  --output_path "models/my_character_merged"
```

### Validating the Result

```bash
python3 scripts/validate_voice.py \
  --model_path "models/my_character_merged" \
  --base_path "/path/to/mlx-community/fish-audio-s2-pro-bf16" \
  --list_file "/path/to/dataset.list"
```

See `README_MLX_TRAINING.md` for the full guide, hyperparameter table, and
architecture notes.

---

## Implementation Notes

1.  **No reference audio needed after fine-tuning.** A trained voice is baked
    into the merged weights; generate from plain text. (Reference audio remains
    the zero-shot cloning path for the base model.)
2.  **Cache management**: periodic `mx.clear_cache()` keeps unified memory
    stable on smaller Macs at the cost of brief synchronization pauses.
3.  **Pinned dependency**: `requirements.txt` pins the `mlx-audio` commit this
    pipeline was validated against (the `fish_qwen3_omni` model implementation
    is the ground truth for the training objective — alignment matters).

---

## Copyright, Ethics, & Voice Cloning Disclaimer

> [!WARNING]
> Voice cloning technology carries significant ethical and legal responsibilities.

*   **Consent**: Ensure you have explicit consent from any voice actor or speaker before training or generating synthetic voice clones.
*   **Copyright**: Fine-tuning models on copyrighted media (e.g., characters from TV shows, movies, or public broadcasts) may fall under fair-use guidelines for personal, non-commercial, educational, or transformative purposes depending on your jurisdiction. However, distributing commercial audio or using clones to impersonate real individuals violates copyright, trademark, and publicity rights.
*   **Watermarking**: We highly encourage retaining or integrating audio watermarks in downstream synthesis systems to clearly flag generated files as AI-synthesized audio.

---

## Release Distribution Checklist

1.  Core scripts: `mlx_finetune.py`, `mlx_dataset.py`, `mlx_lora.py`,
    `merge_mlx_lora.py`, `validate_voice.py`, `setup_mlx_training.sh`.
2.  `requirements.txt` (pinned `mlx-audio` commit).
3.  This file as `README.md`, plus `README_MLX_TRAINING.md`.
