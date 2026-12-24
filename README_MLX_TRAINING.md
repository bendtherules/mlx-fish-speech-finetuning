# Local MLX LoRA Fine-Tuning for Fish Audio S2 Pro

Fine-tune a custom voice fully locally on any Apple Silicon (M-series) Mac using the
Metal-accelerated MLX framework. No CUDA, no cloud rental.

> **June 2026 rewrite:** the training pipeline now trains **both** halves of the
> dual-AR transformer with the correct causal alignment (see *Architecture Notes*
> below). Adapters trained with the pre-rewrite scripts are misaligned with
> inference and should be retrained.

---

## Directory & Format Layout
*   `checkpoints/mlx/`: Raw local MLX training adapter checkpoints (e.g., `checkpoints/mlx/willie_dual_v1/`).
*   `checkpoints/pytorch/`: Legacy/remote PyTorch-native checkpoints (`s2-pro-willie`, `s2-pro-homer`, etc.).
*   `checkpoints/mlx/archive/`: Interrupted or dry-run local MLX runs.
*   `voices/<character>/mlx-model/`: Active merged bfloat16 models loaded dynamically by `fish-s2-pro`.

---

## Prerequisites
1.  **macOS Sonoma (14.0+)** or later.
2.  **Xcode Command Line Tools** (`xcode-select --install`).
3.  **Python 3.10+**.
4.  **Unified memory:** 32 GB+ recommended (the bf16 base model alone needs ~9.5 GB).
    16 GB works with `--batch_size 1`; on 8 GB Macs full training is not realistic.

Run the automated setup to configure the virtual environment and verify your device:
```bash
bash setup_mlx_training.sh
```

---

## Dataset Guidelines
Transcripts must be in a single `.list` file:
```text
/absolute/path/to/audio.wav|speaker_name|language|transcription text
```
*   **Optimal size:** 200–300 clean, noise-free, well-transcribed audio clips.
*   **Audio prep:** loudness-normalize; keep silence padding under 1 second.
*   Malformed/empty-transcript lines are skipped with a warning.

---

## 1. Running Training
```bash
source .venv/bin/activate
PYTHONUNBUFFERED=1 python3 scripts/mlx_finetune.py \
  --list_file "/path/to/dataset.list" \
  --model_path "/path/to/fish-audio-s2-pro-bf16-snapshot" \
  --epochs 40 \
  --save_every 5 \
  --save_path "checkpoints/mlx/my_voice_v1"
```

Batch size, defaults to a hardware-tuned value (8 on 64 GB, 4 on 32 GB, 2 on 24 GB,
1 below that). Override with `--batch_size`.

What you get per run:
*   `epoch_N/adapters.safetensors` + `adapter_config.json` every `--save_every` epochs.
*   `best/` — automatically tracks the lowest **validation loss** (every 10th sample
    is held out by default; tune with `--val_split`, disable with `--val_split 0`).
*   Per-step logging of both loss components (`sem` = slow-AR semantic loss,
    `fast` = codebook residual loss) plus gradient norm.

Key flags:
| Flag | Default | Notes |
|---|---|---|
| `--r` / `--alpha` | 16 / 16 | LoRA rank/scale. Recorded in `adapter_config.json` and read back automatically at merge time. |
| `--dropout` | 0.05 | LoRA dropout. |
| `--no_train_slow` | off | Fast-decoder-only training (legacy mode — *not* recommended; voice identity and prosody live in the slow model). |
| `--val_split` | 10 | Hold out every Nth sample for validation. |
| `--dummy_data` | off | End-to-end dry run with generated audio; verifies the whole pipeline on a new machine. |

### Picking a checkpoint
Use `best/` (lowest validation loss) as the starting point. Overfitting shows up as
val loss rising while train loss falls — the per-epoch log line makes this obvious.

---

### Using it as a library (this fork)

Install into a project's venv (the scripts become top-level modules, no console commands):

```
pip install git+https://github.com/bendtherules/mlx-fish-speech-finetuning.git
```

```python
from mlx_finetune import main
main(["--model_path", "mlx-community/fish-audio-s2-pro-bf16",   # repo id or local dir
      "--list_file", "data/me.list", "--save_path", "checkpoints/run1",
      "--epochs", "8", "--no_train_fast"])
```

`--model_path` accepts a HF repo id; the HF cache is checked offline first (`fish_model.resolve_model`).
Training always uses the bf16 base. Precision of the *inference* model is chosen by which merged
directory (bf16 or 8-bit) you pass to the render scripts.

## 2. Merging LoRA Adapters
```bash
python3 scripts/merge_mlx_lora.py \
  --base_path "/path/to/fish-audio-s2-pro-bf16-snapshot" \
  --adapter_path "checkpoints/mlx/my_voice_v1/best/adapters.safetensors" \
  --output_path "models/my_voice_v1_merged"
```
The merge is **shard-agnostic**: it locates every target tensor through
`model.safetensors.index.json`, so both slow-AR adapters (spread across shards) and
fast-AR adapters merge correctly. `r`/`alpha` are read from `adapter_config.json`.

---

## 3. Validating a Voice (no listening required)
```bash
python3 scripts/validate_voice.py \
  --model_path "models/my_voice_v1_merged" \
  --base_path "/path/to/base-snapshot" \
  --list_file "/path/to/dataset.list" \
  --out_dir validation_out
```
Writes test WAVs and a `report.json` with duration/RMS/silence sanity checks and an
MFCC-statistics similarity score against the training clips for both the fine-tuned
and base model — the fine-tuned model should score meaningfully higher.

---

## 4. Inference & Best Practices
A properly fine-tuned voice needs **no reference audio** — generate plain text and
the voice is baked in. Reference audio remains useful for zero-shot cloning with the
base model.

### The Mismatch Pitfall (Pacing & Slurring)
> [!IMPORTANT]
> If you do use reference audio, the `ref_text` **must exactly match** the
> transcript of the reference WAV. Drift or mismatch causes severe slurring and
> wonky pacing.

### Recommended Inference Parameters
*   **Temperature:** `0.70` — official default; tones down wonkiness vs. 0.80.
*   **Top P:** `0.70` — official default; stable vocabulary breadth.
*   **Top K:** `30–40`

---

## Architecture Notes (why the rewrite was necessary)

Fish S2 Pro is a **dual-AR** transformer:
*   **Slow AR** (36 layers): consumes text + previous audio frames; its output head
    predicts the next **semantic token** (codebook 0). Voice identity, accent,
    prosody, and timing live here.
*   **Fast AR** (4 layers): given the slow model's hidden state, predicts the 9
    **residual codebooks** of the next frame, teacher-forced within the frame.

Two properties of the original port made training ineffective:

1.  **Off-by-one alignment.** At inference, the hidden state at position *t*
    conditions generation of frame *t+1*. The original loss paired hidden state *t*
    with frame *t* — and since frame *t*'s codebooks are summed into the slow
    model's *input* at position *t*, the answer leaked into the features. The loss
    decreased while learning a copy task that never transfers to inference.
2.  **Frozen slow model.** Only the 4-layer fast decoder was trained, so semantic
    token generation (prosody/identity) could never adapt to the target speaker.

The current `scripts/mlx_finetune.py` applies the standard causal shift
(`inputs = seq[:-1]`, `targets = seq[1:]`) to **both** losses and LoRA-trains both
transformers, mirroring the official fish-speech objective
(`loss = base_loss + semantic_loss`).
