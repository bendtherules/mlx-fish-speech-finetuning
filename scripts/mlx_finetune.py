"""LoRA fine-tuning for Fish Audio S2 Pro on Apple Silicon (MLX).

Trains BOTH halves of the dual-AR transformer, mirroring the official
fish-speech training objective:

  * Slow AR (36-layer text model): predicts the next semantic token
    (row 0) — this is where voice identity, prosody and timing live.
  * Fast AR (4-layer audio decoder): predicts the residual codebooks of
    the NEXT frame given the slow hidden state, teacher-forced within
    the frame.

Both losses use the standard causal shift: the hidden state at position
t predicts position t+1. This matches inference, where
`hidden_state[:, -1]` (position t) conditions generation of frame t+1.
"""

import argparse
import gc
import json
import re
import socket
import subprocess
import time
import os
from functools import partial
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
from mlx.utils import tree_flatten, tree_map

from fish_model import resolve_model
from mlx_dataset import DataLoader, FishSpeechDataset
from mlx_lora import get_lora_parameters, replace_linear_with_lora

def grad_checkpoint(layer):
    """Update all instances of type(layer) to use gradient checkpointing."""
    fn = type(layer).__call__

    def checkpointed_fn(model, *args, **kwargs):
        def inner_fn(params, *args, **kwargs):
            model.update(params)
            return fn(model, *args, **kwargs)

        return mx.checkpoint(inner_fn)(model.trainable_parameters(), *args, **kwargs)

    type(layer).__call__ = checkpointed_fn

SLOW_TARGET_MODULES = [
    "model.layers.*.attention.wqkv",
    "model.layers.*.attention.wo",
    "model.layers.*.feed_forward.w1",
    "model.layers.*.feed_forward.w2",
    "model.layers.*.feed_forward.w3",
]

FAST_TARGET_MODULES = [
    "model.fast_layers.*.attention.wqkv",
    "model.fast_layers.*.attention.wo",
    "model.fast_layers.*.feed_forward.w1",
    "model.fast_layers.*.feed_forward.w2",
    "model.fast_layers.*.feed_forward.w3",
    "model.fast_output",
]


def get_avail_mem_gb() -> float:
    try:
        out = subprocess.check_output(["vm_stat"]).decode()
        pagesize_match = re.search(r"page size of (\d+) bytes", out)
        pagesize = int(pagesize_match.group(1)) if pagesize_match else 4096

        counts = {}
        for line in out.splitlines():
            for key in ("free", "inactive", "speculative", "purgeable"):
                if f"Pages {key}:" in line:
                    counts[key] = int(line.split()[-1].strip("."))
        return sum(counts.values()) * pagesize / (1024**3)
    except Exception:
        return 16.0


def adjust_memory_cache():
    try:
        avail_gb = get_avail_mem_gb()
        cache_gb = mx.get_cache_memory() / (1024**3)
        print(f"[Memory] System available: {avail_gb:.2f} GB | MLX cache: {cache_gb:.2f} GB")

        if avail_gb < 6.0:
            print("[Memory] Low available memory! Clearing cache and lowering limit to 4 GB.")
            mx.clear_cache()
            gc.collect()
            mx.set_cache_limit(4 * 1024**3)
        else:
            # Dynamically set cache limit to prevent OS swapping (75% rule)
            hw = detect_hardware_defaults()
            max_safe_memory = hw["mem_gb"] * 0.75
            current_total_usage = hw["mem_gb"] - avail_gb
            # Allow the cache to consume the safe remainder
            dynamic_cache = cache_gb + (max_safe_memory - current_total_usage)
            # Bound between 8GB and a max hardware ceiling
            dynamic_cache = min(max_safe_memory - 10.0, max(8.0, dynamic_cache))
            mx.set_cache_limit(int(dynamic_cache * 1024**3))
    except Exception as e:
        print(f"[Memory] Error in dynamic memory check: {e}")


def detect_hardware_defaults():
    mem_gb = 16.0
    device_name = "Apple Silicon"
    try:
        info = mx.device_info()
        mem_gb = info.get("memory_size", 16 * 1024**3) / (1024**3)
        device_name = info.get("device_name", device_name)
    except Exception:
        try:
            mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
            mem_gb = mem_bytes / (1024**3)
        except Exception:
            pass
    print(f"[Hardware] Detected: {device_name} with {mem_gb:.1f} GB unified memory.")

    # The bf16 base model needs ~9.5 GB before any training state.
    # We enforce the 75% rule to prevent macOS swapping.
    max_safe_memory = mem_gb * 0.75
    dynamic_cache = max(16.0, max_safe_memory - 10.0)

    if mem_gb < 16.0:
        print("[Hardware] WARNING: <16 GB unified memory. Full dual-AR training will "
              "likely swap heavily or fail. Consider --no_train_slow.")
        return {"batch_size": 1, "accumulate_steps": 4, "grad_checkpoint": True, "cache_limit": 2 * 1024**3, "mem_gb": mem_gb}
    if mem_gb < 24.0:
        return {"batch_size": 2, "accumulate_steps": 2, "grad_checkpoint": True, "cache_limit": 4 * 1024**3, "mem_gb": mem_gb}
    if mem_gb < 48.0:
        return {"batch_size": 4, "accumulate_steps": 1, "grad_checkpoint": False, "cache_limit": 8 * 1024**3, "mem_gb": mem_gb}
    if mem_gb < 96.0:
        return {"batch_size": 8, "accumulate_steps": 1, "grad_checkpoint": False, "cache_limit": int(dynamic_cache * 1024**3), "mem_gb": mem_gb}
    if mem_gb < 128.0:
        return {"batch_size": 16, "accumulate_steps": 1, "grad_checkpoint": False, "cache_limit": int(dynamic_cache * 1024**3), "mem_gb": mem_gb}
    if mem_gb < 256.0:
        return {"batch_size": 32, "accumulate_steps": 1, "grad_checkpoint": False, "cache_limit": int(dynamic_cache * 1024**3), "mem_gb": mem_gb}
    
    # Very high-end Macs (e.g., Mac Pro 192GB+)
    return {"batch_size": 64, "accumulate_steps": 1, "grad_checkpoint": False, "cache_limit": int(dynamic_cache * 1024**3), "mem_gb": mem_gb}


def build_dummy_dataset():
    """Tiny silence dataset so the full pipeline can be dry-run anywhere."""
    print("[Finetune] Creating dummy dataset for dry run...")
    import numpy as np
    import soundfile as sf

    dummy_dir = Path("test_data")
    dummy_dir.mkdir(parents=True, exist_ok=True)

    list_file = dummy_dir / "dataset.list"
    rng = np.random.default_rng(0)
    lines = []
    for i in range(4):
        wav_file = dummy_dir / f"sample_{i}.wav"
        # 1-2 s of low-level noise (pure silence can degenerate codec output)
        n = 44100 + i * 11025
        sf.write(str(wav_file), (rng.standard_normal(n) * 0.01).astype(np.float32), 44100)
        lines.append(f"sample_{i}.wav|dummy|en|This is dummy transcription number {i}.\n")

    with open(list_file, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return str(list_file), str(dummy_dir)


def make_loss_fn(sem_start: int, sem_end: int, im_end_id: int, train_fast: bool = True):
    """Build the dual-AR loss. With train_fast=False only the slow (semantic) loss is optimised."""
    def loss_fn(model, batch_input, attention_mask, supervise_from):
        # batch_input: (B, C+1, T) int32 | attention_mask: (B, T) | supervise_from: (B,)
        inp = batch_input[:, :, :-1]   # positions 0 .. T-2
        tgt = batch_input[:, :, 1:]    # positions 1 .. T-1 (causal shift)
        att_in = attention_mask[:, :-1]

        result = model.model(inp, attention_mask=att_in)
        token_logits = result.logits          # (B, T-1, vocab)
        h = result.hidden_states              # (B, T-1, dim) — h[t] predicts target[t]

        tgt0 = tgt[:, 0]                      # (B, T-1) semantic/text token targets
        tm1 = tgt0.shape[1]

        # Supervise only the assistant audio turn: first semantic frame .. <|im_end|>.
        # In target coordinates, original position p sits at index p-1.
        positions = mx.arange(tm1)[None, :]
        in_answer = positions >= (supervise_from[:, None] - 1)
        valid = (attention_mask[:, 1:] > 0) & in_answer

        is_sem = (tgt0 >= sem_start) & (tgt0 <= sem_end)
        is_im_end = tgt0 == im_end_id
        sem_mask = (valid & (is_sem | is_im_end)).reshape(-1)

        # ---- Slow AR loss: next semantic token prediction ----
        vocab = token_logits.shape[-1]
        sem_ce = nn.losses.cross_entropy(
            token_logits.reshape(-1, vocab), tgt0.reshape(-1), reduction="none"
        )
        sem_denom = mx.maximum(mx.sum(sem_mask), 1.0)
        sem_loss = mx.sum(sem_ce * sem_mask) / sem_denom

        # ---- Fast AR loss: residual codebooks of the NEXT frame ----
        # Teacher forcing within the frame: [h_t, emb(c_0..c_{C-2})] -> [c_0..c_{C-1}]
        # where c_* are the codebooks of target position t (original t+1).
        codebooks = mx.transpose(tgt[:, 1:], (0, 2, 1))        # (B, T-1, C)
        num_codebooks = codebooks.shape[-1]
        c_flat = codebooks.reshape(-1, num_codebooks)          # (N, C)
        h_flat = h.reshape(-1, h.shape[-1])[:, None, :]        # (N, 1, dim)

        c_embeds = model.model.fast_embeddings(c_flat[:, :-1])  # (N, C-1, dim)
        x = mx.concatenate([h_flat, c_embeds], axis=1)          # (N, C, dim)

        fast_mask = nn.MultiHeadAttention.create_additive_causal_mask(
            num_codebooks
        ).astype(x.dtype)
        for layer in model.model.fast_layers:
            x = layer(x, mask=fast_mask, cache=None)
        x = model.model.fast_norm(x)
        fast_logits = model.model.fast_output(x)                # (N, C, 4096)

        fast_ce = nn.losses.cross_entropy(
            fast_logits.reshape(-1, fast_logits.shape[-1]),
            c_flat.reshape(-1),
            reduction="none",
        )
        frame_mask = (valid & is_sem).reshape(-1)               # frames only
        fast_token_mask = mx.broadcast_to(
            frame_mask[:, None], (frame_mask.shape[0], num_codebooks)
        ).reshape(-1)
        fast_denom = mx.maximum(mx.sum(fast_token_mask), 1.0)
        fast_loss = mx.sum(fast_ce * fast_token_mask) / fast_denom

        total = sem_loss + fast_loss if train_fast else sem_loss
        return total, (sem_loss, fast_loss)

    return loss_fn


def evaluate(model, loss_fn, dataloader):
    model.eval()
    totals, sems, fasts, n = 0.0, 0.0, 0.0, 0
    for batch_input, attention_mask, supervise_from in dataloader:
        total, (sem, fast) = loss_fn(model, batch_input, attention_mask, supervise_from)
        mx.eval(total, sem, fast)
        totals += total
        sems += sem
        fasts += fast
        mx.clear_cache()
    
    model.train()
    if len(dataloader) == 0:
        return None
    return (totals / len(dataloader)).item(), (sems / len(dataloader)).item(), (fasts / len(dataloader)).item()


def save_adapters(model, save_path: Path, config: dict):
    save_path.mkdir(parents=True, exist_ok=True)
    trainable_weights = dict(tree_flatten(model.trainable_parameters()))
    lora_weights = {
        k: v for k, v in trainable_weights.items() if "lora_a" in k or "lora_b" in k
    }
    mx.save_safetensors(str(save_path / "adapters.safetensors"), lora_weights)
    with open(save_path / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"[Finetune] Saved {len(lora_weights)} LoRA tensors to {save_path}/adapters.safetensors")


def main(argv=None):
    """Run a LoRA fine-tune.

    Args:
        argv: list of CLI-style arguments, e.g.
            ``["--model_path", "mlx-community/fish-audio-s2-pro-bf16",
            "--list_file", "data/me.list", "--save_path", "out", "--epochs", "8"]``.
            ``None`` (default) reads ``sys.argv``, so ``python mlx_finetune.py ...`` behaves as before.

    ``--model_path`` may be a local directory or a HF repo id; ``fish_model.resolve_model``
    turns it into a local snapshot directory (HF cache first, offline).

    Edge cases: ``--no_train_slow`` together with ``--no_train_fast`` exits with a parser error;
    a missing ``--list_file`` raises ``ValueError`` unless ``--dummy_data`` is given.
    """
    hw = detect_hardware_defaults()
    mx.set_cache_limit(hw["cache_limit"])

    parser = argparse.ArgumentParser(description="Fine-tune Fish Audio S2 Pro on MLX using LoRA.")
    parser.add_argument("--list_file", type=str, default="", help="Path to dataset list file.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to local MLX model weights directory.")
    parser.add_argument("--dataset_dir", type=str, default="", help="Directory prefix for relative dataset audio paths.")
    parser.add_argument("--save_path", type=str, default="checkpoints", help="Directory to save adapter checkpoints.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=None, help="Defaults to a hardware-tuned value.")
    parser.add_argument("--accumulate_steps", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument("--grad_checkpoint", action="store_true", default=None, help="Enable gradient checkpointing (auto-enabled on <24GB Macs).")
    parser.add_argument("--no_grad_checkpoint", action="store_true", help="Force disable gradient checkpointing.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha.")
    parser.add_argument("--dropout", type=float, default=0.05, help="LoRA dropout rate.")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Max gradient norm (0 disables).")
    parser.add_argument("--no_train_slow", action="store_true",
                        help="Only train the fast audio decoder (NOT recommended: voice identity lives in the slow model).")
    parser.add_argument("--no_train_fast", action="store_true",
                        help="Only train the slow AR (semantic/prosody/timing); leaves the fast residual decoder (timbre) untouched.")
    parser.add_argument("--speaker_tag", action="store_true",
                        help="Prepend <|speaker:0|> to user text (non-default; inference sends plain text).")
    parser.add_argument("--val_split", type=int, default=10,
                        help="Hold out every Nth sample for validation (0 disables).")
    parser.add_argument("--max_seq_len", type=int, default=2048, help="Skip samples longer than this.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dummy_data", action="store_true", help="Dry run with a generated dummy dataset.")
    parser.add_argument("--save_every", type=int, default=5, help="Save a checkpoint every N epochs.")
    args = parser.parse_args(argv)
    if args.no_train_slow and args.no_train_fast:
        parser.error("--no_train_slow and --no_train_fast together leave nothing to train.")
    # Accept a HF repo id as well as a directory; local paths pass through unchanged.
    args.model_path = resolve_model(args.model_path)

    if args.batch_size is None:
        args.batch_size = hw["batch_size"]
    if args.accumulate_steps is None:
        args.accumulate_steps = hw["accumulate_steps"]
    
    if args.grad_checkpoint is None:
        args.grad_checkpoint = hw["grad_checkpoint"]
    if args.no_grad_checkpoint:
        args.grad_checkpoint = False

    import random as py_random
    py_random.seed(args.seed)
    mx.random.seed(args.seed)

    print(f"[Finetune] Config: batch_size={args.batch_size}, accumulate_steps={args.accumulate_steps}, "
          f"r={args.r}, alpha={args.alpha}, dropout={args.dropout}, lr={args.lr}, "
          f"train_slow={not args.no_train_slow}, train_fast={not args.no_train_fast}, grad_checkpoint={args.grad_checkpoint}")

    # Warn if the local inference service is up (it holds several GB of weights).
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    if s.connect_ex(("127.0.0.1", 8025)) == 0:
        print("[WARNING] Active service on port 8025 (likely fish-s2-pro). "
              "Stop it to free unified memory before training.")
    s.close()

    if args.dummy_data:
        list_file, dataset_dir = build_dummy_dataset()
    else:
        list_file = args.list_file
        dataset_dir = args.dataset_dir
        if not list_file:
            raise ValueError("Must provide --list_file unless running with --dummy_data")

    # 1. Dataset (also loads the model: tokenizer + codec + dual-AR weights)
    dataset = FishSpeechDataset(
        list_file,
        args.model_path,
        dataset_dir,
        speaker_tag=args.speaker_tag,
        max_seq_len=args.max_seq_len,
    )
    if len(dataset) == 0:
        raise RuntimeError("No usable samples after preprocessing — check the dataset list.")
    model = dataset.model
    model.freeze()
    
    if args.grad_checkpoint:
        print("[Finetune] Enabling gradient checkpointing to reduce activation memory.")
        if hasattr(model.model, "layers") and len(model.model.layers) > 0:
            grad_checkpoint(model.model.layers[0])
        if hasattr(model.model, "fast_layers") and len(model.model.fast_layers) > 0:
            if type(model.model.fast_layers[0]) != type(model.model.layers[0]):
                grad_checkpoint(model.model.fast_layers[0])

    gc.collect()
    mx.clear_cache()

    # 2. Inject LoRA adapters
    target_modules = [] if args.no_train_fast else list(FAST_TARGET_MODULES)
    if not args.no_train_slow:
        target_modules += SLOW_TARGET_MODULES
    wrapped = replace_linear_with_lora(
        model, r=args.r, alpha=args.alpha, target_modules=target_modules, dropout=args.dropout
    )
    lora_params = get_lora_parameters(model)
    n_params = sum(p.size for p in lora_params.values())
    print(f"[Finetune] Wrapped {wrapped} linear layers with LoRA "
          f"({len(lora_params)} tensors, {n_params / 1e6:.1f}M trainable params).")

    # 3. Train/val split
    all_idx = list(range(len(dataset)))
    if args.val_split and len(dataset) >= 2 * args.val_split:
        val_idx = all_idx[:: args.val_split]
        train_idx = [i for i in all_idx if i not in set(val_idx)]
    else:
        val_idx, train_idx = [], all_idx
    print(f"[Finetune] Train samples: {len(train_idx)} | Val samples: {len(val_idx)}")

    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, indices=train_idx)
    val_loader = (
        DataLoader(dataset, batch_size=args.batch_size, shuffle=False, indices=val_idx)
        if val_idx else None
    )

    # 4. Optimizer with warmup + cosine decay
    total_steps = len(train_loader) * args.epochs
    total_update_steps = max(1, total_steps // args.accumulate_steps)
    warmup_steps = min(50, max(1, int(total_update_steps * 0.05)))
    warmup = opt.linear_schedule(init=1e-6, end=args.lr, steps=warmup_steps)
    cosine = opt.cosine_decay(init=args.lr, decay_steps=max(1, total_update_steps - warmup_steps))
    lr_scheduler = opt.join_schedules([warmup, cosine], [warmup_steps])
    optimizer = opt.AdamW(learning_rate=lr_scheduler)

    cfg = model.config
    im_end_id = dataset.tokenizer.get_token_id("<|im_end|>")
    loss_fn = make_loss_fn(cfg.semantic_start_token_id, cfg.semantic_end_token_id, im_end_id,
                            train_fast=not args.no_train_fast)
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    adapter_config = {
        "base_model_path": str(args.model_path),
        "r": args.r,
        "alpha": args.alpha,
        "dropout": args.dropout,
        "target_modules": target_modules,
        "train_slow": not args.no_train_slow,
        "train_fast": not args.no_train_fast,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "accumulate_steps": args.accumulate_steps,
        "grad_checkpoint": args.grad_checkpoint,
        "epochs": args.epochs,
        "speaker_tag": args.speaker_tag,
    }

    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Finetune] Starting training: {args.epochs} epochs, {total_steps} steps...")
    model.train()
    step = 0
    best_val = float("inf")
    train_start = time.perf_counter()

    accumulated_grads = None

    for epoch in range(args.epochs):
        epoch_losses, epoch_sem_losses, epoch_fast_losses = [], [], []
        for batch_input, attention_mask, supervise_from in train_loader:
            step_start = time.perf_counter()

            (loss, (sem_loss, fast_loss)), grads = loss_and_grad(
                model, batch_input, attention_mask, supervise_from
            )
            
            if args.accumulate_steps > 1:
                loss = loss / args.accumulate_steps
                sem_loss = sem_loss / args.accumulate_steps
                fast_loss = fast_loss / args.accumulate_steps
                grads = tree_map(lambda x: x / args.accumulate_steps, grads)

            if accumulated_grads is None:
                accumulated_grads = grads
            else:
                accumulated_grads = tree_map(lambda a, b: a + b, accumulated_grads, grads)

            # Do not block the Python thread by calling .item() here
            epoch_losses.append(loss * args.accumulate_steps)
            epoch_fast_losses.append(fast_loss * args.accumulate_steps)
            epoch_sem_losses.append(sem_loss * args.accumulate_steps)

            is_update_step = ((step + 1) % args.accumulate_steps == 0) or (step + 1 == total_steps)

            if is_update_step:
                if args.grad_clip > 0:
                    accumulated_grads, grad_norm = opt.clip_grad_norm(accumulated_grads, max_norm=args.grad_clip)
                else:
                    grad_norm = mx.array(0.0)
                optimizer.update(model, accumulated_grads)
                mx.eval(loss, sem_loss, fast_loss, grad_norm, model.parameters(), optimizer.state)
                accumulated_grads = None
            else:
                mx.eval(loss, sem_loss, fast_loss, accumulated_grads)
                grad_norm = mx.array(0.0)

            if step % 5 == 0:
                # We call .item() here for logging, which forces a sync but only every 5 steps
                l_val = (loss * args.accumulate_steps).item()
                sl_val = (sem_loss * args.accumulate_steps).item()
                fl_val = (fast_loss * args.accumulate_steps).item()
                gn_val = grad_norm.item()
                
                # Clear the Metal cache every step: costs ~ms against multi-second
                # steps and prevents the slow unified-memory creep that gets long
                # runs jetsam-killed under system memory pressure.
                mx.clear_cache()
                if (step + 1) % 10 == 0:
                    adjust_memory_cache()

                elapsed = time.perf_counter() - step_start
                update_step = step // args.accumulate_steps
                current_lr = lr_scheduler(update_step)
                remaining = (total_steps - step - 1) * elapsed
                print(
                    f"Epoch {epoch + 1}/{args.epochs} | Step {step + 1}/{total_steps} | "
                    f"Loss {l_val:.4f} (sem {sl_val:.4f} / fast {fl_val:.4f}) | "
                    f"GradNorm {gn_val:.2f} | LR {current_lr:.6f} | "
                    f"{elapsed:.2f}s/step | ETA {remaining / 60:.0f}m"
                )
            step += 1

        avg = sum(l.item() if hasattr(l, "item") else l for l in epoch_losses) / len(epoch_losses)
        line = f"[Finetune] Epoch {epoch + 1} done. Avg train loss: {avg:.4f}"
        if val_loader is not None:
            val = evaluate(model, loss_fn, val_loader)
            if val:
                line += f" | Val loss: {val[0]:.4f} (sem {val[1]:.4f} / fast {val[2]:.4f})"
                if val[0] < best_val:
                    best_val = val[0]
                    save_adapters(
                        model, save_dir / "best",
                        {**adapter_config, "epoch": epoch + 1, "val_loss": val[0]},
                    )
        print(line)

        if (epoch + 1) == args.epochs or (epoch + 1) % args.save_every == 0:
            save_adapters(
                model, save_dir / f"epoch_{epoch + 1}",
                {**adapter_config, "epoch": epoch + 1},
            )

    total_time = (time.perf_counter() - train_start) / 60
    print(f"[Finetune] Training completed in {total_time:.1f} minutes.")


if __name__ == "__main__":
    main()
