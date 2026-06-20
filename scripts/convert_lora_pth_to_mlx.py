#!/usr/bin/env python3
"""
Convert a PyTorch fish-speech `model.pth` (output of `tools/llama/merge_lora.py`)
into the sharded HuggingFace safetensors layout that `Blaizzy/mlx-audio` expects
for `mlx-community/fish-audio-s2-pro-bf16`.

WHY THIS EXISTS
---------------
fish-speech `merge_lora.py` calls `BaseTransformer.save_pretrained(out, drop_lora=True)`
which writes a single pickled `model.pth` plus tokenizer files. The MLX serving
stack (mlx-audio v0.4.3) only accepts sharded safetensors with the *MLX naming
convention* (`text_model.model.*`, `audio_decoder.*`) — not the PyTorch flat
naming (`layers.*`, `fast_layers.*`).

This script bridges the two by:
  1. Reading the merged state_dict
  2. Renaming each key to its MLX equivalent
  3. Down-casting the 22 LoRA-touched tensors from float32 → bfloat16
     (merge_lora upcasts; the base safetensors stores them as bf16)
  4. Splitting into two shards matching the base's component split
     (text_model → shard 1, audio_decoder → shard 2)
  5. Copying codec, config, tokenizer files from the base snapshot

The output directory is a drop-in replacement for the base; load it with:
    mlx_audio.tts.utils.load_model("/abs/path/to/output_dir")

USAGE
-----
    python convert_lora_pth_to_mlx.py \\
        --pth-dir   /path/to/checkpoints/s2-pro-willie \\
        --base-dir  /path/to/mlx-community-base-snapshot \\
        --out-dir   /path/to/voices/groundskeeper-willie/mlx-model

    # Auto-discover base (uses HF cache):
    python convert_lora_pth_to_mlx.py --pth-dir ... --out-dir ...

VERIFIED AGAINST
----------------
- Base:    mlx-community/fish-audio-s2-pro-bf16 (snapshot eccd57b, May 2026)
- Source:  fish-speech tools/llama/merge_lora.py with Enucatl Fast-AR-only LoRA
           (r=32, alpha=16; 358 tensors; 22 float32; 336 bfloat16)
- Loader:  mlx-audio v0.4.3 + PR #693 fix
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


# ─── Key rename rules ──────────────────────────────────────────────────────────
# PyTorch fish-speech naming  →  MLX-port HF safetensors naming.
# Order matters: longer-prefix rules must come before their shorter parents.

def pth_to_mlx_key(k: str) -> str:
    if k == "embeddings.weight":
        return "text_model.model.embeddings.weight"
    if k == "norm.weight":
        return "text_model.model.norm.weight"
    if k.startswith("layers."):
        # layers.N.* (slow transformer)  →  text_model.model.layers.N.*
        return "text_model.model." + k

    if k == "codebook_embeddings.weight":
        return "audio_decoder.codebook_embeddings.weight"
    if k == "fast_embeddings.weight":
        return "audio_decoder.embeddings.weight"
    if k == "fast_norm.weight":
        return "audio_decoder.norm.weight"
    if k == "fast_output.weight":
        return "audio_decoder.output.weight"
    if k.startswith("fast_layers."):
        # fast_layers.N.* (fast AR)  →  audio_decoder.layers.N.*
        return "audio_decoder." + k.replace("fast_layers", "layers", 1)

    raise ValueError(f"Unrecognised PyTorch fish-speech key: {k!r}")


# ─── Discovery helpers ─────────────────────────────────────────────────────────

def default_base_snapshot() -> Path:
    """Locate the cached `mlx-community/fish-audio-s2-pro-bf16` snapshot."""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    repo = hub / "models--mlx-community--fish-audio-s2-pro-bf16" / "snapshots"
    if not repo.is_dir():
        raise SystemExit(
            f"Couldn't find base model snapshot at {repo}. "
            "Either download mlx-community/fish-audio-s2-pro-bf16 first, "
            "or pass --base-dir explicitly."
        )
    snaps = sorted(repo.iterdir())
    if not snaps:
        raise SystemExit(f"No snapshots in {repo}")
    return snaps[-1]


# ─── Main conversion ───────────────────────────────────────────────────────────

def convert(pth_dir: Path, base_dir: Path, out_dir: Path, *, quiet: bool = False) -> None:
    log = (lambda *a, **kw: None) if quiet else print

    pth_path = pth_dir / "model.pth"
    if not pth_path.exists():
        raise SystemExit(f"No model.pth in {pth_dir}")
    base_index_path = base_dir / "model.safetensors.index.json"
    if not base_index_path.exists():
        raise SystemExit(f"No safetensors index in {base_dir}")

    log(f"→ Reading source state_dict: {pth_path}")
    state_dict = torch.load(pth_path, map_location="cpu", weights_only=True)
    log(f"  {len(state_dict)} tensors")

    log(f"→ Reading base shard map: {base_index_path}")
    base_index = json.loads(base_index_path.read_text())
    weight_map: dict[str, str] = base_index["weight_map"]
    shards: dict[str, dict[str, torch.Tensor]] = {}

    renamed = 0
    downcast = 0
    missing_in_base: list[str] = []

    for k, t in state_dict.items():
        new_k = pth_to_mlx_key(k)
        if new_k not in weight_map:
            missing_in_base.append(new_k)
            continue
        if t.dtype == torch.float32:
            t = t.to(torch.bfloat16)
            downcast += 1
        # safetensors needs contiguous storage
        if not t.is_contiguous():
            t = t.contiguous()
        shard_file = weight_map[new_k]
        shards.setdefault(shard_file, {})[new_k] = t
        renamed += 1

    if missing_in_base:
        raise SystemExit(
            f"{len(missing_in_base)} renamed keys not in base shard map. "
            f"Examples: {missing_in_base[:5]}"
        )

    # Sanity: all expected base keys present?
    expected = set(weight_map.keys())
    produced = {k for s in shards.values() for k in s}
    missing = expected - produced
    if missing:
        raise SystemExit(
            f"{len(missing)} base keys not produced by conversion. "
            f"Examples: {sorted(missing)[:5]}"
        )

    log(f"  renamed {renamed} tensors, downcast {downcast} fp32 → bf16")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Write shards
    for shard_file, tensors in shards.items():
        out = out_dir / shard_file
        log(f"→ Writing {out}  ({len(tensors)} tensors, "
            f"{sum(t.numel()*t.element_size() for t in tensors.values())/1e9:.2f} GB)")
        save_file(tensors, out, metadata={"format": "pt"})

    # Rewrite the index with our shard sizes
    new_total = sum(t.numel() * t.element_size() for s in shards.values() for t in s.values())
    new_index = {
        "metadata": {
            "total_parameters": sum(t.numel() for s in shards.values() for t in s.values()),
            "total_size": new_total,
        },
        "weight_map": weight_map,  # unchanged: same keys, same shard files
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2)
    )

    # Copy auxiliary files from base + pth dir
    AUX_FROM_BASE = [
        "config.json",
        "codec.safetensors",
    ]
    AUX_FROM_PTH = [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ]
    for fname in AUX_FROM_BASE:
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
            log(f"  copied (from base) {fname}")
        else:
            log(f"  ! missing in base: {fname}")
    for fname in AUX_FROM_PTH:
        src = pth_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
            log(f"  copied (from pth)  {fname}")
        else:
            # Fall back to base copy if pth dir doesn't have it
            base_src = base_dir / fname
            if base_src.exists():
                shutil.copy2(base_src, out_dir / fname)
                log(f"  copied (from base) {fname}  [pth had none]")
            else:
                log(f"  ! missing in both: {fname}")

    log(f"✓ Wrote MLX-format checkpoint to {out_dir}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Convert fish-speech merge_lora model.pth → mlx-audio HF safetensors",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--pth-dir", required=True, type=Path,
                   help="Directory containing model.pth + tokenizer files")
    p.add_argument("--base-dir", type=Path, default=None,
                   help="Snapshot dir of mlx-community/fish-audio-s2-pro-bf16 "
                        "(auto-discovered from HF cache if omitted)")
    p.add_argument("--out-dir", required=True, type=Path,
                   help="Output directory (will be created)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    base_dir = args.base_dir or default_base_snapshot()
    convert(args.pth_dir, base_dir, args.out_dir, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
