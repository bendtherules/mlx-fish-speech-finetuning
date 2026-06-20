"""Merge MLX LoRA adapters into the base Fish Audio S2 Pro checkpoint.

Shard-agnostic: keys are located via model.safetensors.index.json, so both
slow-AR (text_model.*, spread across shards) and fast-AR (audio_decoder.*)
adapters merge correctly.

LoRA parameter paths (runtime names) map to checkpoint keys like so:
  model.layers.N.<sub>       -> text_model.model.layers.N.<sub>.weight
  model.fast_layers.N.<sub>  -> audio_decoder.layers.N.<sub>.weight
  model.fast_output          -> audio_decoder.output.weight
(the inverse of Model.sanitize in mlx_audio fish_qwen3_omni)
"""

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx

AUX_FILES = [
    "model.safetensors.index.json",
    "config.json",
    "chat_template.jinja",
    "codec.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
]


def lora_path_to_checkpoint_key(base_prefix: str) -> str | None:
    parts = base_prefix.split(".")
    if len(parts) >= 3 and parts[0] == "model" and parts[1] == "fast_layers":
        return f"audio_decoder.layers.{parts[2]}.{'.'.join(parts[3:])}.weight"
    if len(parts) == 2 and parts[0] == "model" and parts[1] == "fast_output":
        return "audio_decoder.output.weight"
    if len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers":
        return f"text_model.model.layers.{parts[2]}.{'.'.join(parts[3:])}.weight"
    return None


def compute_delta(lora_a: mx.array, lora_b: mx.array, r: int, scale: float) -> mx.array:
    # New aligned format: lora_a (in, r), lora_b (r, out) -> delta (out, in)
    if lora_a.shape[1] == r and lora_b.shape[0] == r:
        return scale * (lora_a @ lora_b).T
    # Old transposed format: lora_a (r, in), lora_b (out, r)
    if lora_a.shape[0] == r and lora_b.shape[1] == r:
        return scale * (lora_b @ lora_a)
    raise ValueError(
        f"Unexpected LoRA shapes: lora_a={lora_a.shape}, lora_b={lora_b.shape} for rank={r}"
    )


def merge_lora(base_path: str, adapter_path: str, output_path: str,
               r: int | None = None, alpha: float | None = None):
    base_dir = Path(base_path)
    adapter_file = Path(adapter_path)
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prefer hyperparameters recorded at training time
    config_file = adapter_file.parent / "adapter_config.json"
    if config_file.exists():
        with open(config_file, encoding="utf-8") as f:
            adapter_config = json.load(f)
        r = adapter_config.get("r", r)
        alpha = adapter_config.get("alpha", alpha)
        print(f"[Merge] Loaded adapter_config.json: r={r}, alpha={alpha}")
    if r is None or alpha is None:
        raise ValueError("No adapter_config.json found — pass --r and --alpha explicitly.")
    scale = alpha / r

    print(f"[Merge] Loading adapters from {adapter_file}...")
    adapters = mx.load(str(adapter_file))
    print(f"[Merge] Found {len(adapters)} LoRA tensors.")

    index_file = base_dir / "model.safetensors.index.json"
    with open(index_file, encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    # Group merge work by shard so each shard is loaded exactly once
    per_shard: dict[str, list[tuple[str, str]]] = {}
    skipped = []
    for key in adapters:
        if not key.endswith(".lora_a"):
            continue
        base_prefix = key[: -len(".lora_a")]
        ckpt_key = lora_path_to_checkpoint_key(base_prefix)
        if ckpt_key is None or ckpt_key not in weight_map:
            skipped.append(base_prefix)
            continue
        per_shard.setdefault(weight_map[ckpt_key], []).append((base_prefix, ckpt_key))

    if skipped:
        print(f"[Merge] WARNING: {len(skipped)} adapters had no matching base key, e.g. {skipped[:3]}")

    all_shards = sorted(set(weight_map.values()))
    merged_count = 0
    for shard_name in all_shards:
        shard_path = base_dir / shard_name
        print(f"[Merge] Loading {shard_name}...")
        shard = mx.load(str(shard_path))

        for base_prefix, ckpt_key in per_shard.get(shard_name, []):
            lora_a = adapters[base_prefix + ".lora_a"]
            lora_b = adapters[base_prefix + ".lora_b"]
            w_base = shard[ckpt_key]
            delta = compute_delta(lora_a, lora_b, r, scale).astype(w_base.dtype)
            if delta.shape != w_base.shape:
                raise ValueError(
                    f"Shape mismatch merging {base_prefix} -> {ckpt_key}: "
                    f"delta {delta.shape} vs base {w_base.shape}"
                )
            shard[ckpt_key] = w_base + delta
            merged_count += 1

        out_shard = output_dir / shard_name
        n = len(per_shard.get(shard_name, []))
        print(f"[Merge] Saving {shard_name} ({n} tensors merged)...")
        mx.save_safetensors(str(out_shard), shard)
        del shard
        mx.clear_cache()

    print("[Merge] Copying auxiliary model files...")
    for file in AUX_FILES:
        src = base_dir / file
        if src.exists():
            shutil.copy2(src, output_dir / file)
        else:
            print(f"  Note: {file} not present in base directory, skipping.")

    print(f"[Merge] Done. Merged {merged_count} layers into {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Merge MLX LoRA adapters into base Fish Audio S2 Pro model.")
    parser.add_argument("--base_path", type=str, required=True, help="Directory containing base model shards.")
    parser.add_argument("--adapter_path", type=str, required=True, help="Path to adapters.safetensors.")
    parser.add_argument("--output_path", type=str, required=True, help="Directory to save the merged model.")
    parser.add_argument("--r", type=int, default=None, help="LoRA rank (fallback if no adapter_config.json).")
    parser.add_argument("--alpha", type=float, default=None, help="LoRA alpha (fallback if no adapter_config.json).")
    args = parser.parse_args()

    merge_lora(args.base_path, args.adapter_path, args.output_path, args.r, args.alpha)


if __name__ == "__main__":
    main()
