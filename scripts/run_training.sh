#!/bin/bash
# LoRA Training Example (MLX, dual-AR: slow + fast transformers)
set -euo pipefail

cd "$(dirname "$0")/.."
echo "=== Starting LoRA Fine-Tuning (MLX dual-AR) ==="

# 1. Activate venv
if [ ! -d ".venv" ]; then
    echo "ERROR: Virtual environment (.venv) not found. Run setup_mlx_training.sh first."
    exit 1
fi
source .venv/bin/activate

# 2. Paths (override via env vars or edit below)
MODEL_PATH="${MODEL_PATH:-./base_model}"
LIST_FILE="${LIST_FILE:-}"
SAVE_PATH="${SAVE_PATH:-checkpoints/mlx/my_voice_v1}"
EPOCHS="${EPOCHS:-40}"

if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: Base model not found at: $MODEL_PATH"
    echo "Ensure you have run setup_mlx_training.sh or set the MODEL_PATH environment variable."
    exit 1
fi

if [ -z "$LIST_FILE" ] || [ ! -f "$LIST_FILE" ]; then
    echo "ERROR: Dataset list file not found. Set the LIST_FILE env variable:"
    echo "  export LIST_FILE=\"/path/to/dataset.list\""
    echo "  ./scripts/run_training.sh"
    exit 1
fi

mkdir -p logs

echo "Model Path:  $MODEL_PATH"
echo "Dataset:     $LIST_FILE"
echo "Save Path:   $SAVE_PATH"
echo "Epochs:      $EPOCHS (checkpoint every 5, best-val tracked automatically)"
echo "--------------------------------------------------"

PYTHONUNBUFFERED=1 python3 scripts/mlx_finetune.py \
    --list_file "$LIST_FILE" \
    --model_path "$MODEL_PATH" \
    --epochs "$EPOCHS" \
    --save_every 5 \
    --save_path "$SAVE_PATH" 2>&1 | tee "logs/$(basename "$SAVE_PATH")_$(date +%Y%m%d_%H%M%S).log"

echo "=== Training Completed! ==="
echo "Merge the best checkpoint with:"
echo "  python3 scripts/merge_mlx_lora.py --base_path \"$MODEL_PATH\" \\"
echo "    --adapter_path \"$SAVE_PATH/best/adapters.safetensors\" \\"
echo "    --output_path models/my_voice_merged"
