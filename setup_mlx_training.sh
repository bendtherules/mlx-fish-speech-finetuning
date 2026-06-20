#!/bin/bash
set -e

echo "=================================================================="
echo "      MLX Local Training Setup & Verification for M-series Mac"
echo "=================================================================="

# 1. Host check (macOS)
if [ "$(uname)" != "Darwin" ]; then
    echo "ERROR: This training system is designed exclusively for macOS (Apple Silicon)."
    exit 1
fi

# 2. Check for Apple Silicon (M-series) architecture
ARCH=$(uname -m)
if [ "$ARCH" != "arm64" ]; then
    echo "WARNING: Running on non-arm64 architecture ($ARCH). Apple Silicon is highly recommended."
fi

# 3. Check Python 3
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 is not installed. Please install Python 3.10+."
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Detected Python version: $PYTHON_VERSION"

# 4. Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment .venv..."
    python3 -m venv .venv
else
    echo "Existing .venv directory found."
fi

# 5. Activate environment and install dependencies
echo "Activating virtual environment..."
source .venv/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing required python packages..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    echo "requirements.txt not found. Installing base packages (mlx, transformers, soundfile, numpy, safetensors)..."
    pip install mlx transformers soundfile numpy safetensors
fi

echo "=================================================================="
echo "               Running 1-Step Smoke Verification Test"
echo "=================================================================="

# Resolve the base model: use $MODEL_PATH if set, otherwise download/locate
# the mlx-community snapshot via huggingface_hub (works on any Mac).
MODEL_REPO="${MODEL_REPO:-mlx-community/fish-audio-s2-pro-bf16}"
if [ -z "${MODEL_PATH:-}" ]; then
    echo "Resolving base model '$MODEL_REPO' via huggingface_hub (downloads ~10 GB if not cached)..."
    MODEL_PATH=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_REPO'))")
fi

if [ ! -d "$MODEL_PATH" ]; then
    echo "WARNING: Model path not found at $MODEL_PATH."
    echo "Please verify model_path before running real fine-tuning."
    echo "Skipping verification test since base model is not available."
else
    echo "Found base model at: $MODEL_PATH"
    
    # Create a symlink to the base model for easy access
    if [ ! -L "base_model" ]; then
        echo "Creating symlink to base model at ./base_model"
        ln -s "$MODEL_PATH" base_model
    fi
    MODEL_PATH="./base_model"

    echo "Running unbuffered dummy-data training test..."
    PYTHONUNBUFFERED=1 python3 scripts/mlx_finetune.py \
        --model_path "$MODEL_PATH" \
        --dummy_data \
        --epochs 1 \
        --batch_size 2 \
        --val_split 0
fi

echo "=================================================================="
echo "                     Setup Completed Successfully!"
echo "=================================================================="
echo "To activate environment:  source .venv/bin/activate"
echo "To start training:        python3 scripts/mlx_finetune.py --list_file <path> --model_path ./base_model"
echo "=================================================================="
