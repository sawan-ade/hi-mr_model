#!/bin/bash
# setup.sh — AdiVaani MT Project: One-shot environment setup
# Run this in Colab/Kaggle before any notebook:
#   !bash setup.sh
# ─────────────────────────────────────────────────────────────────────────────

set -e   # Exit on any error

echo "============================================================"
echo "  AdiVaani MT Project — Environment Setup"
echo "  MISN Lab, IIT Delhi"
echo "============================================================"

# ── 1. Install Python packages ───────────────────────────────────────────────
echo ""
echo "[1/4] Installing Python packages..."
pip install -q \
    torch>=2.0.0 \
    sentencepiece>=0.1.99 \
    sacrebleu>=2.3.1 \
    transformers>=4.35.0 \
    matplotlib>=3.7.0 \
    tqdm>=4.65.0 \
    pandas>=2.0.0 \
    seaborn>=0.12.0 \
    sklearn \
    nbformat>=5.9.0

echo "  Packages installed."

# ── 2. Clone / copy project structure ────────────────────────────────────────
echo ""
echo "[2/4] Setting up project directories..."

mkdir -p /content/adivaani/{checkpoints,plots,logs,reports,tokenizers}
mkdir -p /content/src/{models,training,tokenizers,evaluation,utils,configs,preprocessing}

# Copy source modules if they exist (when running from the repo)
if [ -d "src" ]; then
    cp -r src /content/
    echo "  Copied src/ modules."
else
    echo "  src/ not found — modules will be imported inline from notebooks."
fi

echo "  Directories created."

# ── 3. GPU check ─────────────────────────────────────────────────────────────
echo ""
echo "[3/4] GPU check..."
python3 -c "
import torch
if torch.cuda.is_available():
    name  = torch.cuda.get_device_name(0)
    vram  = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'  GPU   : {name}')
    print(f'  VRAM  : {vram:.1f} GB')
    print(f'  CUDA  : {torch.version.cuda}')
    print(f'  fp16  : Enabled')
else:
    print('  WARNING: No GPU found. Training will be very slow.')
    print('  Colab: Runtime → Change runtime type → T4 GPU')
"

# ── 4. Generate .ipynb files from .py sources ─────────────────────────────────
echo ""
echo "[4/4] Generating Jupyter notebooks..."
if [ -f "build_notebooks.py" ]; then
    python3 build_notebooks.py
else
    echo "  build_notebooks.py not found — skipping .ipynb generation."
    echo "  The .py files in notebooks/ can be opened directly in VS Code."
fi

echo ""
echo "============================================================"
echo "  Setup complete!"
echo "  Notebook order:"
echo "    01_preprocessing.ipynb   → Clean data, train tokenizer"
echo "    02_seq2seq_attention.ipynb → LSTM Seq2Seq + Bahdanau"
echo "    03_bert_embeddings.ipynb  → BERT embedding experiments"
echo "    04_training_evaluation.ipynb → Full evaluation + analysis"
echo "    05_transformer_blocks.ipynb → RoPE, GQA, RMSNorm, SwiGLU"
echo "    06_pretraining.ipynb      → BERT MLM + GPT CLM"
echo "    07_final_analysis.ipynb   → BERT+GPT translator + report"
echo "============================================================"
