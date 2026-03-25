#!/bin/bash
# =============================================================================
# ConDU Reproduction on LibContinual - Environment Setup
# Usage: bash scripts/setup_env.sh
# =============================================================================

set -e

echo "========== 1. Creating conda environment =========="
conda create -n condu python=3.10 -y
eval "$(conda shell.bash hook)"
conda activate condu

echo "========== 2. Installing PyTorch 2.11 (CUDA 12.8) =========="
pip install torch==2.11.0 torchvision==0.25.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128

echo "========== 3. Installing project dependencies =========="
# LibContinual core deps
pip install numpy pillow scikit-learn pandas tqdm timm pyyaml regex ftfy diffdist

# ConDU additional deps (from original repo, needed for compatibility)
pip install peft accelerate transformers huggingface_hub tokenizers

echo "========== 4. Verifying installation =========="
python -c "
import torch
print(f'PyTorch:        {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU:            {torch.cuda.get_device_name(0)}')
    print(f'CUDA version:   {torch.version.cuda}')
    print(f'GPU memory:     {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')
"

echo "========== 5. Pre-downloading CLIP ViT-B/16 weights =========="
python -c "
from core.model.backbone.clip import load_clip
model, _ = load_clip('ViT-B/16', device='cpu')
print('CLIP ViT-B/16 loaded successfully.')
"

echo "========== 6. Pre-downloading all 11 datasets =========="
python -c "
import torchvision.datasets as tvd
import os
root = './data'
os.makedirs(root, exist_ok=True)
datasets = [
    ('Aircraft',     lambda: tvd.FGVCAircraft(root, split='train', download=True)),
    ('Caltech101',   lambda: tvd.Caltech101(root, download=True)),
    ('CIFAR100',     lambda: tvd.CIFAR100(root, train=True, download=True)),
    ('DTD',          lambda: tvd.DTD(root, split='train', download=True)),
    ('EuroSAT',      lambda: tvd.EuroSAT(root, download=True)),
    ('Flowers',      lambda: tvd.Flowers102(root, split='train', download=True)),
    ('Food',         lambda: tvd.Food101(root, split='train', download=True)),
    ('MNIST',        lambda: tvd.MNIST(root, train=True, download=True)),
    ('OxfordPet',    lambda: tvd.OxfordIIITPet(root, split='trainval', download=True)),
    ('StanfordCars', lambda: tvd.StanfordCars(root, split='train', download=True)),
    ('SUN397',       lambda: tvd.SUN397(root, download=True)),
]
for name, loader in datasets:
    try:
        print(f'  {name}...', end=' ', flush=True)
        loader()
        print('OK')
    except Exception as e:
        print(f'FAILED: {e}')
print('Dataset download complete.')
"

echo "========== Setup complete =========="
echo "Run experiments with: bash scripts/run_all_benchmarks.sh"