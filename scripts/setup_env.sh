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
pip install torch==2.11.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "========== 3. Installing project dependencies =========="
# LibContinual core deps
pip install numpy pillow scikit-learn pandas tqdm timm pyyaml regex ftfy diffdist

# scipy is required by torchvision's StanfordCars dataset
pip install scipy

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

echo "========== 6. Pre-downloading datasets (10 of 11) =========="
echo "  NOTE: StanfordCars must be downloaded manually. See instructions below."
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
    ('SUN397',       lambda: tvd.SUN397(root, download=True)),
]
for name, loader in datasets:
    try:
        print(f'  {name}...', end=' ', flush=True)
        loader()
        print('OK')
    except Exception as e:
        print(f'FAILED: {e}')
print('Auto-download complete (10/11 datasets).')
"

echo ""
echo "========== 7. StanfordCars manual setup =========="
echo "  The StanfordCars dataset is no longer available for auto-download."
echo "  Please download it manually and place files as follows:"
echo ""
echo "  data/stanford_cars/"
echo "  ├── devkit/"
echo "  │   └── cars_train_annos.mat"
echo "  ├── cars_train/"
echo "  │   ├── 00001.jpg"
echo "  │   ├── 00002.jpg"
echo "  │   └── ..."
echo "  ├── cars_test/"
echo "  │   ├── 00001.jpg"
echo "  │   ├── 00002.jpg"
echo "  │   └── ..."
echo "  └── cars_test_annos_withlabels.mat"
echo ""
echo "  Download sources (pick one):"
echo "    - Kaggle: https://www.kaggle.com/datasets/jessicali9530/stanford-cars-dataset"
echo "    - HuggingFace: https://huggingface.co/datasets/tanganke/stanford_cars"
echo ""
echo "  After placing the files, verify with:"
echo "    python -c \"from torchvision.datasets import StanfordCars; StanfordCars('./data', split='train'); print('OK')\""
echo ""
echo "========== Setup complete =========="
echo "Run experiments with: bash scripts/run_all_benchmarks.sh"