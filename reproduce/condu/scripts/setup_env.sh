#!/bin/bash
# =============================================================================
# ConDU Reproduction on LibContinual - Environment Setup
# Usage: bash reproduce/condu/scripts/setup_env.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LIBCONTINUAL_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

cd "${LIBCONTINUAL_ROOT}"

echo "This script is a best-effort bootstrap for the ConDU reproduction."
echo "If any step fails because of your CUDA, conda, or network setup, run the commands manually."
echo ""

echo "========== 1. Creating the conda environment =========="
conda create -n condu python=3.12 -y
eval "$(conda shell.bash hook)"
conda activate condu

echo "========== 2. Installing PyTorch (CUDA 12.8 index) =========="
pip install torch==2.11.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "========== 3. Installing project dependencies =========="
# LibContinual core deps
pip install numpy pillow scikit-learn pandas tqdm timm pyyaml regex ftfy diffdist continuum

# Dataset conversion helpers
pip install scipy pyarrow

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
    print(f'GPU memory:     {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
"

echo "========== 5. Pre-downloading CLIP ViT-B/16 weights =========="
python -c "
from core.model.backbone.clip import load
model = load('ViT-B/16', device='cpu', jit=False)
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
echo "  StanfordCars is no longer available for auto-download."
echo "  Download parquet files from HuggingFace, then run the conversion script:"
echo ""
echo "    1. Download train/test parquet files from:"
echo "       https://huggingface.co/datasets/tanganke/stanford_cars/tree/main"
echo "    2. Place parquet files in a directory, then run:"
echo "       python reproduce/condu/datasetHandling/stanford_cars.py --parquet-dir /path/to/parquets --output-base ./data/stanford_cars"
echo ""
echo "  Expected output structure:"
echo "    data/stanford_cars/"
echo "    ├── devkit/"
echo "    │   ├── cars_train_annos.mat"
echo "    │   └── cars_meta.mat"
echo "    ├── cars_train/  (8144 images)"
echo "    ├── cars_test/   (8041 images)"
echo "    └── cars_test_annos_withlabels.mat"
echo ""
echo "  Verify with:"
echo "    python -c \"from torchvision.datasets import StanfordCars; StanfordCars('./data', split='train'); print('OK')\""
echo ""
echo "========== Setup complete =========="
echo "Example commands:"
echo "  python reproduce/condu/scripts/gen_benchmark_configs.py"
echo "  python run_trainer.py --config condu_MTIL_FT"
echo "  bash reproduce/condu/scripts/run_all_benchmarks.sh"
