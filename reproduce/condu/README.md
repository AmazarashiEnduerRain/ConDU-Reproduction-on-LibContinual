# ConDU: Enhanced Continual Learning of Vision-Language Models with Model Fusion [(ICLR 2026)](https://arxiv.org/abs/2503.10705)

## Abstract

ConDU introduces model fusion into continual learning for vision-language models. Instead of storing fully isolated task models, it keeps a unified delta model together with task triggers and prototypes, and alternates between decoupling task-specific updates and re-unifying them. This LibContinual reproduction ports the multi-dataset MTIL setting, LoRA support, prototype-based task-agnostic inference, and the ConDU-specific metrics `Average`, `Last`, and `Transfer` into the LibContinual training pipeline.

## Reproduction Scope

This folder focuses on the LibContinual reproduction of the ConDU project under the 11-dataset MTIL benchmark:

- `MTIL` with full fine-tuning and LoRA.
- `Task-agnostic MTIL` with full fine-tuning and LoRA.
- `Few-shot MTIL` with full fine-tuning and LoRA.
- `Ablation: expert-space prototype`.
- `Ablation: no rescaler`.

The upstream ConDU repository uses separate training and evaluation scripts. In this LibContinual port, training and evaluation are integrated into `Trainer`, so a single `python run_trainer.py --config ...` run is enough to train a session and print the final `ConDU Metrics`.

## Key Files And Scripts

All commands below assume you are in the `LibContinual/` root directory.

| Path | Role | Notes |
| :--- | :--- | :--- |
| `reproduce/condu/scripts/setup_env.sh` | Best-effort environment bootstrap script. | Creates the conda env, installs dependencies, downloads CLIP weights, and tries to pre-download 10 of the 11 datasets. It may fail on some machines, so treat it as an executable checklist rather than a guaranteed one-click installer. |
| `reproduce/condu/scripts/gen_benchmark_configs.py` | Benchmark config generator. | Expands [`config/condu.yaml`](../../config/condu.yaml) into the runnable configs `condu_*.yaml` under [`config/`](../../config). |
| `reproduce/condu/scripts/run_all_benchmarks.sh` | Batch training launcher. | Regenerates configs and runs all 5 experiment families (8 concrete configs), with support for `--only`, `--ft-only`, and `--shutdown`. |
| `reproduce/condu/datasetHandling/SUN397.py` | SUN397 parquet-to-torchvision conversion script. | Converts Hugging Face parquet shards into the folder layout expected by `torchvision.datasets.SUN397`. |
| `reproduce/condu/datasetHandling/stanford_cars.py` | Stanford Cars parquet-to-torchvision conversion script. | Converts parquet shards and builds the `.mat` annotation files required by `torchvision.datasets.StanfordCars`. |
| `reproduce/condu/datasetHandling/GenerateDatasets.md` | Dataset conversion notes. | Documents the manual preparation flow for SUN397 and Stanford Cars. |

## Environment Setup

### Option 1: Use the bootstrap script

```bash
cd LibContinual
bash reproduce/condu/scripts/setup_env.sh
```

This is the fastest way to see the intended environment, but it is not guaranteed to finish cleanly on every machine. CUDA wheel availability, mirror reachability, and dataset download endpoints may vary.

### Option 2: Manual setup

If the script fails, run the steps manually:

```bash
cd LibContinual
conda create -n condu python=3.12 -y
conda activate condu
pip install torch==2.11.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install numpy pillow scikit-learn pandas tqdm timm pyyaml regex ftfy diffdist continuum scipy pyarrow
pip install peft accelerate transformers huggingface_hub tokenizers
```

Optional checks:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "from core.model.backbone.clip import load; load('ViT-B/16', device='cpu', jit=False); print('CLIP ready')"
```

## Dataset Preparation

ConDU uses the 11-dataset MTIL benchmark. By default, the LibContinual config expects all datasets under `./data`, which means `LibContinual/data` when you run from the project root.

| Dataset | Default status | Recommended preparation |
| :--- | :--- | :--- |
| Aircraft | `torchvision` can download it. | Let `setup_env.sh` or `torchvision.datasets.FGVCAircraft` prepare it. |
| Caltech101 | `torchvision` can download it. | No extra processing required. |
| CIFAR100 | `torchvision` can download it. | No extra processing required. |
| DTD | `torchvision` can download it. | No extra processing required. |
| EuroSAT | `torchvision` can download it. | No extra processing required. |
| Flowers102 | `torchvision` can download it. | No extra processing required. |
| Food101 | `torchvision` can download it. | No extra processing required. |
| MNIST | `torchvision` can download it. | No extra processing required. |
| Oxford-IIIT Pet | `torchvision` can download it. | No extra processing required. |
| Stanford Cars | Usually needs manual preparation. | Download parquet shards and convert them with `reproduce/condu/datasetHandling/stanford_cars.py`. |
| SUN397 | Official download is often inconvenient. | The Hugging Face mirror plus `reproduce/condu/datasetHandling/SUN397.py` is usually the most practical path. |

### Manual conversion commands

```bash
cd LibContinual
python reproduce/condu/datasetHandling/SUN397.py --parquet-dir /path/to/sun397_parquet --output-base ./data/SUN397 --max-workers 16
python reproduce/condu/datasetHandling/stanford_cars.py --parquet-dir /path/to/stanford_cars_parquet --output-base ./data/stanford_cars --max-workers 16
```

More details are documented in [`datasetHandling/GenerateDatasets.md`](./datasetHandling/GenerateDatasets.md).

Quick verification:

```bash
python -c "from torchvision.datasets import SUN397, StanfordCars; SUN397('./data'); StanfordCars('./data', split='train'); print('dataset check passed')"
```

## Config Generation And Run Commands

The base reproduction template is [`config/condu.yaml`](../../config/condu.yaml). The script [`reproduce/condu/scripts/gen_benchmark_configs.py`](./scripts/gen_benchmark_configs.py) expands it into 8 runnable configs:

| Experiment family | Generated config(s) | Meaning |
| :--- | :--- | :--- |
| MTIL | `condu_MTIL_FT`, `condu_MTIL_LoRA` | Standard multi-dataset continual learning benchmark. |
| Task-agnostic MTIL | `condu_agnostic_MTIL_FT`, `condu_agnostic_MTIL_LoRA` | All tasks are evaluated in task-agnostic mode. |
| Few-shot MTIL | `condu_fewshot_MTIL_FT`, `condu_fewshot_MTIL_LoRA` | Uses `few_shot: 5` and shorter per-task training. |
| Ablation: expert-space prototype | `condu_ablation_expert_proto_FT` | Computes prototypes from expert space. |
| Ablation: no rescaler | `condu_ablation_no_rescaler_FT` | Disables the ConDU rescaler. |

### Generate the benchmark configs

```bash
cd LibContinual
python reproduce/condu/scripts/gen_benchmark_configs.py
```

### Run a single experiment

```bash
cd LibContinual
python run_trainer.py --config condu_MTIL_FT
python run_trainer.py --config condu_MTIL_LoRA
python run_trainer.py --config condu_agnostic_MTIL_FT
python run_trainer.py --config condu_agnostic_MTIL_LoRA
python run_trainer.py --config condu_fewshot_MTIL_FT
python run_trainer.py --config condu_fewshot_MTIL_LoRA
python run_trainer.py --config condu_ablation_expert_proto_FT
python run_trainer.py --config condu_ablation_no_rescaler_FT
```

### Run the whole benchmark suite

```bash
cd LibContinual
bash reproduce/condu/scripts/run_all_benchmarks.sh
```

Useful variants:

```bash
bash reproduce/condu/scripts/run_all_benchmarks.sh --only MTIL_FT
bash reproduce/condu/scripts/run_all_benchmarks.sh --ft-only
```

## Reproduced Results

### Benchmark-level comparison

The files under [`result/`](../../result) show the current reproduction trajectory. The main FT target is the original ConDU MTIL result stored in [`official_result_MTIL_FT.txt`](../../result/official_result_MTIL_FT.txt).

| Run | Batch Size | Activation | Average | Last | Transfer | Source / Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Official ConDU MTIL-FT reference | 32 | QuickGELU | 78.80 | 87.10 | 70.80 | [`official_result_MTIL_FT.txt`](../../result/official_result_MTIL_FT.txt) |
| Early LibContinual port | 64 | not aligned | 76.72 | 87.07 | 66.24 | [`result_2_batchsize64_MTIL_FT.txt`](../../result/result_2_batchsize64_MTIL_FT.txt) |
| LibContinual with batch size 32 | 32 | not aligned | 76.12 | 86.52 | 66.20 | [`result_3_batchsize32_MTIL_FT.txt`](../../result/result_3_batchsize32_MTIL_FT.txt) |
| LibContinual with batch size 32 + QuickGELU | 32 | QuickGELU | 78.22 | 86.79 | 69.56 | [`result_4_batchsize32_QuickGELU.txt`](../../result/result_4_batchsize32_QuickGELU.txt) |
| LibContinual MTIL-LoRA exploratory run | 32 | QuickGELU | 60.60 | 60.64 | 64.61 | [`result_3_batchsize32_MTIL_LoRA.txt`](../../result/result_3_batchsize32_MTIL_LoRA.txt) |

The closest FT result so far is the `batch size 32 + QuickGELU` run, which is within `-0.58` Average, `-0.31` Last, and `-1.24` Transfer points of the stored official reference.

### Per-dataset FT comparison

The table below compares the official MTIL-FT reference against the best currently recorded LibContinual FT run (`batch size 32 + QuickGELU`).

| Dataset | Official Avg | Reproduced Avg | Official Last | Reproduced Last | Official Transfer | Reproduced Transfer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Aircraft | 59.6 | 59.21 | 58.6 | 58.18 | - | - |
| Caltech101 | 93.4 | 96.51 | 93.7 | 97.24 | 88.1 | 88.59 |
| CIFAR100 | 83.7 | 82.31 | 86.6 | 84.99 | 68.9 | 68.31 |
| DTD | 68.1 | 67.02 | 76.1 | 74.57 | 46.4 | 45.35 |
| EuroSAT | 83.4 | 82.58 | 98.2 | 97.76 | 57.1 | 55.83 |
| Flowers | 83.7 | 83.17 | 93.4 | 93.33 | 71.4 | 70.45 |
| Food | 90.1 | 89.40 | 91.9 | 91.27 | 88.7 | 87.78 |
| MNIST | 76.7 | 74.83 | 99.6 | 99.46 | 65.5 | 60.74 |
| OxfordPet | 90.6 | 89.37 | 94.8 | 94.85 | 89.3 | 87.30 |
| StanfordCars | 68.6 | 67.51 | 84.9 | 84.04 | 65.0 | 63.77 |
| SUN397 | 68.6 | 68.53 | 80.5 | 78.97 | 67.8 | 67.48 |

## Pitfalls And Suggested Fixes

- `QuickGELU` is mandatory. The CLIP backbone was pretrained with `QuickGELU`, and using plain `GELU` causes a noticeable drop in ConDU performance.
- The checked-in base config [`config/condu.yaml`](../../config/condu.yaml) currently uses `batch_size: 64`. If you are chasing the official MTIL-FT numbers, set `batch_size: 32` before regenerating the benchmark configs.
- `setup_env.sh` is a best-effort automation script, not a guaranteed installer. If one step fails, continue manually with the printed commands instead of treating the whole setup as invalid.
- `pyarrow` is required by both dataset conversion scripts, and `scipy` is additionally required for Stanford Cars because the script writes `.mat` files.
- `SUN397` conversion is memory- and I/O-heavy. If the process is killed, lower `--max-workers` from `16` to `8` or `4`.
- `StanfordCars` must end up with `devkit/cars_meta.mat`, `devkit/cars_train_annos.mat`, and `cars_test_annos_withlabels.mat`. If `torchvision.datasets.StanfordCars` cannot load the dataset, verify those files first.
- The upstream ConDU repository separates training and evaluation into different shell scripts. This LibContinual port evaluates inside `Trainer`, so `python run_trainer.py --config ...` is the correct entry point here.
- The upstream `MTIL_LoRA.sh` uses `--iterations 1`, and the original loop effectively performs two optimization steps. If you want strict parity with that schedule, edit [`reproduce/condu/scripts/gen_benchmark_configs.py`](./scripts/gen_benchmark_configs.py) or the generated `condu_*LoRA*.yaml` files before running.

## Citation

```bibtex
@article{gao2025enhanced,
  title={Enhanced Continual Learning of Vision-Language Models with Model Fusion},
  author={Gao, Haoyuan and Zhang, Zicong and Wei, Yuqi and Zhao, Linglan and Li, Guilin and Li, Yexin and Kong, Linghe and Huang, Weiran},
  journal={arXiv preprint arXiv:2503.10705},
  year={2025}
}
```
