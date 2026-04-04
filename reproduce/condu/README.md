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

### Hardware and CUDA compatibility

The torch and CUDA versions should be chosen based on your GPU hardware:

- **Original ConDU**: trained on **4 x RTX 4090** with `torch==2.6.0` (see `requirements.txt` in the upstream repo). The full dependency list includes `apex`, `deepspeed`, `xformers`, etc., but most are not required for the core training and evaluation pipeline.
- **This reproduction**: developed and tested on a single **RTX PRO 6000** (96 GB, Blackwell architecture) with `torch==2.11.0` and CUDA 12.8.
- **Important**: CUDA 12.8 and above currently only supports Blackwell-architecture GPUs (e.g., RTX PRO 6000, RTX 5090). For Ampere/Ada GPUs (e.g., RTX 3090, RTX 4090), use CUDA 12.4 or an earlier compatible version and adjust the torch installation URL accordingly (e.g., `--index-url https://download.pytorch.org/whl/cu124`).

<details>
<summary>Original ConDU requirements.txt (for reference)</summary>

```
continuum
accelerate==1.4.0
apex==0.9.10dev
bitsandbytes
deepspeed==0.10.0
ftfy
huggingface_hub==0.30.2
numpy
pandas
peft==0.8.2
Pillow
regex==2023.5.5
scipy==1.8.1
scikit_learn
tokenizers
torch==2.6.0
torchvision
tqdm==4.65.0
transformers==4.51.3
```

(Trimmed to packages relevant to the core ConDU pipeline; the full file also lists `openai`, `sglang`, `wilds`, `xformers`, etc.)
</details>

### Option 1: Use the bootstrap script

```bash
cd LibContinual
bash reproduce/condu/scripts/setup_env.sh
```

This is the fastest way to see the intended environment, but it is not guaranteed to finish cleanly on every machine. CUDA wheel availability, mirror reachability, and dataset download endpoints may vary.

### Option 2: Manual setup

If the script fails, run the steps manually. Adjust the CUDA version in the `--index-url` to match your hardware:

```bash
cd LibContinual
conda create -n condu python=3.12 -y
conda activate condu
# For Blackwell GPUs (CUDA 12.8):
pip install torch==2.11.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# For Ampere/Ada GPUs (CUDA 12.4):
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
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

If you want to save time, you can also edit the generated configs `config/condu_MTIL_FT.yaml` and `config/condu_MTIL_LoRA.yaml` and set `eval_mode: both`. In this mode, a single run reports both `mixed` and `agnostic` inference results, so you can reuse the standard MTIL runs instead of launching separate task-agnostic evaluation runs just to obtain both metrics.

## Reproduced Results

The final reproduction logs and paper-style result tables are archived in the `reproduced_results` branch under `result/`. This README keeps concise Markdown summary tables here for direct reading, while the branch `reproduced_results` stores the complete logs and the exported table PDFs.

- `Official` rows are the upstream ConDU reference numbers.
- `Reproduced` without a suffix means a strict reproduction of the released ConDU implementation, including the original mean-fusion behavior in task-agnostic inference.
- `Expanded` means the extended LibContinual implementation with `temperature = 0.3`, confidence-weighted aggregation, and dynamic expert-weight gating on top of the released ConDU logic.

### MTIL

Full 11-dataset table: see `result/table_MTIL.pdf` in the `reproduced_results` branch.

| Method | Transfer | Average | Last | Note |
| :--- | :---: | :---: | :---: | :--- |
| Official FT | 70.80 | **78.80** | 87.10 | Upstream ConDU reference |
| Reproduced FT | 69.93 | 78.60 | **87.12** | Main LibContinual FT reproduction |
| Reproduced FT (expanded) | 69.70 | 78.09 | 86.97 | Expanded reproduction variant |
| Official LoRA | **70.30** | 78.30 | 86.20 | Upstream ConDU reference |
| Reproduced LoRA | 70.20 | 77.06 | 84.25 | Main LibContinual LoRA reproduction |
| Reproduced LoRA (expanded) | 69.73 | 76.56 | 84.01 | Expanded reproduction variant |

### Task-agnostic MTIL

Full 11-dataset table: see `result/table_task_agnostic_MTIL.pdf` in the `reproduced_results` branch.

| Method | Average | Last | Note |
| :--- | :---: | :---: | :--- |
| Official FT | **78.10** | **86.40** | Upstream ConDU reference |
| Reproduced FT | 73.37 | 77.92 | Main LibContinual FT reproduction |
| Reproduced FT (expanded) | 78.06 | 86.25 | Expanded reproduction variant |
| Official LoRA | 78.00 | 85.10 | Upstream ConDU reference |
| Reproduced LoRA | 72.49 | 76.76 | Main LibContinual LoRA reproduction |
| Reproduced LoRA (expanded) | 76.46 | 83.44 | Expanded reproduction variant |

### Few-shot MTIL

Full 11-dataset table: see `result/table_few_shot_MTIL.pdf` in the `reproduced_results` branch.

| Method | Transfer | Average | Last | Note |
| :--- | :---: | :---: | :---: | :--- |
| Official FT | 70.00 | 72.30 | 76.60 | Upstream ConDU reference |
| Reproduced FT | 69.75 | 72.19 | 77.10 | Main LibContinual FT reproduction |
| Official LoRA | **70.30** | **72.70** | **77.40** | Upstream ConDU reference |
| Reproduced LoRA | 69.70 | 71.19 | 75.25 | Main LibContinual LoRA reproduction |

### Ablation: no rescaler

Full 11-dataset table: see `result/table_ablation_no_rescaler.pdf` in the `reproduced_results` branch.

| Method | Transfer | Average | Last | Note |
| :--- | :---: | :---: | :---: | :--- |
| Official | **70.40** | **74.20** | **77.10** | Upstream ConDU ablation result |
| Reproduced | 69.00 | 73.21 | 77.02 | LibContinual reproduction |

### Ablation: expert-space prototype

Full 11-dataset table: see `result/table_ablation_expert_based.pdf` in the `reproduced_results` branch.

| Method | Transfer | Average | Note |
| :--- | :---: | :---: | :--- |
| Official | 67.70 | 77.80 | Upstream ConDU ablation result |
| Reproduced | **70.13** | **78.23** | LibContinual reproduction |

Among the final LibContinual runs, the strongest standard MTIL result is the strict FT reproduction at `78.60 / 87.12 / 69.93` (`Average / Last / Transfer`), which is already very close to the upstream FT reference `78.80 / 87.10 / 70.80`. In task-agnostic MTIL, the `FT (expanded)` variant is the closest match to the upstream FT result, reaching `78.06 / 86.25`, while the strict released-code-aligned variant drops much more severely.

The reason for that collapse is not a bookkeeping mistake in metric computation, but the behavior of off-task experts under the original mean fusion. After detailed output diagnosis, we found that in the strict released-code-aligned setting, many off-task experts show very poor cross-task behavior: their logits are flat, low-margin, and high-entropy compared with the own-task expert. Under uniform averaging, these harmful off-task experts dilute the correct expert's signal and cause the task-agnostic performance collapse. The `expanded` variants mitigate this problem by reweighting experts with confidence and applying dynamic expert gating. A more detailed diagnostic discussion is archived in `result/diagnose.md` in the `reproduced_results` branch.

For the LoRA results, the remaining gap to the upstream numbers is not distributed uniformly across datasets. The main deficit in `Average` and `Last` is concentrated on the single Flowers dataset, while most other datasets are already close to the upstream LoRA reference in MTIL, task-agnostic MTIL, and few-shot MTIL. After systematically checking the LoRA injection positions, freezing strategy, rank setting, and optimization path, we did not observe the kind of cross-dataset mismatch that would indicate a general LoRA implementation bug. The logs instead suggest that Flowers is the dominant source of error: the drop already appears at the raw fine-tuned LoRA expert, becomes larger after expert reconstruction, and only changes slightly after task-agnostic fusion. This is consistent with the nature of Flowers102 as a fine-grained dataset with limited training data, where LoRA is more sensitive to training trajectory, numerical path, and hardware differences than full fine-tuning.

## Pitfalls And Suggested Fixes

### Activation function

- `QuickGELU` is mandatory. The CLIP backbone was pretrained with `QuickGELU`, and using plain `GELU` causes a noticeable drop in ConDU performance. Make sure `act_layer: QuickGELU` is present in the backbone config for ALL experiment variants, including LoRA.

### CLIP implementation alignment

- We also introduced a strict alignment path for the original OpenAI/ConDU-style CLIP implementation in order to rule out backbone-implementation mismatch as a reproduction error source.
- In practice, however, the final experiments show that the performance gap between the original CLIP implementation and LibContinual's CLIP implementation is relatively small. This alignment work was still important for reproduction rigor, but it does not appear to be the dominant factor behind the main result differences.

### Batch size setting

- After clarifying with the authors, the `batch_size: 32` statement in the paper should be treated as a paper-side mistake. The released ConDU code uses `batch_size: 64`, and the released-code-aligned reproduction in this repository therefore follows `batch_size: 64`.
- This matters because ConDU controls training length by total iteration count rather than epochs. Changing batch size changes the number of samples seen during training, so `32` and `64` are not interchangeable settings under the same `max_iterations`.
- The checked-in base config [`config/condu.yaml`](../../config/condu.yaml) therefore uses `batch_size: 64`.

### LoRA `max_iterations`

- After clarifying with the authors, the intended `max_iterations` for the standard LoRA setting is `1000`, matching the FT setting. The released script value `--iterations 1` should therefore be treated as an error in the released code rather than the intended training budget.
- If interpreted literally, `--iterations 1` would produce only **2 optimization steps** because the original loop runs `range(iterations + 1)`. Together with `warmup_length: 100`, both steps would remain inside linear warmup, which is inconsistent with the reported LoRA performance and empirically leads to severe underfitting.
- In this reproduction, the standard MTIL LoRA and task-agnostic MTIL LoRA settings use `max_iterations: 1000`, while the few-shot LoRA setting follows the few-shot schedule with `max_iterations: 500`.

### Task-agnostic inference and dynamic expert fusion

- The task-agnostic benchmark was the main challenge of this reproduction and consumed by far the largest amount of debugging and analysis effort.
- In the strict released-code-aligned setting, task-agnostic inference can collapse because off-task experts sometimes generalize very poorly across tasks, and the original uniform mean fusion lets these harmful experts wash out the own-expert signal.
- To fit the original ConDU task-agnostic performance more faithfully, we introduced and tested a series of mechanisms, including `temperature = 0.3`, confidence-weighted aggregation, dynamic expert-weight gating, and related safeguards on expert selection/retention. As the final results show, this direction is effective and can substantially recover the task-agnostic benchmark.
- Another worthwhile follow-up direction is hybrid aggregation that combines confidence and cosine similarity. The current implementation already supports this family of weighting rules, but we did not run a full benchmark sweep for it because repeated task-agnostic multi-benchmark experiments are computationally very expensive in practice.
- The current implementation should therefore be viewed as a validated and promising solution rather than a fully tuned endpoint. Because the computational cost of repeated multi-benchmark runs is very high, we did not continue an exhaustive hyperparameter search.
- Interested readers can continue tuning the task-agnostic fusion logic, for example by increasing the minimum retained weight floor for the top-1 expert, adjusting the retention threshold, experimenting with confidence-plus-cosine weighting, or further refining the gating hyperparameters. The current implementation and the archived diagnostic logs in the `reproduced_results` branch can be used as the practical starting point for such follow-up work.
- If you find issues in this reproduction, or if you successfully match the original ConDU task-agnostic benchmark while staying strictly aligned with the released implementation, feedback is very welcome. Please feel free to contact me at `241880152@smail.nju.edu.cn`; I would sincerely appreciate suggestions on where the current reproduction can still be improved.

### General notes

- `setup_env.sh` is a best-effort automation script, not a guaranteed installer. If one step fails, continue manually with the printed commands instead of treating the whole setup as invalid.
- `pyarrow` is required by both dataset conversion scripts, and `scipy` is additionally required for Stanford Cars because the script writes `.mat` files.
- `SUN397` conversion is memory- and I/O-heavy. If the process is killed, lower `--max-workers` from `16` to `8` or `4`.
- `StanfordCars` must end up with `devkit/cars_meta.mat`, `devkit/cars_train_annos.mat`, and `cars_test_annos_withlabels.mat`. If `torchvision.datasets.StanfordCars` cannot load the dataset, verify those files first.
- The upstream ConDU repository separates training and evaluation into different shell scripts. This LibContinual port evaluates inside `Trainer`, so `python run_trainer.py --config ...` is the correct entry point here.

### Experiment parameter summary

| Experiment | `batch_size` | `max_iterations` | Learning rates | `few_shot` | `block_layer` | `eval_mode` |
| :--- | :---: | :---: | :--- | :---: | :--- | :---: |
| MTIL_FT | 64 | 1000 | `[5e-5, 1e-5, ..., 1e-5]` | 0 | (default) | mixed |
| MTIL_LoRA | 64 | 1000 | `[1e-3, 5e-4, 2e-3, ...]` | 0 | `ResidualAttentionBlock_MLP_LoRA` | mixed |
| agnostic_MTIL_FT | 64 | 1000 | same as MTIL_FT | 0 | (default) | agnostic |
| agnostic_MTIL_LoRA | 64 | 1000 | same as MTIL_LoRA | 0 | `ResidualAttentionBlock_MLP_LoRA` | agnostic |
| fewshot_MTIL_FT | 64 | 500 | `[5e-5, 1e-5, ..., 5e-5, 1e-5, 1e-5]` | 5 | (default) | mixed |
| fewshot_MTIL_LoRA | 64 | 500 | `[3e-3, 8e-4, 1.5e-3, ...]` | 5 | `ResidualAttentionBlock_MLP_LoRA` | mixed |
| ablation_expert_proto_FT | 64 | 1000 | same as MTIL_FT | 0 | (default) | mixed |
| ablation_no_rescaler_FT | 64 | 1000 | same as MTIL_FT | 0 | (default) | mixed |

All experiments use `warmup_length: 100`, `optimizer: AdamW`, `weight_decay: 0.0`, `label_smoothing: 0.2`, and `logits_num: 4`.

For the exact runnable settings, use [`config/condu.yaml`](../../config/condu.yaml), the generated `config/condu_*.yaml` files, and [`scripts/gen_benchmark_configs.py`](./scripts/gen_benchmark_configs.py) as the source of truth.

## Citation

```bibtex
@article{gao2025enhanced,
  title={Enhanced Continual Learning of Vision-Language Models with Model Fusion},
  author={Gao, Haoyuan and Zhang, Zicong and Wei, Yuqi and Zhao, Linglan and Li, Guilin and Li, Yexin and Kong, Linghe and Huang, Weiran},
  journal={arXiv preprint arXiv:2503.10705},
  year={2025}
}
```
