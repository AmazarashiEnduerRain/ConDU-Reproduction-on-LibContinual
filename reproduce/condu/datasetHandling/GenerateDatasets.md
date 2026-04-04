# Dataset Conversion Notes For ConDU

This note explains the two datasets that usually need manual preparation in the ConDU reproduction:

- `SUN397`
- `StanfordCars`

All commands below assume you are in the `LibContinual/` root directory.

## Why These Scripts Exist

Most ConDU datasets can be downloaded directly through `torchvision`. The two exceptions in practice are:

- `SUN397`: the official archive is large and often inconvenient to download reliably.
- `StanfordCars`: the original download path is no longer dependable for automatic setup.

To make the reproduction easier, this folder provides two conversion scripts that transform Hugging Face parquet shards into the directory layouts expected by `torchvision`.

> **Note for users outside China**: The Hugging Face mirror links and download instructions below are primarily intended for users in mainland China, where direct access to Hugging Face is often restricted. If you can access Hugging Face directly, simply download the datasets from the original Hugging Face URLs without using any mirror.

## Required Dependencies

Install these packages before running the conversion scripts:

```bash
pip install pyarrow scipy pillow tqdm
```

Notes:

- `pyarrow` is required by both scripts because the input files are parquet shards.
- `scipy` is required by `stanford_cars.py` because it writes `.mat` annotation files.

## SUN397

### Recommended source

The Hugging Face mirror is usually the easiest source:

- https://huggingface.co/datasets/1aurent/SUN397

Download the parquet shards to a local directory, then run:

```bash
python reproduce/condu/datasetHandling/SUN397.py \
  --parquet-dir /path/to/sun397_parquet \
  --output-base ./data/SUN397 \
  --max-workers 16
```

### What the script does

- Recovers the class-name mapping from parquet metadata or `dataset_info.json`.
- Rebuilds the original hierarchical SUN397 folder structure.
- Generates `ClassName.txt`, which is required by `torchvision.datasets.SUN397`.

### Expected output

```text
data/SUN397/
├── ClassName.txt
├── a/
├── b/
└── ...
```

### Verification

```bash
python -c "from torchvision.datasets import SUN397; ds = SUN397('./data'); print(len(ds))"
```

### Practical notes

- SUN397 conversion is I/O- and memory-heavy. On smaller machines, reduce `--max-workers` to `8` or `4` if the process gets killed.
- **It is strongly recommended to run both conversion scripts in a GPU environment** (e.g., on the same machine where you will train). In our experience, running on a CPU-only machine either requires very low `--max-workers` (resulting in extremely slow processing) or causes crashes at higher worker counts (e.g., `--max-workers 16`). GPU environments typically have better I/O throughput and more stable multiprocessing.

## StanfordCars

### Recommended source

The parquet mirror used during this reproduction was:

- https://huggingface.co/datasets/tanganke/stanford_cars/tree/main

Download the train and test parquet shards, then run:

```bash
python reproduce/condu/datasetHandling/stanford_cars.py \
  --parquet-dir /path/to/stanford_cars_parquet \
  --output-base ./data/stanford_cars \
  --max-workers 16
```

### What the script does

- Recovers the 196 class names from parquet metadata or `dataset_info.json`.
- Saves the train and test images to the torchvision layout.
- Builds `cars_meta.mat`, `cars_train_annos.mat`, and `cars_test_annos_withlabels.mat`.
- Runs a compatibility check with `torchvision.datasets.StanfordCars`.

### Expected output

```text
data/stanford_cars/
├── devkit/
│   ├── cars_meta.mat
│   └── cars_train_annos.mat
├── cars_train/
├── cars_test/
└── cars_test_annos_withlabels.mat
```

### Verification

```bash
python -c "from torchvision.datasets import StanfordCars; ds = StanfordCars('./data', split='train'); print(len(ds))"
```

## Troubleshooting

- `No parquet files were found`: make sure `--parquet-dir` points to the directory that contains the downloaded parquet shards.
- `Could not recover the class-name mapping`: keep `dataset_info.json` next to the parquet files if the metadata has been stripped.
- `Compatibility check failed`: check that the output path is exactly `./data/stanford_cars` and confirm that the `.mat` files were created.
- Process killed or out of memory: reduce `--max-workers` and rerun the conversion.
