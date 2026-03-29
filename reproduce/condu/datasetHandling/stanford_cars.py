import argparse
import gc
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import scipy.io as sio
from PIL import Image
from tqdm import tqdm


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LIBCONTINUAL_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
DEFAULT_OUTPUT_BASE = os.path.join(LIBCONTINUAL_ROOT, "data", "stanford_cars")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Hugging Face Stanford Cars parquet shards to the torchvision StanfordCars layout."
    )
    parser.add_argument(
        "--parquet-dir",
        default="./data",
        help="Directory containing the downloaded Stanford Cars parquet shards.",
    )
    parser.add_argument(
        "--output-base",
        default=DEFAULT_OUTPUT_BASE,
        help="Output directory for the converted Stanford Cars dataset.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Number of worker processes used for image decoding.",
    )
    return parser.parse_args()


def extract_class_names_from_metadata(parquet_file_path):
    """Read the 196 class names from parquet metadata or dataset_info.json."""
    print("Reading the class-name mapping from parquet metadata...")
    table = pq.read_table(parquet_file_path)
    metadata = table.schema.metadata or {}

    if b"huggingface" in metadata:
        hf_meta = json.loads(metadata[b"huggingface"].decode("utf-8"))
        for feature in hf_meta["info"]["features"].values():
            if "names" in feature:
                return feature["names"]

    info_path = os.path.abspath(
        os.path.join(os.path.dirname(parquet_file_path), "..", "dataset_info.json")
    )
    if os.path.exists(info_path):
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        return info["features"]["label"]["names"]

    return None


def save_image_task(args):
    """Decode one image, save it, and return its annotation entry."""
    img_bytes, label_idx, img_id, output_dir = args
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        file_name = f"{img_id:05d}.jpg"
        img.save(os.path.join(output_dir, file_name), quality=95)
        width, height = img.size
        return {
            "fname": file_name,
            "class": label_idx + 1,  # torchvision expects 1-indexed labels
            "x1": 1,
            "y1": 1,
            "x2": width,
            "y2": height,
            "success": True,
        }
    except Exception:
        return {"success": False}


def build_annos_mat(annos_list):
    """Build a torchvision-compatible annotations array for .mat export."""
    dtype = np.dtype(
        [
            ("bbox_x1", "O"),
            ("bbox_y1", "O"),
            ("bbox_x2", "O"),
            ("bbox_y2", "O"),
            ("class", "O"),
            ("fname", "O"),
        ]
    )
    arr = np.empty(len(annos_list), dtype=dtype)
    for i, anno in enumerate(annos_list):
        arr[i] = (
            np.array([[anno["x1"]]], dtype=np.uint16),
            np.array([[anno["y1"]]], dtype=np.uint16),
            np.array([[anno["x2"]]], dtype=np.uint16),
            np.array([[anno["y2"]]], dtype=np.uint16),
            np.array([[anno["class"]]], dtype=np.uint8),
            anno["fname"],
        )
    return arr.reshape(1, -1)


def build_meta_mat(class_names):
    """Build the class_names array used by devkit/cars_meta.mat."""
    return np.array(class_names, dtype=object).reshape(1, -1)


def process_split(split_name, parquet_dir, parquet_files, output_dir, max_workers):
    """Convert one split and return the generated annotation list."""
    os.makedirs(output_dir, exist_ok=True)
    all_annos = []
    global_img_id = 1

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for file_name in parquet_files:
            file_path = os.path.join(parquet_dir, file_name)
            print(f"\nProcessing shard: {file_name}")

            table = pq.read_table(file_path).to_pydict()
            num_images = len(table["label"])
            tasks = []

            for i in range(num_images):
                tasks.append(
                    (
                        table["image"][i]["bytes"],
                        table["label"][i],
                        global_img_id + i,
                        output_dir,
                    )
                )

            results = list(
                tqdm(
                    executor.map(save_image_task, tasks),
                    total=len(tasks),
                    desc=f"Decoding {split_name}",
                )
            )

            for result in results:
                if result["success"]:
                    all_annos.append(result)

            global_img_id += num_images
            del table, tasks, results
            gc.collect()

    print(f"Saved {len(all_annos)} {split_name} images to {output_dir}")
    return all_annos


def run_extraction(parquet_dir, output_base, max_workers):
    all_files = sorted(f for f in os.listdir(parquet_dir) if f.endswith(".parquet"))
    if not all_files:
        print(f"No parquet files were found in {parquet_dir}.")
        return

    class_names = extract_class_names_from_metadata(os.path.join(parquet_dir, all_files[0]))
    if not class_names:
        print("Could not recover the class-name mapping. Keep dataset_info.json next to the parquet shards if needed.")
        return

    print(f"Recovered {len(class_names)} class names.")
    train_files = sorted(f for f in all_files if "train" in f)
    test_files = sorted(f for f in all_files if "test" in f)

    if not train_files and not test_files:
        print(f"Could not infer the train/test split from file names: {all_files}")
        print("Expected shard names to contain 'train' or 'test'.")
        return

    devkit_dir = os.path.join(output_base, "devkit")
    os.makedirs(devkit_dir, exist_ok=True)

    meta_path = os.path.join(devkit_dir, "cars_meta.mat")
    sio.savemat(meta_path, {"class_names": build_meta_mat(class_names)})
    print(f"Generated {meta_path} with {len(class_names)} class names.")

    if train_files:
        print(f"\n{'=' * 50}")
        print(f"Processing the train split ({len(train_files)} shard(s))")
        print(f"{'=' * 50}")
        train_annos = process_split(
            "train",
            parquet_dir,
            train_files,
            os.path.join(output_base, "cars_train"),
            max_workers,
        )
        train_mat_path = os.path.join(devkit_dir, "cars_train_annos.mat")
        sio.savemat(train_mat_path, {"annotations": build_annos_mat(train_annos)})
        print(f"Saved train annotations to {train_mat_path} ({len(train_annos)} entries).")

    if test_files:
        print(f"\n{'=' * 50}")
        print(f"Processing the test split ({len(test_files)} shard(s))")
        print(f"{'=' * 50}")
        test_annos = process_split(
            "test",
            parquet_dir,
            test_files,
            os.path.join(output_base, "cars_test"),
            max_workers,
        )
        test_mat_path = os.path.join(output_base, "cars_test_annos_withlabels.mat")
        sio.savemat(test_mat_path, {"annotations": build_annos_mat(test_annos)})
        print(f"Saved test annotations to {test_mat_path} ({len(test_annos)} entries).")

    print(f"\n{'=' * 50}")
    print("Checking torchvision.datasets.StanfordCars compatibility...")
    try:
        from torchvision.datasets import StanfordCars

        data_root = os.path.dirname(output_base)
        train_ds = StanfordCars(data_root, split="train")
        test_ds = StanfordCars(data_root, split="test")
        img, label = train_ds[0]
        print(f"Train split size: {len(train_ds)}")
        print(f"Test split size:  {len(test_ds)}")
        print(f"Sample check: label={label}, image_size={img.size}")
        print("Compatibility check passed.")
    except Exception as exc:
        print(f"Compatibility check failed: {exc}")

    print(f"\nConversion finished. Output directory: {output_base}")


if __name__ == "__main__":
    args = parse_args()
    run_extraction(args.parquet_dir, args.output_base, args.max_workers)
