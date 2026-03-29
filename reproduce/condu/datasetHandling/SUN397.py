import argparse
import gc
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LIBCONTINUAL_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
DEFAULT_OUTPUT_BASE = os.path.join(LIBCONTINUAL_ROOT, "data", "SUN397")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Hugging Face SUN397 parquet shards to the torchvision SUN397 layout."
    )
    parser.add_argument(
        "--parquet-dir",
        default="./data",
        help="Directory containing the downloaded SUN397 parquet shards.",
    )
    parser.add_argument(
        "--output-base",
        default=DEFAULT_OUTPUT_BASE,
        help="Output directory for the converted SUN397 dataset.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Number of worker processes used for image decoding.",
    )
    return parser.parse_args()


def extract_class_names_from_metadata(parquet_file_path):
    """Read the class-name mapping from parquet metadata or dataset_info.json."""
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
    """Decode one image and save it into the original SUN397 folder structure."""
    img_bytes, label_idx, img_id, class_names, output_base = args
    try:
        label_path = class_names[label_idx].strip("/")
        target_dir = os.path.join(output_base, label_path)
        os.makedirs(target_dir, exist_ok=True)

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img.save(os.path.join(target_dir, f"{img_id}.jpg"), quality=95)
        return True
    except Exception:
        return False


def generate_classname_txt(class_names, output_base):
    """Generate the ClassName.txt file required by torchvision.datasets.SUN397."""
    txt_path = os.path.join(output_base, "ClassName.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for name in class_names:
            line = name if name.startswith("/") else "/" + name
            f.write(line + "\n")
    print(f"Generated {txt_path} with {len(class_names)} class names.")


def run_extraction(parquet_dir, output_base, max_workers):
    files = sorted(f for f in os.listdir(parquet_dir) if f.endswith(".parquet"))
    if not files:
        print(f"No parquet files were found in {parquet_dir}.")
        return

    class_names = extract_class_names_from_metadata(os.path.join(parquet_dir, files[0]))
    if not class_names:
        print("Could not recover the class-name mapping. Keep dataset_info.json next to the parquet shards if needed.")
        return

    print(f"Recovered {len(class_names)} class names.")
    os.makedirs(output_base, exist_ok=True)
    generate_classname_txt(class_names, output_base)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for file_name in files:
            file_path = os.path.join(parquet_dir, file_name)
            print(f"\nProcessing shard: {file_name}")

            table = pq.read_table(file_path).to_pydict()
            tasks = []
            for i in range(len(table["label"])):
                tasks.append(
                    (
                        table["image"][i]["bytes"],
                        table["label"][i],
                        f"sun_{file_name.split('-')[1]}_{i:05d}",
                        class_names,
                        output_base,
                    )
                )

            list(
                tqdm(
                    executor.map(save_image_task, tasks),
                    total=len(tasks),
                    desc="Decoding images",
                )
            )

            del table, tasks
            gc.collect()

    print(f"\nConversion finished. Output directory: {output_base}")


if __name__ == "__main__":
    args = parse_args()
    run_extraction(args.parquet_dir, args.output_base, args.max_workers)
