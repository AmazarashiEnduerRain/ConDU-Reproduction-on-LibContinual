import os
import io
import json
import gc
import numpy as np
import pyarrow.parquet as pq
import scipy.io as sio
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# ================= 配置区 =================
PARQUET_DIR = "./data"
OUTPUT_BASE = "/root/autodl-tmp/LibContinual/data/stanford_cars"
MAX_WORKERS = 16
# ==========================================

# torchvision.datasets.StanfordCars 期望的目录结构:
#   stanford_cars/
#   ├── devkit/
#   │   ├── cars_train_annos.mat   (annotations: structured array with fname, class, bbox)
#   │   └── cars_meta.mat          (class_names: 196 个类名)
#   ├── cars_train/
#   │   ├── 00001.jpg ... 08144.jpg
#   ├── cars_test/
#   │   ├── 00001.jpg ... 08041.jpg
#   └── cars_test_annos_withlabels.mat  (同 train 标注格式)
#
# torchvision 使用 sio.loadmat(path, squeeze_me=True)["annotations"] 解析,
# 每条标注需提供 annotation["fname"] (str) 和 annotation["class"] (int, 1-indexed).


def extract_class_names_from_metadata(parquet_file_path):
    """从 Parquet 文件的 HuggingFace 元数据中提取 196 个类名"""
    print("正在从 Parquet 元数据中提取类名映射...")
    table = pq.read_table(parquet_file_path)
    metadata = table.schema.metadata
    if b'huggingface' in metadata:
        hf_meta = json.loads(metadata[b'huggingface'].decode('utf-8'))
        for feature in hf_meta['info']['features'].values():
            if 'names' in feature:
                return feature['names']

    info_path = os.path.join(os.path.dirname(parquet_file_path), "../dataset_info.json")
    if os.path.exists(info_path):
        with open(info_path, 'r') as f:
            info = json.load(f)
            return info['features']['label']['names']

    return None


def save_image_task(args):
    """多进程核心: 解码图片, 返回标注信息"""
    img_bytes, label_idx, img_id, output_dir = args
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        fname = f'{img_id:05d}.jpg'
        img.save(os.path.join(output_dir, fname), quality=95)
        w, h = img.size
        return {
            'fname': fname,
            # HuggingFace label 0-indexed -> torchvision .mat 要求 1-indexed
            'class': label_idx + 1,
            'x1': 1, 'y1': 1, 'x2': w, 'y2': h,
            'success': True,
        }
    except:
        return {'success': False}


def build_annos_mat(annos_list):
    """构建 torchvision StanfordCars 兼容的 .mat 标注结构

    sio.loadmat(path, squeeze_me=True)["annotations"] 后:
    - 返回 shape=(N,) 的结构化数组
    - 每条: annotation["fname"] -> str, annotation["class"] -> int
    - bbox 字段虽非 StanfordCars.__init__ 必需, 但保留以兼容原始格式
    """
    dt = np.dtype([
        ('bbox_x1', 'O'), ('bbox_y1', 'O'), ('bbox_x2', 'O'), ('bbox_y2', 'O'),
        ('class', 'O'), ('fname', 'O'),
    ])
    arr = np.empty(len(annos_list), dtype=dt)
    for i, a in enumerate(annos_list):
        arr[i] = (
            np.array([[a['x1']]], dtype=np.uint16),
            np.array([[a['y1']]], dtype=np.uint16),
            np.array([[a['x2']]], dtype=np.uint16),
            np.array([[a['y2']]], dtype=np.uint16),
            np.array([[a['class']]], dtype=np.uint8),
            a['fname'],
        )
    return arr.reshape(1, -1)


def build_meta_mat(class_names):
    """构建 devkit/cars_meta.mat

    sio.loadmat(path, squeeze_me=True)["class_names"].tolist() 后:
    - 返回 list[str], 长度 196
    """
    names_arr = np.array(class_names, dtype=object).reshape(1, -1)
    return names_arr


def process_split(split_name, parquet_files, output_dir):
    """处理单个 split 的所有 parquet 分片, 返回标注列表"""
    os.makedirs(output_dir, exist_ok=True)
    all_annos = []
    global_img_id = 1

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for f_name in parquet_files:
            file_path = os.path.join(PARQUET_DIR, f_name)
            print(f"\n正在处理分片: {f_name}")

            table = pq.read_table(file_path).to_pydict()
            n = len(table['label'])

            tasks = []
            for i in range(n):
                tasks.append((
                    table['image'][i]['bytes'],
                    table['label'][i],
                    global_img_id + i,
                    output_dir,
                ))

            results = list(tqdm(
                executor.map(save_image_task, tasks),
                total=len(tasks),
                desc=f"解码 {split_name}"
            ))

            for r in results:
                if r['success']:
                    all_annos.append(r)

            global_img_id += n
            del table, tasks, results
            gc.collect()

    print(f"  {split_name}: {len(all_annos)} 张图片已保存至 {output_dir}")
    return all_annos


def run_extraction():
    all_files = sorted([f for f in os.listdir(PARQUET_DIR) if f.endswith('.parquet')])
    if not all_files:
        print("未找到 Parquet 文件，请检查 PARQUET_DIR 路径。")
        return

    # 1. 提取类名 (196 类)
    class_names = extract_class_names_from_metadata(os.path.join(PARQUET_DIR, all_files[0]))
    if class_names:
        print(f"成功提取 {len(class_names)} 个类名。")
    else:
        print("无法获取类名映射！请检查 Parquet 元数据或 dataset_info.json。")
        return

    # 2. 按文件名区分 train/test 分片
    train_files = sorted([f for f in all_files if 'train' in f])
    test_files = sorted([f for f in all_files if 'test' in f])

    if not train_files and not test_files:
        print(f"无法自动区分 train/test 分片。当前文件: {all_files}")
        print("请确保文件名包含 'train' 或 'test' 关键词。")
        return

    # 3. 创建目录
    devkit_dir = os.path.join(OUTPUT_BASE, 'devkit')
    os.makedirs(devkit_dir, exist_ok=True)

    # 4. 生成 cars_meta.mat
    meta_path = os.path.join(devkit_dir, 'cars_meta.mat')
    sio.savemat(meta_path, {'class_names': build_meta_mat(class_names)})
    print(f"已生成: {meta_path} ({len(class_names)} 个类名)")

    # 5. 处理 train split
    if train_files:
        print(f"\n{'='*50}")
        print(f"处理 train split ({len(train_files)} 个分片)")
        print(f"{'='*50}")
        train_annos = process_split('train', train_files, os.path.join(OUTPUT_BASE, 'cars_train'))
        mat_path = os.path.join(devkit_dir, 'cars_train_annos.mat')
        sio.savemat(mat_path, {'annotations': build_annos_mat(train_annos)})
        print(f"  标注已保存: {mat_path} ({len(train_annos)} 条)")

    # 6. 处理 test split
    if test_files:
        print(f"\n{'='*50}")
        print(f"处理 test split ({len(test_files)} 个分片)")
        print(f"{'='*50}")
        test_annos = process_split('test', test_files, os.path.join(OUTPUT_BASE, 'cars_test'))
        mat_path = os.path.join(OUTPUT_BASE, 'cars_test_annos_withlabels.mat')
        sio.savemat(mat_path, {'annotations': build_annos_mat(test_annos)})
        print(f"  标注已保存: {mat_path} ({len(test_annos)} 条)")

    # 7. 验证 torchvision 兼容性
    print(f"\n{'='*50}")
    print("验证 torchvision.datasets.StanfordCars 兼容性...")
    data_root = os.path.dirname(OUTPUT_BASE)
    try:
        from torchvision.datasets import StanfordCars
        train_ds = StanfordCars(data_root, split='train')
        test_ds = StanfordCars(data_root, split='test')
        print(f"  Train: {len(train_ds)} 张图片")
        print(f"  Test:  {len(test_ds)} 张图片")
        # 验证首张图片可正常加载
        img, label = train_ds[0]
        print(f"  样本验证: label={label}, img_size={img.size}")
        print("  验证通过!")
    except Exception as e:
        print(f"  验证失败: {e}")


if __name__ == "__main__":
    run_extraction()
    print(f"\n提取完成！输出目录: {OUTPUT_BASE}")