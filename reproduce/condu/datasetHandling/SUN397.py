import os
import io
import json
import gc
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# ================= 配置区 =================
PARQUET_DIR = "./data"
OUTPUT_BASE = "/root/autodl-tmp/LibContinual/data/SUN397"
MAX_WORKERS = 16 # 5090 算力机建议开启 12-16 进程
# ==========================================

def extract_class_names_from_metadata(parquet_file_path):
    """直接从 Parquet 文件头读取 Hugging Face 注入的类名映射"""
    print("正在从 Parquet 元数据中提取类名映射...")
    table = pq.read_table(parquet_file_path)
    # 查找 pandas/huggingface 特有的元数据
    metadata = table.schema.metadata
    if b'huggingface' in metadata:
        hf_meta = json.loads(metadata[b'huggingface'].decode('utf-8'))
        # 寻找 label 对应的 names 列表
        for feature in hf_meta['info']['features'].values():
            if 'names' in feature:
                return feature['names']
    
    # 备选方案：如果元数据被剥离，尝试寻找本地 dataset_info.json
    info_path = os.path.join(os.path.dirname(parquet_file_path), "../dataset_info.json")
    if os.path.exists(info_path):
        with open(info_path, 'r') as f:
            info = json.load(f)
            return info['features']['label']['names']
            
    return None

def save_image_task(args):
    """多进程核心：解码并按层级存储"""
    img_bytes, label_idx, img_id, class_names = args
    try:
        # 获取层级路径，例如 "a/abbey"
        # 注意：这里会自动保留原有的 a/abbey 结构
        label_path = class_names[label_idx].strip("/")
        target_dir = os.path.join(OUTPUT_BASE, label_path)
        os.makedirs(target_dir, exist_ok=True)
        
        # JPEG 解码与保存
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img.save(os.path.join(target_dir, f"{img_id}.jpg"), quality=95)
        return True
    except:
        return False

def run_extraction():
    files = sorted([f for f in os.listdir(PARQUET_DIR) if f.endswith('.parquet')])
    if not files:
        print("未找到 Parquet 文件，请检查路径。")
        return

    # 1. 强行提取类名
    class_names = extract_class_names_from_metadata(os.path.join(PARQUET_DIR, files[0]))
    if not class_names:
        print("❌ 无法获取类名映射！请检查当前目录下是否有 dataset_info.json")
        return
    print(f"✅ 成功找回 {len(class_names)} 个类名。")

    # 2. 创建输出目录 & 生成 ClassName.txt (torchvision 必需)
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    generate_classname_txt(class_names)

    # 3. 开启进程池
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for f_name in files:
            file_path = os.path.join(PARQUET_DIR, f_name)
            print(f"\n正在并发处理分片: {f_name}")
            
            # 有卡模式内存充足，直接读取整表提升速度
            table = pq.read_table(file_path).to_pydict()
            
            # 构建高并发任务包
            tasks = []
            for i in range(len(table['label'])):
                tasks.append((
                    table['image'][i]['bytes'],
                    table['label'][i],
                    f"sun_{f_name.split('-')[1]}_{i:05d}",
                    class_names
                ))
            
            # 并行执行
            list(tqdm(executor.map(save_image_task, tasks), total=len(tasks), desc="多核并行解码中"))
            
            # 及时释放内存
            del table, tasks
            gc.collect()

def generate_classname_txt(class_names):
    """生成 torchvision SUN397 所需的 ClassName.txt"""
    txt_path = os.path.join(OUTPUT_BASE, "ClassName.txt")
    with open(txt_path, 'w') as f:
        for name in class_names:
            # torchvision 期望每行格式: /a/abbey
            line = name if name.startswith("/") else "/" + name
            f.write(line + "\n")
    print(f"已生成: {txt_path} ({len(class_names)} 个类名)")


if __name__ == "__main__":
    run_extraction()
    print(f"\n✨ 提取完成！结构已完美对齐：{OUTPUT_BASE}")