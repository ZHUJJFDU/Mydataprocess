import os
import shutil
import json
import random
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
import logging
from concurrent.futures import ThreadPoolExecutor

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("dataset_creation.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger()

def ensure_dir(directory):
    """确保目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")

def read_nifti(file_path):
    """读取NIfTI文件并返回numpy数组"""
    try:
        image = sitk.ReadImage(file_path)
        array = sitk.GetArrayFromImage(image)
        return array
    except Exception as e:
        logger.error(f"读取文件 {file_path} 时出错: {str(e)}")
        return None

def has_non_zero_labels(label_array):
    """检查标签数组是否包含非零值"""
    return np.any(label_array != 0)

def check_case(args):
    """检查病例是否有非零标签"""
    case_id, label_file, setone_file = args
    
    # 读取标签文件
    label_array = read_nifti(label_file)
    if label_array is None:
        logger.error(f"无法读取标签文件 {label_file}")
        return case_id, False, False
    
    # 检查标签是否有非零值
    label_has_non_zero = has_non_zero_labels(label_array)
    
    # 读取setone标签文件
    setone_array = read_nifti(setone_file)
    if setone_array is None:
        logger.error(f"无法读取setone标签文件 {setone_file}")
        return case_id, label_has_non_zero, False
    
    # 检查setone标签是否有非零值
    setone_has_non_zero = has_non_zero_labels(setone_array)
    
    return case_id, label_has_non_zero, setone_has_non_zero

def copy_file(src, dst):
    """复制文件并确保目标目录存在"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        shutil.copy2(src, dst)
        return True
    except Exception as e:
        logger.error(f"复制文件 {src} 到 {dst} 时出错: {str(e)}")
        return False

def process_case(args):
    """处理单个病例，复制文件到目标位置"""
    case_id, image_file, label_file, json_file, setone_file, is_train, output_dir = args
    
    try:
        # 确定目标子目录
        if is_train:
            image_subdir = "imagesTr"
            label_subdir = "labelsTr"
            setone_subdir = "labelsTr1"
        else:
            image_subdir = "imagesTs"
            label_subdir = "labelsTs"
            setone_subdir = "labelsTs1"
        
        # 构建目标文件路径
        image_dst = os.path.join(output_dir, image_subdir, os.path.basename(image_file))
        label_dst = os.path.join(output_dir, label_subdir, os.path.basename(label_file))
        json_dst = os.path.join(output_dir, label_subdir, os.path.basename(json_file))
        setone_dst = os.path.join(output_dir, setone_subdir, os.path.basename(setone_file))
        
        # 复制文件
        success = True
        success = success and copy_file(image_file, image_dst)
        success = success and copy_file(label_file, label_dst)
        success = success and copy_file(json_file, json_dst)
        success = success and copy_file(setone_file, setone_dst)
        
        return case_id, success
    except Exception as e:
        logger.error(f"处理病例 {case_id} 时出错: {str(e)}")
        return case_id, False

def create_dataset(input_dir, output_dir, num_cases=200, train_ratio=0.8, max_workers=None):
    """创建数据集，从输入目录选择指定数量的病例，按比例划分训练和测试集"""
    import time
    start_time = time.time()
    
    # 确保输出目录存在
    ensure_dir(output_dir)
    
    # 创建所需的子目录
    subdirs = ["imagesTr", "imagesTs", "labelsTr", "labelsTs", "labelsTr1", "labelsTs1"]
    for subdir in subdirs:
        ensure_dir(os.path.join(output_dir, subdir))
    
    # 定义输入目录
    image_dir = os.path.join(input_dir, "image")
    label_dir = os.path.join(input_dir, "labelTr")
    setone_dir = os.path.join(input_dir, "labelsetone")
    
    # 检查目录是否存在
    if not all(os.path.exists(d) for d in [image_dir, label_dir, setone_dir]):
        logger.error(f"输入目录不存在: {image_dir}, {label_dir}, 或 {setone_dir}")
        return
    
    # 获取所有图像文件
    image_files = [f for f in os.listdir(image_dir) if f.endswith("_0000.nii.gz")]
    
    if not image_files:
        logger.error(f"在 {image_dir} 中未找到图像文件")
        return
    
    logger.info(f"找到 {len(image_files)} 个图像文件")
    
    # 准备检查任务
    check_tasks = []
    valid_cases = []
    
    for image_file in image_files:
        # 从图像文件名中提取case_id
        # 文件名格式: case_序号_0000.nii.gz
        case_id = image_file.split("_0000.nii.gz")[0]
        
        # 构建标签和setone文件名
        label_file = f"{case_id}.nii.gz"
        json_file = f"{case_id}.json"
        
        # 检查文件是否存在
        label_path = os.path.join(label_dir, label_file)
        json_path = os.path.join(label_dir, json_file)
        setone_path = os.path.join(setone_dir, label_file)
        
        if not all(os.path.exists(p) for p in [label_path, json_path, setone_path]):
            logger.warning(f"病例 {case_id} 缺少必要文件，跳过")
            continue
        
        # 添加到检查任务
        check_tasks.append((case_id, label_path, setone_path))
    
    # 使用多线程检查标签是否有非零值
    logger.info("检查标签是否有非零值...")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(check_case, check_tasks),
            total=len(check_tasks),
            desc="检查标签"
        ))
        
        # 筛选有效病例（标签和setone都有非零值）
        for case_id, label_has_non_zero, setone_has_non_zero in results:
            if label_has_non_zero and setone_has_non_zero:
                valid_cases.append(case_id)
            else:
                logger.warning(f"病例 {case_id} 标签无非零值，跳过 (label: {label_has_non_zero}, setone: {setone_has_non_zero})")
    
    logger.info(f"找到 {len(valid_cases)} 个有效病例（标签和setone都有非零值）")
    
    # 如果有效病例数量不足，则使用所有有效病例
    if len(valid_cases) < num_cases:
        logger.warning(f"有效病例数量 ({len(valid_cases)}) 少于请求数量 ({num_cases})，使用所有有效病例")
        selected_cases = valid_cases
    else:
        # 随机选择指定数量的病例
        selected_cases = random.sample(valid_cases, num_cases)
    
    # 计算训练集和测试集的数量
    num_train = int(len(selected_cases) * train_ratio)
    num_test = len(selected_cases) - num_train
    
    # 划分训练集和测试集
    random.shuffle(selected_cases)
    train_cases = selected_cases[:num_train]
    test_cases = selected_cases[num_train:]
    
    logger.info(f"选择了 {len(selected_cases)} 个病例，其中训练集 {len(train_cases)} 例，测试集 {len(test_cases)} 例")
    
    # 准备处理任务
    process_tasks = []
    
    # 训练集任务
    for case_id in train_cases:
        image_file = os.path.join(image_dir, f"{case_id}_0000.nii.gz")
        label_file = os.path.join(label_dir, f"{case_id}.nii.gz")
        json_file = os.path.join(label_dir, f"{case_id}.json")
        setone_file = os.path.join(setone_dir, f"{case_id}.nii.gz")
        
        process_tasks.append((
            case_id,
            image_file,
            label_file,
            json_file,
            setone_file,
            True,  # is_train
            output_dir
        ))
    
    # 测试集任务
    for case_id in test_cases:
        image_file = os.path.join(image_dir, f"{case_id}_0000.nii.gz")
        label_file = os.path.join(label_dir, f"{case_id}.nii.gz")
        json_file = os.path.join(label_dir, f"{case_id}.json")
        setone_file = os.path.join(setone_dir, f"{case_id}.nii.gz")
        
        process_tasks.append((
            case_id,
            image_file,
            label_file,
            json_file,
            setone_file,
            False,  # is_train
            output_dir
        ))
    
    # 使用多线程处理所有任务
    logger.info("开始复制文件...")
    success_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(process_case, process_tasks),
            total=len(process_tasks),
            desc="复制文件"
        ))
        
        for case_id, success in results:
            if success:
                success_count += 1
            else:
                logger.error(f"处理病例 {case_id} 失败")
    
    # 创建dataset.json文件
    dataset_json = {
        "name": "Task104_200",
        "description": "Vessel and PE detection dataset with 200 cases",
        "reference": "",
        "licence": "",
        "release": "1.0",
        "tensorImageSize": "3D",
        "modality": {
            "0": "CT"
        },
        "labels": {
            "0": "background",
            "1": "vessel",
            "2": "thrombus"
        },
        "numTraining": len(train_cases),
        "numTest": len(test_cases),
        "training": [
            {"image": f"./imagesTr/{case_id}_0000.nii.gz", "label": f"./labelsTr/{case_id}.nii.gz"} 
            for case_id in train_cases
        ],
        "test": [
            f"./imagesTs/{case_id}_0000.nii.gz" for case_id in test_cases
        ]
    }
    
    # 保存dataset.json
    with open(os.path.join(output_dir, "dataset.json"), 'w') as f:
        json.dump(dataset_json, f, indent=4)
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 打印统计信息
    logger.info(f"\n数据集创建完成! 耗时: {elapsed_time:.2f}秒")
    logger.info(f"成功处理 {success_count}/{len(process_tasks)} 个病例")
    logger.info(f"训练集: {len(train_cases)} 例")
    logger.info(f"测试集: {len(test_cases)} 例")
    logger.info(f"数据集已保存到: {output_dir}")

if __name__ == "__main__":
    import time
    
    # 设置随机种子，确保结果可重复
    random.seed(42)
    
    # 设置输入和输出目录
    input_dir = r"D:\myData\chaoyang\new"
    output_dir = r"D:\myData\chaoyang\datasets\Task104_200"
    
    # 设置数据集参数
    num_cases = 200  # 选择的病例数量
    train_ratio = 0.8  # 训练集比例
    
    # 设置并行处理的最大线程数，None表示自动决定（通常为CPU核心数）
    max_workers = None
    
    # 创建数据集
    create_dataset(input_dir, output_dir, num_cases, train_ratio, max_workers) 