import os
import shutil
import random
import json
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import time

def ensure_dir(directory):
    """确保目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"创建目录: {directory}")

def collect_matching_files(image_dir, label_dir, vessel_dir, json_dir):
    """
    收集匹配的文件（图像、标签和血管标签）
    
    返回:
    一个列表，包含匹配的文件名元组 [(image_file, label_file, vessel_file), ...]
    """
    # 获取所有图像文件
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.nii.gz')]
    
    matched_files = []
    for img_file in image_files:
        # 根据图像文件名构造对应的标签和血管文件名
        case_id = img_file.split('_0000.nii.gz')[0]  # 提取case_id
        label_file = f"{case_id}.nii.gz"
        json_file = f"{case_id}.json"
        vessel_file = f"{case_id}_vessel.nii.gz"
        
        # 检查对应的标签和血管文件是否存在
        if os.path.exists(os.path.join(label_dir, label_file)) and \
           os.path.exists(os.path.join(vessel_dir, vessel_file)) and \
           os.path.exists(os.path.join(json_dir, json_file)):
            matched_files.append((img_file, label_file, vessel_file, json_file))
    
    return matched_files

def copy_file(src_file, dst_file):
    """复制文件并返回结果"""
    try:
        shutil.copy2(src_file, dst_file)
        return True
    except Exception as e:
        print(f"复制文件时出错: {src_file} -> {dst_file}: {str(e)}")
        return False

def copy_files_with_multithreading(file_tasks, max_workers=None):
    """
    使用多线程复制文件
    
    参数:
    file_tasks -- 列表，每项为(源文件路径, 目标文件路径)元组
    max_workers -- 最大线程数
    
    返回:
    (成功次数, 失败次数)
    """
    # 自动设置线程数
    if max_workers is None:
        max_workers = min(32, os.cpu_count() * 5)
    
    successful = 0
    failed = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        
        # 提交所有任务
        for src, dst in file_tasks:
            futures.append(executor.submit(copy_file, src, dst))
        
        # 使用tqdm显示进度
        for future in tqdm(futures, total=len(futures), desc="复制文件"):
            if future.result():
                successful += 1
            else:
                failed += 1
    
    return successful, failed

def create_dataset(source_dir, output_dir, train_ratio=0.8, max_workers=None, max_samples=None):
    """
    创建数据集
    
    参数:
    source_dir -- 源数据目录，包含image, labelTr, artery三个子目录
    output_dir -- 输出目录，将创建Task103_vesspe结构
    train_ratio -- 训练集比例，默认0.8
    max_workers -- 最大线程数，默认自动设置
    max_samples -- 最大样本数，默认None表示使用所有可用样本
    """
    start_time = time.time()
    
    # 源目录
    image_dir = os.path.join(source_dir, 'image')
    label_dir = os.path.join(source_dir, 'labelTr')
    vessel_dir = os.path.join(source_dir, 'artery')

    # 检查源目录是否存在
    for dir_path in [image_dir, label_dir, vessel_dir]:
        if not os.path.exists(dir_path):
            print(f"错误: 源目录不存在: {dir_path}")
            return
    
    # 创建目标目录结构
    task_dir = os.path.join(output_dir, 'Task103_vesspe')
    raw_split_dir = os.path.join(task_dir, 'raw_splitted')
    
    # 训练集目录
    imagesTr_dir = os.path.join(raw_split_dir, 'imagesTr')
    labelsTr_dir = os.path.join(raw_split_dir, 'labelsTr')
    vesselsTr_dir = os.path.join(raw_split_dir, 'vesselsTr')
    
    # 测试集目录
    imagesTs_dir = os.path.join(raw_split_dir, 'imagesTs')
    labelsTs_dir = os.path.join(raw_split_dir, 'labelsTs')
    vesselsTs_dir = os.path.join(raw_split_dir, 'vesselsTs')
    
    # 创建所有目录
    for dir_path in [imagesTr_dir, labelsTr_dir, vesselsTr_dir, 
                    imagesTs_dir, labelsTs_dir, vesselsTs_dir]:
        ensure_dir(dir_path)
    
    # 收集匹配的文件
    print("收集匹配的文件...")
    matched_files = collect_matching_files(image_dir, label_dir, vessel_dir, label_dir)
    
    if not matched_files:
        print("错误: 未找到匹配的文件!")
        return
    
    original_count = len(matched_files)
    print(f"找到 {original_count} 组匹配的文件")
    
    # 如果指定了最大样本数，随机选择指定数量的样本
    if max_samples is not None and max_samples > 0 and max_samples < len(matched_files):
        random.shuffle(matched_files)  # 先随机打乱
        matched_files = matched_files[:max_samples]  # 选择指定数量
        print(f"根据max_samples参数，随机选择了 {max_samples} 组文件（从 {original_count} 组中）")
    
    # 再次随机打乱文件列表（用于训练/测试集划分）
    random.shuffle(matched_files)
    
    # 计算训练集和测试集的分割点
    split_index = int(len(matched_files) * train_ratio)
    train_files = matched_files[:split_index]
    test_files = matched_files[split_index:]
    
    print(f"数据集划分: 训练集 {len(train_files)} 例, 测试集 {len(test_files)} 例 (比例 {train_ratio:.2f})")
    
    # 准备复制任务
    file_tasks = []
    
    # 训练集复制任务
    for img_file, label_file, vessel_file, json_file in train_files:
        file_tasks.extend([
            (os.path.join(image_dir, img_file), os.path.join(imagesTr_dir, img_file)),
            (os.path.join(label_dir, label_file), os.path.join(labelsTr_dir, label_file)),
            (os.path.join(label_dir, json_file), os.path.join(labelsTr_dir, json_file)),
            (os.path.join(vessel_dir, vessel_file), os.path.join(vesselsTr_dir, vessel_file))
        ])
    
    # 测试集复制任务
    for img_file, label_file, vessel_file, json_file in test_files:
        file_tasks.extend([
            (os.path.join(image_dir, img_file), os.path.join(imagesTs_dir, img_file)),
            (os.path.join(label_dir, label_file), os.path.join(labelsTs_dir, label_file)),
            (os.path.join(label_dir, json_file), os.path.join(labelsTs_dir, json_file)),
            (os.path.join(vessel_dir, vessel_file), os.path.join(vesselsTs_dir, vessel_file))
        ])
    
    # 创建dataset.json文件
    create_dataset_json(task_dir, train_files, test_files)
    
    # 使用多线程复制文件
    print(f"开始复制文件, 共 {len(file_tasks)} 个文件...")
    successful, failed = copy_files_with_multithreading(file_tasks, max_workers)
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 打印统计信息
    print(f"\n数据集创建完成! 耗时: {elapsed_time:.2f}秒")
    print(f"总文件数: {len(file_tasks)}, 成功: {successful}, 失败: {failed}")
    print(f"数据集路径: {task_dir}")

def create_dataset_json(task_dir, train_files, test_files):
    """
    创建dataset.json文件
    
    参数:
    task_dir -- 任务目录
    train_files -- 训练集文件列表
    test_files -- 测试集文件列表
    """
    # 提取case ID
    train_cases = [file[0].split('_0000.nii.gz')[0] for file in train_files]
    test_cases = [file[0].split('_0000.nii.gz')[0] for file in test_files]
    
    # 构造JSON数据
    dataset_json = {
        "task": "Task103_vesspe",
        "name": "102",
        "target_class": 0,
        "test_labels": true,
        "labels": {
            "0": "thrombus"
        },
        "modalities": {
            "0": "CT"
        },
        "dim": 3
    }
    
    # 保存JSON文件
    json_path = os.path.join(task_dir, 'dataset.json')
    with open(json_path, 'w') as f:
        json.dump(dataset_json, f, indent=4)
    
    print(f"保存dataset.json: {json_path}")

if __name__ == "__main__":
    # 源数据目录
    source_dir = r"d:\myData\chaoyang\new"
    
    # 输出目录
    output_dir = r"d:\myData\chaoyang\datasets"
    
    # 训练集比例
    train_ratio = 0.8  # 80%训练, 20%测试
    
    # 限制样本数量 (设置为None表示使用所有可用样本)
    max_samples = None  # 可以根据需要修改为任意正整数，或设置为None
    
    # 创建数据集
    create_dataset(source_dir, output_dir, train_ratio, max_samples=max_samples) 