import os
import shutil
import SimpleITK as sitk
import numpy as np
from tqdm import tqdm
import logging
import concurrent.futures
import time
from functools import partial

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("collect_data.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger()

def has_thrombus(mask_path):
    """
    检查掩码文件中是否包含血栓标签
    
    参数:
    mask_path -- penew_mask.nii.gz的路径
    
    返回:
    True 如果包含血栓标签，否则 False
    """
    try:
        mask = sitk.ReadImage(mask_path)
        mask_array = sitk.GetArrayFromImage(mask)
        # 如果掩码中有非零值（血栓标签），则返回True
        return np.any(mask_array > 0)
    except Exception as e:
        logger.error(f"读取或处理文件 {mask_path} 时出错: {str(e)}")
        return False

def ensure_dir(directory):
    """确保目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")

def process_single_case(case_tuple, output_dirs):
    """
    处理单个案例（用于多线程）
    
    参数:
    case_tuple -- 包含(索引, ((image_path, penew_mask_path, artery_mask_path), original_path))的元组
    output_dirs -- 输出目录字典
    
    返回:
    (索引, 原始路径, 新文件名, 是否成功)的元组
    """
    i, ((image_path, penew_mask_path, artery_mask_path), original_path) = case_tuple
    
    # 新文件名
    new_image_name = f"case_{i}_0000.nii.gz"
    new_label_name = f"case_{i}.nii.gz"
    new_artery_name = f"case_{i}_vessel.nii.gz"
    
    # 新文件路径
    new_image_path = os.path.join(output_dirs['image'], new_image_name)
    new_label_path = os.path.join(output_dirs['label'], new_label_name)
    new_artery_path = os.path.join(output_dirs['artery'], new_artery_name)
    
    # 复制文件
    try:
        shutil.copy2(image_path, new_image_path)
        shutil.copy2(penew_mask_path, new_label_path)
        shutil.copy2(artery_mask_path, new_artery_path)
        logger.info(f"成功复制案例 {i}: {os.path.dirname(image_path)}")
        return (i, original_path, new_image_name, True)
    except Exception as e:
        logger.error(f"复制案例 {i} 时出错: {str(e)}")
        return (i, original_path, new_image_name, False)

def collect_and_organize_data(base_dir=r'd:/04', max_workers=None):
    """
    收集并整理数据
    
    参数:
    base_dir -- 基本目录，默认为d:/04
    max_workers -- 最大工作线程数，默认为None（自动设置为处理器数量的5倍）
    """
    start_time = time.time()
    
    # 自动设置最大工作线程数
    if max_workers is None:
        # 通常I/O密集型任务可以使用较多线程
        max_workers = min(32, os.cpu_count() * 5)
        logger.info(f"自动设置线程数为: {max_workers}")
    
    # 确保输出目录存在
    output_dirs = {
        'image': 'd:D:\myData\chaoyang\new\image',
        'label': 'd:D:\myData\chaoyang\new\label',
        'artery': 'd:D:\myData\chaoyang\new\artery'
    }
    
    # 确保输出根目录存在
    root_output_dir = 'd:/new'
    ensure_dir(root_output_dir)
    
    # 创建映射文件
    mapping_file_path = os.path.join(root_output_dir, 'mapping.txt')
    
    for dir_name in output_dirs.values():
        ensure_dir(dir_name)
    
    # 收集所有包含血栓的案例
    valid_cases = []
    original_paths = []  # 存储原始路径信息
    
    # 获取所有一级文件夹（患者文件夹）
    patient_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    logger.info(f"开始扫描文件，共找到 {len(patient_dirs)} 个患者文件夹")
    
    # 遍历每个患者文件夹
    for patient_dir in tqdm(patient_dirs, desc="扫描患者文件夹"):
        patient_path = os.path.join(base_dir, patient_dir)
        
        # 获取所有二级文件夹（CT文件夹）
        ct_dirs = [d for d in os.listdir(patient_path) if os.path.isdir(os.path.join(patient_path, d))]
        
        for ct_dir in ct_dirs:
            ct_path = os.path.join(patient_path, ct_dir)
            
            # 检查所需的三个文件是否都存在
            image_path = os.path.join(ct_path, "image.nii.gz")
            penew_mask_path = os.path.join(ct_path, "penew_mask.nii.gz")
            artery_mask_path = os.path.join(ct_path, "artery_mask.nii.gz")
            
            if all(os.path.exists(p) for p in [image_path, penew_mask_path, artery_mask_path]):
                # 检查penew_mask.nii.gz是否包含血栓标签
                if has_thrombus(penew_mask_path):
                    # 记录一级文件夹/二级文件夹/image.nii.gz格式的原始路径
                    relative_path = f"{patient_dir}/{ct_dir}/image.nii.gz"
                    valid_cases.append((image_path, penew_mask_path, artery_mask_path))
                    original_paths.append(relative_path)
                    logger.info(f"找到有效案例: {ct_path}")
    
    # 复制并重命名文件
    case_count = len(valid_cases)
    logger.info(f"共找到 {case_count} 个包含血栓的有效案例")
    
    # 使用多线程处理文件复制
    successful_cases = 0
    failed_cases = 0
    mapping_entries = []  # 用于存储映射条目
    
    # 创建进度条
    with tqdm(total=case_count, desc="多线程处理案例") as pbar:
        # 使用ThreadPoolExecutor进行多线程处理
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 创建任务列表
            futures = []
            for i, case_data in enumerate(zip(valid_cases, original_paths)):
                futures.append(executor.submit(process_single_case, (i, case_data), output_dirs))
            
            # 处理完成的任务
            for future in concurrent.futures.as_completed(futures):
                i, original_path, new_image_name, success = future.result()
                if success:
                    successful_cases += 1
                    mapping_entries.append((i, original_path, new_image_name))
                else:
                    failed_cases += 1
                pbar.update(1)
    
    # 按照索引排序映射条目
    mapping_entries.sort(key=lambda x: x[0])
    
    # 写入映射文件
    with open(mapping_file_path, 'w', encoding='utf-8') as mapping_file:
        for _, original_path, new_image_name in mapping_entries:
            mapping_file.write(f"{original_path} -> {new_image_name}\n")
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time_per_case = total_time / case_count if case_count > 0 else 0
    
    logger.info("数据收集和整理完成")
    logger.info(f"共处理 {case_count} 个案例, 成功: {successful_cases}, 失败: {failed_cases}")
    logger.info(f"总处理时间: {total_time:.2f} 秒, 平均每个案例: {avg_time_per_case:.2f} 秒")
    logger.info(f"映射文件已保存到: {mapping_file_path}")
    logger.info(f"数据已保存到:")
    for key, path in output_dirs.items():
        logger.info(f"  - {key}: {path}")

if __name__ == "__main__":
    # 使用指定目录作为基础目录，可选择指定线程数
    base_dir = r"D:\myData\chaoyang\04"
    # 使用默认线程数（CPU核心数 * 5，最大32）
    collect_and_organize_data(base_dir)
    
    # 或者指定线程数（例如，使用8个线程）
    # collect_and_organize_data(base_dir, max_workers=8) 