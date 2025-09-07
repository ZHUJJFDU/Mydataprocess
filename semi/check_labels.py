import os
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
import logging
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import time

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("label_check.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger()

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
    if label_array is None:
        return False
    return np.any(label_array != 0)

def check_label_file(args):
    """检查单个标签文件是否包含非零值，并返回详细统计信息"""
    file_path, subset = args
    
    try:
        # 读取标签文件
        label_array = read_nifti(file_path)
        
        if label_array is None:
            return {
                'file': os.path.basename(file_path),
                'subset': subset,
                'has_non_zero': False,
                'error': 'Failed to read file',
                'unique_values': [],
                'min': None,
                'max': None,
                'non_zero_count': 0,
                'total_voxels': 0,
                'non_zero_percentage': 0
            }
        
        # 检查是否包含非零值
        has_non_zero = has_non_zero_labels(label_array)
        
        # 获取唯一值
        unique_values = np.unique(label_array).tolist()
        
        # 计算非零体素数量和百分比
        non_zero_count = np.sum(label_array != 0)
        total_voxels = label_array.size
        non_zero_percentage = (non_zero_count / total_voxels) * 100 if total_voxels > 0 else 0
        
        return {
            'file': os.path.basename(file_path),
            'subset': subset,
            'has_non_zero': has_non_zero,
            'error': None,
            'unique_values': unique_values,
            'min': np.min(label_array),
            'max': np.max(label_array),
            'non_zero_count': int(non_zero_count),
            'total_voxels': int(total_voxels),
            'non_zero_percentage': float(non_zero_percentage)
        }
    except Exception as e:
        logger.error(f"处理文件 {file_path} 时出错: {str(e)}")
        return {
            'file': os.path.basename(file_path),
            'subset': subset,
            'has_non_zero': False,
            'error': str(e),
            'unique_values': [],
            'min': None,
            'max': None,
            'non_zero_count': 0,
            'total_voxels': 0,
            'non_zero_percentage': 0
        }

def check_labels(base_dir, max_workers=None):
    """检查所有标签文件是否包含非零值"""
    start_time = time.time()
    
    # 定义标签目录
    train_dir = os.path.join(base_dir, "labelsTr")
    test_dir = os.path.join(base_dir, "labelsTs")
    
    # 检查目录是否存在
    if not os.path.exists(train_dir):
        logger.error(f"训练集标签目录不存在: {train_dir}")
        return
    
    if not os.path.exists(test_dir):
        logger.error(f"测试集标签目录不存在: {test_dir}")
        return
    
    # 获取所有标签文件
    train_files = [os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.endswith(".nii.gz")]
    test_files = [os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.endswith(".nii.gz")]
    
    logger.info(f"找到 {len(train_files)} 个训练集标签文件")
    logger.info(f"找到 {len(test_files)} 个测试集标签文件")
    
    # 准备检查任务
    tasks = []
    for file_path in train_files:
        tasks.append((file_path, 'train'))
    for file_path in test_files:
        tasks.append((file_path, 'test'))
    
    # 使用多线程检查所有标签文件
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(check_label_file, tasks),
            total=len(tasks),
            desc="检查标签文件"
        ))
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 保存结果到CSV文件
    csv_path = "label_check_results.csv"
    df.to_csv(csv_path, index=False)
    
    # 计算统计信息
    total_files = len(results)
    files_with_non_zero = sum(1 for r in results if r['has_non_zero'])
    files_with_error = sum(1 for r in results if r['error'] is not None)
    
    train_total = sum(1 for r in results if r['subset'] == 'train')
    train_with_non_zero = sum(1 for r in results if r['subset'] == 'train' and r['has_non_zero'])
    
    test_total = sum(1 for r in results if r['subset'] == 'test')
    test_with_non_zero = sum(1 for r in results if r['subset'] == 'test' and r['has_non_zero'])
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 打印统计信息
    logger.info(f"\n检查完成! 耗时: {elapsed_time:.2f}秒")
    logger.info(f"总文件数: {total_files}")
    logger.info(f"包含非零值的文件数: {files_with_non_zero} ({files_with_non_zero/total_files*100:.2f}%)")
    logger.info(f"读取错误的文件数: {files_with_error}")
    logger.info(f"训练集: {train_with_non_zero}/{train_total} ({train_with_non_zero/train_total*100:.2f}%) 包含非零值")
    logger.info(f"测试集: {test_with_non_zero}/{test_total} ({test_with_non_zero/test_total*100:.2f}%) 包含非零值")
    logger.info(f"结果已保存到: {csv_path}")
    
    # 打印不包含非零值的文件
    files_without_non_zero = [r['file'] for r in results if not r['has_non_zero'] and r['error'] is None]
    if files_without_non_zero:
        logger.warning(f"以下 {len(files_without_non_zero)} 个文件不包含非零值:")
        for file_name in files_without_non_zero:
            logger.warning(f"  - {file_name}")
    
    # 打印读取错误的文件
    files_with_error = [r['file'] for r in results if r['error'] is not None]
    if files_with_error:
        logger.error(f"以下 {len(files_with_error)} 个文件读取出错:")
        for file_name in files_with_error:
            logger.error(f"  - {file_name}")
    
    return df

if __name__ == "__main__":
    # 设置基础目录
    base_dir = r"D:\myData\chaoyang\datasets\Task102_vesspe200\raw_splitted"
    
    # 设置并行处理的最大线程数，None表示自动决定（通常为CPU核心数）
    max_workers = None
    
    # 检查标签
    results_df = check_labels(base_dir, max_workers)
    
    # 打印一些额外的统计信息
    if results_df is not None:
        # 按标签值分组统计
        unique_values_counts = {}
        for _, row in results_df.iterrows():
            if row['unique_values']:
                values_str = ','.join(map(str, row['unique_values']))
                unique_values_counts[values_str] = unique_values_counts.get(values_str, 0) + 1
        
        logger.info("\n标签值分布:")
        for values_str, count in sorted(unique_values_counts.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  - 值 {values_str}: {count} 个文件")
        
        # 按非零百分比分组统计
        percentage_ranges = [(0, 0), (0, 0.1), (0.1, 1), (1, 10), (10, 100)]
        percentage_counts = {f"{r[0]}-{r[1]}%": 0 for r in percentage_ranges}
        
        for _, row in results_df.iterrows():
            percentage = row['non_zero_percentage']
            for r in percentage_ranges:
                if r[0] <= percentage < r[1] or (r[1] == 100 and percentage <= r[1]):
                    percentage_counts[f"{r[0]}-{r[1]}%"] += 1
                    break
        
        logger.info("\n非零标签百分比分布:")
        for range_str, count in percentage_counts.items():
            logger.info(f"  - {range_str}: {count} 个文件") 