import os
import json
import numpy as np
import nibabel as nib
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import time

def ensure_dir(directory):
    """确保目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"创建目录: {directory}")

def check_and_fix_label_continuity(file_path, fixed_files_list):
    """
    检查并修复标签文件中的标签值连续性
    
    参数:
    file_path -- 标签文件路径
    fixed_files_list -- 用于记录修复的文件的列表
    
    返回:
    True 如果文件被修复, False 如果文件不需要修复或修复失败
    """
    try:
        file_name = os.path.basename(file_path)
        
        # 读取NIfTI文件
        label_img = nib.load(file_path)
        label_data = label_img.get_fdata()
        affine = label_img.affine
        
        # 获取所有非零标签值
        unique_labels = np.unique(label_data)
        unique_labels = unique_labels[unique_labels > 0]  # 排除背景值0
        
        # 检查标签是否连续
        expected_labels = np.arange(1, len(unique_labels) + 1)
        
        # 如果标签值已经连续，不需要修复
        if np.array_equal(unique_labels, expected_labels):
            return False
        
        print(f"发现标签值不连续: {file_name}, 当前标签值: {unique_labels}")
        
        # 创建标签映射
        label_mapping = dict(zip(sorted(unique_labels), expected_labels))
        
        # 创建新数据数组
        new_data = np.zeros_like(label_data)
        
        # 应用映射
        for old_label, new_label in label_mapping.items():
            new_data[label_data == old_label] = new_label
        
        # 保存修复后的文件
        fixed_img = nib.Nifti1Image(new_data, affine)
        nib.save(fixed_img, file_path)
        
        # 生成新的JSON文件
        json_path = file_path.replace('.nii.gz', '.json')
        json_data = {"instances": {str(int(new_label)): 0 for new_label in expected_labels}}
        
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=4)
        
        # 添加到已修复列表
        fixed_files_list.append((file_name, sorted(unique_labels), expected_labels))
        
        print(f"已修复标签文件: {file_name}, 新标签值: {expected_labels}")
        print(f"已更新JSON文件: {os.path.basename(json_path)}")
        
        return True
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {str(e)}")
        return False

def fix_labels_with_multithreading(input_dir, max_workers=None):
    """
    使用多线程处理所有标签文件
    
    参数:
    input_dir -- 输入标签文件目录
    max_workers -- 最大线程数，默认为None（自动设置）
    """
    start_time = time.time()
    
    # 列出所有标签文件
    files = [f for f in os.listdir(input_dir) if f.endswith('.nii.gz')]
    total_files = len(files)
    
    if total_files == 0:
        print(f"在 {input_dir} 中未找到.nii.gz文件")
        return
    
    print(f"找到 {total_files} 个标签文件需要检查")
    
    # 自动设置线程数
    if max_workers is None:
        max_workers = min(32, os.cpu_count() * 5)
        print(f"自动设置线程数为: {max_workers}")
    
    # 记录已修复的文件
    fixed_files = []
    
    # 成功和失败计数
    scanned_count = 0
    fixed_count = 0
    failed_count = 0
    
    # 使用ThreadPoolExecutor进行多线程处理
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        
        # 提交所有任务
        for file_name in files:
            file_path = os.path.join(input_dir, file_name)
            futures.append(executor.submit(check_and_fix_label_continuity, file_path, fixed_files))
        
        # 使用tqdm显示进度
        for future in tqdm(futures, total=len(futures), desc="检查和修复标签"):
            scanned_count += 1
            try:
                if future.result():
                    fixed_count += 1
            except Exception:
                failed_count += 1
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 打印统计信息
    print(f"\n处理完成! 耗时: {elapsed_time:.2f}秒")
    print(f"总文件数: {total_files}, 修复: {fixed_count}, 未修改: {total_files - fixed_count - failed_count}, 失败: {failed_count}")
    
    # 打印被修复的文件详情
    if fixed_files:
        print("\n以下文件的标签值已修复为连续值:")
        for file_name, old_labels, new_labels in fixed_files:
            print(f"  - {file_name}:")
            print(f"    原始标签值: {old_labels}")
            print(f"    修复后标签值: {new_labels}")
    else:
        print("\n所有文件的标签值均为连续，无需修复")

if __name__ == "__main__":
    # 设置路径
    input_label_dir = r"d:\myData\chaoyang\new\labelTr"
    
    # 处理标签文件
    fix_labels_with_multithreading(input_label_dir) 