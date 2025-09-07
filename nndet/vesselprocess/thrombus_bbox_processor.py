import os
import json
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import time

def ensure_dir(directory):
    """确保目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"创建目录: {directory}")

def process_label_file(file_path, output_dir, json_dir):
    """
    处理单个标签文件:
    1. 读取NIfTI标签文件
    2. 为每个标签找到包围盒
    3. 创建新的标签文件，只包含包围盒信息
    4. 生成JSON文件记录标签信息
    
    参数:
    file_path -- 输入标签文件路径
    output_dir -- 输出包围盒标签文件目录
    json_dir -- 输出JSON文件目录
    """
    try:
        # 获取文件名
        file_name = os.path.basename(file_path)
        print(f"处理标签文件: {file_name}")
        
        # 读取NIfTI文件
        label_img = nib.load(file_path)
        label_data = label_img.get_fdata()
        affine = label_img.affine
        
        # 创建一个全零数组，用于存储包围盒信息
        bbox_data = np.zeros_like(label_data)
        
        # 读取所有非零标签值，排除背景0
        unique_labels = np.unique(label_data)
        unique_labels = unique_labels[unique_labels > 0]  # 排除背景值0
        
        # 创建用于JSON的字典
        json_data = {"instances": {}}
        
        # 对每个标签值处理
        for label in unique_labels:
            # 找到标签所有非零位置的坐标
            coords = np.array(np.where(label_data == label))
            
            # 如果该标签没有任何像素，跳过
            if coords.size == 0:
                continue
                
            # 计算包围盒 (min_x, min_y, min_z, max_x, max_y, max_z)
            min_coords = np.min(coords, axis=1)
            max_coords = np.max(coords, axis=1)
            
            # 解包坐标
            min_x, min_y, min_z = min_coords
            max_x, max_y, max_z = max_coords
            
            # 创建包围盒区域
            bbox_data[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1] = label
            
            # 添加到JSON数据
            json_data["instances"][str(int(label))] = 0
        
        # 保存包围盒标签文件
        output_path = os.path.join(output_dir, file_name)
        bbox_img = nib.Nifti1Image(bbox_data, affine)
        nib.save(bbox_img, output_path)
        
        # 保存JSON文件
        json_path = os.path.join(json_dir, file_name.replace('.nii.gz', '.json'))
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=4)
            
        print(f"保存包围盒标签: {output_path}")
        print(f"保存JSON文件: {json_path}")
        
        return True
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {str(e)}")
        return False

def process_labels_with_multithreading(input_dir, output_dir, max_workers=None):
    """
    使用多线程处理所有标签文件
    
    参数:
    input_dir -- 输入标签文件目录
    output_dir -- 输出包围盒标签文件目录
    max_workers -- 最大线程数，默认为None（自动设置）
    """
    start_time = time.time()
    
    # 确保输出目录存在
    ensure_dir(output_dir)
    
    # 列出所有标签文件
    files = [f for f in os.listdir(input_dir) if f.endswith('.nii.gz')]
    total_files = len(files)
    
    if total_files == 0:
        print(f"在 {input_dir} 中未找到.nii.gz文件")
        return
    
    print(f"找到 {total_files} 个标签文件需要处理")
    
    # 自动设置线程数
    if max_workers is None:
        max_workers = min(32, os.cpu_count() * 5)
        print(f"自动设置线程数为: {max_workers}")
    
    # 成功和失败计数
    successful = 0
    failed = 0
    
    # 使用ThreadPoolExecutor进行多线程处理
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        
        # 提交所有任务
        for file_name in files:
            file_path = os.path.join(input_dir, file_name)
            futures.append(executor.submit(process_label_file, file_path, output_dir, output_dir))
        
        # 使用tqdm显示进度
        for future in tqdm(futures, total=len(futures), desc="处理血栓标签"):
            if future.result():
                successful += 1
            else:
                failed += 1
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 打印统计信息
    print(f"\n处理完成! 耗时: {elapsed_time:.2f}秒")
    print(f"总文件数: {total_files}, 成功: {successful}, 失败: {failed}")
    if total_files > 0:
        print(f"平均每个文件处理时间: {elapsed_time/total_files:.2f}秒")

if __name__ == "__main__":
    # 设置路径
    input_label_dir = r"d:\myData\chaoyang\new\label"
    output_bbox_dir = r"d:\myData\chaoyang\new\labelTr"
    
    # 处理标签文件
    process_labels_with_multithreading(input_label_dir, output_bbox_dir) 