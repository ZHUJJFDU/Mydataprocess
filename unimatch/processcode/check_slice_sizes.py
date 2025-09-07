import os
import numpy as np
import nrrd
from glob import glob
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
from tqdm import tqdm

def check_slice_sizes(base_dir):
    """
    检查切片数据的尺寸分布
    
    Args:
        base_dir: 基础目录路径，包含x_dilate_box_slice, y_dilate_box_slice, z_dilate_box_slice
    """
    
    # 定义轴向
    axials = ['x', 'y', 'z']
    
    # 存储所有尺寸信息
    all_sizes = []
    size_stats = defaultdict(list)
    
    for axial in axials:
        print(f"\n=== 检查 {axial} 轴向数据 ===")
        
        image_dir = os.path.join(base_dir, f"{axial}_dilate_box_slice", "image")
        label_dir = os.path.join(base_dir, f"{axial}_dilate_box_slice", "label")
        
        # 检查目录是否存在
        if not os.path.exists(image_dir):
            print(f"图像目录不存在: {image_dir}")
            continue
        if not os.path.exists(label_dir):
            print(f"标签目录不存在: {label_dir}")
            continue
        
        # 获取所有图像文件
        image_files = glob(os.path.join(image_dir, "*.nrrd"))
        print(f"找到 {len(image_files)} 个图像文件")
        
        if len(image_files) == 0:
            print(f"在 {image_dir} 中没有找到图像文件")
            continue
        
        # 检查每个图像文件对应的标签文件
        for image_file in tqdm(image_files, desc=f"处理 {axial} 轴向"):
            try:
                # 读取图像文件
                image_data, image_header = nrrd.read(image_file)
                image_shape = image_data.shape
                
                # 构建对应的标签文件名
                image_basename = os.path.basename(image_file)
                label_basename = image_basename.replace('.nrrd', '.seg.nrrd')
                label_file = os.path.join(label_dir, label_basename)
                
                # 检查标签文件是否存在
                if not os.path.exists(label_file):
                    print(f"警告: 标签文件不存在: {label_file}")
                    continue
                
                # 读取标签文件
                label_data, label_header = nrrd.read(label_file)
                label_shape = label_data.shape
                
                # 检查尺寸是否匹配
                if image_shape != label_shape:
                    print(f"错误: 尺寸不匹配 - 图像: {image_shape}, 标签: {label_shape}")
                    print(f"  图像文件: {image_file}")
                    print(f"  标签文件: {label_file}")
                    continue
                
                # 计算面积（前两个维度）
                if len(image_shape) >= 2:
                    area = image_shape[0] * image_shape[1]
                else:
                    area = image_shape[0] if len(image_shape) == 1 else 1
                
                # 记录信息
                file_info = {
                    'axial': axial,
                    'filename': image_basename,
                    'image_shape': image_shape,
                    'label_shape': label_shape,
                    'width': image_shape[0] if len(image_shape) >= 1 else 0,
                    'height': image_shape[1] if len(image_shape) >= 2 else 0,
                    'area': area,
                    'dimensions': len(image_shape)
                }
                
                all_sizes.append(file_info)
                size_stats[axial].append(file_info)
                
            except Exception as e:
                print(f"处理文件 {image_file} 时出错: {str(e)}")
    
    return all_sizes, size_stats

def analyze_size_distribution(all_sizes, size_stats):
    """
    分析尺寸分布
    """
    print("\n" + "="*60)
    print("尺寸分布分析")
    print("="*60)
    
    # 创建DataFrame
    df = pd.DataFrame(all_sizes)
    
    if len(df) == 0:
        print("没有找到有效的数据文件")
        return
    
    # 总体统计
    print(f"\n总文件数: {len(df)}")
    print(f"平均面积: {df['area'].mean():.2f}")
    print(f"面积标准差: {df['area'].std():.2f}")
    print(f"最小面积: {df['area'].min()}")
    print(f"最大面积: {df['area'].max()}")
    
    # 按轴向统计
    print("\n按轴向统计:")
    for axial in ['x', 'y', 'z']:
        if axial in size_stats and len(size_stats[axial]) > 0:
            axial_df = pd.DataFrame(size_stats[axial])
            print(f"\n{axial} 轴向:")
            print(f"  文件数: {len(axial_df)}")
            print(f"  平均面积: {axial_df['area'].mean():.2f}")
            print(f"  面积范围: {axial_df['area'].min()} - {axial_df['area'].max()}")
            print(f"  平均尺寸: {axial_df['width'].mean():.1f} x {axial_df['height'].mean():.1f}")
    
    # 面积分布统计
    print("\n面积分布统计:")
    area_ranges = [
        (0, 100, "极小 (0-100)"),
        (100, 500, "小 (100-500)"),
        (500, 1000, "中小 (500-1000)"),
        (1000, 2000, "中 (1000-2000)"),
        (2000, 5000, "中大 (2000-5000)"),
        (5000, float('inf'), "大 (>5000)")
    ]
    
    for min_area, max_area, label in area_ranges:
        if max_area == float('inf'):
            count = len(df[df['area'] >= min_area])
        else:
            count = len(df[(df['area'] >= min_area) & (df['area'] < max_area)])
        percentage = count / len(df) * 100
        print(f"  {label}: {count} 个文件 ({percentage:.1f}%)")
    
    return df

def suggest_size_thresholds(df):
    """
    根据数据分布建议尺寸阈值
    """
    print("\n" + "="*60)
    print("尺寸阈值建议")
    print("="*60)
    
    if len(df) == 0:
        return
    
    # 计算分位数
    percentiles = [25, 50, 75, 90, 95]
    print("\n面积分位数:")
    for p in percentiles:
        value = df['area'].quantile(p/100)
        print(f"  {p}%: {value:.0f}")
    
    # 建议阈值
    p25 = df['area'].quantile(0.25)
    p75 = df['area'].quantile(0.75)
    
    print(f"\n建议的尺寸分类阈值:")
    print(f"  小尺寸 (< {p25:.0f}): 约25%的数据")
    print(f"  中尺寸 ({p25:.0f} - {p75:.0f}): 约50%的数据")
    print(f"  大尺寸 (> {p75:.0f}): 约25%的数据")
    
    # 更细致的分类
    p50 = df['area'].quantile(0.5)
    p90 = df['area'].quantile(0.9)
    
    print(f"\n更细致的分类建议:")
    print(f"  极小 (< {p25:.0f}): 约25%的数据")
    print(f"  小 ({p25:.0f} - {p50:.0f}): 约25%的数据")
    print(f"  中 ({p50:.0f} - {p75:.0f}): 约25%的数据")
    print(f"  大 ({p75:.0f} - {p90:.0f}): 约15%的数据")
    print(f"  极大 (> {p90:.0f}): 约10%的数据")

def save_results(df, output_file="slice_size_analysis.csv"):
    """
    保存分析结果
    """
    if len(df) > 0:
        df.to_csv(output_file, index=False)
        print(f"\n分析结果已保存到: {output_file}")

def main():
    # 基础目录
    base_dir = r"C:\Users\Administrator\Desktop\dataprocess\unimatch"
    
    print("开始检查切片数据尺寸分布...")
    print(f"基础目录: {base_dir}")
    
    # 检查数据
    all_sizes, size_stats = check_slice_sizes(base_dir)
    
    # 分析分布
    df = analyze_size_distribution(all_sizes, size_stats)
    
    # 建议阈值
    suggest_size_thresholds(df)
    
    # 保存结果
    save_results(df)
    
    print("\n检查完成!")

if __name__ == "__main__":
    main()
