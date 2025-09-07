import nrrd
import numpy as np
import os
from glob import glob

def record_label_shapes(label_dir, output_txt):
    """
    读取指定目录下的所有标签文件，并按面积大小统计每个标签的数量。
    统计的面积范围包括：小于 8x8x8，8x8x8 ~ 16x16x16，16x16x16 ~ 32x32x32 等。
    :param label_dir: 标签文件所在的目录
    :param output_txt: 输出文本文件路径
    :return: None
    """
    # 获取目录下所有的 .nrrd 标签文件路径
    label_files = glob(os.path.join(label_dir, "*.nrrd"))

    # 统计不同面积区间的标签数量
    area_bins = {
        "<8x8x8": 0,
        "8x8x8-16x16x16": 0,
        "16x16x16-32x32x32": 0,
        "32x32x32-64x64x64": 0,
        "64x64x64-128x128x128": 0,
        "128x128x128-256x256x256": 0,
        ">256x256x256": 0
    }

    # 打开输出文本文件以写入数据
    with open(output_txt, "w") as f:
        for label_file in label_files:
            print(f"Processing: {label_file}")

            # 读取标签数据
            label_data, label_header = nrrd.read(label_file)

            # 获取标签的形状信息 (x, y, z)
            label_shape = label_data.shape
            x, y, z = label_shape[:3]  # 只关心前三个维度

            # 计算面积（x * y * z）
            volume = x * y * z

            # 根据体积大小分类
            if volume < 8 * 8 * 8:
                area_bins["<8x8x8"] += 1
            elif 8 * 8 * 8 <= volume < 16 * 16 * 16:
                area_bins["8x8x8-16x16x16"] += 1
            elif 16 * 16 * 16 <= volume < 32 * 32 * 32:
                area_bins["16x16x16-32x32x32"] += 1
            elif 32 * 32 * 32 <= volume < 64 * 64 * 64:
                area_bins["32x32x32-64x64x64"] += 1
            elif 64 * 64 * 64 <= volume < 128 * 128 * 128:
                area_bins["64x64x64-128x128x128"] += 1
            elif 128 * 128 * 128 <= volume < 256 * 256 * 256:
                area_bins["128x128x128-256x256x256"] += 1
            else:
                area_bins[">256x256x256"] += 1

            # 写入文件信息
            f.write(f"File: {label_file}, Shape: ({x}, {y}, {z}), Volume: {volume}\n")
            print(f"Processed: {label_file}, Shape: ({x}, {y}, {z}), Volume: {volume}")

    # 打印统计结果
    print("\nArea distribution:")
    for area_range, count in area_bins.items():
        print(f"{area_range}: {count} labels")

    return area_bins

# 设置标签文件夹路径和输出的txt文件路径
label_dir = "C:/Users/Administrator/Desktop/uni_data/box/label"
output_txt = "C:/Users/Administrator/Desktop/uni_data/label_shapes.txt"

# 调用函数记录标签形状和面积分类统计
area_bins = record_label_shapes(label_dir, output_txt)