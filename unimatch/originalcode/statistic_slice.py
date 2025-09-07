import nrrd
import numpy as np
import os
from glob import glob

def record_label_shapes(label_dir, output_txt):
    """
    读取指定目录下的所有标签文件，并按面积大小统计每个标签的数量。
    统计的面积范围包括：小于 8x8，8x8 ~ 16x16，16x16 ~ 32x32 等。
    :param label_dir: 标签文件所在的目录
    :param output_txt: 输出文本文件路径
    :return: None
    """
    # 获取目录下所有的 .nrrd 标签文件路径
    label_files = glob(os.path.join(label_dir, "*.nrrd"))

    # 统计不同面积区间的标签数量
    area_bins = {
        "<8x8": 0,
        "8x8-16x16": 0,
        "16x16-32x32": 0,
        "32x32-64x64": 0,
        "64x64-128x128": 0,
        "128x128-256x256": 0,
        ">256x256": 0
    }

    # 打开输出文本文件以写入数据
    with open(output_txt, "w") as f:
        for label_file in label_files:
            try:
                # 读取标签数据
                label_data, label_header = nrrd.read(label_file)

                # 获取标签的形状信息 (x, y)
                label_shape = label_data.shape
                x, y = label_shape[:2]  # 只关心前两个维度，忽略z轴等

                # 计算面积（x * y）
                area = x * y

                # 根据面积大小统计所属区间
                if area < 8 * 8:
                    area_bins["<8x8"] += 1
                elif 8 * 8 <= area < 16 * 16:
                    area_bins["8x8-16x16"] += 1
                elif 16 * 16 <= area < 32 * 32:
                    area_bins["16x16-32x32"] += 1
                elif 32 * 32 <= area < 64 * 64:
                    area_bins["32x32-64x64"] += 1
                elif 64 * 64 <= area < 128 * 128:
                    area_bins["64x64-128x128"] += 1
                elif 128 * 128 <= area < 256 * 256:
                    area_bins["128x128-256x256"] += 1
                else:
                    area_bins[">256x256"] += 1

                # 写入标签文件名和形状到文本文件
                f.write(f"File: {label_file}, Shape: ({x}, {y}), Area: {area}\n")
                print(f"Processed: {label_file}, Shape: ({x}, {y}), Area: {area}")

            except Exception as e:
                print(f"Error processing {label_file}: {e}")

    # 输出统计结果
    print("\nArea Range Statistics:")
    for area_range, count in area_bins.items():
        print(f"{area_range}: {count}")

    # 也可以将统计结果保存到文件
    with open(output_txt, "a") as f:
        f.write("\nArea Range Statistics:\n")
        for area_range, count in area_bins.items():
            f.write(f"{area_range}: {count}\n")

# 设置标签文件夹路径和输出的txt文件路径
label_dir = "C:/Users/Administrator/Desktop/uni_data/dilate_box_slice/label"
output_txt = "C:/Users/Administrator/Desktop/uni_data/dilate_box_slice/label_shapes.txt"

# 调用函数记录标签形状并输出统计信息
record_label_shapes(label_dir, output_txt)
