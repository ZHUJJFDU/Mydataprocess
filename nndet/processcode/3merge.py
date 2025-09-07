import os
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation


def is_boxes_overlapping(box1, box2):
    """
    判断两个3D bounding box是否重合。
    参数：
        box1 (tuple): (x1_min, x1_max, y1_min, y1_max, z1_min, z1_max)
        box2 (tuple): (x2_min, x2_max, y2_min, y2_max, z2_min, z2_max)
    返回：
        bool: 如果两个bounding box重合，返回True，否则返回False。
    """
    x_overlap = (box1[0] < box2[1]) and (box1[1] > box2[0])
    y_overlap = (box1[2] < box2[3]) and (box1[3] > box2[2])
    z_overlap = (box1[4] < box2[5]) and (box1[5] > box2[4])
    return x_overlap and y_overlap and z_overlap


def merge_boxes(boxes, labels, threshold=0.5):
    """
    合并重合的3D bounding box，并统一标签值。
    参数：
        boxes (list): 每个元素是一个tuple，表示一个3D bounding box (x_min, x_max, y_min, y_max, z_min, z_max)
        labels (list): 每个元素是一个float或int，表示对应bounding box的标签值
        threshold (float): 重合的阈值，用于判断两个bounding box是否重合
    返回：
        list: 合并后的bounding box列表
        list: 合并后的标签值列表
    """
    merged_boxes = []
    merged_labels = []

    while boxes:
        # 取出第一个box和标签
        current_box = boxes.pop(0)
        current_label = labels.pop(0)

        # 初始化合并后的box
        merged_x_min = current_box[0]
        merged_x_max = current_box[1]
        merged_y_min = current_box[2]
        merged_y_max = current_box[3]
        merged_z_min = current_box[4]
        merged_z_max = current_box[5]

        # 初始化合并后的标签
        merged_label = current_label

        # 遍历剩余的box
        i = 0
        while i < len(boxes):
            box = boxes[i]
            label = labels[i]

            # 判断是否重合
            if is_boxes_overlapping(current_box, box):
                # 合并box
                merged_x_min = min(merged_x_min, box[0])
                merged_x_max = max(merged_x_max, box[1])
                merged_y_min = min(merged_y_min, box[2])
                merged_y_max = max(merged_y_max, box[3])
                merged_z_min = min(merged_z_min, box[4])
                merged_z_max = max(merged_z_max, box[5])

                # 统一标签值（这里取最大值）
                merged_label = max(merged_label, label)

                # 移除重合的box和标签
                boxes.pop(i)
                labels.pop(i)
            else:
                i += 1

        # 将合并后的box和标签添加到结果列表
        merged_boxes.append((merged_x_min, merged_x_max, merged_y_min, merged_y_max, merged_z_min, merged_z_max))
        merged_labels.append(merged_label)

    return merged_boxes, merged_labels


def process_nii_files(input_folder, output_folder):
    """
    处理 `.nii.gz` 格式的标签文件，优化重合的 bounding box，并保存结果。
    参数：
        input_folder (str): 输入文件夹路径，包含 `.nii.gz` 格式的标签文件。
        output_folder (str): 输出文件夹路径，用于保存优化后的标签文件。
    """
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)

    # 获取输入文件夹中的所有 `.nii.gz` 文件
    nii_files = [f for f in os.listdir(input_folder) if f.endswith('.nii.gz')]

    # 遍历每个文件
    for file_name in nii_files:
        input_path = os.path.join(input_folder, file_name)
        output_path = os.path.join(output_folder, file_name)

        # 读取数据
        nii = nib.load(input_path)
        data = nii.get_fdata().astype(np.uint8)

        # 提取 bounding box 和标签值
        boxes = []
        labels = []
        unique_values = np.unique(data)
        for value in unique_values:
            if value == 0:
                continue  # 跳过背景
            mask = data == value
            x_min, x_max = np.where(np.any(mask, axis=(1, 2)))[0][[0, -1]]
            y_min, y_max = np.where(np.any(mask, axis=(0, 2)))[0][[0, -1]]
            z_min, z_max = np.where(np.any(mask, axis=(0, 1)))[0][[0, -1]]
            boxes.append((x_min, x_max, y_min, y_max, z_min, z_max))
            labels.append(value)

        # 合并重合的 bounding box
        merged_boxes, merged_labels = merge_boxes(boxes, labels)

        # 创建新的数据数组
        new_data = np.zeros_like(data)
        for box, label in zip(merged_boxes, merged_labels):
            x_min, x_max, y_min, y_max, z_min, z_max = box
            new_data[x_min:x_max + 1, y_min:y_max + 1, z_min:z_max + 1] = label

        # 保存结果
        new_nii = nib.Nifti1Image(new_data, nii.affine, nii.header)
        nib.save(new_nii, output_path)
        print(f"保存优化后的文件: {output_path}")


# 设置文件夹路径
input_folder = r"C:\Users\Administrator\Desktop\2\v001"  # 替换为你的输入文件夹路径
output_folder = r"C:\Users\Administrator\Desktop\2\v001merge"  # 替换为你的输出文件夹路径

# 处理 `.nii.gz` 文件
process_nii_files(input_folder, output_folder)