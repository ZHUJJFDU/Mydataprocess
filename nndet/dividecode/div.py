import json
import os
from itertools import combinations
import SimpleITK as sitk
import nrrd
import nibabel as nib
import numpy as np
import ast

def process_img(data_path, output_path):
    """
    处理 nrrd 图像文件，将其转换为 .nii.gz 格式并保存
    :param rawimg_path: 原始 nrrd 图像文件所在的目录
    :param outputimg_path: 输出的 .nii.gz 文件目录
    """

    print("处理 nrrd 图像文件: " + str(data_path))

    # 读取 NRRD 文件
    data, options = nrrd.read(data_path)
    print(f"Data shape: {data.shape}, dtype: {data.dtype}")

    # 限制窗宽和窗位
    window_center = 40
    window_width = 350
    window_min = window_center - 0.5 * window_width
    window_max = window_center + 0.5 * window_width
    data = np.clip(data, window_min, window_max)

    # 在 xy 平面上旋转180度
    data = np.flip(data, axis=(0, 1))

    # 保存为 NIfTI 文件
    save_path = output_path
    try:
        img = nib.Nifti1Image(data, np.eye(4))  # 创建 NIfTI 图像对象
        nib.save(img, save_path)  # 保存图像
        print("nrrd 图像处理完毕，存储于: " + str(save_path))
    except Exception as e:
        print(f"Error creating or saving image: {e}")

def get_bounding_box(label_array, label_value):
    """获取标注物体的最小包围框"""
    positions = np.where(label_array == label_value)
    if len(positions[0]) == 0:
        return None
    min_z, min_y, min_x = np.min(positions[0]), np.min(positions[1]), np.min(positions[2])
    max_z, max_y, max_x = np.max(positions[0]), np.max(positions[1]), np.max(positions[2])

    #print(f"标签 {label_value} 的包围框: 最小值=({min_x}, {min_y}, {min_z}), 最大值=({max_x}, {max_y}, {max_z})")
    return (min_x, min_y, min_z), (max_x, max_y, max_z)

def is_overlapping(box1, box2):
    """判断两个三维包围框是否有重叠"""
    (min_x1, min_y1, min_z1), (max_x1, max_y1, max_z1) = box1
    (min_x2, min_y2, min_z2), (max_x2, max_y2, max_z2) = box2

    # 在 x, y, z 方向上无重叠的条件
    if (max_x1 < min_x2 or max_x2 < min_x1 or
            max_y1 < min_y2 or max_y2 < min_y1 or
            max_z1 < min_z2 or max_z2 < min_z1):
        return False  # 无重叠

    return True  # 有重叠

def is_fully_contained(box1, box2):
    """判断 box1 是否完全包含 box2"""
    (min_x1, min_y1, min_z1), (max_x1, max_y1, max_z1) = box1
    (min_x2, min_y2, min_z2), (max_x2, max_y2, max_z2) = box2

    return (min_x1 <= min_x2 and min_y1 <= min_y2 and min_z1 <= min_z2 and
            max_x1 >= max_x2 and max_y1 >= max_y2 and max_z1 >= max_z2)

def find_overlapping_objects(label_array, unique_labels):
    """找出数组中所有有重叠的标注物体，并分类为完全重叠和非完全重叠"""
    bounding_boxes = {}
    for label in unique_labels:
        bbox = get_bounding_box(label_array, label)
        if bbox is not None:
            bounding_boxes[label] = bbox

    fully_contained_pairs = []
    partially_overlapping_pairs = []

    # 对每对物体进行比较
    for label1, label2 in combinations(bounding_boxes.keys(), 2):
        box1 = bounding_boxes[label1]
        box2 = bounding_boxes[label2]

        if is_overlapping(box1, box2):
            # 如果 box1 完全包含 box2
            if is_fully_contained(box1, box2):
                fully_contained_pairs.append((label1, label2))
            # 如果 box2 完全包含 box1
            elif is_fully_contained(box2, box1):
                fully_contained_pairs.append((label2, label1))
            else:
                # 如果部分重叠
                partially_overlapping_pairs.append((label1, label2))

    return fully_contained_pairs, partially_overlapping_pairs

def split_bounding_box(bounding_box_ring, bounding_box_sphere):
    min_x_ring, min_y_ring, min_z_ring = bounding_box_ring[0]
    max_x_ring, max_y_ring, max_z_ring = bounding_box_ring[1]

    min_x_sphere, min_y_sphere, min_z_sphere = bounding_box_sphere[0]
    max_x_sphere, max_y_sphere, max_z_sphere = bounding_box_sphere[1]

    # 假设将环状物体分成上下左右四部分，不与球状物体重叠
    boxes = []

    # 上方部分
    if min_y_ring < min_y_sphere:
        boxes.append(((min_x_ring, min_y_ring, min_z_ring), (max_x_ring, min_y_sphere, max_z_ring)))

    # 下方部分
    if max_y_ring > max_y_sphere:
        boxes.append(((min_x_ring, max_y_sphere, min_z_ring), (max_x_ring, max_y_ring, max_z_ring)))

    # 左侧部分
    if min_x_ring < min_x_sphere:
        boxes.append(((min_x_ring, min_y_sphere, min_z_ring), (min_x_sphere, max_y_sphere, max_z_ring)))

    # 右侧部分
    if max_x_ring > max_x_sphere:
        boxes.append(((max_x_sphere, min_y_sphere, min_z_ring), (max_x_ring, max_y_sphere, max_z_ring)))

    return boxes

def convert_box_to_dict(box):
    """
    将 box 坐标转换为字典形式
    :param box: ((min_x, min_y, min_z), (max_x, max_y, max_z)) 表示的 box
    :return: 转换后的字典 {'x_min': ..., 'x_max': ..., 'y_min': ..., 'y_max': ..., 'z_min': ..., 'z_max': ...}
    """
    (min_x, min_y, min_z), (max_x, max_y, max_z) = box
    return {
        'x_min': min_x,
        'x_max': max_x,
        'y_min': min_y,
        'y_max': max_y,
        'z_min': min_z,
        'z_max': max_z
    }

def process_fully_contained_objects_and_save(data, label_array, fully_contained_objects, output_path):
    """
    处理完全重叠的物体对，分割外部物体，并保存被包含的标签和新的分割标签文件
    :param data: 处理好的图像数据
    :param label_array: 标签数组
    :param fully_contained_objects: 完全包含的标签对 [(label_outer, label_inner), ...]
    :param output_path: 输出保存的 .nii.gz 文件路径
    """
    label_dict_list = []  # 保存所有标签和对应的 bounding box

    # 获取处理好的nii.gz图像文件的xyz长度
    x_len, y_len, z_len = data.shape
    print(f"图像尺寸为：x_len={x_len}, y_len={y_len}, z_len={z_len}")

    # 创建一个与图像尺寸相同的空标签数组
    empty_label_array = np.zeros((x_len, y_len, z_len), dtype=np.uint32)

    # 保存原始标签的 bounding box
    unique_labels = np.unique(label_array)[1:]  # 排除背景标签
    for label in unique_labels:
        bbox = get_bounding_box(label_array, label)
        if bbox:
            label_dict_list.append(convert_box_to_dict(bbox))

    # 处理完全包含的标签并保存分割后的新标签
    for label_outer, label_inner in fully_contained_objects:
        bounding_box_outer = get_bounding_box(label_array, label_outer)
        bounding_box_inner = get_bounding_box(label_array, label_inner)

        if bounding_box_outer and bounding_box_inner:
            # 分割外部物体
            split_boxes = split_bounding_box(bounding_box_outer, bounding_box_inner)
            split_boxes.append(bounding_box_inner)  # 保留内标签
            for box in split_boxes:
                label_dict_list.append(convert_box_to_dict(box))

    # 将处理后的标签值写入空标签数组
    new_label_value = 1
    for entry in label_dict_list:
        empty_label_array[entry['x_min']:entry['x_max'] + 1,
                          entry['y_min']:entry['y_max'] + 1,
                          entry['z_min']:entry['z_max'] + 1] = new_label_value
        new_label_value += 1

    # 保存新的标签文件
    try:
        # 在 xy 平面上旋转180度
        rotated_data = np.flip(empty_label_array, axis=(0, 1))

        # 创建新的 NIfTI 对象并保存
        rotated_img = nib.Nifti1Image(rotated_data, np.eye(4))
        nib.save(rotated_img, output_path)
        print(f"新的标签文件已保存于: {output_path}")
    except Exception as e:
        print(f"Error saving label image: {e}")

def process_single_label_file(nii_file_path, output_json_path):
    """
    处理单个标签文件，并生成对应的 JSON 文件
    :param nii_file_path: 输入的 .nii.gz 标签文件路径
    :param output_json_path: 输出 JSON 文件的路径
    """
    if not nii_file_path.endswith('.nii.gz'):
        raise ValueError("输入的文件必须是 .nii.gz 格式")

    # 读取 .nii.gz 文件
    print("正在处理 json 文件：" + str(nii_file_path))
    data = sitk.ReadImage(nii_file_path)
    data_arr = sitk.GetArrayFromImage(data).astype(np.uint32)

    # 获取文件的形状
    z, x, y = data_arr.shape
    print(f"数据形状: {data_arr.shape}")

    # 获取唯一标签值
    unique_values = np.unique(data_arr)
    unique_count = len(unique_values)
    print(f"唯一标签值: {unique_values}")

    # 创建 JSON 数据结构
    json_data = {"instances": {}}
    for i in range(1, unique_count):
        json_data["instances"][str(i)] = 0

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)

    # 将 JSON 数据写入文件
    with open(output_json_path, 'w') as f:
        json.dump(json_data, f, indent=4)

    print(f"保存 JSON 文件: {output_json_path}")


if __name__ == "__main__":
    # 设置文件路径
    seg_path = r'../seg_data/8.seg.nrrd'  # 标签 nrrd 文件路径
    data_path = r'../raw_data/8.nrrd'  # 原始 nrrd 文件路径
    output_path = r'/case_38_0000.nii.gz'  # 处理后的图像输出路径
    segoutput_path = r'/case_38.nii.gz'  # 处理后的标签输出路径
    output_json_path= r'/case_38.json'  # 标签文件对应的 JSON 输出路径

    # 步骤1：加载并处理原始 nrrd 图像，转换为 nii.gz 格式
    print("步骤1：处理原始 nrrd 图像并保存为 .nii.gz")
    process_img(data_path, output_path)

    # 步骤2：读取标签 nrrd 文件并转换为数组
    print("步骤2：读取标签 nrrd 文件")
    seg_data = sitk.ReadImage(seg_path)  # 读取标签文件
    data_arr = sitk.GetArrayFromImage(seg_data).astype(np.uint32)  # 将标签文件转换为数组

    # 步骤3：读取原始 nrrd 图像文件并获取标签的唯一值
    print("步骤3：获取图像中的标签")
    data, options = nrrd.read(data_path)
    labels = np.unique(data_arr)[1:]  # 排除背景值，获取标签的唯一值
    print(f"标签的最大值: {max(labels)}")

    # 打印每个标签的包围框信息
    for label in labels:
        (min_x, min_y, min_z), (max_x, max_y, max_z) = get_bounding_box(data_arr, label)
        print(f"Label {label}: {{'x_min': {min_x}, 'x_max': {max_x}, 'y_min': {min_y}, 'y_max': {max_y}, 'z_min': {min_z}, 'z_max': {max_z}}}")

    # 步骤4：查找完全重叠和部分重叠的物体
    print("步骤4：查找完全重叠和部分重叠的标签")
    fully_contained_objects, partially_overlapping_objects = find_overlapping_objects(data_arr, labels)
    print("完全重叠的物体对：", fully_contained_objects)
    print("部分重叠的物体对：", partially_overlapping_objects)

    # 步骤5：处理完全包含的标签，并保存为新的分割标签文件
    print("步骤5：处理完全包含的标签并保存为新的 .nii.gz 文件")
    process_fully_contained_objects_and_save(data, data_arr, fully_contained_objects, segoutput_path)

    # 步骤6：生成对应的 JSON 文件
    print("步骤6：生成标签文件的 JSON 描述")
    process_single_label_file(segoutput_path, output_json_path)

    print("所有处理步骤完成。")
