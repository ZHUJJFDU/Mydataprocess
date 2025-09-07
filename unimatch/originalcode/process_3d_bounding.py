import nrrd
import numpy as np
import os
from glob import glob
import SimpleITK as sitk
from scipy.ndimage import binary_dilation

# SimpleITK 默认返回的形状是 (z, x, y)，而 NRRD 文件读取函数返回的是 (x, y, z)

def save_image_and_label(image_data, label_data, image_filename, label_filename):
    nrrd.write(image_filename, image_data)
    nrrd.write(label_filename, label_data)
    print(f"Saved image and label data to {image_filename} and {label_filename}.")


def get_bounding_box(label_data, lbl):
    # 获取所有标签值为 lbl 的坐标
    label_coords = np.argwhere(label_data == lbl)  # 找到所有与 lbl 匹配的像素位置 (z, x, y)

    # 计算标签的 bounding box
    min_x, min_y, min_z = label_coords.min(axis=0)  # 最小坐标 (z, x, y)
    max_x, max_y, max_z = label_coords.max(axis=0)  # 最大坐标 (z, x, y)

    return min_x, max_x, min_y, max_y, min_z, max_z

def windows(image):
    # 限制窗宽窗位
    window_center = 40
    window_width = 350
    window_min = window_center - 0.5 * window_width
    window_max = window_center + 0.5 * window_width
    data = np.clip(image, window_min, window_max)
    return data

def extend_bounding_box(min_x, max_x, min_y, max_y, image_data_shape, extension=4):
    """
    根据给定的包围框，将 x 和 y 方向分别扩展指定的范围。如果越界则抛出异常。
    """
    # print(extension)

    # 向上下左右各扩展
    new_min_x = min_x - extension
    new_max_x = max_x + extension
    new_min_y = min_y - extension
    new_max_y = max_y + extension

    # 检查是否越界
    if new_min_x < 0 or new_max_x >= image_data_shape[0]:
        raise ValueError(f"Error: x-bounding box is out of bounds. "
                         f"min_x: {new_min_x}, max_x: {new_max_x}, "
                         f"image width: {image_data_shape[0]}")

    if new_min_y < 0 or new_max_y >= image_data_shape[1]:
        raise ValueError(f"Error: y-bounding box is out of bounds. "
                         f"min_y: {new_min_y}, max_y: {new_max_y}, "
                         f"image height: {image_data_shape[1]}")

    return new_min_x, new_max_x, new_min_y, new_max_y

def create_image_label_pairs(image_filename, label_filename):
    # 读取图像和标签
    global Y, X
    image_data, image_header = nrrd.read(image_filename)
    label_data, label_header = nrrd.read(label_filename)
    print(image_data.shape, label_data.shape)

    # 获取所有唯一的标签值（不包括背景值）
    unique_labels = np.unique(label_data)
    unique_labels = unique_labels[unique_labels != 0]  # 假设0是背景
    print(f"Unique labels found: {unique_labels}")

    # 遍历每个标签，处理其对应的切片
    for lbl in unique_labels:
        print(f"Processing label: {lbl}")
        min_x, max_x, min_y, max_y, min_z, max_z = get_bounding_box(label_data, lbl)
        print(min_x, max_x, min_y, max_y, min_z, max_z)
        new_image_slices = []
        new_label_slices = []
        min_x, max_x, min_y, max_y = extend_bounding_box(min_x, max_x, min_y, max_y, image_data.shape, extension=1)
        print(min_x, max_x, min_y, max_y)
        # 遍历每个 z 轴切片
        for z in range(min_z, max_z + 1):
            # 提取当前切片的图像和标签
            image_slice = image_data[:, :, z]
            label_slice = label_data[:, :, z]

            # 如果当前切片包含标签 lbl，则进行处理
            if np.any(label_slice == lbl):
                label_slice = binary_dilation(label_slice, iterations=1)
                cropped_image_slice = image_slice[min_x:max_x + 1, min_y:max_y + 1]
                cropped_label_slice = label_slice[min_x:max_x + 1, min_y:max_y + 1]


                new_image_slices.append(cropped_image_slice)
                new_label_slices.append(cropped_label_slice)

        # 保存裁剪后的图像和标签
        if len(new_image_slices) > 0 and len(new_label_slices) > 0:
            new_image = np.stack(new_image_slices, axis=2)  # 在 z 轴方向堆叠
            new_label = np.stack(new_label_slices, axis=2)  # 在 z 轴方向堆叠
            new_label = np.where(new_label == 0, 0, 1)

            # 为当前标签保存新的图像和标签文件
            # 获取原始图像和标签的基础文件名（不包含路径和扩展名）
            image_base_name = os.path.splitext(os.path.basename(image_filename))[0]
            # print(image_base_name)
            # 使用原图像名称和标签值（lbl）生成新的文件名
            new_image_filename = os.path.join(out_image_folder, f"{image_base_name}_{lbl}.nrrd")
            new_label_filename = os.path.join(out_label_folder, f"{image_base_name}_{lbl}.seg.nrrd")

            new_image=windows(new_image)
            save_image_and_label(new_image, new_label, new_image_filename, new_label_filename)

            print(f"Processed label {lbl}: {len(new_image_slices)} slices")


def process_directory():
    image_files = glob(os.path.join(image_folder, "*.nrrd"))
    for image_file in image_files:
        print(image_file)
        lbl_file = image_file.replace(image_folder, label_folder).replace('.nrrd', '_1.seg.nrrd')
        print(lbl_file)
        create_image_label_pairs(image_file, lbl_file)


image_folder = r'C:\Users\Administrator\Desktop\medical\dataset\ours\image'
label_folder = r'C:\Users\Administrator\Desktop\medical\dataset\ours\label'
out_image_folder = r"C:\Users\Administrator\Desktop\uni_data\dilate_box\image"  # 输出图像文件夹
out_label_folder = r"C:\Users\Administrator\Desktop\uni_data\dilate_box\label"  # 输出标签文件夹

# 创建输出文件夹（如果不存在）
os.makedirs(out_image_folder, exist_ok=True)
os.makedirs(out_label_folder, exist_ok=True)

process_directory()

