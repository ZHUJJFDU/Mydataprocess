import nibabel as nib
import numpy as np
import os


def get_bounding_box(label_array, label_value):
    """获取指定标签的最小包围框"""
    positions = np.where(label_array == label_value)
    if len(positions[0]) == 0:
        return None
    min_z, min_y, min_x = np.min(positions[0]), np.min(positions[1]), np.min(positions[2])
    max_z, max_y, max_x = np.max(positions[0]), np.max(positions[1]), np.max(positions[2])

    return (min_x, min_y, min_z), (max_x, max_y, max_z)


def read_nii_labels(nii_path):
    """
    读取 .nii.gz 文件，返回标签数组和原始标签列表
    """
    nii_image = nib.load(nii_path)
    label_array = nii_image.get_fdata().astype(np.uint32)  # 确保标签为整数
    original_labels = np.unique(label_array)

    # 去掉背景标签 0
    if 0 in original_labels:
        original_labels = original_labels[1:]

    return label_array, original_labels


def relabel_labels(label_array, original_labels):
    """
    重新分配标签编号，并返回新的标签数组
    """
    # 创建一个新数组，初始值为 0
    new_label_array = np.zeros_like(label_array, dtype=np.uint32)

    # 按照标签的顺序重新编号
    new_label_value = 1
    for original_label in original_labels:
        new_label_array[label_array == original_label] = new_label_value
        new_label_value += 1

    return new_label_array


def save_new_nii(new_label_array, original_nii_path, output_path):
    """
    将新的标签数组保存为 .nii.gz 文件
    """
    original_nii = nib.load(original_nii_path)
    new_nii = nib.Nifti1Image(new_label_array, original_nii.affine, original_nii.header)
    nib.save(new_nii, output_path)
    print(f"新的标签文件已保存于: {output_path}")


def process_and_relabel_nii(nii_path, output_path):
    """
    处理 .nii.gz 标签文件，确保标签编号递增，并保存新的文件
    """
    # 读取标签文件
    label_array, original_labels = read_nii_labels(nii_path)

    print(f"原始标签值: {original_labels}")

    # 重新编号标签
    new_label_array = relabel_labels(label_array, original_labels)

    # 保存新的标签文件
    save_new_nii(new_label_array, nii_path, output_path)


if __name__ == "__main__":
    # 示例路径
    input_nii_path = r'/case_8.nii.gz'
    output_nii_path = r'/case_81.nii.gz'

    # 处理并重新编号标签
    process_and_relabel_nii(input_nii_path, output_nii_path)
