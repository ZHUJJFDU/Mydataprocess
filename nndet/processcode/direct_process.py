import os
import nrrd
import nibabel as nib
import numpy as np

def nrrd_to_nii_gz(input_folder, output_folder):
    """
    将指定文件夹中的所有 .nrrd 文件转换为 .nii.gz 格式。
    参数：
        input_folder (str): 输入文件夹路径，包含 .nrrd 文件。
        output_folder (str): 输出文件夹路径，保存转换后的 .nii.gz 文件。
    """
    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 获取文件夹中的所有 .nrrd 文件
    files = [f for f in os.listdir(input_folder) if f.endswith('.nrrd')]

    # 遍历每个 .nrrd 文件
    for file_name in files:
        print(file_name)
        # 构建输入文件路径
        input_path = os.path.join(input_folder, file_name)

        # 读取 .nrrd 文件
        data, header = nrrd.read(input_path)

        rotated_data = np.flip(data, axis=(0, 1))
        img = nib.Nifti1Image(rotated_data, np.eye(4))
        # 构建输出文件路径
        output_file_name = os.path.splitext(file_name)[0] + '.nii.gz'
        output_path = os.path.join(output_folder, output_file_name)

        # 保存为 .nii.gz 文件
        nib.save(img, output_path)

        print(f"Converted {file_name} to {output_file_name}")


# 设置输入文件夹和输出文件夹路径
input_folder = r'C:\Users\Administrator\Desktop\dataprocess\nndet\seg_data'  # 替换为你的输入文件夹路径
output_folder = r'C:\Users\Administrator\Desktop\dataprocess\nndet\direct'  # 替换为你的输出文件夹路径

# 调用函数进行转换
nrrd_to_nii_gz(input_folder, output_folder)