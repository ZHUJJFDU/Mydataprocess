import numpy as np
import h5py
import nrrd
import os
from glob import glob


# 函数：将 .h5 文件转换为 .nrrd 格式
def convert_h5_to_nrrd(h5_folder, output_image_folder, output_label_folder):
    # 获取所有 .h5 文件
    h5_files = glob(os.path.join(h5_folder, "*.h5"))

    # 遍历每个 .h5 文件
    for h5_file in h5_files:
        print(h5_file)
        # 读取 .h5 文件中的图像和标签数据
        with h5py.File(h5_file, 'r') as f:
            image = f['image'][:]
            label = f['label'][:]

        # 保存图像为 .nrrd 文件
        image_output_path = os.path.join(output_image_folder, os.path.basename(h5_file).replace('.h5', '.nrrd'))
        print(image_output_path)
        nrrd.write(image_output_path, image)

        # 保存标签为 .seg.nrrd 文件
        label_output_path = os.path.join(output_label_folder, os.path.basename(h5_file).replace('.h5', '.seg.nrrd'))
        print(label_output_path)
        nrrd.write(label_output_path, label)


if __name__ == '__main__':
    h5_folder = r'C:\Users\Administrator\Desktop\medical\dataset\ACDC\data'  # 输入的 .h5 文件夹路径
    output_image_folder = r'C:\Users\Administrator\Desktop\medical\dataset\ACDC\image'  # 输出图像的 .nrrd 文件夹路径
    output_label_folder = r'C:\Users\Administrator\Desktop\medical\dataset\ACDC\label'  # 输出标签的 .seg.nrrd 文件夹路径

    # 创建输出文件夹（如果不存在）
    os.makedirs(output_image_folder, exist_ok=True)
    os.makedirs(output_label_folder, exist_ok=True)

    # 转换 .h5 文件为 .nrrd 和 .seg.nrrd 文件
    convert_h5_to_nrrd(h5_folder, output_image_folder, output_label_folder)
