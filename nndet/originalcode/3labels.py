import os
import nrrd
import numpy as np
import nibabel as nib
import gzip
import shutil

folder_path = r'C:\Users\Administrator\Desktop\dataprocess\raw_data'


files = os.listdir(folder_path)

i = 1

for file_name in files:
    if not file_name.endswith('.nrrd'):
        continue

    # 文件路径
    data_path = folder_path + '\\' + file_name

    # 读取 NRRD 文件
    data, options = nrrd.read(data_path)

    # 定义图像尺寸
    x_size, y_size, z_size = data.shape[0], data.shape[1], data.shape[2]

    # 创建空的图像
    data = np.zeros((x_size, y_size, z_size))

    coordinate_file = r'C:\Users\Administrator\Desktop\dataprocess\tmp_data'+'\\' + file_name + '.txt'
    print(coordinate_file)

    # 从文件中读取坐标范围并设置相应区域的值为1
    j = 1
    with open(coordinate_file, 'r') as file:
        lines = file.readlines()
        for line in lines:
            region = {}
            exec(f'region = {line.strip()}')
            data[region['x_min']:region['x_max'] + 1, region['y_min']:region['y_max'] + 1,
            region['z_min']:region['z_max'] + 1] = j
            j += 1

    # 创建 NIfTI 图像对象
    img = nib.Nifti1Image(data, np.eye(4))  # 这里的 np.eye(4) 通常是单位矩阵，表示没有任何旋转或缩放

    # 保存为 NIfTI 文件
    nii_save_path = r'C:\Users\Administrator\Desktop\dataprocess\pre_data\labels'+'\\'+'case_' + str(i) + '.nii'
    nib.save(img, nii_save_path)

    # 保存为 NIfTI.GZ 文件
    with open(nii_save_path, 'rb') as f_in:
        with gzip.open(nii_save_path + '.gz', 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)

    os.remove(nii_save_path)

    i += 1

# 文件夹路径
folder_path = r'C:\Users\Administrator\Desktop\dataprocess\pre_data\labels'
save_folder_path = r'C:\Users\Administrator\Desktop\dataprocess\final_data\labels'

# 获取文件夹中的所有文件
files = os.listdir(folder_path)

# 循环处理每个文件
for file_name in files:
    file_path = os.path.join(folder_path, file_name)

    # 读取nii.gz文件
    img = nib.load(file_path)
    data = img.get_fdata()

    # 在xy平面上旋转180度
    rotated_data = np.flip(data, axis=(0, 1))

    # 创建一个新的NIfTI对象
    rotated_img = nib.Nifti1Image(rotated_data, img.affine)

    # 保存新的nii.gz文件
    output_file_path = os.path.join(save_folder_path, file_name)
    nib.save(rotated_img, output_file_path)