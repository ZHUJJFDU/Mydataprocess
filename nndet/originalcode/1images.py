import os
import nrrd
import numpy as np
import nibabel as nib
import gzip

folder_path = r'C:\Users\Administrator\Desktop\medical\dataset\ours\image'


files = os.listdir(folder_path)

i = 1
for file_name in files:
    print(i)
    if not file_name.endswith('.nrrd'):
        continue

    # 文件路径
    data_path = folder_path + '\\' + file_name
    print(data_path)
    # 读取 NRRD 文件
    data, options = nrrd.read(data_path)

    # 限制窗宽窗位
    # window_center = 40
    # window_width = 350
    # window_min = window_center - 0.5 * window_width
    # window_max = window_center + 0.5 * window_width
    # data = np.clip(data, window_min, window_max)

    # 创建 NIfTI 图像对象
    img = nib.Nifti1Image(data, np.eye(4))  # 这里的 np.eye(4) 通常是单位矩阵，表示没有任何旋转或缩放

    # 将图像保存到临时文件中
    temp_file_path = r'C:\Users\Administrator\Desktop\dataprocess\raw_data\temp.nii'
    nib.save(img, temp_file_path)

    # 保存路径
    save_path = r'C:\Users\Administrator\Desktop\dataprocess\pre_data1' + '\\case_' + str(i) + '.nii.gz'

    # 将临时文件压缩为 .gz 格式
    with open(temp_file_path, 'rb') as f:
        with gzip.open(save_path, 'wb') as gz_file:
            gz_file.write(f.read())

    # 删除临时文件
    os.remove(temp_file_path)

    print(save_path)
    i += 1

# 文件夹路径
folder_path = r'C:\Users\Administrator\Desktop\dataprocess\pre_data1'
save_folder_path = r'C:\Users\Administrator\Desktop\dataprocess\final_data1\images'

# 获取文件夹中的所有文件
files = os.listdir(folder_path)
print(files)
# 循环处理每个文件
for file_name in files:
    file_path = os.path.join(folder_path, file_name)
    print(file_path)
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