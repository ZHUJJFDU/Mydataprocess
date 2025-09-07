import os
import numpy as np
import nibabel as nib
import gzip
import pickle
import shutil

folder_path = r'C:\Users\Administrator\Desktop\nnDetection\det_models\Task102_vesspe200\RetinaUNetV004_D3V001_3d\fold0\test_predictions'

files = os.listdir(folder_path)

print(files)

for file_name in files:

    path = folder_path + '\\' + file_name
    with open(path, 'rb') as f:
        data = pickle.load(f)

    print(file_name[:7])

    # 创建保存文件
    output_file = r'C:\Users\Administrator\Desktop\nnDetection\det_models\Task102_vesspe200\RetinaUNetV004_D3V001_3d\fold0\filtered_boxes.txt'

    # 打开文件以写入数据
    with open(output_file, 'w') as f:
        # 遍历pred_boxes数组，保存分数大于0.8的边界框
        for i, box in enumerate(data['pred_boxes']):
            score = data['pred_scores'][i]
            if score > 0.5:  # 设置阈值
                print(score)
                z_min, y_min, z_max, y_max, x_min, x_max = box
                box_info = {
                    'x_min': int(x_min),
                    'x_max': int(x_max),
                    'y_min': int(y_min),
                    'y_max': int(y_max),
                    'z_min': int(z_min),
                    'z_max': int(z_max)
                }
                # 将边界框信息写入文件
                f.write(
                    "{" + f"'x_min': {box_info['x_min']}, 'x_max': {box_info['x_max']}, 'y_min': {box_info['y_min']}, 'y_max': {box_info['y_max']}, 'z_min': {box_info['z_min']}, 'z_max': {box_info['z_max']}" + "}\n")
    print("保存成功！")


    # 定义图像尺寸
    x_size, y_size, z_size = 512, 512, 700

    # 创建空的图像
    data = np.zeros((x_size, y_size, z_size))

    coordinate_file = r'C:\Users\Administrator\Desktop\nnDetection\det_models\Task102_vesspe200\RetinaUNetV004_D3V001_3d\fold0\filtered_boxes.txt'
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

    print(j - 1)
    print("-----------------------------------------------------")
    # 创建 NIfTI 图像对象
    img = nib.Nifti1Image(data, np.eye(4))  # 这里的 np.eye(4) 通常是单位矩阵，表示没有任何旋转或缩放

    # 保存为 NIfTI 文件
    nii_save_path = os.path.join(r'C:\Users\Administrator\Desktop\nnDetection\det_models\Task102_vesspe200\RetinaUNetV004_D3V001_3d\fold0\test_predictions_nii', file_name[:7] + '.nii')
    print(nii_save_path)
    nib.save(img, nii_save_path)
    gz_dir = r'C:\Users\Administrator\Desktop\nnDetection\det_models\Task102_vesspe200\RetinaUNetV004_D3V001_3d\fold0\0.5'
    gz_save_path = os.path.join(gz_dir, file_name[:7] + '.nii')
    os.makedirs(gz_dir, exist_ok=True)
    os.makedirs(r'C:\Users\Administrator\Desktop\nnDetection\det_models\Task102_vesspe200\RetinaUNetV004_D3V001_3d\fold0\test_predictions_nii', exist_ok=True)
    # 保存为 NIfTI.GZ 文件
    with open(nii_save_path, 'rb') as f_in:
        with gzip.open(gz_save_path + '.gz', 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)


