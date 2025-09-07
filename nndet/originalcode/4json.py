import numpy as np
import SimpleITK as sitk
import os
import json

folder_path = r'C:\Users\Administrator\Desktop\dataprocess\final_data\labels'
output_folder_path = r'C:\Users\Administrator\Desktop\dataprocess\final_data\jsons'

os.makedirs(output_folder_path, exist_ok=True)

# 获取文件夹中的所有文件
files = os.listdir(folder_path)

# 遍历每个文件
for file_name in files:
    if not file_name.endswith('.nii.gz'):
        continue
    print(file_name)

    file_path = os.path.join(folder_path, file_name)
    print(file_path)

    data = sitk.ReadImage(file_path)
    data_arr = sitk.GetArrayFromImage(data).astype(np.uint32)
    z, x, y = data_arr.shape
    # print(data_arr.shape)
    unique_values = np.unique(data_arr)
    unique_count = len(unique_values)
    print(unique_count)

    # 创建 JSON 数据结构
    json_data = {"instances": {}}
    for i in range(1, unique_count):
        json_data["instances"][str(i)] = 0

    # 定义输出 JSON 文件的路径
    output_json_path = os.path.join(output_folder_path, file_name[:-7] + '.json')

    # 将 JSON 数据写入文件
    with open(output_json_path, 'w') as f:
        json.dump(json_data, f, indent=4)
