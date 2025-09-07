import os
import ast
import nrrd
import json
import numpy as np
import nibabel as nib
import SimpleITK as sitk

def process_img(rawimg_path, outputimg_path, mapping_file_path):  # 增加mapping_file_path参数用于存储对照表
    files = os.listdir(rawimg_path)  # 打开原始图像文件
    i = 0
    with open(mapping_file_path, 'w') as mapping_file:  # 打开对照表文件用于写入
        for file_name in files:
            if not file_name.endswith('.nrrd'):
                continue
            # 文件路径
            data_path = rawimg_path + '\\' + file_name
            print("处理nrrd图像文件:" + str(data_path))
            # 读取 NRRD 文件
            data, options = nrrd.read(data_path)
            print(f"Data shape: {data.shape}, dtype: {data.dtype}")

            # 限制窗宽窗位
            window_center = 40
            window_width = 350
            window_min = window_center - 0.5 * window_width
            window_max = window_center + 0.5 * window_width
            data = np.clip(data, window_min, window_max)

            # 在xy平面上旋转180度,3dslicer读取是反过来的
            data = np.flip(data, axis=(0, 1))
            save_path = os.path.join(outputimg_path, f'case_{i}_0000.nii.gz')

            try:
                img = nib.Nifti1Image(data, np.eye(4))
                nib.save(img, save_path)
                print("nrrd图像处理完毕，存储于：" + str(save_path))

                # 写入文件名的对照表
                mapping_file.write(f'{file_name} -> case_{i}_0000.nii.gz\n')

            except Exception as e:
                print(f"Error creating or saving image: {e}")
            i += 1


def process_seg(rawimg_path, rawseg_path, tmpseg_path, outputseg_path):  # 处理seg.nrrd图像文件
    files = os.listdir(rawseg_path)
    for file_name in files:
        if not file_name.endswith('.seg.nrrd'):
            continue
        print("处理标签文件：" + str(file_name))

        # 读取原始seg文件
        seg_path = rawseg_path + '\\' + file_name
        data = sitk.ReadImage(seg_path)
        data_arr = sitk.GetArrayFromImage(data).astype(np.uint32)
        z, x, y = data_arr.shape  # 读取3d图像文件的总的，zxy边长
        print("读取3d图像文件的总的zxy边长为：" + str(data_arr.shape))

        # 读取所有非零标签值，并排除背景值0，储存在label列表中
        original_labels = np.unique(data_arr)[1:]  # 标签的原始值列表
        print("写入前的标签列表：" + str(original_labels))

        boxes = {}
        for i in original_labels:
            boxes[i] = {}
            boxes[i]['x_min'] = 10000
            boxes[i]['x_max'] = -1
            boxes[i]['y_min'] = 10000
            boxes[i]['y_max'] = -1
            boxes[i]['z_min'] = 10000
            boxes[i]['z_max'] = -1

        for k in range(z):
            for j in range(y):
                for i in range(x):
                    if data_arr[k][j][i] in original_labels:
                        a = data_arr[k][j][i]
                        if i < boxes[a]['x_min']:
                            boxes[a]['x_min'] = i
                        if i > boxes[a]['x_max']:
                            boxes[a]['x_max'] = i
                        if j < boxes[a]['y_min']:
                            boxes[a]['y_min'] = j
                        if j > boxes[a]['y_max']:
                            boxes[a]['y_max'] = j
                        if k < boxes[a]['z_min']:
                            boxes[a]['z_min'] = k
                        if k > boxes[a]['z_max']:
                            boxes[a]['z_max'] = k
        print(boxes)

        save_path = tmpseg_path + '\\' + file_name[:-9] + '.nrrd.txt'
        with open(save_path, 'w') as f:
            for value in boxes.values():
                f.write(str(value))
                f.write('\n')

    # 从tmp文件夹中txt生成nii.gz文件
    files = os.listdir(rawimg_path)
    i = 0 #######################
    for file_name in files:
        if not file_name.endswith('.nrrd'):
            continue
        print("处理txt文件中：" + str(file_name))

        # 文件路径
        data_path = rawimg_path + '\\' + file_name
        # 读取 NRRD 文件
        data, options = nrrd.read(data_path)
        # 定义图像尺寸
        x_size, y_size, z_size = data.shape[0], data.shape[1], data.shape[2]
        # 创建空的图像
        data = np.zeros((x_size, y_size, z_size))
        coordinate_file = tmpseg_path + '\\' + file_name + '.txt'
        print("处理txt文件路径为：" + str(coordinate_file))

        # 从文件中读取坐标范围并设置相应区域的值为1
        j = 1
        with open(coordinate_file, 'r') as file:
            lines = file.readlines()
            print("标签内容为：" + str(lines))
            for line in lines:
                region = ast.literal_eval(line.strip())
                data[region['x_min']:region['x_max'] + 1, region['y_min']:region['y_max'] + 1,
                region['z_min']:region['z_max'] + 1] = j
                j += 1

        # 创建 NIfTI 图像对象
        img = nib.Nifti1Image(data, np.eye(4))  # 这里的 np.eye(4) 通常是单位矩阵，表示没有任何旋转或缩放
        data = img.get_fdata()

        # 在xy平面上旋转180度
        rotated_data = np.flip(data, axis=(0, 1))

        # 创建一个新的NIfTI对象
        rotated_img = nib.Nifti1Image(rotated_data, img.affine)

        # 保存为 NIfTI 文件
        nii_save_path = outputseg_path + '\\' + 'case_' + str(i) + '.nii.gz'
        nib.save(rotated_img, nii_save_path)
        print("标签处理完毕，存储于：" + str(nii_save_path))

        # 检查写入后的标签
        data_check = nib.load(nii_save_path).get_fdata().astype(np.uint32)
        final_labels = np.unique(data_check)
        print(f"写入后的标签列表: {final_labels}")

        # 对比写入前后标签列表
        if not np.array_equal(np.array(list(range(1, len(original_labels) + 1))), final_labels):
            print(f"注意：写入前的标签与写入后的标签不一致！\n写入前: {original_labels}\n写入后: {final_labels}")

        i += 1

def process_json(outputseg_path, outputjson_path):
    # 获取 outputseg_path 文件夹中的所有文件
    files = os.listdir(outputseg_path)
    # 遍历每个文件
    for file_name in files:
        # 只处理以 .nii.gz 结尾的文件
        if not file_name.endswith('.nii.gz'):
            continue
        file_path = os.path.join(outputseg_path, file_name)
        print(f"正在处理 json 文件：{file_path}")
        # 读取 NIfTI 文件
        data = sitk.ReadImage(file_path)
        data_arr = sitk.GetArrayFromImage(data).astype(np.uint32)  # 转换为 numpy 数组
        # 获取标签值（去除背景0）
        unique_values = np.unique(data_arr)
        unique_values = unique_values[unique_values != 0]  # 排除背景值 0
        unique_count = len(unique_values)
        # 创建 JSON 数据结构
        json_data = {"instances": {}}
        for i in range(1, unique_count + 1):
            json_data["instances"][str(i)] = 0
        # 定义输出 JSON 文件的路径
        output_json_file = os.path.join(outputjson_path, file_name.replace('.nii.gz', '.json'))
        # 将 JSON 数据写入文件
        with open(output_json_file, 'w') as f:
            json.dump(json_data, f, indent=4)
        print(f"保存 json 文件：{output_json_file}")


if __name__ == '__main__':
    rawimg_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\raw_data'
    outputimg_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\final_data\images'
    rawseg_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\seg_data'
    tmpseg_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\tmp_data'
    outputseg_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\final_data\labels'

    # 对照表的文件路径
    mapping_file_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\final_data\image_mapping.txt'

    for path in [rawimg_path, outputimg_path, rawseg_path, tmpseg_path, outputseg_path]:
        os.makedirs(path, exist_ok=True)
        print(f"确保文件夹存在: {path}")

    # 传递mapping_file_path给process_img函数
    process_img(rawimg_path, outputimg_path, mapping_file_path)
    process_seg(rawimg_path, rawseg_path, tmpseg_path, outputseg_path)
    process_json(outputseg_path, outputseg_path)



