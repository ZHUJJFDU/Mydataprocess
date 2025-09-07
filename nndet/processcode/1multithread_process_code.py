import os
import nrrd
import json
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from concurrent.futures import ThreadPoolExecutor


def windows(data):
    window_center = 40
    window_width = 350
    window_min = window_center - 0.5 * window_width
    window_max = window_center + 0.5 * window_width
    data = np.clip(data, window_min, window_max)
    return data


# 处理原始 NRRD 图像数据并保存为 NIfTI 文件
def process_img(rawimg_path, outputimg_path, mapping_file_path, i):
    try:
        print(f"处理nrrd图像文件: {rawimg_path}")
        data, options = nrrd.read(rawimg_path)
        # 在xy平面上旋转180度
        data = np.flip(data, axis=(0, 1))

        # 限制窗宽窗位
        data = windows(data)

        # 创建 NIfTI 图像对象
        save_path = os.path.join(outputimg_path, f'case_{i}_0000.nii.gz')
        img = nib.Nifti1Image(data, np.eye(4))
        nib.save(img, save_path)

        print(f"nrrd图像处理完毕，存储于: {save_path}")

        # 写入对照表
        with open(mapping_file_path, 'a') as mapping_file:
            mapping_file.write(f'{os.path.basename(rawimg_path)} -> {os.path.basename(save_path)}\n')

    except Exception as e:
        print(f"Error creating or saving image: {e}")


# 处理标签文件并保存为 NIfTI 文件
def process_seg(rawseg_path, outputseg_path, i):
    try:
        print(f"处理标签文件: {rawseg_path}")
        data_arr, _ = nrrd.read(rawseg_path)

        # 读取所有非零标签值，排除背景0
        original_labels = np.unique(data_arr)[1:]

        print(f"原始标签列表：{original_labels}")

        # 使用 NumPy 来优化包围盒计算
        for label in original_labels:
            coords = np.array(np.where(data_arr == label))  # 获取标签的坐标索引，形状为 (3, N)
            x_min, y_min, z_min = np.min(coords, axis=1)  # 获取最小坐标
            x_max, y_max, z_max = np.max(coords, axis=1)  # 获取最大坐标

            # 将 data_arr 中对应区域的值设置为该标签
            data_arr[x_min:x_max + 1, y_min:y_max + 1, z_min:z_max + 1] = label

        # 保存为 NIfTI 文件
        save_path = os.path.join(outputseg_path, f'case_{i}.nii.gz')
        rotated_data = np.flip(data_arr, axis=(0, 1))
        img = nib.Nifti1Image(rotated_data, np.eye(4))
        nib.save(img, save_path)

        print(f"标签图像已保存：{save_path}")

    except Exception as e:
        print(f"Error processing segmentation: {e}")


# 处理生成 JSON 文件
def process_json(outputseg_path, outputjson_path):
    files = os.listdir(outputseg_path)
    for file_name in files:
        if not file_name.endswith('.nii.gz'):
            continue

        file_path = os.path.join(outputseg_path, file_name)
        print(f"正在处理 json 文件：{file_path}")

        # 读取 NIfTI 文件
        data = sitk.ReadImage(file_path)
        data_arr = sitk.GetArrayFromImage(data).astype(np.uint32)

        # 获取标签值（去除背景0）
        unique_values = np.unique(data_arr)
        unique_values = unique_values[unique_values != 0]  # 排除背景0

        # 创建 JSON 数据
        json_data = {"instances": {str(val): 0 for val in unique_values}}

        # 输出 JSON 文件
        output_json_file = os.path.join(outputjson_path, file_name.replace('.nii.gz', '.json'))
        with open(output_json_file, 'w') as f:
            json.dump(json_data, f, indent=4)

        print(f"保存 json 文件：{output_json_file}")


# 使用并行化来加速处理
def process_files_in_parallel(img_files, rawimg_path, rawseg_path, outputimg_path, outputseg_path, mapping_file_path):
    with ThreadPoolExecutor() as executor:
        futures = []

        for i, img_file in enumerate(img_files):
            img_path = os.path.join(rawimg_path, img_file)
            lbl_path = os.path.join(rawseg_path, img_file).replace('.nrrd', '.seg.nrrd')

            futures.append(executor.submit(process_img, img_path, outputimg_path, mapping_file_path, i))
            futures.append(executor.submit(process_seg, lbl_path, outputseg_path, i))

        # 等待所有任务完成
        for future in futures:
            future.result()


def fix_label_values(folder_path):
    # 获取文件夹中的所有 .nii.gz 文件
    files = [f for f in os.listdir(folder_path) if f.endswith('.nii.gz')]
    print(f"找到 {len(files)} 个 .nii.gz 文件。")

    def fix_file(file_name):
        file_path = os.path.join(folder_path, file_name)
        print(f"处理文件: {file_path}")
        # 加载 NIfTI 文件
        img = nib.load(file_path)
        data = img.get_fdata().astype(np.uint32)  # 确保数据类型为整数
        # 获取所有唯一的标签值
        unique_labels = np.unique(data)
        unique_labels = unique_labels[unique_labels > 0]  # 排除背景值 0
        # 检查标签值是否连续
        if len(unique_labels) == 0:
            print(f"文件 {file_name} 中没有标签值。")
            return
        expected_labels = np.arange(1, len(unique_labels) + 1)
        if np.array_equal(unique_labels, expected_labels):
            print(f"文件 {file_name} 的标签值已经是连续的，无需修改。")
            return
        # 创建标签值映射表
        label_mapping = dict(zip(unique_labels, expected_labels))
        # 修正标签值
        for old_label, new_label in label_mapping.items():
            data[data == old_label] = new_label
        # 保存修正后的文件
        fixed_img = nib.Nifti1Image(data, img.affine, img.header)
        nib.save(fixed_img, file_path)
        print(f"文件 {file_name} 的标签值已修正并保存。")

    # 使用 ThreadPoolExecutor 来并行处理文件
    with ThreadPoolExecutor() as executor:
        executor.map(fix_file, files)
    print("所有文件处理完成。")


if __name__ == '__main__':
    rawimg_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\raw_data'
    rawseg_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\seg_data'
    outputimg_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\final_data\images'
    outputseg_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\final_data\labels'
    mapping_file_path = r'C:\Users\Administrator\Desktop\dataprocess\nndet\final_data\image_mapping.txt'
    # 确保路径存在
    for path in [rawimg_path, outputimg_path, rawseg_path, outputseg_path]:
        os.makedirs(path, exist_ok=True)
        print(f"确保文件夹存在: {path}")
    # 获取所有 .nrrd 文件
    files = os.listdir(rawimg_path)
    img_files = [file for file in files if file.endswith('.nrrd')]
    # 使用并行处理
    process_files_in_parallel(img_files, rawimg_path, rawseg_path, outputimg_path, outputseg_path, mapping_file_path)
    fix_label_values(outputseg_path)
    # 生成 JSON 文件
    process_json(outputseg_path, outputseg_path)
