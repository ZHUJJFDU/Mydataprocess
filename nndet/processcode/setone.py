import os
import nibabel as nib
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed


def process_single_file(file_name, input_folder, output_folder):
    """处理单个.nii.gz文件（线程安全）"""
    try:
        file_path = os.path.join(input_folder, file_name)
        # 加载文件
        img = nib.load(file_path)
        data = img.get_fdata()

        # 将非零值置为1
        data[data != 0] = 1

        # 保存处理后的文件
        output_file_path = os.path.join(output_folder, file_name)
        processed_img = nib.Nifti1Image(data.astype(np.uint8), img.affine)
        nib.save(processed_img, output_file_path)

        return f"Processed: {file_name}"
    except Exception as e:
        return f"Error processing {file_name}: {str(e)}"


def process_nii_files(input_folder, output_folder, max_workers=5):
    """
    多线程处理.nii.gz文件

    参数：
        input_folder (str): 输入文件夹路径
        output_folder (str): 输出文件夹路径
        max_workers (int): 最大线程数（默认5）
    """
    # 确保输出目录存在
    os.makedirs(output_folder, exist_ok=True)

    # 获取需要处理的文件列表
    file_list = [f for f in os.listdir(input_folder) if f.endswith('.nii.gz')]

    # 使用线程池处理文件
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for file_name in file_list:
            future = executor.submit(
                process_single_file,
                file_name,
                input_folder,
                output_folder
            )
            futures.append(future)

        # 等待所有任务完成并获取结果
        for future in as_completed(futures):
            print(future.result())


# 使用示例
if __name__ == "__main__":
    input_folder = r'C:\Users\Administrator\Desktop\nnUNet-master\DATASET\nnUNet_raw\Dataset104_PE\labelsTs'
    output_folder = r'C:\Users\Administrator\Desktop\nnUNet-master\DATASET\nnUNet_raw\Dataset104_PE\1'
    process_nii_files(input_folder, output_folder, max_workers=8)  # 根据CPU核心数调整