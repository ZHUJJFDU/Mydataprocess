import numpy as np
import os
import h5py
import nrrd
from glob import glob
from concurrent.futures import ThreadPoolExecutor, as_completed


# 函数：将 .nrrd 文件转换为 .h5 格式
def convert_nrrd_to_h5(image_folder, label_folder, output_folder):
    """
    将指定文件夹中的 .nrrd 文件转换为 .h5 格式，并保存到输出文件夹中。
    :param image_folder: 图像文件夹路径
    :param label_folder: 标签文件夹路径
    :param output_folder: 输出文件夹路径
    """
    # 获取图像文件夹中的所有 .nrrd 文件
    image_files = glob(os.path.join(image_folder, "*.nrrd"))

    # 遍历每个图像文件
    for image_file in image_files:
        try:
            print(f"Processing: {image_file}")
            # 读取图像文件
            image, img_header = nrrd.read(image_file)

            # 获取标签文件路径（假设标签文件名和图像文件名相同，只是后缀不同）
            label_file = image_file.replace(image_folder, label_folder).replace('.nrrd', '.seg.nrrd')
            print(f"Label file: {label_file}")

            # 读取标签文件
            label, gt_header = nrrd.read(label_file)

            # 标签二值化处理（假设标签值为255表示目标区域）
            # label = (label == 255).astype(np.uint8)

            # 标准化图像（减去均值，除以标准差）
            # image = (image - np.mean(image)) / np.std(image)
            # image = image.astype(np.float32)

            # 构建保存的 .h5 文件路径
            output_file = os.path.join(output_folder, os.path.basename(image_file).replace('.nrrd', '.h5'))
            print(f"Output file: {output_file}")

            # 创建并保存图像和标签到 .h5 文件
            with h5py.File(output_file, 'w') as f:
                f.create_dataset('image', data=image, compression="gzip")
                f.create_dataset('label', data=label, compression="gzip")

            print(f"Finished processing: {image_file}")

        except Exception as e:
            print(f"Error processing {image_file}: {e}")


def process_axial(axial):
    """
    处理单个轴向的数据转换任务。
    :param axial: 轴向名称（如 'x1', 'y1', 'z1' 等）
    """
    image_folder = rf'C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}\image'
    label_folder = rf'C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}\label'
    output_folder = rf'C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}\data\slices'

    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)

    # 调用转换函数
    convert_nrrd_to_h5(image_folder, label_folder, output_folder)


if __name__ == '__main__':
    # 5分类的轴向列表：x1-x5, y1-y5, z1-z5
    axials = []
    for axis in ['x', 'y', 'z']:
        for size in range(1, 6):  # 1到5
            axials.append(f'{axis}{size}')

    print(f"处理 {len(axials)} 个轴向: {axials}")

    # 使用 ThreadPoolExecutor 来并行处理不同轴向的数据
    with ThreadPoolExecutor(max_workers=len(axials)) as executor:
        futures = [executor.submit(process_axial, axial) for axial in axials]
        for future in as_completed(futures):
            try:
                future.result()  # 获取线程执行结果，确保异常能被捕获
            except Exception as e:
                print(f"Error in processing: {e}")