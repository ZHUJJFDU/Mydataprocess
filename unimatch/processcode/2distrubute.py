import nrrd
import numpy as np
import os
from glob import glob
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed


def copy_files_by_label_size(label_dir, image_dir, output_dirs, stats_files, axial):
    """
    根据标签大小将文件复制到不同的文件夹中，并记录每个文件的名称、形状和面积到不同的文本文件中。
    :param label_dir: 标签文件所在的目录
    :param image_dir: 图像文件所在的目录
    :param output_dirs: 包含十个输出目录路径的列表（前五个是标签文件夹，后五个是图像文件夹）
    :param stats_files: 包含五个统计信息输出文件路径的列表
    :param axial: 轴向标识符 ("x", "y", "z")
    :return: None
    """
    # 根据轴向标识符动态生成目标目录（5分类）
    label_output_dirs = [os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}1/label"),
                         os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}2/label"),
                         os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}3/label"),
                         os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}4/label"),
                         os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}5/label")]
    image_output_dirs = [os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}1/image"),
                         os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}2/image"),
                         os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}3/image"),
                         os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}4/image"),
                         os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}5/image")]

    stats_file = [os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}1/{axial}1_stats.txt"),
                  os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}2/{axial}2_stats.txt"),
                  os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}3/{axial}3_stats.txt"),
                  os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}4/{axial}4_stats.txt"),
                  os.path.join(r"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset", f"{axial}5/{axial}5_stats.txt")]

    # 获取目录下所有的 .nrrd 标签文件路径
    label_files = glob(os.path.join(label_dir, "*.nrrd"))

    # 遍历所有的 .nrrd 文件
    for label_file in label_files:
        try:
            print(label_file)
            # 读取标签数据
            label_data, label_header = nrrd.read(label_file)

            # 获取标签的形状信息 (x, y)
            label_shape = label_data.shape
            x, y = label_shape[:2]  # 只关心前两个维度，忽略z轴等

            # 计算面积（x * y）
            area = x * y

            # 根据面积大小确定目标文件夹的位置（索引0-4对应五种面积范围）
            # 基于您的数据分布：25%:667, 50%:1656, 75%:5451, 90%:9804, 95%:13221
            if area < 667:  # 极小尺寸 (< 25%分位数)
                target_index = 0
            elif 667 <= area < 1656:  # 小尺寸 (25%-50%分位数)
                target_index = 1
            elif 1656 <= area < 5451:  # 中尺寸 (50%-75%分位数)
                target_index = 2
            elif 5451 <= area < 9804:  # 大尺寸 (75%-90%分位数)
                target_index = 3
            else:  # 极大尺寸 (> 90%分位数)
                target_index = 4

            # 获取对应的图像文件路径
            image_file = os.path.join(image_dir, os.path.basename(label_file).replace('.seg.nrrd', '.nrrd'))
            print(f"Processing label file: {label_file}")

            # 检查图像文件是否存在
            if not os.path.exists(image_file):
                print(f"Warning: Image file not found for {label_file}")
                continue

            # 确保目标文件夹存在
            os.makedirs(label_output_dirs[target_index], exist_ok=True)
            os.makedirs(image_output_dirs[target_index], exist_ok=True)

            # 复制图像文件和标签文件
            shutil.copy(label_file, os.path.join(label_output_dirs[target_index], os.path.basename(label_file)))
            shutil.copy(image_file, os.path.join(image_output_dirs[target_index], os.path.basename(image_file)))

            # 写入统计信息到文本文件
            with open(stats_file[target_index], "a") as f:
                f.write(f"File: {label_file}, Shape: ({x}, {y}), Area: {area}\n")

            print(f"Processed: {label_file}, Shape: ({x}, {y}), Area: {area}")

        except Exception as e:
            print(f"Error processing {label_file}: {e}")


def process_axial(axial):
    label_dir = rf"C:/Users/Administrator/Desktop/dataprocess/unimatch/{axial}_dilate_box_slice/label"
    image_dir = rf"C:/Users/Administrator/Desktop/dataprocess/unimatch/{axial}_dilate_box_slice/image"
    output_dirs = [
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}1/label",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}2/label",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}3/label",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}4/label",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}5/label",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}1/image",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}2/image",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}3/image",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}4/image",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}5/image"
    ]
    stats_files = [
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}1/{axial}1_stats.txt",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}2/{axial}2_stats.txt",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}3/{axial}3_stats.txt",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}4/{axial}4_stats.txt",
        rf"C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}5/{axial}5_stats.txt"
    ]

    # 确保输出目录存在
    for dir in output_dirs:
        if not os.path.exists(dir):
            os.makedirs(dir)

    # 调用函数根据标签大小复制文件并记录统计信息
    copy_files_by_label_size(label_dir, image_dir, output_dirs, stats_files, axial)


# 循环三个轴向
axials = ['x', 'y', 'z']

# 使用 ThreadPoolExecutor 来并行处理不同轴向的数据
with ThreadPoolExecutor(max_workers=len(axials)) as executor:
    futures = [executor.submit(process_axial, axial) for axial in axials]
    for future in as_completed(futures):
        try:
            future.result()  # 获取线程执行结果，确保异常能被捕获
        except Exception as e:
            print(f"Error in processing: {e}")