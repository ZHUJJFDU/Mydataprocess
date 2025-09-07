import os
from glob import glob
from sklearn.model_selection import train_test_split


def split_and_save_filenames(folder_path, output_txt_paths, test_size=0.1, val_size=0.1, random_seed=42):
    """
    将文件夹中的 .h5 文件按 8:1:1 划分为训练集、验证集和测试集，
    然后将训练集划分为标注集和未标注集，最终保存各类数据的文件路径到 4 个不同的文本文件中。

    :param folder_path: 包含 .h5 文件的文件夹路径。
    :param output_txt_paths: 包含四个输出文本文件路径的元组 (标注集, 未标注集, 验证集, 测试集)。
    :param test_size: 测试集的比例（默认 0.1）。
    :param val_size: 验证集的比例（默认 0.1）。
    :param random_seed: 随机种子（默认 42），保证可复现性。
    :return: None
    """
    # 检查文件夹是否存在
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"文件夹 {folder_path} 不存在。")

    # 获取所有 .h5 文件
    h5_files = glob(os.path.join(folder_path, '*.h5'))
    if not h5_files:
        raise FileNotFoundError(f"在文件夹 {folder_path} 中未找到任何 .h5 文件。")

    # 获取文件名列表
    filenames = [os.path.basename(h5_file) for h5_file in h5_files]

    # 先将数据划分为 训练集、验证集、测试集，比例为 8:1:1
    train_filenames, temp_filenames = train_test_split(filenames, test_size=(test_size + val_size),
                                                       random_state=random_seed)
    val_filenames, test_filenames = train_test_split(temp_filenames, test_size=(test_size / (test_size + val_size)),
                                                     random_state=random_seed)

    # 然后将训练集划分为 标注集和未标注集，比例为 5:5
    labeled_filenames, unlabeled_filenames = train_test_split(train_filenames, test_size=0.5, random_state=random_seed)

    # 确保输出文件夹存在
    os.makedirs(os.path.dirname(output_txt_paths[0]), exist_ok=True)
    os.makedirs(os.path.dirname(output_txt_paths[1]), exist_ok=True)
    os.makedirs(os.path.dirname(output_txt_paths[2]), exist_ok=True)
    os.makedirs(os.path.dirname(output_txt_paths[3]), exist_ok=True)

    # 写入标注集的文件路径
    with open(output_txt_paths[0], 'w') as f:
        for filename in labeled_filenames:
            f.write(f"data/slices/{filename}\n")
            print(f"添加到标注集 txt: data/slices/{filename}")

    # 写入未标注集的文件路径
    with open(output_txt_paths[1], 'w') as f:
        for filename in unlabeled_filenames:
            f.write(f"data/slices/{filename}\n")
            print(f"添加到未标注集 txt: data/slices/{filename}")

    # 写入验证集的文件路径
    with open(output_txt_paths[2], 'w') as f:
        for filename in val_filenames:
            f.write(f"data/slices/{filename}\n")
            print(f"添加到验证集 txt: data/slices/{filename}")

    # 写入测试集的文件路径
    with open(output_txt_paths[3], 'w') as f:
        for filename in test_filenames:
            f.write(f"data/slices/{filename}\n")
            print(f"添加到测试集 txt: data/slices/{filename}")


# 5分类的轴向列表：x1-x5, y1-y5, z1-z5
axials = []
for axis in ['x', 'y', 'z']:
    for size in range(1, 6):  # 1到5
        axials.append(f'{axis}{size}')

print(f"处理 {len(axials)} 个轴向: {axials}")

for axial in axials:
    # 设置文件夹路径和输出的文本文件路径
    folder_path = rf'C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset\{axial}\data\slices'  # 替换为实际的文件夹路径
    output_txt_paths = (
        rf'C:\Users\Administrator\Desktop\uni\Unimatch-V1\splits\{axial}\5\labeled.txt',  # 标注集路径
        rf'C:\Users\Administrator\Desktop\uni\Unimatch-V1\splits\{axial}\5\unlabeled.txt',  # 未标注集路径
        rf'C:\Users\Administrator\Desktop\uni\Unimatch-V1\splits\{axial}\valtest.txt',  # 验证集路径
        rf'C:\Users\Administrator\Desktop\uni\Unimatch-V1\splits\{axial}\test.txt'  # 测试集路径
    )
    print(f"处理轴向: {axial}")
    # 调用函数划分并保存文件路径
    split_and_save_filenames(folder_path, output_txt_paths)
