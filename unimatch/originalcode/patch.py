import SimpleITK as sitk
import numpy as np
import os


def load_nrrd_image(image_path):
    image = sitk.ReadImage(image_path)
    return sitk.GetArrayFromImage(image)  # 转换为 numpy 数组


def save_nrrd_patch(patch, patch_path):
    patch_image = sitk.GetImageFromArray(patch)
    sitk.WriteImage(patch_image, patch_path)


def slice_and_patch_3d_image(image, label, image_filename, patch_size=(64, 64), slice_size=128,
                             image_output_dir="image_patches", label_output_dir="label_patches"):
    """
    对 3D 图像和标签进行切片，然后切割 patches，并保存为 NRRD 文件。
    :param image: 3D 图像数据 (numpy array)
    :param label: 3D 标签数据 (numpy array)
    :param image_filename: 图像的文件名，用于生成 Patch 名称
    :param patch_size: Patch 的大小 (height, width)，默认 64x64
    :param slice_size: 切片的大小，即每次从深度方向切多少个切片
    :param image_output_dir: 图像 patches 保存目录
    :param label_output_dir: 标签 patches 保存目录
    """
    # 创建输出目录（如果不存在的话）
    if not os.path.exists(image_output_dir):
        os.makedirs(image_output_dir)
    if not os.path.exists(label_output_dir):
        os.makedirs(label_output_dir)

    # 图像尺寸
    depth, height, width = image.shape
    label_depth, label_height, label_width = label.shape

    assert image.shape == label.shape, "图像和标签的尺寸不匹配"

    for i in range(depth):  # 遍历每个切片
        patch_id_counter = 0  # 用于为每个 Patch 生成唯一 ID
        # 获取当前切片（深度方向）
        image_slice = image[i, :, :]  # image 的第 i 个切片，所有高度和宽度
        label_slice = label[i, :, :]  # label 的第 i 个切片，所有高度和宽度

        # 对当前切片进行 Patch 切割
        patch_id_counter = slice_and_patch_2d_slice(image_slice, label_slice, image_filename, i, patch_size,
                                                     patch_id_counter, image_output_dir, label_output_dir)


def slice_and_patch_2d_slice(image_slice, label_slice, image_filename, slice_idx, patch_size, patch_id_counter,
                             image_output_dir, label_output_dir):
    """
    对 2D 切片进行 Patch 切割。
    :param image_slice: 当前的 2D 图像切片
    :param label_slice: 当前的 2D 标签切片
    :param image_filename: 图像的文件名，用于生成 Patch 名称
    :param slice_idx: 当前切片的索引（用于生成 Patch 名称）
    :param patch_size: Patch 的大小 (height, width)
    :param patch_id_counter: 用于生成唯一 Patch ID 的计数器
    :param image_output_dir: 图像 patches 保存目录
    :param label_output_dir: 标签 patches 保存目录
    :return: 更新后的 Patch ID 计数器
    """
    # 确保 Patch 大小不超过切片尺寸
    assert image_slice.shape[0] >= patch_size[0], "切片高度小于 Patch 高度"
    assert image_slice.shape[1] >= patch_size[1], "切片宽度小于 Patch 宽度"

    for h in range(0, image_slice.shape[0] - patch_size[0] + 1, patch_size[0]):
        for w in range(0, image_slice.shape[1] - patch_size[1] + 1, patch_size[1]):
            # 从切片中提取 Patch
            image_patch = image_slice[h:h + patch_size[0], w:w + patch_size[1]]
            label_patch = label_slice[h:h + patch_size[0], w:w + patch_size[1]]

            # 为每个 Patch 生成一个唯一 ID
            patch_id_counter += 1
            patch_id = f"{image_filename}_{slice_idx+1}_{patch_id_counter}"

            # 保存图像和标签的 Patch 为 NRRD 文件
            image_patch_path = os.path.join(image_output_dir, f"{patch_id}.nrrd")
            label_patch_path = os.path.join(label_output_dir, f"{patch_id}.seg.nrrd")

            save_nrrd_patch(image_patch, image_patch_path)
            save_nrrd_patch(label_patch, label_patch_path)

            print(f"已保存: {image_patch_path} 和 {label_patch_path}")
    
    return patch_id_counter



def main():
    # 设置图像和标签文件夹路径
    image_folder = r'C:\Users\Administrator\Desktop\medical\dataset\ours\image'
    label_folder = r'C:\Users\Administrator\Desktop\medical\dataset\ours\label'

    # 设置输出文件夹路径
    image_output_dir = r"C:\Users\Administrator\Desktop\uni_data\patch\image"  # 输出图像 Patch 的文件夹
    label_output_dir = r"C:\Users\Administrator\Desktop\uni_data\patch\label"  # 输出标签 Patch 的文件夹

    # 获取图像文件列表
    image_files = [f for f in os.listdir(image_folder) if f.endswith(".nrrd")]

    for image_file in image_files:
        # 构建图像和标签的路径
        image_path = os.path.join(image_folder, image_file)
        print(image_path)
        label_path = image_path.replace(image_folder, label_folder).replace('.nrrd', '_1.seg.nrrd')
        print(label_path)
        # 确保标签文件存在
        if not os.path.exists(label_path):
            print(f"标签文件 {label_path} 不存在，跳过该图像！")
            continue

        # 加载图像和标签
        image = load_nrrd_image(image_path)
        label = load_nrrd_image(label_path)

        label[label != 0] = 1

        # 提取图像文件名（不包括路径和扩展名）
        image_filename = os.path.splitext(image_file)[0]

        # 进行切片和 patch 切割，并保存到输出文件夹
        slice_and_patch_3d_image(image, label, image_filename, patch_size=(64, 64), slice_size=128,
                                 image_output_dir=image_output_dir, label_output_dir=label_output_dir)


if __name__ == "__main__":
    main()
