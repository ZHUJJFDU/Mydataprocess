import numpy as np
import os
import h5py
import nrrd
import SimpleITK as sitk
from scipy.ndimage import binary_dilation
from glob import glob
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import shutil


def windows(image, center=40, width=350):
    """CT图像窗宽窗位调整"""
    window_min = center - 0.5 * width
    window_max = center + 0.5 * width
    return np.clip(image, window_min, window_max)


def extend_bounding_box(min_x, max_x, min_y, max_y, image_shape, extension=4):
    """扩展边界框"""
    new_min_x = max(min_x - extension, 0)
    new_max_x = min(max_x + extension, image_shape[0] - 1)
    new_min_y = max(min_y - extension, 0)
    new_max_y = min(max_y + extension, image_shape[1] - 1)
    return new_min_x, new_max_x, new_min_y, new_max_y


def get_bounding_box(label_slice, lbl):
    """获取标签的边界框"""
    label_coords = np.argwhere(label_slice == lbl)
    if label_coords.size == 0:
        return None
    min_x, min_y = label_coords.min(axis=0)
    max_x, max_y = label_coords.max(axis=0)
    return min_x, max_x, min_y, max_y


def find_target_center(label_data):
    """找到标签中目标区域的中心点"""
    coords = np.where(label_data > 0)
    if len(coords[0]) == 0:
        return None
    center_y = int(np.mean(coords[0]))
    center_x = int(np.mean(coords[1]))
    return center_y, center_x


def get_crop_coordinates(center_y, center_x, target_size, image_shape):
    """根据中心点和目标尺寸计算裁剪坐标"""
    half_size = target_size // 2
    y1 = max(0, center_y - half_size)
    y2 = min(image_shape[0], center_y + half_size)
    x1 = max(0, center_x - half_size)
    x2 = min(image_shape[1], center_x + half_size)
    
    if y2 - y1 < target_size:
        if y1 == 0:
            y2 = min(image_shape[0], y1 + target_size)
        else:
            y1 = max(0, y2 - target_size)
    
    if x2 - x1 < target_size:
        if x1 == 0:
            x2 = min(image_shape[1], x1 + target_size)
        else:
            x1 = max(0, x2 - target_size)
    
    return y1, y2, x1, x2


def sliding_window_crop(image_data, label_data, target_size=64, stride=32):
    """使用滑动窗口对大目标进行裁剪"""
    crops = []
    height, width = image_data.shape[:2]
    
    for y in range(0, height - target_size + 1, stride):
        for x in range(0, width - target_size + 1, stride):
            window_label = label_data[y:y+target_size, x:x+target_size]
            if np.any(window_label > 0):
                window_image = image_data[y:y+target_size, x:x+target_size]
                crops.append((window_image, window_label))
    
    return crops


def random_crop_large_target(image_data, label_data, target_size=64, num_samples=3):
    """对大目标进行随机裁剪采样"""
    crops = []
    height, width = image_data.shape[:2]
    
    target_coords = np.where(label_data > 0)
    if len(target_coords[0]) == 0:
        return crops
    
    min_y, max_y = np.min(target_coords[0]), np.max(target_coords[0])
    min_x, max_x = np.min(target_coords[1]), np.max(target_coords[1])
    
    for _ in range(num_samples):
        center_y = np.random.randint(min_y, max_y + 1)
        center_x = np.random.randint(min_x, max_x + 1)
        
        y1, y2, x1, x2 = get_crop_coordinates(center_y, center_x, target_size, (height, width))
        
        crop_image = image_data[y1:y2, x1:x2]
        crop_label = label_data[y1:y2, x1:x2]
        
        if crop_image.shape[0] < target_size or crop_image.shape[1] < target_size:
            final_image = np.zeros((target_size, target_size), dtype=image_data.dtype)
            final_label = np.zeros((target_size, target_size), dtype=label_data.dtype)
            final_image[:crop_image.shape[0], :crop_image.shape[1]] = crop_image
            final_label[:crop_label.shape[0], :crop_label.shape[1]] = crop_label
        else:
            final_image = crop_image
            final_label = crop_label
        
        crops.append((final_image, final_label))
    
    return crops


def process_slice_with_fixed_size(image_slice, label_slice, base_name, lbl, count, axis, target_size=64):
    """处理单个切片并裁剪为固定尺寸"""
    min_x, max_x, min_y, max_y = get_bounding_box(label_slice, lbl)
    if min_x is None:
        return []
    
    # 直接使用边界框，不扩展
    # 二值化膨胀
    label_slice = binary_dilation(label_slice, iterations=2)
    cropped_image_slice = image_slice[min_x:max_x + 1, min_y:max_y + 1]
    cropped_label_slice = label_slice[min_x:max_x + 1, min_y:max_y + 1]
    cropped_label_slice = np.where(cropped_label_slice == 0, 0, 1)
    
    # 窗宽窗位调整
    cropped_image_slice = windows(cropped_image_slice)
    
    # 计算目标区域大小
    target_coords = np.where(cropped_label_slice > 0)
    if len(target_coords[0]) == 0:
        return []
    
    target_height = np.max(target_coords[0]) - np.min(target_coords[0]) + 1
    target_width = np.max(target_coords[1]) - np.min(target_coords[1]) + 1
    target_area = target_height * target_width
    
    crops = []
    
    # 方案B：多尺度采样策略
    if target_area <= target_size * target_size:
        # 小目标（<64×64）：中心扩展
        center = find_target_center(cropped_label_slice)
        if center:
            center_y, center_x = center
            y1, y2, x1, x2 = get_crop_coordinates(center_y, center_x, target_size, cropped_image_slice.shape)
            crop_image = cropped_image_slice[y1:y2, x1:x2]
            crop_label = cropped_label_slice[y1:y2, x1:x2]
            
            final_image = np.zeros((target_size, target_size), dtype=cropped_image_slice.dtype)
            final_label = np.zeros((target_size, target_size), dtype=cropped_label_slice.dtype)
            final_image[:crop_image.shape[0], :crop_image.shape[1]] = crop_image
            final_label[:crop_label.shape[0], :crop_label.shape[1]] = crop_label
            
            crops.append((final_image, final_label))
    
    elif target_area <= target_size * target_size * 4:  # 64×64 ~ 128×128
        # 中等目标：随机采样2-3个区域
        crops = random_crop_large_target(cropped_image_slice, cropped_label_slice, target_size, 3)
    
    else:  # >128×128
        # 大目标：滑动窗口采样
        crops = sliding_window_crop(cropped_image_slice, cropped_label_slice, target_size, 32)
        # 如果滑动窗口产生太多样本，随机选择5个
        if len(crops) > 5:
            indices = np.random.choice(len(crops), 5, replace=False)
            crops = [crops[i] for i in indices]
    
    return crops


def save_image_and_label(image_data, label_data, image_filename, label_filename):
    """保存图像和标签为NRRD格式"""
    nrrd.write(image_filename, image_data)
    nrrd.write(label_filename, label_data)
    print(f"Saved: {os.path.basename(image_filename)}")


def process_image_label_by_axis(image_filename, label_filename, output_base_dir, target_size=64):
    """处理单个图像标签对，按xyz轴分别处理"""
    if not os.path.exists(label_filename):
        print(f"Label file not found: {label_filename}")
        return
    
    # 读取NIfTI文件
    image_sitk = sitk.ReadImage(image_filename)
    label_sitk = sitk.ReadImage(label_filename)
    
    image_data = sitk.GetArrayFromImage(image_sitk)
    label_data = sitk.GetArrayFromImage(label_sitk)
    
    unique_labels = np.unique(label_data)
    unique_labels = unique_labels[unique_labels != 0]
    
    image_base_name = os.path.basename(image_filename).replace('_0000.nii.gz', '')
    x, y, z = label_data.shape
    
    # 为每个轴向统一计数
    x_count = 1
    y_count = 1
    z_count = 1
    
    print(f"处理: {image_base_name}")
    
    for lbl in unique_labels:
        # 处理x轴切片
        for x_slice in range(x):
            image_slice = image_data[x_slice, :, :]
            label_slice = label_data[x_slice, :, :]
            if np.any(label_slice == lbl):
                crops = process_slice_with_fixed_size(
                    image_slice, label_slice, image_base_name, lbl, x_count, "x", target_size
                )
                for i, (crop_image, crop_label) in enumerate(crops):
                    # 保存到x轴目录
                    image_output_dir = os.path.join(output_base_dir, "x", "image")
                    label_output_dir = os.path.join(output_base_dir, "x", "label")
                    os.makedirs(image_output_dir, exist_ok=True)
                    os.makedirs(label_output_dir, exist_ok=True)
                    
                    image_filename = os.path.join(image_output_dir, f"x_{image_base_name}_slice_{x_count:03d}.nrrd")
                    label_filename = os.path.join(label_output_dir, f"x_{image_base_name}_slice_{x_count:03d}.seg.nrrd")
                    
                    save_image_and_label(crop_image, crop_label, image_filename, label_filename)
                x_count += 1
        
        # 处理y轴切片
        for y_slice in range(y):
            image_slice = image_data[:, y_slice, :]
            label_slice = label_data[:, y_slice, :]
            if np.any(label_slice == lbl):
                crops = process_slice_with_fixed_size(
                    image_slice, label_slice, image_base_name, lbl, y_count, "y", target_size
                )
                for i, (crop_image, crop_label) in enumerate(crops):
                    # 保存到y轴目录
                    image_output_dir = os.path.join(output_base_dir, "y", "image")
                    label_output_dir = os.path.join(output_base_dir, "y", "label")
                    os.makedirs(image_output_dir, exist_ok=True)
                    os.makedirs(label_output_dir, exist_ok=True)
                    
                    image_filename = os.path.join(image_output_dir, f"y_{image_base_name}_slice_{y_count:03d}.nrrd")
                    label_filename = os.path.join(label_output_dir, f"y_{image_base_name}_slice_{y_count:03d}.seg.nrrd")
                    
                    save_image_and_label(crop_image, crop_label, image_filename, label_filename)
                y_count += 1
        
        # 处理z轴切片
        for z_slice in range(z):
            image_slice = image_data[:, :, z_slice]
            label_slice = label_data[:, :, z_slice]
            if np.any(label_slice == lbl):
                crops = process_slice_with_fixed_size(
                    image_slice, label_slice, image_base_name, lbl, z_count, "z", target_size
                )
                for i, (crop_image, crop_label) in enumerate(crops):
                    # 保存到z轴目录
                    image_output_dir = os.path.join(output_base_dir, "z", "image")
                    label_output_dir = os.path.join(output_base_dir, "z", "label")
                    os.makedirs(image_output_dir, exist_ok=True)
                    os.makedirs(label_output_dir, exist_ok=True)
                    
                    image_filename = os.path.join(image_output_dir, f"z_{image_base_name}_slice_{z_count:03d}.nrrd")
                    label_filename = os.path.join(label_output_dir, f"z_{image_base_name}_slice_{z_count:03d}.seg.nrrd")
                    
                    save_image_and_label(crop_image, crop_label, image_filename, label_filename)
                z_count += 1


def convert_nrrd_to_h5(image_folder, label_folder, output_folder):
    """将NRRD文件转换为H5格式"""
    image_files = glob(os.path.join(image_folder, "*.nrrd"))
    
    for image_file in image_files:
        try:
            # 读取图像文件
            image, _ = nrrd.read(image_file)
            
            # 获取标签文件路径
            label_file = image_file.replace(image_folder, label_folder).replace('.nrrd', '.seg.nrrd')
            
            # 读取标签文件
            label, _ = nrrd.read(label_file)
            
            # 构建保存的H5文件路径
            output_file = os.path.join(output_folder, os.path.basename(image_file).replace('.nrrd', '.h5'))
            
            # 创建并保存图像和标签到H5文件
            with h5py.File(output_file, 'w') as f:
                f.create_dataset('image', data=image, compression="gzip")
                f.create_dataset('label', data=label, compression="gzip")
            
            print(f"转换完成: {os.path.basename(output_file)}")
            
        except Exception as e:
            print(f"转换文件 {image_file} 时出错: {e}")


def split_and_save_filenames(folder_path, output_txt_paths, test_size=0.1, val_size=0.1, random_seed=42):
    """创建数据集划分"""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"文件夹 {folder_path} 不存在。")
    
    h5_files = glob(os.path.join(folder_path, '*.h5'))
    if not h5_files:
        raise FileNotFoundError(f"在文件夹 {folder_path} 中未找到任何 .h5 文件。")
    
    filenames = [os.path.basename(h5_file) for h5_file in h5_files]
    
    # 划分数据集
    train_filenames, temp_filenames = train_test_split(filenames, test_size=(test_size + val_size), random_state=random_seed)
    val_filenames, test_filenames = train_test_split(temp_filenames, test_size=(test_size / (test_size + val_size)), random_state=random_seed)
    labeled_filenames, unlabeled_filenames = train_test_split(train_filenames, test_size=0.5, random_state=random_seed)
    
    # 确保输出文件夹存在
    for path in output_txt_paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # 写入文件
    with open(output_txt_paths[0], 'w') as f:
        for filename in labeled_filenames:
            f.write(f"data/slices/{filename}\n")
    
    with open(output_txt_paths[1], 'w') as f:
        for filename in unlabeled_filenames:
            f.write(f"data/slices/{filename}\n")
    
    with open(output_txt_paths[2], 'w') as f:
        for filename in val_filenames:
            f.write(f"data/slices/{filename}\n")
    
    with open(output_txt_paths[3], 'w') as f:
        for filename in test_filenames:
            f.write(f"data/slices/{filename}\n")
    
    print(f"数据集划分完成: 标注集 {len(labeled_filenames)}, 未标注集 {len(unlabeled_filenames)}, "
          f"验证集 {len(val_filenames)}, 测试集 {len(test_filenames)}")


def main():
    """主函数"""
    # 配置参数
    image_folder = r'D:\myData\chaoyang\datasets\Task102_vesspe200\raw_splitted\imagesTr'
    label_folder = r'D:\myData\chaoyang\datasets\Task102_vesspe200\raw_splitted\labelsTr'
    output_base_dir = r'C:\Users\Administrator\Desktop\uni\Unimatch-V1\dataset'
    output_txt_paths = r'C:\Users\Administrator\Desktop\uni\Unimatch-V1'
    target_size = 64
    
    print("=" * 60)
    print("开始完整的数据处理流程")
    print(f"输入图像文件夹: {image_folder}")
    print(f"输入标签文件夹: {label_folder}")
    print(f"输出目录: {output_base_dir}")
    print(f"目标尺寸: {target_size}×{target_size}")
    print("=" * 60)
    
    # 步骤1: 从NIfTI数据切片并裁剪
    print("\n步骤1: 从NIfTI数据切片并裁剪...")
    image_files = glob(os.path.join(image_folder, "*.nii.gz"))
    print(f"找到 {len(image_files)} 个图像文件")
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = []
        for image_file in image_files:
            image_basename = os.path.basename(image_file)
            if image_basename.startswith('case_') and '_0000.nii.gz' in image_basename:
                case_number = image_basename.replace('_0000.nii.gz', '')
                label_file = os.path.join(label_folder, f"{case_number}.nii.gz")
                if os.path.exists(label_file):
                    futures.append(executor.submit(process_image_label_by_axis, image_file, label_file, output_base_dir, target_size))
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="处理病例"):
            try:
                future.result()
            except Exception as e:
                print(f"处理时出错: {e}")
    
    # 步骤2: 转换为H5格式
    print("\n步骤2: 转换为H5格式...")
    for axis in ['x', 'y', 'z']:
        print(f"处理 {axis} 轴...")
        image_folder_axis = os.path.join(output_base_dir, axis, "image")
        label_folder_axis = os.path.join(output_base_dir, axis, "label")
        output_folder_axis = os.path.join(output_base_dir, axis, "data", "slices")
        
        os.makedirs(output_folder_axis, exist_ok=True)
        convert_nrrd_to_h5(image_folder_axis, label_folder_axis, output_folder_axis)
    
    # 步骤3: 创建数据集划分
    print("\n步骤3: 创建数据集划分...")
    for axis in ['x', 'y', 'z']:
        print(f"为 {axis} 轴创建数据集划分...")
        folder_path = os.path.join(output_base_dir, axis, "data", "slices")
        try:
            split_and_save_filenames(folder_path, output_txt_paths)
        except Exception as e:
            print(f"为 {axis} 轴创建数据集划分时出错: {e}")
    
    print("=" * 60)
    print("数据处理完成！")
    print(f"输出目录: {output_base_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
