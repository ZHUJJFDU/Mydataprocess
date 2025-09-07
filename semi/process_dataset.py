import os
import h5py
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
import logging
from concurrent.futures import ThreadPoolExecutor

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("dataset_conversion.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger()

def ensure_dir(directory):
    """确保目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")

def read_nifti(file_path):
    """读取NIfTI文件并返回numpy数组和原始图像"""
    try:
        image = sitk.ReadImage(file_path)
        array = sitk.GetArrayFromImage(image)
        return array, image
    except Exception as e:
        logger.error(f"读取文件 {file_path} 时出错: {str(e)}")
        return None, None

def has_non_zero_labels(label_array):
    """检查标签数组是否包含非零值"""
    return np.any(label_array != 0)

def find_non_zero_slices(label_array):
    """找出包含非零标签的切片索引"""
    # 对每个切片判断是否包含非零值
    non_zero_slices = []
    for i in range(label_array.shape[0]):
        if np.any(label_array[i] != 0):
            non_zero_slices.append(i)
    return non_zero_slices

def save_case_to_h5(image_array, label_array, non_zero_slices, output_file):
    """将图像和标签数据保存为H5格式"""
    try:
        # 只保留有标签的切片
        image_cropped = image_array[non_zero_slices]
        label_cropped = label_array[non_zero_slices]
        
        # 创建H5文件
        with h5py.File(output_file, 'w') as f:
            f.create_dataset('image', data=image_cropped, compression="gzip")
            f.create_dataset('label', data=label_cropped, compression="gzip")
        
        logger.info(f"保存文件: {output_file}, 形状: {image_cropped.shape}")
        return True
    except Exception as e:
        logger.error(f"保存文件 {output_file} 时出错: {str(e)}")
        return False

def save_slice_to_h5(image_slice, label_slice, output_file):
    """将单个切片的图像和标签保存为H5格式"""
    try:
        # 创建H5文件
        with h5py.File(output_file, 'w') as f:
            f.create_dataset('image', data=image_slice, compression="gzip")
            f.create_dataset('label', data=label_slice, compression="gzip")
        
        return True
    except Exception as e:
        logger.error(f"保存切片 {output_file} 时出错: {str(e)}")
        return False

def process_case(args):
    """处理单个病例的图像和标签"""
    case_id, image_file, label_file, output_dir, slice_dir = args
    
    # 读取图像和标签
    image_array, image_obj = read_nifti(image_file)
    label_array, label_obj = read_nifti(label_file)
    
    if image_array is None or label_array is None:
        logger.error(f"处理 {case_id} 时出错: 无法读取图像或标签")
        return case_id, False
    
    # 检查标签是否包含非零值
    if not has_non_zero_labels(label_array):
        logger.warning(f"病例 {case_id} 不包含非零标签，跳过")
        return case_id, False
    
    # 找出包含非零标签的切片
    non_zero_slices = find_non_zero_slices(label_array)
    logger.info(f"病例 {case_id} 包含 {len(non_zero_slices)} 个非零标签切片")
    
    # 保存整个病例的H5文件
    output_file = os.path.join(output_dir, f"{case_id}.h5")
    case_success = save_case_to_h5(image_array, label_array, non_zero_slices, output_file)
    
    # 保存单个切片的H5文件
    slice_success = True
    for i, slice_idx in enumerate(non_zero_slices):
        slice_file = os.path.join(slice_dir, f"{case_id}_slice_{slice_idx:04d}.h5")
        slice_success = slice_success and save_slice_to_h5(
            image_array[slice_idx], label_array[slice_idx], slice_file
        )
    
    return case_id, case_success and slice_success

def convert_dataset(input_dir, output_dir, max_workers=None):
    """转换整个数据集"""
    start_time = import_time = time.time()
    
    # 确保输出目录存在
    ensure_dir(output_dir)
    slice_dir = os.path.join(output_dir, "slice")
    ensure_dir(slice_dir)
    
    # 定义输入目录
    images_dir = os.path.join(input_dir, "imagesTr")
    labels_dir = os.path.join(input_dir, "labelsTr1")
    
    # 检查目录是否存在
    if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
        logger.error(f"输入目录不存在: {images_dir} 或 {labels_dir}")
        return
    
    # 获取所有图像文件
    image_files = [f for f in os.listdir(images_dir) if f.endswith(".nii.gz")]
    
    if not image_files:
        logger.error(f"在 {images_dir} 中未找到图像文件")
        return
    
    logger.info(f"找到 {len(image_files)} 个图像文件")
    
    # 准备处理任务
    tasks = []
    for image_file in image_files:
        # 从图像文件名中提取case_id
        # 文件名格式: case_序号_0000.nii.gz
        case_id = image_file.split("_0000.nii.gz")[0]
        
        # 构建标签文件名: case_序号.nii.gz
        label_file = f"{case_id}.nii.gz"
        
        # 检查标签文件是否存在
        if not os.path.exists(os.path.join(labels_dir, label_file)):
            logger.warning(f"标签文件不存在: {label_file}，跳过 {case_id}")
            continue
        
        # 添加到处理任务
        tasks.append((
            case_id,
            os.path.join(images_dir, image_file),
            os.path.join(labels_dir, label_file),
            output_dir,
            slice_dir
        ))
    
    # 使用多线程处理所有任务
    success_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(process_case, tasks),
            total=len(tasks),
            desc="处理病例"
        ))
        
        for case_id, success in results:
            if success:
                success_count += 1
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 打印统计信息
    logger.info(f"\n数据集转换完成! 耗时: {elapsed_time:.2f}秒")
    logger.info(f"成功转换 {success_count}/{len(tasks)} 个病例")
    logger.info(f"H5文件已保存到: {output_dir}")
    logger.info(f"切片文件已保存到: {slice_dir}")

if __name__ == "__main__":
    import time
    
    # 设置输入和输出目录
    input_dir = r"D:\myData\chaoyang\datasets\Task102_vesspe200\raw_splitted"
    output_dir = r"D:\myData\chaoyang\datasets\data"
    
    # 设置并行处理的最大线程数，None表示自动决定（通常为CPU核心数）
    max_workers = None
    
    # 转换数据集
    convert_dataset(input_dir, output_dir, max_workers) 