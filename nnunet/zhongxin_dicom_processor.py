import os
import glob
import SimpleITK as sitk
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("zhongxin_conversion.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger()

def ensure_dir(directory):
    """确保目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")

def convert_dicom_series_to_nifti(dicom_dir, output_file):
    """
    将单个DICOM序列转换为NIfTI文件，选择切片数量最多的系列
    
    参数:
    dicom_dir -- 包含DICOM文件的目录
    output_file -- 输出NIfTI文件的路径
    
    返回:
    True 如果转换成功，否则 False
    """
    try:
        # 确保输出目录存在
        output_dir = os.path.dirname(output_file)
        ensure_dir(output_dir)
        
        # 读取DICOM序列
        reader = sitk.ImageSeriesReader()
        # 使用通配符匹配所有dcm文件，适应不同命名格式
        dicom_files = glob.glob(os.path.join(dicom_dir, '*.dcm'))
        
        if not dicom_files:
            logger.warning(f"在目录 {dicom_dir} 中未找到DICOM文件")
            return False
            
        # 获取DICOM序列ID
        series_IDs = sitk.ImageSeriesReader.GetGDCMSeriesIDs(dicom_dir)
        
        if not series_IDs:
            logger.warning(f"在目录 {dicom_dir} 中未找到有效的DICOM序列")
            return False
        
        # 查找切片数量最多的序列
        max_slice_count = 0
        selected_series_ID = None
        
        for series_ID in series_IDs:
            dicom_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(dicom_dir, series_ID)
            slice_count = len(dicom_names)
            
            logger.info(f"序列 {series_ID} 包含 {slice_count} 个切片")
            
            if slice_count > max_slice_count:
                max_slice_count = slice_count
                selected_series_ID = series_ID
        
        if selected_series_ID is None:
            logger.warning(f"在目录 {dicom_dir} 中未找到有效的序列")
            return False
            
        logger.info(f"选择切片数量最多的序列: {selected_series_ID}，共 {max_slice_count} 个切片")
        
        # 使用选中的序列ID
        dicom_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(dicom_dir, selected_series_ID)
        
        reader.SetFileNames(dicom_names)
        image = reader.Execute()
        
        # 保存为NIfTI格式
        sitk.WriteImage(image, output_file)
        
        logger.info(f"成功转换: {dicom_dir} -> {output_file} (序列: {selected_series_ID}, 切片数: {max_slice_count})")
        return True
    except Exception as e:
        logger.error(f"转换目录 {dicom_dir} 时出错: {str(e)}")
        return False

def find_dicom_folders(base_dir):
    """
    在特定结构中查找所有包含DICOM文件的文件夹
    
    参数:
    base_dir -- 批次目录路径 (D:\myData\zhongxin\rawdata\1, 2, 3, 4)
    
    返回:
    包含DICOM文件的文件夹路径、患者ID和模态ID的列表
    [(dicom_folder_path, patient_id, modality_id), ...]
    """
    dicom_folders = []
    
    # 获取所有患者文件夹
    patient_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    for patient_dir in patient_dirs:
        patient_path = os.path.join(base_dir, patient_dir)
        patient_id = patient_dir  # 使用文件夹名作为患者ID
        
        # 获取所有模态文件夹
        modality_dirs = [d for d in os.listdir(patient_path) if os.path.isdir(os.path.join(patient_path, d))]
        
        for modality_dir in modality_dirs:
            modality_path = os.path.join(patient_path, modality_dir)
            modality_id = modality_dir  # 使用文件夹名作为模态ID
            
            # 检查是否包含DICOM文件
            dicom_files = glob.glob(os.path.join(modality_path, '*.dcm'))
            if dicom_files:
                dicom_folders.append((modality_path, patient_id, modality_id))
    
    return dicom_folders

def process_single_dicom_folder(args):
    """
    处理单个DICOM文件夹的函数，用于多线程处理
    
    参数:
    args -- 元组 (dicom_path, patient_id, modality_id, output_dir, index)
    
    返回:
    元组 (index, success, patient_id, modality_id) 其中 success 为 True 表示成功
    """
    dicom_path, patient_id, modality_id, output_dir, index = args
    
    # 构建输出文件路径
    output_file = os.path.join(output_dir, f"case_{index:03d}_0000.nii.gz")
    
    # 转换DICOM序列为NIfTI
    success = convert_dicom_series_to_nifti(dicom_path, output_file)
    
    return index, success, patient_id, modality_id

def process_batch(batch_dir, output_dir, start_index, mapping_file, max_workers=None):
    """
    处理一个批次的数据
    
    参数:
    batch_dir -- 批次目录路径
    output_dir -- 输出目录
    start_index -- 起始索引
    mapping_file -- 映射文件对象
    max_workers -- 最大线程数，None表示自动决定
    
    返回:
    成功转换的个数, 下一个起始索引
    """
    # 查找该批次中所有DICOM文件夹
    dicom_folders = find_dicom_folders(batch_dir)
    
    if not dicom_folders:
        logger.warning(f"在批次 {batch_dir} 中未找到DICOM文件夹")
        return 0, start_index
    
    logger.info(f"在批次 {batch_dir} 中找到 {len(dicom_folders)} 个DICOM序列")
    
    # 成功计数
    success_count = 0
    
    # 准备多线程处理参数
    task_args = []
    for i, (dicom_path, patient_id, modality_id) in enumerate(dicom_folders):
        task_args.append((dicom_path, patient_id, modality_id, output_dir, start_index + i))
    
    # 使用线程池处理所有DICOM文件夹
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务并获取Future对象
        future_to_index = {executor.submit(process_single_dicom_folder, args): args[4] for args in task_args}
        
        # 使用tqdm显示进度
        with tqdm(total=len(dicom_folders), desc=f"处理批次 {os.path.basename(batch_dir)}") as pbar:
            # 处理完成的任务
            for future in tqdm(executor.map(lambda f: f.result(), future_to_index.keys()), total=len(future_to_index), leave=False):
                index, success, patient_id, modality_id = future
                
                if success:
                    # 记录映射关系
                    mapping_file.write(f"{patient_id}/{modality_id} -> case_{index:03d}_0000.nii.gz\n")
                    success_count += 1
                
                pbar.update(1)
    
    next_index = start_index + len(dicom_folders)
    return success_count, next_index

def process_all_batches(input_base_dir, output_dir, max_workers=None):
    """
    处理所有批次的数据
    
    参数:
    input_base_dir -- 输入基础目录，包含批次子目录
    output_dir -- 输出目录
    max_workers -- 每个批次的最大线程数，默认为None（自动设置）
    """
    start_time = time.time()
    
    # 确保输出目录存在
    ensure_dir(output_dir)
    
    # 打开映射文件
    mapping_file_path = os.path.join(output_dir, "mapping.txt")
    with open(mapping_file_path, 'w', encoding='utf-8') as mapping_file:
        # 写入标题
        mapping_file.write("原始路径 -> 重命名文件\n")
        mapping_file.write("-" * 50 + "\n")
        
        # 获取所有批次目录
        batch_dirs = []
        for batch_id in ["1"]:
        # for batch_id in ["1", "2", "3", "4"]:
            batch_path = os.path.join(input_base_dir, batch_id)
            print(batch_path)
            if os.path.isdir(batch_path):
                batch_dirs.append(batch_path)
        
        logger.info(f"找到 {len(batch_dirs)} 个批次目录")
        
        # 顺序处理每个批次
        total_success = 0
        next_index = 1  # 从1开始计数
        
        for batch_dir in batch_dirs:
            batch_name = os.path.basename(batch_dir)
            logger.info(f"开始处理批次 {batch_name}")
            
            success_count, next_index = process_batch(
                batch_dir, output_dir, next_index, mapping_file, max_workers=max_workers
            )
            
            total_success += success_count
            logger.info(f"批次 {batch_name} 处理完成，成功转换 {success_count} 个序列")
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # 打印统计信息
    logger.info(f"\n所有批次处理完成! 耗时: {elapsed_time:.2f}秒")
    logger.info(f"总共成功转换 {total_success} 个序列")
    logger.info(f"NIfTI文件已保存到: {output_dir}")
    logger.info(f"映射关系已保存到: {mapping_file_path}")

if __name__ == "__main__":
    # 设置输入和输出目录
    input_base_dir = r"D:\myData\ss"
    output_dir = r"D:\myData\data"
    
    # 设置并行处理的最大线程数，None表示自动决定（通常为CPU核心数）
    # 也可以手动指定，例如max_workers=8
    max_workers = None
    
    # 处理所有批次
    process_all_batches(input_base_dir, output_dir, max_workers=max_workers) 