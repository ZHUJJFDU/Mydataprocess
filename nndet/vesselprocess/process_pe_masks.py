import os
import SimpleITK as sitk
import numpy as np
import glob
from tqdm import tqdm
import logging
import concurrent.futures
import time
import logging.handlers
import multiprocessing

# 为多进程设置安全的日志处理
def setup_logging():
    # 创建一个队列，用于从子进程传递日志记录到主进程
    log_queue = multiprocessing.Queue(-1)
    
    # 监听队列的处理器
    queue_handler = logging.handlers.QueueHandler(log_queue)
    
    # 根日志配置，所有进程中的日志先发送到队列
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(queue_handler)
    
    # 创建文件处理器，明确指定UTF-8编码
    file_handler = logging.FileHandler("process_pe_masks.log", encoding='utf-8')
    
    # 主进程中的日志监听器
    listener = logging.handlers.QueueListener(
        log_queue,
        file_handler,
        logging.StreamHandler()
    )
    listener.start()
    
    return listener

def process_pe_mask(pe_mask_path):
    """
    处理单个pe_mask.nii.gz文件：
    1. 提取标签值为1的动脉分割
    2. 提取所有血栓标签（不是0、1和最大值的标签）
    3. 合并动脉和血栓标签为artery_mask.nii.gz
    4. 单独保存血栓标签为penew_mask.nii.gz，保持不同血栓的不同标签
    """
    try:
        logger = logging.getLogger()
        # 读取PE掩码
        pe_mask = sitk.ReadImage(pe_mask_path)
        pe_mask_array = sitk.GetArrayFromImage(pe_mask)
        
        # 获取元数据
        origin = pe_mask.GetOrigin()
        spacing = pe_mask.GetSpacing()
        direction = pe_mask.GetDirection()
        
        # 找到最大标签值（静脉标签）
        max_label = int(np.max(pe_mask_array))
        logger.info(f"处理文件 {pe_mask_path}，最大标签值: {max_label}")
        
        # 创建动脉掩码（标签1 + 所有血栓标签）
        artery_mask_array = np.zeros_like(pe_mask_array)
        # 设置标签1的部分为1（纯动脉）
        artery_mask_array[pe_mask_array == 1] = 1
        
        # 设置所有血栓标签为1（标签值在2到max_label-1之间）
        thrombus_found = False
        for label in range(2, max_label):  # 注意这里不包括max_label
            mask = (pe_mask_array == label)
            if np.any(mask):
                thrombus_found = True
                artery_mask_array[mask] = 1
                logger.info(f"  - 发现标签值为 {label} 的血栓")
        
        if not thrombus_found:
            logger.warning(f"  - 警告: 未在 {pe_mask_path} 中找到任何血栓标签")
        
        # 创建血栓掩码（保留不同血栓的不同标签，但重新编号为1,2,3,4等）
        pe_new_mask_array = np.zeros_like(pe_mask_array)
        
        # 找出所有存在的血栓标签
        thrombus_labels = []
        for label in range(2, max_label):  # 不包括max_label
            if np.any(pe_mask_array == label):
                thrombus_labels.append(label)
        
        # 为每个血栓标签重新赋值
        for new_value, original_label in enumerate(thrombus_labels, 1):
            pe_new_mask_array[pe_mask_array == original_label] = new_value
            logger.info(f"  - 血栓标签 {original_label} 在新掩码中被赋值为 {new_value}")
        
        # 转换回SimpleITK图像
        artery_mask = sitk.GetImageFromArray(artery_mask_array)
        artery_mask.SetOrigin(origin)
        artery_mask.SetSpacing(spacing)
        artery_mask.SetDirection(direction)
        
        pe_new_mask = sitk.GetImageFromArray(pe_new_mask_array)
        pe_new_mask.SetOrigin(origin)
        pe_new_mask.SetSpacing(spacing)
        pe_new_mask.SetDirection(direction)
        
        # 保存新掩码
        folder_path = os.path.dirname(pe_mask_path)
        artery_mask_path = os.path.join(folder_path, "artery_mask.nii.gz")
        pe_new_mask_path = os.path.join(folder_path, "penew_mask.nii.gz")
        
        sitk.WriteImage(artery_mask, artery_mask_path)
        sitk.WriteImage(pe_new_mask, pe_new_mask_path)
        
        logger.info(f"  - 成功生成 {artery_mask_path} 和 {pe_new_mask_path}")
        return True, pe_mask_path
    except Exception as e:
        logging.getLogger().error(f"处理文件 {pe_mask_path} 时出错: {str(e)}")
        return False, pe_mask_path

def collect_files(base_dir):
    """
    收集所有需要处理的pe_mask.nii.gz文件路径
    """
    pe_mask_files = []
    
    # 获取所有一级文件夹（患者文件夹）
    patient_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    for patient_dir in patient_dirs:
        patient_path = os.path.join(base_dir, patient_dir)
        
        # 获取所有二级文件夹（CT文件夹）
        ct_dirs = [d for d in os.listdir(patient_path) if os.path.isdir(os.path.join(patient_path, d))]
        
        for ct_dir in ct_dirs:
            ct_path = os.path.join(patient_path, ct_dir)
            pe_mask_path = os.path.join(ct_path, "pe_mask.nii.gz")
            
            # 检查pe_mask.nii.gz是否存在
            if os.path.exists(pe_mask_path):
                pe_mask_files.append(pe_mask_path)
    
    return pe_mask_files

def init_worker():
    """为工作进程设置日志处理器"""
    # 禁用工作进程中的默认日志处理器
    logging.getLogger().handlers = []
    # 确保日志级别正确
    logging.getLogger().setLevel(logging.INFO)
    # 添加队列处理器
    queue_handler = logging.handlers.QueueHandler(multiprocessing.Queue(-1))
    logging.getLogger().addHandler(queue_handler)

def main():
    """
    主函数：使用多进程并行处理文件
    """
    # 设置多进程安全的日志系统
    listener = setup_logging()
    logger = logging.getLogger()
    
    try:
        start_time = time.time()
        
        # 使用当前目录作为基础目录，也可以更改为实际的根目录
        base_dir = r"D:\04"
        
        # 收集所有需要处理的文件
        pe_mask_files = collect_files(base_dir)
        total_files = len(pe_mask_files)
        
        logger.info(f"开始处理，共找到 {total_files} 个待处理文件")
        
        # 设置进程数，可以根据你的CPU核心数调整
        max_workers = min(os.cpu_count(), 16)  # 最多使用16个进程，或者CPU核心数（取较小值）
        logger.info(f"使用 {max_workers} 个进程进行并行处理")
        
        success_count = 0
        failure_count = 0
        
        # 使用进度条跟踪处理进度
        with tqdm(total=total_files, desc="处理文件") as pbar:
            # 使用多进程处理
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=max_workers,
                initializer=init_worker
            ) as executor:
                # 提交所有任务
                future_to_file = {executor.submit(process_pe_mask, file): file for file in pe_mask_files}
                
                # 处理结果
                for future in concurrent.futures.as_completed(future_to_file):
                    success, file_path = future.result()
                    if success:
                        success_count += 1
                    else:
                        failure_count += 1
                    
                    pbar.update(1)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        logger.info(f"处理完成。总共处理: {total_files} 个文件，成功: {success_count} 个，失败: {failure_count} 个")
        logger.info(f"总处理时间: {processing_time:.2f} 秒，平均每个文件: {processing_time/total_files:.2f} 秒")
    
    finally:
        # 确保日志监听器正确关闭
        listener.stop()

if __name__ == "__main__":
    main() 