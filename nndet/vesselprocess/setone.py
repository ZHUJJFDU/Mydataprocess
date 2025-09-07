import os
import nibabel as nib
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import argparse

def process_single_file(src_path, dst_path):
    """处理单个NIfTI文件：非零值设为1并保存"""
    try:
        # 加载NIfTI文件
        img = nib.load(src_path)
        data = img.get_fdata()
        affine = img.affine
        header = img.header.copy()
        
        # 处理数据：非零值设为1
        binary_data = np.where(data != 0, 1, 0).astype(np.int16)
        
        # 创建新的NIfTI图像
        new_img = nib.Nifti1Image(binary_data, affine, header)
        
        # 保持与原图相同的数据类型
        new_img.set_data_dtype(np.int16)
        
        # 保存到目标路径
        nib.save(new_img, dst_path)
        print(f"处理成功: {os.path.basename(src_path)}")
        return True
    except Exception as e:
        print(f"处理失败: {os.path.basename(src_path)} - {str(e)}")
        return False

def process_directory(src_dir, dst_dir, max_workers=4):
    """处理目录下的所有nii.gz文件（多线程）"""
    if not os.path.exists(src_dir):
        raise FileNotFoundError(f"源目录不存在: {src_dir}")
    
    os.makedirs(dst_dir, exist_ok=True)
    
    tasks = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for file in os.listdir(src_dir):
            if file.endswith('.nii.gz'):
                src_path = os.path.join(src_dir, file)
                dst_path = os.path.join(dst_dir, file)
                tasks.append(executor.submit(process_single_file, src_path, dst_path))
        
        # 等待所有任务完成
        results = [task.result() for task in tasks]
    
    success_count = sum(results)
    print(f"\n处理完成! 成功: {success_count}/{len(tasks)} 文件")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='NIfTI文件二值化处理器')
    parser.add_argument('--src_dir', type=str, required=True, help='包含.nii.gz文件的源目录')
    parser.add_argument('--dst_dir', type=str, required=True, help='保存处理后文件的目标目录')
    parser.add_argument('--workers', type=int, default=16, help='线程数量 (默认: 4)')
    args = parser.parse_args()

    print(f"源目录: {args.src_dir}")
    print(f"目标目录: {args.dst_dir}")
    print(f"使用线程数: {args.workers}\n")
    
    process_directory(args.src_dir, args.dst_dir, args.workers)