import os
import shutil
from concurrent.futures import ThreadPoolExecutor
import argparse

def copy_file(source_file, target_file):
    """复制文件到目标路径"""
    try:
        shutil.copy2(source_file, target_file)
        print(f"已复制: {os.path.basename(source_file)}")
        return True
    except Exception as e:
        print(f"复制失败: {os.path.basename(source_file)} - {str(e)}")
        return False

def copy_matching_files(reference_dir, search_dir, output_dir, max_workers=4):
    """
    查找并复制匹配的文件
    
    参数:
    reference_dir - 包含参考文件的目录
    search_dir - 需要搜索匹配文件的目录
    output_dir - 输出目录
    max_workers - 线程数
    """
    # 确保目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取参考文件列表
    reference_files = [f for f in os.listdir(reference_dir) if f.endswith('.nii.gz')]
    print(f"在参考目录中找到 {len(reference_files)} 个nii.gz文件")
    
    # 获取搜索目录中的所有文件
    search_files = {f for f in os.listdir(search_dir) if f.endswith('.nii.gz')}
    print(f"在搜索目录中找到 {len(search_files)} 个nii.gz文件")
    
    # 找出匹配的文件
    matching_files = [f for f in reference_files if f in search_files]
    print(f"找到 {len(matching_files)} 个匹配的文件")
    
    # 如果没有匹配文件则退出
    if not matching_files:
        print("没有找到匹配的文件!")
        return
    
    # 创建复制任务
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        tasks = []
        for filename in matching_files:
            src_path = os.path.join(search_dir, filename)
            dst_path = os.path.join(output_dir, filename)
            tasks.append(executor.submit(copy_file, src_path, dst_path))
        
        # 等待所有任务完成并统计结果
        results = [task.result() for task in tasks]
        success_count = sum(results)
        print(f"\n处理完成! 成功复制 {success_count}/{len(matching_files)} 个文件")

if __name__ == "__main__":
    # 配置路径
    REF_DIR = r"D:\myData\chaoyang\datasets\Task103_vesspe\raw_splitted\labelsTs"
    SEARCH_DIR = r"D:\myData\chaoyang\new\labelsetone"
    OUTPUT_DIR = r"D:\myData\chaoyang\datasets\Task103_vesspe\raw_splitted\labelsTs1"
    
    parser = argparse.ArgumentParser(description='复制匹配的nii.gz文件')
    parser.add_argument('--ref_dir', type=str, default=REF_DIR, help='参考文件目录')
    parser.add_argument('--search_dir', type=str, default=SEARCH_DIR, help='搜索文件目录')
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR, help='输出目录')
    parser.add_argument('--workers', type=int, default=4, help='线程数量 (默认: 4)')
    args = parser.parse_args()
    
    print("===== 文件匹配复制程序 =====")
    print(f"参考目录: {args.ref_dir}")
    print(f"搜索目录: {args.search_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"使用线程数: {args.workers}\n")
    
    copy_matching_files(args.ref_dir, args.search_dir, args.output_dir, args.workers)