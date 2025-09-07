import os

# 定义 yolo_data 文件夹路径
yolo_data_folder = r'C:\Users\Administrator\Desktop\dataprocess\yolodata'

# 列出 yolodata 文件夹中的所有 .txt 文件，并按字母顺序排序
yolo_data_files = sorted([f for f in os.listdir(yolo_data_folder) if f.endswith('.txt')])

# 检查文件数量是否正确
assert len(yolo_data_files) == 20, "应有20个标签文件"

# 定义重命名的函数
def rename_files(files, set_type, start_index):
    for idx, file_name in enumerate(files, start=start_index):
        new_file_name = f"{set_type}_img{idx:03d}.txt"
        src = os.path.join(yolo_data_folder, file_name)
        dst = os.path.join(yolo_data_folder, new_file_name)
        os.rename(src, dst)
        print(f"重命名: {file_name} -> {new_file_name}")

# 前15个文件重命名为训练集
train_files = yolo_data_files[:15]
rename_files(train_files, 'train', 1)

# 后5个文件重命名为验证集
val_files = yolo_data_files[15:]
rename_files(val_files, 'val', 1)

print("文件重命名完成。")
