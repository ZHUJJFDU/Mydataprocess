import os
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation

def calculate_recall(prediction, ground_truth):
    """
    计算预测结果中正确预测的正类占真实标注中正类的比例。
    参数：
        prediction (ndarray): 预测结果的二值掩膜。
        ground_truth (ndarray): 标签的二值掩膜。
    返回：
        float: Recall值。
    """
    # 将预测和标签转换为布尔类型
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    # 计算交集和真实标注的总数
    intersection = np.sum(prediction & ground_truth)
    total_true_positive = np.sum(ground_truth)

    # 避免除以零的情况
    if total_true_positive == 0:
        return 1.0  # 如果真实标注中没有正类，则Recall为1

    # 计算Recall
    return intersection / total_true_positive


def compute_total_recall(prediction_folder, ground_truth_folder):
    """
    计算两个文件夹中所有对应文件的总体Recall值，自动裁剪尺寸。
    参数：
        prediction_folder (str): 预测结果文件夹路径。
        ground_truth_folder (str): 标签文件夹路径。
    返回：
        float: 所有文件的总体Recall值。
    """
    # 获取文件名列表
    prediction_files = os.listdir(prediction_folder)
    ground_truth_files = os.listdir(ground_truth_folder)

    # 确保文件名一致
    # assert sorted(prediction_files) == sorted(ground_truth_files), "文件夹中的文件名不一致"

    total_recall = 0.0
    num_files = len(prediction_files)

    # 遍历所有文件并计算Recall值
    for file_name in prediction_files:
        # 加载预测结果和标签
        prediction_path = os.path.join(prediction_folder, file_name)
        ground_truth_path = os.path.join(ground_truth_folder, file_name)

        # 读取数据
        prediction_nii = nib.load(prediction_path)
        prediction_data = prediction_nii.get_fdata().astype(np.uint8)

        ground_truth_nii = nib.load(ground_truth_path)
        ground_truth_data = ground_truth_nii.get_fdata().astype(np.uint8)

        # 检查并调整维度
        if prediction_data.shape != ground_truth_data.shape:
            print(
                f"Warning: 文件 {file_name} 的维度不一致。预测：{prediction_data.shape} vs 标签：{ground_truth_data.shape}")
            # 裁剪预测结果的维度到标签的大小
            prediction_data = prediction_data[
                              0:ground_truth_data.shape[0],
                              0:ground_truth_data.shape[1],
                              0:ground_truth_data.shape[2]
                              ]
            print(f"Dimension after cropping: {prediction_data.shape}")

        # 确保数据维度一致
        assert prediction_data.shape == ground_truth_data.shape, \
            f"文件 {file_name} 的数据维度不一致。预测：{prediction_data.shape} vs 标签：{ground_truth_data.shape}"

        prediction_data = binary_dilation(prediction_data, iterations=3).astype(np.uint8)

        # 计算Recall值
        current_recall = calculate_recall(prediction_data, ground_truth_data)
        total_recall += current_recall

        print(f"File: {file_name} | Recall: {current_recall:.4f}")

    # 计算总体Recall值的平均值
    average_recall = total_recall / num_files
    return average_recall


# 设置文件夹路径
prediction_folder = r"C:\Users\Administrator\Desktop\2\v001"  # 替换为你的预测结果文件夹路径
ground_truth_folder = r"D:\myData\chaoyang\new\label"  # 替换为你的标签文件夹路径


average_recall = compute_total_recall(prediction_folder, ground_truth_folder)

print(f"健全率: {average_recall:.4f}")