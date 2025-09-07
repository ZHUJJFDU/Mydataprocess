# 医学影像数据处理框架

这个项目提供了一套完整的医学影像数据处理工具链，专注于肺栓塞(PE)检测、血管分析和半监督学习。项目包含多个模块，用于数据预处理、标签生成、数据集创建、模型训练准备以及不同深度学习框架的数据适配。

## 项目结构

```
dataprocess/
├── nndet/              # 肺栓塞检测与血管分析模块
│   ├── vesselprocess/  # 血管和血栓处理相关代码
│   ├── processcode/    # 通用数据处理代码
│   ├── originalcode/   # 原始参考代码和Jupyter notebooks
│   ├── dividecode/     # 数据分割相关代码
│   ├── raw_data/       # 原始NRRD格式数据
│   ├── seg_data/       # 分割标签数据
│   └── final_data/     # 处理后的最终数据
├── unimatch/           # UniMatch半监督学习数据处理模块
│   ├── processcode/    # 切片处理和数据转换代码
│   ├── originalcode/   # 原始处理脚本
│   ├── dilate_box/     # 膨胀边界框数据
│   ├── x_dilate_box_slice/  # X轴切片数据
│   ├── y_dilate_box_slice/  # Y轴切片数据
│   └── z_dilate_box_slice/  # Z轴切片数据
├── semi/               # 半监督学习数据集处理模块
│   ├── check_labels.py      # 标签检查工具
│   ├── create_dataset_task104.py  # Task104数据集创建
│   └── process_dataset.py   # 数据集处理工具
├── nnunet/             # nnU-Net框架数据处理模块
│   ├── zhongxin_dicom_processor.py  # 中信医院DICOM处理
│   └── README_zhongxin.md          # 中信数据处理说明
└── 1.py                # 主处理脚本
```

## 主要功能模块

### 1. nndet模块 - 肺栓塞检测与血管分析

#### 1.1 DICOM转换工具 (`processcode/dicom_to_nifti.py`)
- 将DICOM格式的医学影像转换为NIfTI (.nii.gz) 格式
- 支持单个患者数据转换和批量多目录转换
- 多线程并行处理，提高转换效率

#### 1.2 数据采集和预处理
- **process_pe_masks.py**: 处理肺栓塞掩码图像，提取动脉和血栓区域
- **collect_processed_data.py**: 收集处理后的数据，并组织到标准化目录结构中
- **1multithread_process_code.py**: NRRD到NIfTI格式转换，应用窗宽窗位调整

#### 1.3 血栓边界框处理 (`vesselprocess/thrombus_bbox_processor.py`)

- 将像素级别的血栓标签转换为边界框表示
- 生成对应的JSON文件记录标签信息
- 使用多线程加速处理过程

#### 1.4 标签修复工具 (`vesselprocess/fix_label_continuity.py`)
- 检查标签值连续性并修复不连续标签
- 重新生成与修复后标签对应的JSON文件
- 提供详细的修复报告

#### 1.5 数据集创建工具 (`vesselprocess/create_task103_dataset.py`)
- 创建符合医学影像分析标准的数据集结构
- 自动划分训练集和测试集
- 控制数据集大小和样本比例
- 生成描述性JSON文件

### 2. unimatch模块 - UniMatch半监督学习数据处理

#### 2.1 3D切片处理 (`processcode/1multithread_process_slice_bounding.py`)
- 从3D NIfTI数据中提取2D切片
- 支持X、Y、Z三个轴向的切片提取
- 应用膨胀操作扩展边界框区域
- 窗宽窗位调整优化图像对比度

#### 2.2 数据分布和组织 (`processcode/2distrubute.py`)
- 根据标签大小将切片数据分配到不同组别
- 支持5个不同尺寸范围的数据分组
- 生成统计信息文件记录数据分布

#### 2.3 格式转换 (`processcode/3nrrd_to_h5.py`)
- 将NRRD格式切片数据转换为HDF5格式
- 优化存储效率和读取速度
- 支持批量并行处理

#### 2.4 完整处理流程 (`processcode/6complete_pipeline.py`)
- 集成完整的数据处理管道
- 从NIfTI数据到最终训练数据的一站式处理
- 自动创建训练和验证数据集划分

#### 2.5 数据质量检查 (`processcode/check_slice_sizes.py`)
- 分析切片数据的尺寸分布
- 生成详细的统计报告
- 建议合适的尺寸阈值

### 3. semi模块 - 半监督学习数据集处理

#### 3.1 标签检查工具 (`check_labels.py`)
- 检查标签文件的完整性和一致性
- 统计标签值分布和非零像素比例
- 生成详细的检查报告

#### 3.2 Task104数据集创建 (`create_dataset_task104.py`)
- 创建符合nnU-Net Task104标准的数据集
- 自动划分训练集和测试集
- 支持多标签处理（血管和血栓）
- 生成标准的数据集描述文件

#### 3.3 数据集处理工具 (`process_dataset.py`)
- 批量处理和转换数据集格式
- 多线程并行处理提高效率
- 支持自定义处理参数

### 4. nnunet模块 - nnU-Net框架数据处理

#### 4.1 中信医院DICOM处理器 (`zhongxin_dicom_processor.py`)
- 专门处理中信医院特定目录结构的DICOM数据
- 自动识别并选择最完整的DICOM序列
- 批量转换为连续编号的NIfTI格式
- 生成详细的映射关系文件
- 支持多线程并行处理提高效率

详细说明请参考：[中信医院DICOM数据处理说明](nnunet/README_zhongxin.md)

## 数据处理流程

### 流程一: nndet模块 - 肺栓塞检测数据处理

#### 从DICOM数据开始
1. **DICOM数据转换**
   ```bash
   python nndet/processcode/dicom_to_nifti.py
   ```
   - 将DICOM格式数据转换为NIfTI格式

#### 从NRRD数据开始
1. **原始数据准备**
   - 将原始NRRD格式CT图像放入`nndet/raw_data/`目录
   - 将分割标签放入`nndet/seg_data/`目录

2. **格式转换**
   ```bash
   python nndet/processcode/1multithread_process_code.py
   ```
   - 将NRRD格式转换为NIfTI格式，应用窗宽窗位调整

3. **肺栓塞掩码处理**
   ```bash
   python nndet/vesselprocess/process_pe_masks.py
   ```
   - 处理肺栓塞掩码，提取动脉和血栓标签

4. **数据收集和整理**
   ```bash
   python nndet/vesselprocess/collect_processed_data.py
   ```
   - 收集和整理处理后的数据到指定目录

5. **血栓包围盒生成**
   ```bash
   python nndet/vesselprocess/thrombus_bbox_processor.py
   ```
   - 为血栓标签创建包围盒表示

6. **标签连续性修复**
   ```bash
   python nndet/vesselprocess/fix_label_continuity.py
   ```
   - 检查并修复不连续的标签值

7. **数据集创建**
   ```bash
   python nndet/vesselprocess/create_task103_dataset.py
   ```
   - 创建标准化的数据集结构供模型训练使用

### 流程二: unimatch模块 - 半监督学习数据处理

1. **3D切片提取**
   ```bash
   python unimatch/processcode/1multithread_process_slice_bounding.py
   ```
   - 从3D NIfTI数据提取2D切片，支持X/Y/Z三个轴向

2. **数据分布和组织**
   ```bash
   python unimatch/processcode/2distrubute.py
   ```
   - 根据标签大小将数据分配到不同组别

3. **格式转换**
   ```bash
   python unimatch/processcode/3nrrd_to_h5.py
   ```
   - 将NRRD格式转换为HDF5格式

4. **完整处理流程**
   ```bash
   python unimatch/processcode/6complete_pipeline.py
   ```
   - 一站式处理从NIfTI到训练数据

### 流程三: semi模块 - 半监督学习数据集

1. **标签检查**
   ```bash
   python semi/check_labels.py
   ```
   - 检查标签文件完整性和一致性

2. **数据集创建**
   ```bash
   python semi/create_dataset_task104.py
   ```
   - 创建Task104标准数据集

3. **数据集处理**
   ```bash
   python semi/process_dataset.py
   ```
   - 批量处理和转换数据集格式

### 流程四: nnunet模块 - 中信医院数据处理

1. **DICOM批量转换**
   ```bash
   python nnunet/zhongxin_dicom_processor.py
   ```
   - 处理中信医院特定目录结构的DICOM数据

## 技术特点

- **多线程/多进程处理**: 所有主要处理脚本都采用并行设计，大幅提高处理效率
- **模块化设计**: 不同功能模块独立，便于维护和扩展
- **多格式支持**: 支持DICOM、NRRD、NIfTI、HDF5等多种医学影像格式
- **健壮性**: 包含全面的错误处理和日志记录，确保数据处理过程稳定可靠
- **灵活配置**: 允许通过参数调整处理行为，适应不同的数据集和需求
- **可视化反馈**: 使用进度条和详细日志提供实时处理状态反馈
- **标准化输出**: 生成符合各种深度学习框架要求的标准数据集格式

## 依赖库

### 核心依赖
- **numpy**: 数值计算和数组操作
- **nibabel**: NIfTI格式文件读写
- **SimpleITK**: DICOM文件处理和医学影像操作
- **nrrd**: NRRD格式文件读写
- **h5py**: HDF5格式文件操作
- **tqdm**: 进度条显示
- **concurrent.futures**: 多线程/多进程处理

### 图像处理
- **scipy**: 科学计算和图像处理
- **opencv-python**: 图像处理操作

### 数据分析
- **pandas**: 数据分析和统计
- **matplotlib**: 数据可视化（可选）

### 安装命令
```bash
pip install numpy nibabel SimpleITK nrrd h5py tqdm scipy opencv-python pandas
```

## 注意事项

1. **存储空间**: 确保有足够的磁盘空间用于处理和存储医学影像数据，建议至少预留原始数据大小的3-5倍空间
2. **系统环境**: 所有脚本都是为Windows环境设计的，路径使用Windows格式
3. **内存需求**: 处理大型医学影像可能需要较大的内存资源，建议至少16GB RAM
4. **数据备份**: 为避免数据丢失，建议在处理前备份原始数据
5. **路径配置**: 使用前请根据实际情况修改脚本中的输入输出路径
6. **并行处理**: 可根据CPU核心数调整多线程/多进程参数以优化性能
7. **格式兼容**: 确保输入数据格式正确，遵循相应的命名规范

## 许可证

本项目采用MIT许可证，详情请参见LICENSE文件。

## 贡献

欢迎提交Issue和Pull Request来改进这个项目。

## 联系方式

如有问题或建议，请通过GitHub Issues联系。