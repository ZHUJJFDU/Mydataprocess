import numpy as np
import SimpleITK as sitk
import os

folder_path = r'C:\Users\Administrator\Desktop\dataprocess\seg_data'

files = os.listdir(folder_path)

for file_name in files:
    if not file_name[-9:] == '.seg.nrrd':
        continue
    print(file_name)

    file_path = folder_path + '\\' + file_name
    data = sitk.ReadImage(file_path)
    data_arr = sitk.GetArrayFromImage(data).astype(np.uint32)
    z, x, y = data_arr.shape
    print(data_arr.shape) # 读取3d图像文件的总的，zxy边长
    print(np.unique(data_arr))

    # number=len(np.unique(data_arr))-1
    # print(number)
    label = np.unique(data_arr)[1:]
    print(label)
    boxes = {}
    for i in label:
        boxes[i] = {}
        boxes[i]['x_min'] = 10000
        boxes[i]['x_max'] = -1
        boxes[i]['y_min'] = 10000
        boxes[i]['y_max'] = -1
        boxes[i]['z_min'] = 10000
        boxes[i]['z_max'] = -1
    # print(boxes)

    for k in range(z):
        # print(k,end=' ')
        for j in range(y):
            for i in range(x):
                if data_arr[k][j][i] in label:
                    a = data_arr[k][j][i]
                    if i < boxes[a]['x_min']:
                        boxes[a]['x_min'] = i
                    if i > boxes[a]['x_max']:
                        boxes[a]['x_max'] = i
                    if j < boxes[a]['y_min']:
                        boxes[a]['y_min'] = j
                    if j > boxes[a]['y_max']:
                        boxes[a]['y_max'] = j
                    if k < boxes[a]['z_min']:
                        boxes[a]['z_min'] = k
                    if k > boxes[a]['z_max']:
                        boxes[a]['z_max'] = k
    print()
    print(boxes)

    save_path = r'C:\Users\Administrator\Desktop\dataprocess\tmp_data' + '\\' + file_name[:-9] + '.nrrd.txt'
    with open(save_path, 'w') as f:
        for value in boxes.values():
            f.write(str(value))
            f.write('\n')



