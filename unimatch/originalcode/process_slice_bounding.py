import nrrd
import numpy as np
import os
from glob import glob
import SimpleITK as sitk
from scipy.ndimage import binary_dilation


def windows(image, center=40, width=350):
    window_min = center - 0.5 * width
    window_max = center + 0.5 * width
    return np.clip(image, window_min, window_max)


def save_image_and_label(image_data, label_data, image_filename, label_filename):
    nrrd.write(image_filename, image_data)
    nrrd.write(label_filename, label_data)
    print(f"Saved image and label data to {image_filename} and {label_filename}.")


def extend_bounding_box(min_x, max_x, min_y, max_y, image_shape, extension=4):
    """
      根据给定的包围框，将 x 和 y 方向分别扩展指定的范围。如果越界则抛出异常。
      """
    new_min_x = max(min_x - extension, 0)
    new_max_x = min(max_x + extension, image_shape[0] - 1)
    new_min_y = max(min_y - extension, 0)
    new_max_y = min(max_y + extension, image_shape[1] - 1)

    return new_min_x, new_max_x, new_min_y, new_max_y


def get_bounding_box(label_slice, lbl):
    label_coords = np.argwhere(label_slice == lbl)
    if label_coords.size == 0:
        return None
    min_x, min_y = label_coords.min(axis=0)
    max_x, max_y = label_coords.max(axis=0)
    return min_x, max_x, min_y, max_y


def process_slice(image_slice, label_slice, base_name, lbl, count, axis):
    min_x, max_x, min_y, max_y = get_bounding_box(label_slice, lbl)
    if min_x is None:
        return

    try:
        min_x, max_x, min_y, max_y = extend_bounding_box(min_x, max_x, min_y, max_y, image_slice.shape)
    except ValueError as e:
        print(f"Skipping slice due to invalid bounding box: {e}")
        return

    label_slice = binary_dilation(label_slice, iterations=2)
    cropped_image_slice = image_slice[min_x:max_x + 1, min_y:max_y + 1]
    cropped_label_slice = label_slice[min_x:max_x + 1, min_y:max_y + 1]
    cropped_label_slice = np.where(cropped_label_slice == 0, 0, 1)

    cropped_image_slice = windows(cropped_image_slice)

    # Generate file names based on axis and count
    axis_prefixes = ["x", "y", "z"]
    image_output_dir = output_dirs[0] if axis == "x" else output_dirs[2] if axis == "y" else output_dirs[4]
    label_output_dir = output_dirs[1] if axis == "x" else output_dirs[3] if axis == "y" else output_dirs[5]
    new_image_filename = os.path.join(image_output_dir, f"{axis}_{base_name}_{lbl}_slice{count}.nrrd")
    new_label_filename = os.path.join(label_output_dir, f"{axis}_{base_name}_{lbl}_slice{count}.seg.nrrd")

    save_image_and_label(cropped_image_slice, cropped_label_slice, new_image_filename, new_label_filename)


def process_image_label(image_filename, label_filename):
    image_data, image_header = nrrd.read(image_filename)
    label_data, label_header = nrrd.read(label_filename)

    unique_labels = np.unique(label_data)
    unique_labels = unique_labels[unique_labels != 0]  # Assuming 0 is background
    print(f"Unique labels found: {unique_labels}")

    image_base_name = os.path.splitext(os.path.basename(image_filename))[0]
    x, y, z = label_data.shape
    print(f"Image dimensions (x, y, z): {x}, {y}, {z}")

    for lbl in unique_labels:
        print(f"Processing label: {lbl}")
        count = 1
        # Process x-axis slices
        for x_slice in range(x):
            image_slice = image_data[x_slice, :, :]
            label_slice = label_data[x_slice, :, :]
            if np.any(label_slice == lbl):
                process_slice(image_slice, label_slice, image_base_name, lbl, count, "x")
                count += 1

        count = 1
        # Process y-axis slices
        for y_slice in range(y):
            image_slice = image_data[:, y_slice, :]
            label_slice = label_data[:, y_slice, :]
            if np.any(label_slice == lbl):
                process_slice(image_slice, label_slice, image_base_name, lbl, count, "y")
                count += 1

        count = 1
        # Process z-axis slices
        for z_slice in range(z):
            image_slice = image_data[:, :, z_slice]
            label_slice = label_data[:, :, z_slice]
            if np.any(label_slice == lbl):
                process_slice(image_slice, label_slice, image_base_name, lbl, count, "z")
                count += 1


def process_directory():
    image_files = glob(os.path.join(image_folder, "*.nrrd"))
    for image_file in image_files:
        lbl_file = image_file.replace(image_folder, label_folder).replace('.nrrd', '_1.seg.nrrd')
        process_image_label(image_file, lbl_file)


# Configuration
image_folder = r'C:\Users\Administrator\Desktop\medical\dataset\ours\image'
label_folder = r'C:\Users\Administrator\Desktop\medical\dataset\ours\label'

output_dirs = [
    r"C:\Users\Administrator\Desktop\dataprocess\unimatch\x_dilate_box_slice\image",
    r"C:\Users\Administrator\Desktop\dataprocess\unimatch\x_dilate_box_slice\label",
    r"C:\Users\Administrator\Desktop\dataprocess\unimatch\y_dilate_box_slice\image",
    r"C:\Users\Administrator\Desktop\dataprocess\unimatch\y_dilate_box_slice\label",
    r"C:\Users\Administrator\Desktop\dataprocess\unimatch\z_dilate_box_slice\image",
    r"C:\Users\Administrator\Desktop\dataprocess\unimatch\z_dilate_box_slice\label"
]

# Create output directories if they don't exist
for path in output_dirs:
    if not os.path.exists(path):
        os.makedirs(path)

# Run processing
process_directory()