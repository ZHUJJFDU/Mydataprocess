import os
import pydicom
import numpy as np
import nibabel as nib
from collections import defaultdict


def dicom_to_nii(dicom_folder, output_folder, sequence_id):
    # Read all dicom files in the directory
    dicom_files = [os.path.join(dicom_folder, f) for f in os.listdir(dicom_folder) if f.endswith('.dcm')]

    # Dictionary to store images per series
    series_dict = defaultdict(list)

    # Read each DICOM file and group them by series UID
    for dicom_file in dicom_files:
        dicom_data = pydicom.dcmread(dicom_file)
        series_uid = dicom_data.SeriesInstanceUID
        series_dict[series_uid].append(dicom_data)

    # Find the series with the most slices
    max_slices = 0
    selected_series = None
    for series_uid, dicom_data_list in series_dict.items():
        if len(dicom_data_list) > max_slices:
            max_slices = len(dicom_data_list)
            selected_series = dicom_data_list

    if selected_series is None:
        print(f"No DICOM series found in {dicom_folder}!")
        return None

    # Sort the selected series by InstanceNumber (slice position)
    selected_series.sort(key=lambda x: int(x.InstanceNumber))

    # Create the 3D image stack
    image_data = np.stack([dcm.pixel_array for dcm in selected_series], axis=-1)

    # Create a NIfTI object and save it
    nii_img = nib.Nifti1Image(image_data, np.eye(4))  # Identity matrix for orientation

    # Define the new file name with the sequence_id
    nii_filename = os.path.join(output_folder, f"ss_{sequence_id:03d}_0000.nii.gz")
    nib.save(nii_img, nii_filename)
    print(f"Saved NIfTI file: {nii_filename}")

    return nii_filename


def process_folders(base_folder, output_folder):
    # Create the output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Prepare the mapping list
    mapping = []

    # Iterate through all subdirectories (patients or studies) inside the base folder
    sequence_id = 1  # Start with sequence 1
    for folder_name in os.listdir(base_folder):
        folder_path = os.path.join(base_folder, folder_name)
        if os.path.isdir(folder_path):
            nii_filename = dicom_to_nii(folder_path, output_folder, sequence_id)
            if nii_filename:
                # Add to the mapping file
                mapping.append(f"{folder_name} -> {nii_filename}")
                sequence_id += 1

    # Save the mapping.txt file
    mapping_file = os.path.join(output_folder, "mapping.txt")
    with open(mapping_file, 'w') as f:
        for line in mapping:
            f.write(line + '\n')

    print(f"Mapping file saved as: {mapping_file}")


# Example usage:
base_folder = "D:/myData/ss/1"  # Folder containing subfolders with DICOM files
output_folder = "D:/myData/ss"  # Save output (NIfTI and mapping.txt) in this folder
process_folders(base_folder, output_folder)
