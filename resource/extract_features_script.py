import os
import subprocess
from glob import glob
import matplotlib.pyplot as plt
import cv2
import numpy as np
import json
import pandas as pd
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from tqdm import tqdm
import shutil
from os.path import exists, join, basename, splitext

# --- OpenFace and dlib related functions from the notebook ---

# This function is from the notebook, it's a helper for dlib face detection
def dlib_face_detector(image_path, detector):
    # This function would typically use dlib.get_frontal_face_detector()
    # and then process the image. For a direct script, you'd need dlib installed.
    # As this is a helper for the notebook's specific setup, 
    # we'll assume OpenFace's FeatureExtraction handles detection internally.
    pass # Placeholder, as OpenFace's FeatureExtraction handles detection

# This function executes OpenFace's FeatureExtraction.py
def extract_openface_features(input_image_path, output_dir, openface_path="/root/OpenFace", verbose=False):
    # Ensure OpenFace's FeatureExtraction.py is accessible
    feature_extraction_script = os.path.join(openface_path, 'build/bin/FeatureExtraction')
    
    if not os.path.exists(feature_extraction_script):
        raise FileNotFoundError(f"OpenFace FeatureExtraction not found at {feature_extraction_script}. "
                                f"Please ensure OpenFace is installed and openface_path is correct.")

    command = [
        feature_extraction_script,
        '-f', input_image_path,
        '-out_dir', output_dir,
        '-q', # Suppress verbose output
        '-2dhp', '-3dhp', '-pdmparams', '-au', '-gaze', # Extract all relevant features
        '-simalign', # Align faces
        '-nobadframe', # Skip frames where face is not detected
    ]
    
    if verbose:
        print(f"Running OpenFace command: {' '.join(command)}")

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        if verbose:
            print("OpenFace Stdout:", result.stdout)
            print("OpenFace Stderr:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"OpenFace FeatureExtraction failed for {input_image_path}: {e}")
        if verbose:
            print("OpenFace Stdout:", e.stdout)
            print("OpenFace Stderr:", e.stderr)
        return False

# This function processes a subject's images and extracts features
def process_subject_openface(subject_path, output_base_dir, openface_path="/root/OpenFace", verbose=False):
    subject_id = basename(subject_path)
    image_dir = join(subject_path, 'images')
    output_subject_features_dir = join(output_base_dir, subject_id)
    os.makedirs(output_subject_features_dir, exist_ok=True)

    image_files = sorted(glob(join(image_dir, '*.png')))
    
    all_features_df = pd.DataFrame()
    
    for img_path in tqdm(image_files, desc=f"Processing {subject_id}"):
        img_filename = basename(img_path)
        img_name_without_ext = splitext(img_filename)[0]
        
        # Create a temporary directory for OpenFace output for this image
        temp_output_dir = join(output_subject_features_dir, "temp_openface_output")
        os.makedirs(temp_output_dir, exist_ok=True)

        success = extract_openface_features(img_path, temp_output_dir, openface_path, verbose)
        
        if success:
            # OpenFace creates a CSV file with the same name as the image in the output_dir
            output_csv_path = join(temp_output_dir, f"{img_name_without_ext}.csv")
            if exists(output_csv_path):
                df_frame = pd.read_csv(output_csv_path)
                # Add original image filename for reference
                df_frame['image_filename'] = img_filename
                all_features_df = pd.concat([all_features_df, df_frame], ignore_index=True)
            else:
                if verbose: print(f"Warning: OpenFace did not produce CSV for {img_path}")
        
        # Clean up temporary output directory
        if exists(temp_output_dir): shutil.rmtree(temp_output_dir)

    if not all_features_df.empty:
        final_output_csv = join(output_base_dir, f"{subject_id}.csv")
        all_features_df.to_csv(final_output_csv, index=False)
        print(f"Successfully extracted and saved features for {subject_id} to {final_output_csv}")
        return {"subject_id": subject_id, "status": "success", "num_images": len(image_files), "num_features_extracted": len(all_features_df)}
    else:
        print(f"No features extracted for {subject_id}.")
        return {"subject_id": subject_id, "status": "no_features", "num_images": len(image_files), "num_features_extracted": 0}

# --- Main execution block (example usage) ---
if __name__ == '__main__':
    # IMPORTANT: You need to set the correct paths for your environment
    # input_base should point to the directory containing subject folders with 'images' subdirectories
    # output_base should be where you want to save the extracted feature CSVs
    # openface_path should point to the root directory of your OpenFace installation

    # Example usage (uncomment and modify for your needs):
    # input_base_path = "/path/to/your/dipseer_dataset/group_1"
    # output_features_base_path = "/path/to/save/extracted_features"
    # openface_installation_path = "/path/to/your/OpenFace"

    # os.makedirs(output_features_base_path, exist_ok=True)

    # # Example: Process a single subject
    # single_subject_dir = os.path.join(input_base_path, "subject_01") # e.g., /path/to/your/dipseer_dataset/group_1/subject_01
    # if os.path.exists(single_subject_dir):
    #     print(f"Processing single subject: {single_subject_dir}")
    #     result = process_subject_openface(single_subject_dir, output_features_base_path, openface_path=openface_installation_path, verbose=True)
    #     print(result)
    # else:
    #     print(f"Subject directory not found: {single_subject_dir}")

    print("Script extracted. Please modify the __main__ block and set paths correctly to run.")
    print("Remember to install OpenFace and its dependencies first.")