import os
import subprocess
import pandas as pd
import tempfile
import shutil

# --- Configuration for OpenFace (YOU MUST CONFIGURE THIS) ---
# IMPORTANT: Replace this with the actual path to your OpenFace installation
# For example: openface_path = "/home/user/OpenFace"
# The 'FeatureExtraction' executable should be found at {openface_path}/build/bin/FeatureExtraction
OPENFACE_PATH = "/Users/anca/Code/thesis-tata/OpenFace"

# --- Path to the image you want to process ---
# IMPORTANT: Replace this with the path to the image you want to test
IMAGE_TO_PROCESS = "/Users/anca/Code/thesis-tata/API/10_56_17_027710.png"

def extract_openface_features(input_image_path, openface_path="/root/OpenFace", verbose=True):
    # Create a temporary directory for OpenFace output
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = os.path.join(tmpdir, "openface_output")
        os.makedirs(output_dir, exist_ok=True)

        # Path to OpenFace FeatureExtraction executable
        feature_extraction_executable = os.path.join(openface_path, 'build/bin/FeatureExtraction')
        
        if not os.path.exists(feature_extraction_executable):
            raise FileNotFoundError(f"OpenFace FeatureExtraction not found at {feature_extraction_executable}. "
                                    f"Please ensure OpenFace is installed and openface_path is correct.")

        command = [
            feature_extraction_executable,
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
            
            # OpenFace creates a CSV file with the same name as the image in the output_dir
            img_name_without_ext = os.path.splitext(os.path.basename(input_image_path))[0]
            output_csv_path = os.path.join(output_dir, f"{img_name_without_ext}.csv")

            if os.path.exists(output_csv_path):
                df_features = pd.read_csv(output_csv_path)
                return df_features
            else:
                print(f"Warning: OpenFace did not produce CSV for {input_image_path}")
                return None

        except subprocess.CalledProcessError as e:
            print(f"OpenFace FeatureExtraction failed for {input_image_path}: {e}")
            if verbose:
                print("OpenFace Stdout:", e.stdout)
                print("OpenFace Stderr:", e.stderr)
            return None

if __name__ == '__main__':
    if not os.path.exists(IMAGE_TO_PROCESS):
        print(f"Error: Image not found at {IMAGE_TO_PROCESS}")
    else:
        print(f"Processing image: {IMAGE_TO_PROCESS}")
        features_df = extract_openface_features(IMAGE_TO_PROCESS, openface_path=OPENFACE_PATH)
        
        if features_df is not None:
            print("\n--- OpenFace Feature Extraction Successful ---")
            print(f"Number of features extracted: {features_df.shape[1]}")
            print("\nSample of extracted features (first 5 columns):")
            print(features_df.iloc[:, :5])
            
            # You can save the full feature set to a CSV for inspection if you like:
            # features_df.to_csv("single_image_features.csv", index=False)
            # print("\nFull feature set saved to single_image_features.csv")
        else:
            print("\n--- OpenFace Feature Extraction Failed ---")
