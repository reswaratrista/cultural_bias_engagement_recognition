import os
import subprocess
import tempfile
from typing import List

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from sklearn.preprocessing import MinMaxScaler

from models import AttentionLayer, create_conv_lstm_model, create_ensemble_model


# --- Helper function for flattening dictionaries (from previous steps) ---
def flatten_dict(d, parent_key="", sep="_"):
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        elif isinstance(v, list):
            if all(isinstance(x, (int, float)) for x in v):
                for i, item in enumerate(v):
                    items.append((f"{new_key}_{i}", item))
            else:
                items.append((new_key, str(v)))  # Fallback for complex lists
        else:
            items.append((new_key, v))
    return dict(items)


app = FastAPI()

# --- Load Models ---
model_dipseer = tf.keras.models.load_model(
    "./models/DIPSEER_ConvBiLSTM_weight.keras",
    custom_objects={"AttentionLayer": AttentionLayer},
)
model_daisee = tf.keras.models.load_model(
    "./models/DaiSEE_ConvLSTM_weight.keras",
    custom_objects={"AttentionLayer": AttentionLayer},
)
ensemble_model = create_ensemble_model(model_dipseer, model_daisee)

scaler = MinMaxScaler()

# --- Configuration for OpenFace (YOU MUST CONFIGURE THIS) ---
OPENFACE_PATH = "/Users/trista/cultural_bias_engagement_recognition/OpenFace"


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)

    # Define columns to exclude based on the notebook
    exclude_cols = [
        "frame",
        "face_id",
        "timestamp",
        "confidence",
        "success",
        "subject",
        "image",
        "group",
        "person_id",
        "clip_id",
        "aggregated_attention",
        "subject_id",
        "unique_subject",
        "attention_1",
        "attention_2",
        "attention_3",
        "attention_4",
        "attention_self",
    ]

    # Drop excluded columns
    try:
        df_features = df.drop(columns=exclude_cols, errors="ignore")
    except KeyError as e:
        raise HTTPException(
            status_code=400, detail=f"Missing columns in input file: {e}"
        )

    # Verify the number of features matches the model's expected input
    expected_features_count = 709
    if df_features.shape[1] != expected_features_count:
        raise HTTPException(
            status_code=400,
            detail=f"Input file has {df_features.shape[1]} features, but the model expects {expected_features_count}. Please ensure the correct feature columns are provided.",
        )

    # Preprocessing steps
    scaled_data = scaler.fit_transform(df_features)

    # Reshape data
    num_samples = scaled_data.shape[0] // 10
    if scaled_data.shape[0] % 10 != 0:
        scaled_data = scaled_data[: -(scaled_data.shape[0] % 10)]
        num_samples = scaled_data.shape[0] // 10

    np_array = scaled_data.reshape(num_samples, 10, expected_features_count)
    prediction = model_dipseer.predict(np_array)
    predicted_classes = np.argmax(prediction, axis=1)
    return {"prediction": predicted_classes.tolist()}


@app.post("/predict_image/")
async def predict_image(file: UploadFile = File(...)):
    with tempfile.TemporaryDirectory() as tmpdir:
        input_image_path = os.path.join(tmpdir, file.filename)
        output_openface_dir = os.path.join(tmpdir, "openface_output")
        os.makedirs(output_openface_dir, exist_ok=True)

        contents = await file.read()
        with open(input_image_path, "wb") as f:
            f.write(contents)

        feature_extraction_executable = os.path.join(
            OPENFACE_PATH, "build/bin/FeatureExtraction"
        )

        if not os.path.exists(feature_extraction_executable):
            raise HTTPException(
                status_code=500,
                detail=f"OpenFace FeatureExtraction not found at {feature_extraction_executable}.",
            )

        command = [
            feature_extraction_executable,
            "-f",
            input_image_path,
            "-out_dir",
            output_openface_dir,
            "-q",
            "-2dhp",
            "-3dhp",
            "-pdmparams",
            "-au",
            "-gaze",
            "-simalign",
            "-nobadframe",
        ]

        try:
            subprocess.run(command, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            raise HTTPException(
                status_code=500, detail=f"OpenFace FeatureExtraction failed: {e.stderr}"
            )

        img_name_without_ext = os.path.splitext(file.filename)[0]
        output_csv_path = os.path.join(
            output_openface_dir, f"{img_name_without_ext}.csv"
        )

        if not os.path.exists(output_csv_path):
            raise HTTPException(
                status_code=400, detail="OpenFace did not produce feature CSV."
            )

        df_features = pd.read_csv(output_csv_path)

        expected_features_count = 709
        try:
            sample_df = pd.read_csv(
                "./dipseer-features/dipseer_features_v02/dipseer_group_1_features_v02/subject_01.csv",
                nrows=1,
            )
            exclude_cols_from_sample = [
                "frame",
                "face_id",
                "timestamp",
                "confidence",
                "success",
                "subject",
                "image",
                "group",
                "person_id",
                "clip_id",
                "aggregated_attention",
                "subject_id",
                "unique_subject",
                "attention_1",
                "attention_2",
                "attention_3",
                "attention_4",
                "attention_self",
            ]
            expected_709_columns = [
                col for col in sample_df.columns if col not in exclude_cols_from_sample
            ]
            if len(expected_709_columns) != expected_features_count:
                raise ValueError(
                    f"Mismatch in expected feature count from sample CSV: {len(expected_709_columns)} vs {expected_features_count}"
                )
            df_processed = df_features.reindex(
                columns=expected_709_columns, fill_value=0
            )
        except Exception as e:
            print(
                f"Warning: Could not load exact column names from sample CSV. Using numeric columns as fallback. Error: {e}"
            )
            df_processed = df_features.select_dtypes(include=np.number)
            if df_processed.shape[1] != expected_features_count:
                raise HTTPException(
                    status_code=400,
                    detail=f"OpenFace extracted {df_processed.shape[1]} numeric features, but model expects {expected_features_count}.",
                )

        scaled_data = scaler.fit_transform(df_processed)
        np_array = np.tile(scaled_data, (1, 10, 1)).reshape(
            1, 10, expected_features_count
        )

        prediction = model_dipseer.predict(np_array)
        predicted_class = np.argmax(prediction, axis=1)
        return {"prediction": predicted_class.tolist()}


@app.post("/predict_video/")
async def predict_video(file: UploadFile = File(...)):
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, file.filename)
        contents = await file.read()
        with open(video_path, "wb") as f:
            f.write(contents)

        # Extract frames from video
        frames_dir = os.path.join(tmpdir, "frames")
        os.makedirs(frames_dir, exist_ok=True)

        # Execute ffmpeg command
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-i",
                    video_path,
                    os.path.join(frames_dir, "frame_%04d.png"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise HTTPException(
                status_code=500, detail=f"Frame extraction failed: {e.stderr}"
            )

        # Get list of extracted frames
        frame_files = sorted(os.listdir(frames_dir))
        if not frame_files:
            raise HTTPException(
                status_code=400, detail="No frames extracted from video."
            )

        all_features_df = pd.DataFrame()

        feature_extraction_executable = os.path.join(
            OPENFACE_PATH, "build/bin/FeatureExtraction"
        )

        if not os.path.exists(feature_extraction_executable):
            raise HTTPException(
                status_code=500,
                detail=f"OpenFace FeatureExtraction not found at {feature_extraction_executable}.",
            )

        for frame_filename in frame_files:
            input_image_path = os.path.join(frames_dir, frame_filename)
            output_openface_dir = os.path.join(tmpdir, "openface_output")
            os.makedirs(output_openface_dir, exist_ok=True)

            command = [
                feature_extraction_executable,
                "-f",
                input_image_path,
                "-out_dir",
                output_openface_dir,
                "-q",
                "-2dhp",
                "-3dhp",
                "-pdmparams",
                "-au",
                "-gaze",
                "-simalign",
                "-nobadframe",
            ]

            try:
                subprocess.run(command, capture_output=True, text=True, check=True)
            except subprocess.CalledProcessError:
                # Continue if OpenFace fails on a frame
                continue

            img_name_without_ext = os.path.splitext(frame_filename)[0]
            output_csv_path = os.path.join(
                output_openface_dir, f"{img_name_without_ext}.csv"
            )

            if os.path.exists(output_csv_path):
                df_frame = pd.read_csv(output_csv_path)
                all_features_df = pd.concat(
                    [all_features_df, df_frame], ignore_index=True
                )

        if all_features_df.empty:
            raise HTTPException(
                status_code=400,
                detail="OpenFace could not extract features from any frame.",
            )

        # Preprocess features
        exclude_cols = [
            "frame",
            "face_id",
            "timestamp",
            "confidence",
            "success",
        ]
        df_features = all_features_df.drop(columns=exclude_cols, errors="ignore")

        expected_features_count = 709

        # Align columns with the expected 709 features
        try:
            sample_df = pd.read_csv(
                "./dipseer-features/dipseer_features_v02/dipseer_group_1_features_v02/subject_01.csv",
                nrows=1,
            )
            exclude_cols_from_sample = [
                "frame",
                "face_id",
                "timestamp",
                "confidence",
                "success",
                "subject",
                "image",
                "group",
                "person_id",
                "clip_id",
                "aggregated_attention",
                "subject_id",
                "unique_subject",
                "attention_1",
                "attention_2",
                "attention_3",
                "attention_4",
                "attention_self",
            ]
            expected_709_columns = [
                col for col in sample_df.columns if col not in exclude_cols_from_sample
            ]
            if len(expected_709_columns) != expected_features_count:
                raise ValueError(
                    f"Mismatch in expected feature count from sample CSV: {len(expected_709_columns)} vs {expected_features_count}"
                )
            df_processed = df_features.reindex(
                columns=expected_709_columns, fill_value=0
            )
        except Exception as e:
            df_processed = df_features.select_dtypes(include=np.number)

        if df_processed.shape[1] != expected_features_count:
            # Pad with zeros if less than 709
            if df_processed.shape[1] < expected_features_count:
                num_missing_cols = expected_features_count - df_processed.shape[1]
                for i in range(num_missing_cols):
                    df_processed[f"padding_col_{i}"] = 0
            # Truncate if more than 709
            else:
                df_processed = df_processed.iloc[:, :expected_features_count]

        scaled_data = scaler.fit_transform(df_processed)

        # Reshape data
        num_samples = scaled_data.shape[0] // 10
        if num_samples == 0:
            raise HTTPException(
                status_code=400,
                detail="Not enough frames with detected faces to form a prediction sequence.",
            )

        if scaled_data.shape[0] % 10 != 0:
            scaled_data = scaled_data[: -(scaled_data.shape[0] % 10)]
            num_samples = scaled_data.shape[0] // 10

        np_array = scaled_data.reshape(num_samples, 10, expected_features_count)
        prediction = model_dipseer.predict(np_array)
        predicted_classes = np.argmax(prediction, axis=1)
        return {"prediction": predicted_classes.tolist()}


@app.post("/predict_video_ensemble/")
async def predict_video_ensemble(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded or filename missing.")

    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, file.filename)
        contents = await file.read()
        with open(video_path, "wb") as f:
            f.write(contents)

        # 1. Extract frames
        frames_dir = os.path.join(tmpdir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-i",
                    video_path,
                    os.path.join(frames_dir, "frame_%04d.png"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise HTTPException(
                status_code=500, detail=f"Frame extraction failed: {e.stderr}"
            )

        # 2. Run OpenFace on all frames
        frame_files = sorted(os.listdir(frames_dir))
        if not frame_files:
            raise HTTPException(
                status_code=400, detail="No frames were extracted from the video."
            )

        all_features_df = pd.DataFrame()
        feature_extraction_executable = os.path.join(
            OPENFACE_PATH, "build/bin/FeatureExtraction"
        )
        if not os.path.exists(feature_extraction_executable):
            raise HTTPException(
                status_code=500, detail="OpenFace executable not found."
            )

        for frame_filename in frame_files:
            input_image_path = os.path.join(frames_dir, frame_filename)
            output_openface_dir = os.path.join(tmpdir, "openface_output")
            os.makedirs(output_openface_dir, exist_ok=True)

            command = [
                feature_extraction_executable,
                "-f",
                input_image_path,
                "-out_dir",
                output_openface_dir,
                "-q",
                "-2dhp",
                "-3dhp",
                "-pdmparams",
                "-au",
                "-gaze",
                "-simalign",
                "-nobadframe",
            ]
            try:
                subprocess.run(command, capture_output=True, text=True, check=True)
            except subprocess.CalledProcessError:
                continue

            output_csv_path = os.path.join(
                output_openface_dir, f"{os.path.splitext(frame_filename)[0]}.csv"
            )
            if os.path.exists(output_csv_path):
                df_frame = pd.read_csv(output_csv_path)
                all_features_df = pd.concat(
                    [all_features_df, df_frame], ignore_index=True
                )

        if all_features_df.empty:
            raise HTTPException(
                status_code=400,
                detail="OpenFace could not extract features from any frame.",
            )

        # 3. Prepare data for both models (709 features)
        try:
            sample_df = pd.read_csv(
                "./dipseer-features/dipseer_features_v02/dipseer_group_1_features_v02/subject_01.csv",
                nrows=1,
            )
            exclude_cols = [
                "frame",
                "face_id",
                "timestamp",
                "confidence",
                "success",
                "subject",
                "image",
                "group",
                "person_id",
                "clip_id",
                "aggregated_attention",
                "subject_id",
                "unique_subject",
                "attention_1",
                "attention_2",
                "attention_3",
                "attention_4",
                "attention_self",
            ]
            expected_cols = [
                col for col in sample_df.columns if col not in exclude_cols
            ]
            df_processed = all_features_df.reindex(columns=expected_cols, fill_value=0)
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Error preparing features: {e}"
            )

        # 4. Preprocess and reshape the dataset
        scaled_data = scaler.fit_transform(df_processed)

        num_samples = scaled_data.shape[0] // 10
        if num_samples == 0:
            raise HTTPException(
                status_code=400,
                detail="Not enough data for a single prediction sequence.",
            )

        data_len = num_samples * 10

        np_array = scaled_data[:data_len].reshape(num_samples, 10, 709)

        # 5. Predict using the ensemble model
        ensemble_prediction = ensemble_model.predict([np_array, np_array])
        predicted_classes = np.argmax(ensemble_prediction, axis=1)

        return {"prediction": predicted_classes.tolist()}

