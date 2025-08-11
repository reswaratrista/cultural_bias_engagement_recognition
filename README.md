# Engagement Level Prediction API

This project provides a FastAPI application for predicting student engagement levels from video files. It uses an ensemble of Deep Learning models to process facial features extracted by OpenFace.

## Core Technologies

- **API Framework:** FastAPI
- **Deep Learning:** TensorFlow/Keras
- **Feature Extraction:** OpenFace

## Setup

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd API
```

### 2. Install Python Dependencies

It is recommended to use a virtual environment:

```bash
conda create -n tugas-akhir python=3.11
conda activate tugas-akhir
pip install -r requirements.txt
pip install deepface
```

### 3. Install OpenFace

This project requires a local OpenFace installation. Follow the official OpenFace instructions for your operating system. For reference, the setup on macOS with Apple Silicon is detailed below.

**a. Install Dependencies via Homebrew:**
```bash
brew install opencv cmake boost dlib openblas
```

**b. Clone and Build OpenFace:**
Clone the repository outside of this project's directory (e.g., in a parent `Code/` folder).
```bash
git clone https://github.com/TadasBaltrusaitis/OpenFace.git
```

Add this first to your shell (`.zshrc`):
```
export OpenBLAS_HOME=/opt/homebrew/opt/openblas
```

```
cd OpenFace
mkdir build && cd build
cmake -D CMAKE_BUILD_TYPE=RELEASE ..
make
```

### 4. Configure API

**a. Model Placement:**
Download the pre-trained models and place them in the `API/models/` directory.

**b. OpenFace Path:**
Open `main.py` and ensure the `OPENFACE_PATH` constant points to your OpenFace installation directory.

```python
# In main.py
OPENFACE_PATH = "/path/to/your/OpenFace"
```

## Running the API

From the `API` directory, start the server:

```bash
python -m uvicorn main:app --reload
```
The API will be available at `http://127.0.0.1:8000`.

## API Endpoints

The primary endpoint for prediction is `/predict_video_ensemble/`.

### Ensemble Video Prediction

- **Endpoint:** `/predict_video_ensemble/`
- **Method:** `POST`
- **Description:** Accepts a single video file, extracts frames and features, and returns an engagement prediction for each 10-frame sequence using the full ensemble model.
- **Input:** A video file (`video/mp4`, `video/avi`, etc.).
- **Output:** A JSON object with a list of predictions. The labels correspond to:
    - **0**: Not Engaged (mapped from raw labels 0 & 1)
    - **1**: Engaged (mapped from raw label 2)
    - **2**: Highly Engaged (mapped from raw label 3)

**Example Request:**
```bash
curl -X POST -F "file=@/path/to/your/video.mp4" http://127.0.0.1:8000/predict_video_ensemble/
```

---

### Other Endpoints

The following endpoints are also available for more direct model evaluation:

- **`/predict_video/`**: `POST` - Takes a video and predicts using only the DIPSEER model.
- **`/predict_image/`**: `POST` - Takes a single image and predicts using the DIPSEER model.
- **`/predict/`**: `POST` - Takes a pre-extracted 709-feature CSV and predicts using the DIPSEER model.
