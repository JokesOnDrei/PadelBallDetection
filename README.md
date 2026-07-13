# PadelPOP — Shot Detection

A computer-vision project for detecting padel shots from video. This first phase
sets up the environment and verifies **MediaPipe Pose** body-landmark tracking
from a webcam. Later phases will add frame labeling and object detection.

## Folder structure

```
PadelShotDetection/
├── data/
│   ├── raw_videos/        # source padel videos (input footage)
│   ├── labeled_frames/    # extracted frames annotated for training
│   └── yolo_labels/       # YOLO-format label files (later phase)
├── models/                # trained / downloaded model weights
├── exports/               # processed outputs, clips, results
├── scripts/
│   └── test_pose_webcam.py  # MediaPipe Pose webcam smoke test
├── requirements.txt       # pinned Python dependencies
└── README.md
```

## Requirements

- **Python 3.11** (3.10 also supported). The pinned package versions do **not**
  have wheels for Python 3.12+, so use 3.11.
- A working webcam for the pose test.

## Setup

Create and activate a virtual environment, then install the dependencies.
Run all commands from the **project root**.

```bash
# Create the virtual environment with Python 3.11
py -3.11 -m venv venv          # Windows
# python3.11 -m venv venv      # macOS / Linux

# Activate it
venv\Scripts\activate          # Windows (PowerShell / cmd)
# source venv/bin/activate     # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

Pinned dependencies:

```
mediapipe==0.10.9
opencv-python==4.9.0.80
numpy==1.26.4
```

## Run the pose test

With the venv activated, from the **project root**:

```bash
python scripts/test_pose_webcam.py
```

What it does:

- Opens the default webcam.
- Runs MediaPipe Pose on each frame and draws the full skeleton overlay.
- Shows a live readout of the **right wrist** landmark (index 16) in the
  top-left corner.
- Displays the feed in a window titled **"PadelPOP - Pose Test"**.

Press **Q** to quit.
