# Real-Time Driver Drowsiness Detection

A real-time driver drowsiness detection system using facial landmark analysis. The system captures live video from a webcam, analyzes facial features using MediaPipe Face Mesh, and classifies the driver's state as **AWAKE**, **DROWSY ALERT**, or **NO FACE DETECTED**.

## Features

- **Eye Closure Detection**: Monitors Eye Aspect Ratio (EAR) to detect prolonged eye closure
- **Yawning Detection**: Monitors Mouth Aspect Ratio (MAR) to detect yawning
- **Head-Down Detection**: Estimates head pose using facial landmark ratios
- **Real-Time Metrics Display**: Shows EAR, MAR, and Head Ratio values live on screen
- **Visual Alerts**: Color-coded status display with alert reasons
- **Time-Based Thresholds**: Prevents false positives from brief eye closures or natural mouth movements

## Dataset Strategy & Roadmap

The project follows a mixed-dataset strategy for training a binary image classifier and evaluating real-time performance.

### Roadmap
1. **Train a binary image classifier using DDD:** Predict `awake` vs `drowsy` states.
2. **Support yawning evaluation with YawDD:** Use selected videos/frames from YawDD for yawning-specific analysis.
3. **Literature and benchmark testing:** Use UTA-RLDD and NTHU-DDD as realistic video benchmarks, keeping them separate from the main training set.
4. **Real-time Demo:** Continue using MediaPipe for real-time EAR + MAR + head ratio detection.
5. **Report Formulation:**
   > "Multiple datasets were reviewed. DDD was selected as the main training dataset because it provides cropped face images. YawDD was used to support yawning-related analysis. UTA-RLDD and NTHU-DDD were considered as realistic video benchmarks."

## Technologies

- Python 3.11
- OpenCV — Video capture and image processing
- MediaPipe — Face mesh landmark detection (468 points)
- NumPy — Numerical calculations
- Matplotlib — Visualization (confusion matrix)
- scikit-learn — Evaluation metrics

## Project Structure

```text
rt-driver-dds/
│
├── camera_test.py           # Simple webcam test script
├── drowsiness_demo.py       # Main drowsiness detection application
├── evaluate_results.py      # Test results evaluation and metrics
├── dataset_documentation.md # Documentation of dataset schemas and preprocessing
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── .gitignore               # Git ignore rules
│
├── data/                    # Local datasets (ignored by git)
│   └── .gitkeep
│
├── screenshots/             # Demo screenshots
│   └── README.md            # Screenshot capture instructions
│
├── results/                 # Evaluation results
│   ├── test_results.csv     # Manual test results
│   └── confusion_matrix.png # Generated confusion matrix
│
└── report_materials/        # Report and presentation materials
    ├── methodology_notes.md
    ├── testing_notes.md
    └── presentation_notes.md
```

## Installation

### Prerequisites

- Python 3.11 (recommended)
- Webcam (built-in or external)

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sierra236/rt-driver-dds.git
   cd rt-driver-dds
   ```

2. **Create a virtual environment:**
   ```bash
   python3.11 -m venv venv
   ```

3. **Activate the virtual environment:**

   macOS / Linux:
   ```bash
   source venv/bin/activate
   ```

   Windows:
   ```bash
   venv\Scripts\activate
   ```

4. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Running the Project

### 1. Test the Camera

First, verify your webcam is working:

```bash
python camera_test.py
```

Press `q` to exit.

### 2. Run Drowsiness Detection

Start the main detection system:

```bash
python drowsiness_demo.py
```

Press `q` to exit.

### 3. Evaluate Results (Optional)

After filling in `results/test_results.csv` with your test observations:

```bash
python evaluate_results.py
```

This generates a confusion matrix at `results/confusion_matrix.png`.

## How It Works

### Detection Pipeline

```
Webcam → Frame Capture → Face Detection → Landmark Extraction
                                                  ↓
                        Status Display ← Classification Logic
                                                  ↓
                                         Feature Calculation
                                       (EAR, MAR, Head Ratio)
```

### Classification Thresholds

| Feature | Metric | Threshold | Duration |
|---------|--------|-----------|----------|
| Eye Closure | EAR < 0.21 | Below threshold | ≥ 1.5 seconds |
| Yawning | MAR > 0.60 | Above threshold | ≥ 1.0 seconds |
| Head Down | Ratio < 0.30 | Below threshold | Instant |

### States

| State | Color | Description |
|-------|-------|-------------|
| AWAKE | 🟢 Green | Normal driving state |
| DROWSY ALERT | 🔴 Red | Drowsiness signs detected |
| NO FACE DETECTED | 🟡 Yellow | No face visible in frame |

## References

1. Soukupová, T., & Čech, J. (2016). Real-Time Eye Blink Detection using Facial Landmarks.
2. Lugaresi, C., et al. (2019). MediaPipe: A Framework for Building Perception Pipelines.
3. National Highway Traffic Safety Administration. (2017). Drowsy Driving.