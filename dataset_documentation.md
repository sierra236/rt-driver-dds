# Dataset Documentation

This document outlines the mixed-dataset strategy and preprocessing rules for training the binary image classifier for drowsiness detection.

## Label Mapping Strategy

To train a robust binary classifier, all dataset-specific labels are normalized into a unified `awake` vs `drowsy` schema.

- **`awake`**: alert, normal driving, awake
- **`drowsy`**: drowsy, falling asleep, eyes closed, slow blink, yawning, low vigilance
- **Excluded**: laughing, unclear frames, no face, corrupted frames

---

## Primary Training Dataset: DDD (Driver Drowsiness Dataset)

- **Source**: Kaggle (`ismailnasri20/driver-drowsiness-dataset-ddd`)
- **Original Labels**: `Drowsy`, `Non Drowsy`
- **Mapped Labels**:
  - `Non Drowsy` -> `awake`
  - `Drowsy` -> `drowsy`
- **Number of Samples Used**: Total 41,793 images (`awake`: 19,445 | `drowsy`: 22,348)
- **Preprocessing Steps**:
  - Load images directly.
  - Apply standard resizing and normalization for the model.
- **Limitations**:
  - Contains mostly cropped face images, which may lack full body posture context.
- **Notes**: Selected as the main training dataset because it provides pre-cropped driver face images, simplifying the training pipeline.

---

## Supporting Dataset: YawDD (Yawning Detection Dataset)

- **Source**: *[Insert Source/Link]*
- **Original Labels**: Normal, Yawning, Talking/Singing
- **Mapped Labels**:
  - Normal -> `awake`
  - Yawning -> `drowsy`
  - Talking/Singing -> Excluded
- **Number of Samples Used**: *[To be filled]*
- **Preprocessing Steps**:
  - Extract frames from videos at a specified FPS.
  - Run face detection to crop the face.
- **Limitations**:
  - Simulated yawning; may not capture genuine fatigue micro-expressions.
- **Notes**: Used specifically to support yawning-related analysis and supplement the `drowsy` class.

---

## Benchmark Dataset: UTA-RLDD (Real-Life Drowsiness Dataset)

- **Source**: *[Insert Source/Link]*
- **Original Labels**: Alert, Low Vigilance, Drowsy
- **Mapped Labels**:
  - Alert -> `awake`
  - Low Vigilance, Drowsy -> `drowsy`
- **Number of Samples Used**: *[To be filled]*
- **Preprocessing Steps**:
  - Optionally extract frames at a fixed FPS.
  - Face cropping required.
- **Limitations**:
  - Highly realistic but potentially noisy.
- **Notes**: Kept separate from the main training set. Used as a realistic video benchmark for literature review and testing.

---

## Benchmark Dataset: NTHU-DDD

- **Source**: *[Insert Source/Link]*
- **Original Labels**: Normal, Yawning, Sleepy, etc.
- **Mapped Labels**:
  - Normal -> `awake`
  - Sleepy, Yawning -> `drowsy`
- **Number of Samples Used**: *[To be filled]*
- **Preprocessing Steps**:
  - Optionally extract frames at a fixed FPS.
  - Face cropping required.
- **Limitations**:
  - Simulated driving scenarios with varying illumination.
- **Notes**: Kept separate from the main training set. Used as a realistic video benchmark for literature review and testing.
