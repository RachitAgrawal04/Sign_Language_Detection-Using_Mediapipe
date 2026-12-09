# Real-Time ASL Alphabet Recognition

A B.Tech Computer Science final-year project that explores real-time recognition of supported American Sign Language (ASL) alphabet signs from a webcam feed.

The application uses MediaPipe to locate and track hand landmarks, OpenCV to process and display the camera feed, and gesture-recognition logic to identify supported static signs. The repository also includes utilities for collecting gesture images and experimenting with a TensorFlow/Keras CNN classifier.

> This is an educational prototype for supported alphabet signs, not a full sign-language translation system. Sign languages include dynamic signs, grammar, facial expressions, and context that are outside this project's scope.

## Project in action

The live interface overlays the detected hand landmarks, shows the predicted sign, and builds a short text history from stable detections.

![Live ASL alphabet recognition interface](<Screenshot 2025-11-20 161905.png>)

Gesture samples are collected through a webcam workflow. MediaPipe first detects the hand, then the captured region is prepared for model experimentation.

![MediaPipe gesture-capture workflow](<Screenshot 2025-11-20 155727.png>)

## Features

- Real-time webcam input and on-screen feedback
- MediaPipe hand tracking with 21 hand landmarks
- Recognition of the supported static alphabet signs shown in the application
- Detection history and assembled text display
- Gesture-image capture utility for creating a custom dataset
- CNN training and evaluation utilities for classification experiments

## How it works

1. OpenCV reads frames from the webcam.
2. MediaPipe detects a hand and returns its 21 landmark coordinates.
3. The application evaluates the landmark positions to identify a supported sign.
4. A sign must remain stable for several frames before it is added to the history, reducing accidental repeated input.
5. The interface displays the detected sign, hand-tracking status, FPS, and accumulated text.

## Tech stack

| Area | Tools |
| --- | --- |
| Hand tracking | MediaPipe |
| Video capture and UI | OpenCV |
| Numerical processing | NumPy |
| Dataset storage | SQLite, pickle |
| CNN experimentation | TensorFlow/Keras, scikit-learn |

## Getting started

### Prerequisites

- Python 3
- A webcam
- A desktop environment that can open OpenCV windows

### Installation

```bash
git clone https://github.com/RachitAgrawal04/Sign_Language_Detection-Using_Mediapipe.git
cd Sign_Language_Detection-Using_Mediapipe/Sign_Language_Detection-main
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install the runtime packages:

```bash
pip install opencv-python mediapipe numpy
```

Run the application:

```bash
python main.py
```

Press `Q` to quit. The interface also supports `C` to clear the detection history and `Space` to insert a blank.

## Collecting gesture data

The capture script saves up to 1,200 processed hand images per gesture. Run it from the project directory:

```bash
python Code/create_gestures_mediapipe.py
```

Choose a gesture ID and name, keep the hand in frame, then press `C` to start or pause capture. Press `Q` to finish.

## CNN experiments

The repository includes a CNN training script for experiments with the collected gesture images. Install the additional packages first:

```bash
pip install tensorflow scikit-learn seaborn matplotlib
```

Then run:

```bash
python Code/cnn_model_train.py
```

The script trains a CNN on the prepared train/validation data and saves the best model as `cnn_model_keras2.keras`.

## Limitations and next steps

- The prototype focuses on a subset of static ASL alphabet signs.
- Recognition can vary with lighting, camera angle, hand position, and background.
- It does not interpret dynamic signs, words, sentences, facial expressions, or ASL grammar.

Potential next steps include expanding the dataset, evaluating performance on diverse users and environments, supporting dynamic gestures, and designing the project with feedback from Deaf ASL users.

## Repository structure

```text
Sign_Language_Detection-main/
├── main.py                          # Real-time recognition application
├── HandTrackingModule.py            # MediaPipe hand-tracking wrapper
├── Code/
│   ├── create_gestures_mediapipe.py # Webcam dataset collection
│   ├── cnn_model_train.py           # CNN training experiment
│   └── evaluate.py                  # Model evaluation utility
├── gestures/                        # Captured gesture images
└── cnn_model_keras2.keras           # Saved model artifact
```
