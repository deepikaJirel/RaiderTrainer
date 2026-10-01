# OCR and Pose Tracking

This folder contains the OCR and pose tracking components for RaiderTrainer.

## Requirements

- Python 3.10 or newer
- Webcam
- Git
- A working Python virtual environment

## Setup

Clone the repository:

```bash
git clone git@github.com:deepikaJirel/RaiderTrainer.git
cd ~/Git/RaiderTrainer
git checkout prince-ocr-pose

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/Scripts/activate

Install the required Python libraries:

pip install opencv-python ultralytics easyocr

OCR
Go to the OCR folder:
cd ocr

Run the OCR program:
python ocr.py

The program uses the webcam to scan the weight printed on a dumbbell.
Press S to scan and Q to quit.
Pose Tracking
Go to the pose tracking folder:
cd ../poseTracking

Run:
python bicepCurl.py

The program uses the webcam and YOLO pose estimation to track bicep curls.
Press Q to quit.
Model
The pose tracking program uses:
yolov8n-pose.pt

The model file is included in the poseTracking folder.
```
