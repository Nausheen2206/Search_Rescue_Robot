SEARCH & RESCUE ROBOT - STARTER PROJECT

1. This is a starter template, not a recovered copy of your earlier files.
2. Copy your trained models/best.pt into this project's models/ folder.
3. Check config.py and set every motor GPIO pin to match your actual wiring.
4. The motor pin values are examples only. Do not connect motors based on
   these values without checking your physical TB6612FNG wiring.
5. AUTO_MOVE is False and main.py deliberately keeps motors stopped.
6. Picamera2 should be installed using apt on Raspberry Pi OS.
7. Test camera, I2C, motor channels separately before combining them.

Typical system packages:
sudo apt update
sudo apt install -y python3-venv python3-pip python3-picamera2 i2c-tools python3-smbus

Create environment:
python3 -m venv --system-site-packages vision_env
source vision_env/bin/activate

Install Python dependencies only after checking the supported PyTorch/Ultralytics
installation for your Raspberry Pi OS and Python version:
pip install -r requirements.txt

Run:
python main.py
# Search & Rescue Robot

A prototype that uses computer vision to detect people, fire, and smoke. It
includes tools to train the detector, assess video detections, and run live
detection on a Raspberry Pi.

## What it does

- Trains a YOLO model to detect `Person`, `Fire`, and `Smoke`.
- Analyzes video and applies experimental risk-assessment rules.
- Runs live camera detection on a Raspberry Pi and logs detections.
- Includes motor and MPU6050 sensor interfaces; autonomous movement is disabled.

## What it uses

- Python and Ultralytics YOLO
- OpenCV for image and video processing
- Raspberry Pi Camera (Picamera2)
- GPIO Zero with TB6612FNG motor drivers
- MPU6050 over I2C


