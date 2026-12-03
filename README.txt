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


