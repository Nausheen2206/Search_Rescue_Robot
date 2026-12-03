SEARCH & RESCUE ROBOT - STARTER PROJECT

1. This is a starter template, not a recovered copy of your earlier files.
2. The robot app uses the existing models/yolo11n_v2_best.pt checkpoint by
   default. Set MODEL_PATH in config.py if you want to use another model.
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
