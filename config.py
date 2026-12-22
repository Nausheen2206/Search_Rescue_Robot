"""Central configuration for the Search & Rescue Robot.

IMPORTANT:
- GPIO numbers below are BCM numbers and are EXAMPLE assignments only.
- Change them to match your actual TB6612FNG wiring before enabling motors.
- Keep AUTO_MOVE=False during initial testing.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
#MODEL_PATH = BASE_DIR / "models" / "best.pt"
MODEL_PATH = BASE_DIR / "models" / "yolo11n_v2_best.pt"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

# Camera
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15

# YOLO
CONFIDENCE_THRESHOLD = 0.40
INFERENCE_SIZE = 640

# Safety: this program does NOT drive automatically by default.
AUTO_MOVE = False

# Example BCM GPIO assignments for two TB6612FNG boards.
# Board 1: left-front and left-rear motors (channels A and B)
# Board 2: right-front and right-rear motors (channels A and B)
# Replace these with your real wiring.
MOTOR_PINS = {
    "left_front":  {"in1": 5,  "in2": 6,  "pwm": 12, "standby": 16},
    "left_rear":   {"in1": 13, "in2": 19, "pwm": 18, "standby": 16},
    "right_front": {"in1": 20, "in2": 21, "pwm": 23, "standby": 26},
    "right_rear":  {"in1": 24, "in2": 25, "pwm": 12, "standby": 26},
}
# NOTE: A single GPIO PWM pin cannot be shared by two independent PWM outputs.
# If using the mapping above, assign a distinct PWM pin to every motor channel.
# Also ensure each board's STBY pin is connected to its own configured GPIO,
# or change the driver/config to reflect your actual shared STBY wiring.

MOTOR_FREQUENCY = 1000
DEFAULT_SPEED = 0.45

# MPU6050 I2C address
MPU6050_ADDRESS = 0x68
