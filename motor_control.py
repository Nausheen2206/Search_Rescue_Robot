"""TB6612FNG motor control for four DC motors using gpiozero."""

from gpiozero import DigitalOutputDevice, PWMOutputDevice
from config import MOTOR_PINS, MOTOR_FREQUENCY, DEFAULT_SPEED


class MotorChannel:
    def __init__(self, pins):
        self.in1 = DigitalOutputDevice(pins["in1"])
        self.in2 = DigitalOutputDevice(pins["in2"])
        self.pwm = PWMOutputDevice(pins["pwm"], frequency=MOTOR_FREQUENCY)
        self.standby = DigitalOutputDevice(pins["standby"])
        self.stop()

    def forward(self, speed):
        self.standby.on()
        self.in1.on()
        self.in2.off()
        self.pwm.value = max(0.0, min(1.0, speed))

    def backward(self, speed):
        self.standby.on()
        self.in1.off()
        self.in2.on()
        self.pwm.value = max(0.0, min(1.0, speed))

    def stop(self):
        self.pwm.value = 0
        self.in1.off()
        self.in2.off()

    def close(self):
        self.stop()
        self.pwm.close()
        self.in1.close()
        self.in2.close()
        self.standby.close()


class RobotMotors:
    def __init__(self):
        self.motors = {
            name: MotorChannel(pins) for name, pins in MOTOR_PINS.items()
        }

    def forward(self, speed=DEFAULT_SPEED):
        for motor in self.motors.values():
            motor.forward(speed)

    def backward(self, speed=DEFAULT_SPEED):
        for motor in self.motors.values():
            motor.backward(speed)

    def stop(self):
        for motor in self.motors.values():
            motor.stop()

    def cleanup(self):
        self.stop()
        for motor in self.motors.values():
            motor.close()


# Backward-compatible convenience functions for simple testing.
_robot = None

def _get_robot():
    global _robot
    if _robot is None:
        _robot = RobotMotors()
    return _robot

def forward(speed=DEFAULT_SPEED):
    _get_robot().forward(speed)

def backward(speed=DEFAULT_SPEED):
    _get_robot().backward(speed)

def stop():
    if _robot is not None:
        _robot.stop()

def cleanup():
    global _robot
    if _robot is not None:
        _robot.cleanup()
        _robot = None
