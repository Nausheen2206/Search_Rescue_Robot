"""Minimal MPU6050 accelerometer/gyroscope reader over I2C."""

import time
from smbus2 import SMBus
from config import MPU6050_ADDRESS

PWR_MGMT_1 = 0x6B
ACCEL_XOUT_H = 0x3B
GYRO_XOUT_H = 0x43


def _signed(value):
    return value - 65536 if value > 32767 else value


class MPU6050:
    def __init__(self, bus_number=1, address=MPU6050_ADDRESS):
        self.address = address
        self.bus = SMBus(bus_number)
        self.bus.write_byte_data(self.address, PWR_MGMT_1, 0)
        time.sleep(0.1)

    def _read_axis_group(self, register):
        data = self.bus.read_i2c_block_data(self.address, register, 6)
        return [
            _signed((data[i] << 8) | data[i + 1])
            for i in (0, 2, 4)
        ]

    def read(self):
        ax, ay, az = self._read_axis_group(ACCEL_XOUT_H)
        gx, gy, gz = self._read_axis_group(GYRO_XOUT_H)
        return {
            "accel_g": [ax / 16384.0, ay / 16384.0, az / 16384.0],
            "gyro_dps": [gx / 131.0, gy / 131.0, gz / 131.0],
        }

    def close(self):
        self.bus.close()
