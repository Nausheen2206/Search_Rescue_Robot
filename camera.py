"""Camera wrapper for Raspberry Pi Camera Module using Picamera2."""

import time

class RobotCamera:
    def __init__(self, width=640, height=480):
        from picamera2 import Picamera2

        self.camera = Picamera2()
        config = self.camera.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"}
        )
        self.camera.configure(config)
        self.camera.start()
        time.sleep(1)

    def read(self):
        """Return an OpenCV-compatible BGR frame, or None on failure."""
        import cv2
        frame = self.camera.capture_array()
        if frame is None:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def close(self):
        if self.camera:
            self.camera.stop()
            self.camera.close()
