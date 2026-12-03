"""Main Search & Rescue Robot vision program.

For the first run, the robot remains stopped. This program performs camera
capture, YOLO detection, display, and logging. It does not autonomously drive.
"""

import csv
import time
from datetime import datetime

import cv2

from config import (
    CAMERA_WIDTH, CAMERA_HEIGHT, LOGS_DIR, RESULTS_DIR, AUTO_MOVE
)
from camera import RobotCamera
from vision import VisionDetector
from motor_control import RobotMotors
from rescue_logic import evaluate_detections


def write_log(writer, detections, decision):
    timestamp = datetime.now().isoformat(timespec="seconds")
    if not detections:
        writer.writerow([timestamp, "NONE", 0, decision["status"], decision["action"]])
    else:
        for item in detections:
            writer.writerow([
                timestamp, item["label"], round(item["confidence"], 3),
                decision["status"], decision["action"]
            ])


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "detections.csv"

    camera = None
    motors = None

    try:
        motors = RobotMotors()
        motors.stop()  # Always stop before starting camera/model.

        detector = VisionDetector()
        camera = RobotCamera(CAMERA_WIDTH, CAMERA_HEIGHT)

        with open(log_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow([
                    "timestamp", "class", "confidence", "status", "action"
                ])

            print("Search & Rescue vision started. Press Q to quit.")
            while True:
                frame = camera.read()
                if frame is None:
                    print("Camera frame unavailable.")
                    time.sleep(0.2)
                    continue

                detections = detector.detect(frame)
                decision = evaluate_detections(detections)

                # Safety-first behavior: no autonomous movement in this template.
                motors.stop()

                for item in detections:
                    x1, y1, x2, y2 = item["box"]
                    label = f'{item["label"]} {item["confidence"]:.2f}'
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )

                cv2.putText(
                    frame, f'{decision["status"]} | {decision["action"]}',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                )
                write_log(writer, detections, decision)
                file.flush()

                cv2.imshow("Search & Rescue Robot", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if motors is not None:
            motors.stop()
            motors.cleanup()
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
