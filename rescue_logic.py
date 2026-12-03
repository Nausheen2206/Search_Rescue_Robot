"""Simple decision layer. It deliberately defaults to STOP."""

ALERT_CLASSES = {"fire", "smoke", "inconscient", "unconscious", "person"}

def evaluate_detections(detections):
    """Return a simple status/action based on detected class labels."""
    alerts = []
    for detection in detections:
        label = detection["label"].strip().lower()
        if label in ALERT_CLASSES:
            alerts.append(detection)

    if alerts:
        return {
            "status": "ALERT",
            "action": "STOP",
            "message": "Potential rescue-related object detected",
            "alerts": alerts,
        }

    return {
        "status": "CLEAR",
        "action": "STOP",
        "message": "No configured alert class detected; robot remains stopped",
        "alerts": [],
    }
