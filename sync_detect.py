import os
import time
from datetime import datetime
import cv2
import Jetson.GPIO as GPIO
from ultralytics import YOLO

# Hardware & Model Configuration
RELAY_PIN = 12
CAMERA_INDEX = 0
MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.25
IMAGE_SIZE = 640

# Relay polarity (swap HIGH and LOW if your relay module is Active-LOW)
RELAY_ON = GPIO.HIGH
RELAY_OFF = GPIO.LOW

# Capture Timing & Paths
SETTLE_SECONDS = 1.0      # Wait for LED illumination & camera exposure to settle
BUFFER_FLUSH_FRAMES = 5   # Discard queued V4L2 frames after switching the relay
CAPTURE_INTERVAL = 0.4    # Delay between consecutive captures
IMAGES_PER_STATE = 3

RAW_DIR = "sync_captures"
DETECT_DIR = os.path.join(RAW_DIR, "detections")
FINAL_IMAGE_PATH = "final_detection.jpg"


def init_gpio():
    GPIO.setmode(GPIO.BOARD)
    GPIO.setwarnings(False)
    GPIO.setup(RELAY_PIN, GPIO.OUT, initial=RELAY_OFF)


def init_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open Logitech C270 on /dev/video{CAMERA_INDEX}")

    print("Warming up camera sensor for 2.0 seconds...")
    time.sleep(2.0)
    return cap


def flush_camera_buffer(cap, count=BUFFER_FLUSH_FRAMES):
    """Discard stale frames in the V4L2 buffer after lighting changes."""
    for _ in range(count):
        cap.grab()


def capture_batch(cap, state_label, run_id, count=IMAGES_PER_STATE):
    captured = []
    for i in range(1, count + 1):
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"[WARNING] Failed to capture frame {i} during {state_label}")
            continue

        raw_filename = f"{run_id}_{state_label}_{i}.jpg"
        raw_path = os.path.join(RAW_DIR, raw_filename)
        cv2.imwrite(raw_path, frame)
        print(f"Captured: {raw_path}")

        captured.append({
            "state": state_label,
            "index": i,
            "filename": raw_filename,
            "frame": frame,
        })

        if i < count:
            time.sleep(CAPTURE_INTERVAL)

    return captured


def add_summary_banner(image, state_label, particle_count, avg_conf, source_name):
    """Draw a top status bar on the final output image."""
    annotated = image.copy()
    h, w = annotated.shape[:2]
    banner_h = 46

    cv2.rectangle(annotated, (0, 0), (w, banner_h), (20, 20, 20), -1)
    summary_text = (
        f"State: {state_label.upper()} | "
        f"Microplastics: {particle_count} | "
        f"Avg Conf: {avg_conf * 100:.1f}% | "
        f"Source: {source_name}"
    )
    cv2.putText(
        annotated,
        summary_text,
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    return annotated


def run_yolo_pipeline(model, captured_items, run_id):
    """Run YOLOv8 inference on all captured frames and select the best result."""
    best_result = None

    print("\nRunning YOLOv8 microplastic detection on captured frames...")
    for item in captured_items:
        results = model.predict(
            source=item["frame"],
            imgsz=IMAGE_SIZE,
            conf=CONF_THRESHOLD,
            verbose=False,
        )
        res = results[0]
        boxes = res.boxes
        particle_count = len(boxes)
        avg_conf = float(boxes.conf.mean().item()) if particle_count > 0 else 0.0

        plotted = res.plot()
        det_path = os.path.join(DETECT_DIR, f"det_{item['filename']}")
        cv2.imwrite(det_path, plotted)

        print(
            f"  -> {item['filename']}: {particle_count} particles detected "
            f"(avg conf: {avg_conf * 100:.1f}%)"
        )

        # Rank by particle count first, then confidence, preferring relay_on on ties
        score = (particle_count, avg_conf, 1 if item["state"] == "relay_on" else 0)
        if best_result is None or score > best_result["score"]:
            best_result = {
                "score": score,
                "state": item["state"],
                "filename": item["filename"],
                "count": particle_count,
                "avg_conf": avg_conf,
                "plotted": plotted,
            }

    if best_result is not None:
        final_img = add_summary_banner(
            best_result["plotted"],
            best_result["state"],
            best_result["count"],
            best_result["avg_conf"],
            best_result["filename"],
        )
        cv2.imwrite(FINAL_IMAGE_PATH, final_img)
        archived_final = os.path.join(DETECT_DIR, f"{run_id}_FINAL.jpg")
        cv2.imwrite(archived_final, final_img)

        print("\n--- FINAL DETECTION RESULT ---")
        print(f"Selected Frame : {best_result['filename']} ({best_result['state']})")
        print(f"Particles Found: {best_result['count']}")
        print(f"Avg Confidence : {best_result['avg_conf'] * 100:.1f}%")
        print(f"Final Image    : {os.path.abspath(FINAL_IMAGE_PATH)}")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(DETECT_DIR, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    cap = None

    try:
        print(f"Loading YOLOv8 model from {MODEL_PATH}...")
        model = YOLO(MODEL_PATH)

        init_gpio()
        cap = init_camera()
        all_captures = []

        # Phase 1: Relay ON (3 images)
        print("\nTurning Relay ON...")
        GPIO.output(RELAY_PIN, RELAY_ON)
        time.sleep(SETTLE_SECONDS)
        flush_camera_buffer(cap)
        all_captures.extend(capture_batch(cap, "relay_on", run_id, IMAGES_PER_STATE))

        # Phase 2: Relay OFF (3 images)
        print("\nTurning Relay OFF...")
        GPIO.output(RELAY_PIN, RELAY_OFF)
        time.sleep(SETTLE_SECONDS)
        flush_camera_buffer(cap)
        all_captures.extend(capture_batch(cap, "relay_off", run_id, IMAGES_PER_STATE))

        # Release hardware immediately before running inference
        cap.release()
        cap = None
        GPIO.output(RELAY_PIN, RELAY_OFF)

        if all_captures:
            run_yolo_pipeline(model, all_captures, run_id)
        else:
            print("[ERROR] No frames were captured.")

    except KeyboardInterrupt:
        print("\nProcess interrupted by user.")
    finally:
        if cap is not None:
            cap.release()
        GPIO.output(RELAY_PIN, RELAY_OFF)
        GPIO.cleanup()
        print("Camera released and GPIO cleaned up.")


if __name__ == "__main__":
    main()
