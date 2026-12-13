import os
import time
from datetime import datetime
import cv2
import Jetson.GPIO as GPIO

# Hardware configuration (Physical BOARD pin numbering)
RELAY_PIN = 12
CAMERA_INDEX = 0

# Relay polarity: swap HIGH and LOW below if your relay triggers on LOW
RELAY_ON = GPIO.HIGH
RELAY_OFF = GPIO.LOW

# Capture timing & buffer settings
SETTLE_SECONDS = 1.0      # Wait for relay + camera auto-exposure to adjust
BUFFER_FLUSH_FRAMES = 5   # Discard stale V4L2 frames after switching light
CAPTURE_INTERVAL = 0.4    # Delay between each of the 3 shots
IMAGES_PER_STATE = 3
OUTPUT_DIR = "sync_captures"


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
        raise RuntimeError(f"Could not open Logitech camera on /dev/video{CAMERA_INDEX}")

    print("Warming up camera sensor for 2.0 seconds...")
    time.sleep(2.0)
    return cap


def flush_camera_buffer(cap, count=BUFFER_FLUSH_FRAMES):
    """Grab and discard queued frames so the next read reflects current lighting."""
    for _ in range(count):
        cap.grab()


def capture_batch(cap, state_label, run_id, count=IMAGES_PER_STATE):
    saved_files = []
    for i in range(1, count + 1):
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"[WARNING] Failed to read frame {i} during {state_label}")
            continue

        filename = os.path.join(OUTPUT_DIR, f"{run_id}_{state_label}_{i}.jpg")
        cv2.imwrite(filename, frame)
        saved_files.append(filename)
        print(f"Saved: {filename}")

        if i < count:
            time.sleep(CAPTURE_INTERVAL)

    return saved_files


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    cap = None

    try:
        init_gpio()
        cap = init_camera()

        # --- PHASE 1: RELAY ON (3 IMAGES) ---
        print("\nTurning Relay ON...")
        GPIO.output(RELAY_PIN, RELAY_ON)
        time.sleep(SETTLE_SECONDS)
        flush_camera_buffer(cap)
        capture_batch(cap, "relay_on", run_id, IMAGES_PER_STATE)

        # --- PHASE 2: RELAY OFF (3 IMAGES) ---
        print("\nTurning Relay OFF...")
        GPIO.output(RELAY_PIN, RELAY_OFF)
        time.sleep(SETTLE_SECONDS)
        flush_camera_buffer(cap)
        capture_batch(cap, "relay_off", run_id, IMAGES_PER_STATE)

        print(f"\nSynchronized capture complete. All 6 images saved in ./{OUTPUT_DIR}/")

    except KeyboardInterrupt:
        print("\nCapture interrupted by user.")
    finally:
        if cap is not None:
            cap.release()
        GPIO.output(RELAY_PIN, RELAY_OFF)
        GPIO.cleanup()
        print("Camera released and GPIO cleaned up safely.")


if __name__ == "__main__":
    main()
