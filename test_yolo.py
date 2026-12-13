import cv2
from ultralytics import YOLO
import time

def test_yolo():
    print("Loading YOLO model from best.pt...")
    # Load the custom model
    model = YOLO('best.pt') 

    print("Initializing Logitech camera...")
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print("Error: Could not open Logitech camera on /dev/video0.")
        return

    print("Warming up camera exposure for 2 seconds...")
    time.sleep(2)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("Error: Failed to capture frame.")
        return

    print("Running microplastic detection inference...")
    # Run inference (imgsz=640 is standard for YOLOv8)
    results = model(frame, imgsz=640)
    
    # Render bounding boxes onto the image array
    annotated_frame = results[0].plot()
    particle_count = len(results[0].boxes)
    print(f"Success: Detected {particle_count} microplastic particles.")

    cv2.imwrite('yolo_result.jpg', annotated_frame)
    print("Annotated image saved as yolo_result.jpg")

if __name__ == "__main__":
    test_yolo()
