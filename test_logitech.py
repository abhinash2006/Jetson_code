import cv2
import time

def test_camera():
    # Target /dev/video0 using the V4L2 Linux backend
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    
    # Set standard 720p resolution for Logitech
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("Error: Could not open /dev/video0.")
        return

    print("Camera opened. Allowing 2 seconds for auto-exposure to adjust...")
    time.sleep(2)

    ret, frame = cap.read()
    if ret:
        cv2.imwrite('logitech_test.jpg', frame)
        print("Success: logitech_test.jpg saved.")
    else:
        print("Error: Camera opened, but failed to capture a frame.")
        
    cap.release()

if __name__ == "__main__":
    test_camera()

