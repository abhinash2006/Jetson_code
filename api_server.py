import os
import time
import serial
import struct
import threading
import pynmea2
import cv2
from fastapi import FastAPI, Request, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import Jetson.GPIO as GPIO
import uvicorn

# ==========================================
# 1. ECTDS & GPS SENSOR CONFIGURATION
# ==========================================
GPS_PORT = "/dev/ttyUSB0"
GPS_BAUD = 9600
ECTDS_PORT = "/dev/ttyACM0"
ECTDS_BAUD = 9600
SLAVE_ID = 1

lock = threading.Lock()
sensor_data = {
    "gps_connected": False, "latitude": 0.0, "longitude": 0.0, "satellites": 0,
    "ectds_connected": False, "temperature": 0.0, "ec": 0, "salinity": 0, "tds": 0
}

# ==========================================
# 2. CAMERA, RELAY & FILE CONFIGURATION
# ==========================================
RELAY_PIN = 12
IMAGE_DIR = os.path.join(os.getcwd(), "static_images")
PDF_DIR = os.path.join(os.getcwd(), "saved_reports")

os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

app = FastAPI()

# Add CORS & Mount static directory for Flutter image downloads
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")

# Setup Hardware GPIO
GPIO.setwarnings(False)
GPIO.setmode(GPIO.BOARD)
GPIO.setup(RELAY_PIN, GPIO.OUT, initial=GPIO.LOW)

# Load YOLOv8 Model
try:
    print("Loading YOLOv8 best.pt...")
    model = YOLO('best.pt')
    print("YOLOv8 Model Loaded Successfully!")
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    model = None

@app.on_event("shutdown")
def shutdown_event():
    GPIO.cleanup()
    print("GPIO Cleaned up.")

# ==========================================
# 3. BACKGROUND WORKER THREADS (GPS/ECTDS)
# ==========================================
def crc16(data_bytes):
    crc = 0xFFFF
    for byte in data_bytes:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if (crc & 1) else (crc >> 1)
    return crc

def read_ectds(ser):
    req = bytes([SLAVE_ID, 0x04, 0x00, 0x00, 0x00, 0x05])
    req += struct.pack("<H", crc16(req))
    ser.reset_input_buffer()
    ser.write(req)
    ser.flush()
    header = ser.read(3)
    if len(header) == 3 and header[1] == 0x04:
        payload = ser.read(header[2] + 2)
        return struct.unpack(">5H", (header + payload)[3:-2])
    return None

def gps_worker():
    print("Attempting to connect to GPS...")
    try:
        with serial.Serial(GPS_PORT, GPS_BAUD, timeout=1) as gps:
            print("GPS connected successfully.")
            with lock: sensor_data["gps_connected"] = True
            while True:
                raw = gps.readline().decode("ascii", errors="replace").strip()
                msg = pynmea2.parse(raw)
                if msg.sentence_type == "GGA" and int(msg.gps_qual or 0) > 0:
                    with lock:
                        sensor_data["latitude"] = float(msg.latitude)
                        sensor_data["longitude"] = float(msg.longitude)
                        sensor_data["satellites"] = int(msg.num_sats)
    except Exception as e:
        print(f"GPS Worker failed (is sensor plugged in?): {e}")

def ectds_worker():
    print("Attempting to connect to ECTDS sensor...")
    try:
        with serial.Serial(ECTDS_PORT, ECTDS_BAUD, bytesize=8, parity="N", stopbits=1, timeout=2) as ser:
            print("ECTDS connected successfully. Reading data...")
            with lock: sensor_data["ectds_connected"] = True
            while True:
                vals = read_ectds(ser)
                if vals:
                    with lock:
                        sensor_data["temperature"] = round(struct.unpack(">h", struct.pack(">H", vals[0]))[0] / 100.0, 2)
                        sensor_data["ec"] = vals[2]
                        sensor_data["salinity"] = vals[3]
                        sensor_data["tds"] = vals[4]
                time.sleep(1)
    except Exception as e:
        print(f"ECTDS Worker failed (is sensor plugged in?): {e}")

# Start the sensor threads immediately
threading.Thread(target=gps_worker, daemon=True).start()
threading.Thread(target=ectds_worker, daemon=True).start()

# ==========================================
# 4. CAMERA CAPTURE & YOLO HELPER FUNCTIONS
# ==========================================
def capture_raw_burst(cap, color_name, num_frames=3):
    """Flushes stale V4L2 buffered frames, then captures exact raw frames."""
    # Flush old frames from the previous LED state
    for _ in range(5):
        cap.grab()

    frames = []
    for i in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            print(f"Failed to capture frame {i + 1} for {color_name}")
            continue
        frames.append(frame)
        time.sleep(0.2)

    print(f"Captured {len(frames)}/{num_frames} raw frames for {color_name}")
    return frames


def process_burst_with_yolo(frames, color_name, base_url, cache_buster):
    """Saves original images, runs YOLOv8 detection, and saves annotated images."""
    orig_urls = []
    proc_urls = []
    burst_count = 0

    for i, frame in enumerate(frames):
        orig_filename = f"{color_name}_burst_{i + 1}_orig.jpg"
        proc_filename = f"{color_name}_burst_{i + 1}_proc.jpg"

        orig_path = os.path.join(IMAGE_DIR, orig_filename)
        proc_path = os.path.join(IMAGE_DIR, proc_filename)

        cv2.imwrite(orig_path, frame)
        orig_urls.append(f"{base_url}images/{orig_filename}?t={cache_buster}")

        if model:
            results = model(frame, verbose=False)
            burst_count += len(results[0].boxes)
            annotated_frame = results[0].plot()
            cv2.imwrite(proc_path, annotated_frame)
        else:
            cv2.imwrite(proc_path, frame)

        proc_urls.append(f"{base_url}images/{proc_filename}?t={cache_buster}")

    return orig_urls, proc_urls, burst_count

# ==========================================
# 5. FASTAPI ENDPOINTS
# ==========================================
@app.get("/telemetry")
def get_telemetry():
    with lock:
        return sensor_data

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    file_path = os.path.join(PDF_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
    print(f"\n---> SUCCESS: Saved PDF Report to {file_path}")
    return {"status": "success", "message": f"Saved {file.filename} to Jetson memory"}

@app.get("/analyze_fluorescence")
def analyze_fluorescence(request: Request):
    """1) Captures 3 Green + 3 Blue frames with 3s LED settle delays, 2) Runs YOLOv8."""
    base_url = str(request.base_url)
    cache_buster = int(time.time())

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    green_frames = []
    blue_frames = []

    try:
        # --- STEP 1: GREEN LED (3s settle -> flush -> capture 3 frames) ---
        print("Switching to GREEN LED...")
        GPIO.output(RELAY_PIN, GPIO.HIGH)
        time.sleep(3.0)
        green_frames = capture_raw_burst(cap, "green", 3)

        # --- STEP 2: BLUE LED (3s settle -> flush -> capture 3 frames) ---
        print("Switching to BLUE LED...")
        GPIO.output(RELAY_PIN, GPIO.LOW)
        time.sleep(3.0)
        blue_frames = capture_raw_burst(cap, "blue", 3)

    finally:
        # Release camera & reset relay BEFORE running YOLO
        cap.release()
        GPIO.output(RELAY_PIN, GPIO.LOW)

    # --- STEP 3: RUN YOLO ON ALL CAPTURED FRAMES ---
    print("Running YOLOv8 inference on captured bursts...")
    green_orig, green_proc, green_count = process_burst_with_yolo(
        green_frames, "green", base_url, cache_buster
    )
    blue_orig, blue_proc, blue_count = process_burst_with_yolo(
        blue_frames, "blue", base_url, cache_buster
    )

    return JSONResponse({
        "microplastic_count": green_count + blue_count,
        "green_original": green_orig,
        "green_processed": green_proc,
        "blue_original": blue_orig,
        "blue_processed": blue_proc
    })

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
