import serial
import struct
import threading
import time
import pynmea2
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# --- Configuration ---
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

def ectds_worker():
    print("Attempting to connect to ECTDS sensor...")
    with serial.Serial(ECTDS_PORT, ECTDS_BAUD, bytesize=8, parity="N", stopbits=1, timeout=2) as ser:
        print("ECTDS connected successfully. Reading data...")
        with lock: sensor_data["ectds_connected"] = True
        while True:
            vals = read_ectds(ser)
            if vals:
                print(f"Read raw values: {vals}")
                with lock:
                    sensor_data["temperature"] = round(struct.unpack(">h", struct.pack(">H", vals[0]))[0] / 100.0, 2)
                    sensor_data["ec"] = vals[2]
                    sensor_data["salinity"] = vals[3]
                    sensor_data["tds"] = vals[4]
            else:
                print("Read function returned None")
            time.sleep(1)

# Start Threads directly (without try/except) to expose errors
threading.Thread(target=gps_worker, daemon=True).start()
threading.Thread(target=ectds_worker, daemon=True).start()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/telemetry")
def get_telemetry():
    with lock:
        return sensor_data

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
