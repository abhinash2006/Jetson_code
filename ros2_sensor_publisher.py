import json
import serial
import struct
import threading
from datetime import datetime, timezone
import pynmea2
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

# ==========================================
# SENSOR CONFIGURATION
# ==========================================
GPS_PORT = "/dev/ttyUSB0"
GPS_BAUD = 9600

ECTDS_PORT = "/dev/ttyACM0"
ECTDS_BAUD = 9600
SLAVE_ID = 1
START_REGISTER = 0x0000
REGISTER_COUNT = 5

lock = threading.Lock()
stop_event = threading.Event()

data = {
    "gps_connected": False, "gps_fix": False, "latitude": None,
    "longitude": None, "altitude": None, "satellites": None,
    "ectds_connected": False, "temperature": None, "ec": None,
    "salinity": None, "tds": None
}

def crc16(data_bytes: bytes) -> int:
    crc = 0xFFFF
    for byte in data_bytes:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if (crc & 1) else (crc >> 1)
    return crc

def read_ectds(ser):
    req = bytes([SLAVE_ID, 0x04, (START_REGISTER >> 8) & 0xFF, START_REGISTER & 0xFF, 0x00, REGISTER_COUNT])
    req += struct.pack("<H", crc16(req))
    ser.reset_input_buffer()
    ser.write(req)
    ser.flush()
    
    header = ser.read(3)
    if len(header) != 3 or header[0] != SLAVE_ID or header[1] != 0x04:
        raise ValueError("Invalid Modbus response")
        
    payload = ser.read(header[2] + 2)
    if struct.unpack("<H", (header + payload)[-2:])[0] != crc16((header + payload)[:-2]):
        raise ValueError("CRC failed")
        
    return struct.unpack(">5H", (header + payload)[3:-2])

def gps_worker():
    while not stop_event.is_set():
        try:
            with serial.Serial(GPS_PORT, GPS_BAUD, timeout=1) as gps:
                with lock: data["gps_connected"] = True
                while not stop_event.is_set():
                    raw = gps.readline().decode("ascii", errors="replace").strip()
                    if not raw: continue
                    try:
                        msg = pynmea2.parse(raw)
                        if msg.sentence_type == "GGA":
                            with lock:
                                if int(msg.gps_qual or 0) > 0:
                                    data.update({"gps_fix": True, "latitude": float(msg.latitude), 
                                                 "longitude": float(msg.longitude), "altitude": float(msg.altitude) if msg.altitude else None,
                                                 "satellites": int(msg.num_sats) if msg.num_sats else None})
                                else:
                                    data["gps_fix"] = False
                        elif msg.sentence_type == "RMC" and msg.status == "A":
                            with lock: data.update({"gps_fix": True, "latitude": float(msg.latitude), "longitude": float(msg.longitude)})
                    except (pynmea2.ParseError, ValueError, TypeError): pass
        except Exception:
            with lock: data["gps_connected"] = False
            stop_event.wait(3)

def ectds_worker():
    while not stop_event.is_set():
        try:
            with serial.Serial(ECTDS_PORT, ECTDS_BAUD, bytesize=8, parity="N", stopbits=1, timeout=2) as ser:
                with lock: data["ectds_connected"] = True
                while not stop_event.is_set():
                    try:
                        vals = read_ectds(ser)
                        with lock:
                            data.update({"temperature": round(struct.unpack(">h", struct.pack(">H", vals[0]))[0] / 100.0, 2),
                                         "ec": int(vals[2]), "salinity": int(vals[3]), "tds": int(vals[4])})
                    except Exception: pass
                    stop_event.wait(2)
        except Exception:
            with lock: data["ectds_connected"] = False
            stop_event.wait(3)

class SensorPublisher(Node):
    def __init__(self):
        super().__init__("neer_drishti_sensor_node")
        # Android app will listen to HTTP SSE on /neerdrishtiy/telemetry
        self.pub = self.create_publisher(String, "/neerdrishtiy/telemetry", 10)
        self.timer = self.create_timer(2.0, self.publish_data)

    def publish_data(self):
        with lock:
            payload = {"timestamp": datetime.now(timezone.utc).isoformat(), **data}
        msg = String()
        msg.data = json.dumps(payload)
        self.pub.publish(msg)
        print(f"[{payload['timestamp']}] Published GPS Fix: {payload['gps_fix']} | TDS: {payload['tds']}")

def main():
    threading.Thread(target=gps_worker, daemon=True).start()
    threading.Thread(target=ectds_worker, daemon=True).start()
    rclpy.init()
    try: rclpy.spin(SensorPublisher())
    except KeyboardInterrupt: pass
    finally:
        stop_event.set()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
