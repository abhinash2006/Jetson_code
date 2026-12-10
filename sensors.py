"""Shared hardware drivers, protocol decoders, and modular sensor handlers for NeerDrishti."""

from __future__ import annotations

import json
import os
import random
import struct
from typing import Any, Optional

import pynmea2
import serial

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - optional on headless minimal environments
    cv2 = None
    np = None

GPS_PORT = os.getenv("GPS_PORT", "/dev/ttyUSB0")
GPS_BAUD = int(os.getenv("GPS_BAUD", "9600"))

ECTDS_PORT = os.getenv("ECTDS_PORT", "/dev/ttyACM0")
ECTDS_BAUD = int(os.getenv("ECTDS_BAUD", "9600"))
ECTDS_SLAVE_ID = int(os.getenv("ECTDS_SLAVE_ID", "1"))
ECTDS_START_REGISTER = 0x0000
ECTDS_REGISTER_COUNT = 5

TURBIDITY_PORT = os.getenv("TURBIDITY_PORT", "/dev/ttyUSB1")
TURBIDITY_BAUD = int(os.getenv("TURBIDITY_BAUD", "9600"))
CAMERA_INDEX = int(os.getenv("FLUORESCENCE_CAMERA_INDEX", "0"))


def is_mock_mode() -> bool:
    """Return True when explicit mock sensor mode is enabled for testing."""
    return os.getenv("NEERDRISHTI_MOCK", "0").strip().lower() in {"1", "true", "yes"}


def crc16(data_bytes: bytes) -> int:
    """Compute Modbus RTU CRC-16 (polynomial 0xA001, init 0xFFFF)."""
    crc = 0xFFFF
    for byte in data_bytes:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if (crc & 1) else (crc >> 1)
    return crc


def read_ectds_registers(
    ser: serial.Serial,
    slave_id: int = ECTDS_SLAVE_ID,
    start_register: int = ECTDS_START_REGISTER,
    register_count: int = ECTDS_REGISTER_COUNT,
) -> tuple[int, ...]:
    """Read Modbus Function 04 input registers from ECTDS10 with full frame & CRC validation."""
    request = bytes(
        [
            slave_id,
            0x04,
            (start_register >> 8) & 0xFF,
            start_register & 0xFF,
            (register_count >> 8) & 0xFF,
            register_count & 0xFF,
        ]
    )
    request += struct.pack("<H", crc16(request))

    ser.reset_input_buffer()
    ser.write(request)
    ser.flush()

    header = ser.read(3)
    if len(header) != 3:
        raise TimeoutError("No response from ECTDS10")
    if header[0] != slave_id:
        raise ValueError(f"Incorrect slave ID: {header[0]}")
    if header[1] == 0x84:
        exception = ser.read(2)
        raise ValueError(f"Modbus exception: {exception.hex()}")
    if header[1] != 0x04:
        raise ValueError(f"Unexpected function code: {header[1]}")

    byte_count = header[2]
    expected_bytes = register_count * 2
    if byte_count != expected_bytes:
        raise ValueError(f"Unexpected byte count: {byte_count} != {expected_bytes}")

    payload = ser.read(byte_count + 2)
    if len(payload) != byte_count + 2:
        raise TimeoutError("Incomplete Modbus response")

    response = header + payload
    received_crc = struct.unpack("<H", response[-2:])[0]
    calculated_crc = crc16(response[:-2])
    if received_crc != calculated_crc:
        raise ValueError("CRC verification failed")

    return struct.unpack(f">{register_count}H", response[3:-2])


def decode_ectds_registers(registers: tuple[int, ...]) -> dict[str, Any]:
    """Decode raw ECTDS10 input registers into temperature, EC, salinity, and TDS."""
    temp_raw = struct.unpack(">h", struct.pack(">H", registers[0]))[0]
    return {
        "temperature": round(temp_raw / 100.0, 2),
        "ec": int(registers[2]),
        "salinity": int(registers[3]),
        "tds": int(registers[4]),
    }


def parse_nmea_sentence(raw: str) -> Optional[dict[str, Any]]:
    """Parse an NMEA GGA or RMC sentence into a normalized GPS update dict."""
    if not raw or not raw.startswith("$"):
        return None
    try:
        msg = pynmea2.parse(raw)
    except (pynmea2.ParseError, ValueError, TypeError):
        return None

    if msg.sentence_type == "GGA":
        quality = int(msg.gps_qual or 0)
        if quality > 0 and msg.latitude is not None and msg.longitude is not None:
            return {
                "gps_fix": True,
                "latitude": float(msg.latitude),
                "longitude": float(msg.longitude),
                "altitude": float(msg.altitude) if msg.altitude not in (None, "") else None,
                "satellites": int(msg.num_sats) if msg.num_sats not in (None, "") else None,
            }
        return {"gps_fix": False}

    if msg.sentence_type == "RMC":
        if msg.status == "A" and msg.latitude is not None and msg.longitude is not None:
            return {
                "gps_fix": True,
                "latitude": float(msg.latitude),
                "longitude": float(msg.longitude),
            }
        if msg.status == "V":
            return {"gps_fix": False}

    return None


class BaseSensorDriver:
    """Lifecycle interface for on-demand water quality sensors."""

    option_name: str = ""
    mode: str = "hardware"

    def activate(self) -> None:
        """Open hardware device or prepare sensor stream."""

    def read_sample(self) -> dict[str, float | int]:
        """Read a single validated measurement dictionary."""
        raise NotImplementedError

    def deactivate(self) -> None:
        """Release hardware handles cleanly."""


class EctdsSensorDriver(BaseSensorDriver):
    """On-demand Modbus RTU driver for the ECTDS10 sensor."""

    option_name = "ectds"

    def __init__(self, port: str = ECTDS_PORT, baud: int = ECTDS_BAUD, mock: Optional[bool] = None):
        self.port = port
        self.baud = baud
        self.mock = is_mock_mode() if mock is None else mock
        self._ser: Optional[serial.Serial] = None
        self.mode = "simulated" if self.mock else "hardware"

    def activate(self) -> None:
        if self.mock:
            self.mode = "simulated"
            return
        self._ser = serial.Serial(
            self.port,
            self.baud,
            bytesize=8,
            parity="N",
            stopbits=1,
            timeout=2,
        )
        self.mode = "hardware"

    def read_sample(self) -> dict[str, float | int]:
        if self.mock:
            return {
                "temperature": round(24.5 + random.uniform(-0.8, 0.8), 2),
                "ec": int(420 + random.uniform(-20, 25)),
                "salinity": int(210 + random.uniform(-10, 15)),
                "tds": int(275 + random.uniform(-12, 18)),
            }
        if self._ser is None or not self._ser.is_open:
            self.activate()
        assert self._ser is not None
        registers = read_ectds_registers(self._ser)
        return decode_ectds_registers(registers)

    def deactivate(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            finally:
                self._ser = None


class FluorescenceSensorDriver(BaseSensorDriver):
    """On-demand USB camera fluorescence microplastic detector with mock fallback."""

    option_name = "fluorescence"

    def __init__(self, camera_index: int = CAMERA_INDEX, mock: Optional[bool] = None):
        self.camera_index = camera_index
        self.force_mock = is_mock_mode() if mock is None else mock
        self._cap = None
        self.mode = "simulated"

    def activate(self) -> None:
        if self.force_mock or cv2 is None or np is None:
            self.mode = "simulated"
            return
        cap = cv2.VideoCapture(self.camera_index)
        if cap is not None and cap.isOpened():
            self._cap = cap
            self.mode = "camera"
        else:
            if cap is not None:
                cap.release()
            self._cap = None
            self.mode = "simulated"

    def read_sample(self) -> dict[str, float | int]:
        if self._cap is not None and cv2 is not None and np is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                raise RuntimeError("Failed to read frame from fluorescence camera")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            particles = sum(1 for c in contours if 4 <= cv2.contourArea(c) <= 5000)
            intensity = round(float(np.mean(gray)), 2)
            return {
                "microplastics": int(particles),
                "fluorescence_rfu": intensity,
            }

        return {
            "microplastics": random.randint(4, 18),
            "fluorescence_rfu": round(random.uniform(110.0, 240.0), 2),
        }

    def deactivate(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None


class TurbiditySensorDriver(BaseSensorDriver):
    """On-demand serial turbidity sensor driver with simulated fallback when absent."""

    option_name = "turbidity"

    def __init__(self, port: str = TURBIDITY_PORT, baud: int = TURBIDITY_BAUD, mock: Optional[bool] = None):
        self.port = port
        self.baud = baud
        self.force_mock = is_mock_mode() if mock is None else mock
        self._ser: Optional[serial.Serial] = None
        self.mode = "simulated"

    def activate(self) -> None:
        if self.force_mock:
            self.mode = "simulated"
            return
        try:
            self._ser = serial.Serial(self.port, self.baud, timeout=1.5)
            self.mode = "serial"
        except serial.SerialException:
            self._ser = None
            self.mode = "simulated"

    def read_sample(self) -> dict[str, float | int]:
        if self._ser is not None and self._ser.is_open:
            raw = self._ser.readline().decode("ascii", errors="replace").strip()
            if not raw:
                raise TimeoutError("No turbidity reading received")
            if raw.startswith("{"):
                parsed = json.loads(raw)
                return {"turbidity": round(float(parsed["turbidity"]), 2)}
            return {"turbidity": round(float(raw), 2)}

        return {"turbidity": round(random.uniform(1.2, 6.8), 2)}

    def deactivate(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            finally:
                self._ser = None


def build_sensor_driver(option: str) -> BaseSensorDriver:
    """Factory returning the isolated sensor driver for one analysis option."""
    if option == "ectds":
        return EctdsSensorDriver()
    if option == "fluorescence":
        return FluorescenceSensorDriver()
    if option == "turbidity":
        return TurbiditySensorDriver()
    raise ValueError(f"Unknown analysis option: {option}")
