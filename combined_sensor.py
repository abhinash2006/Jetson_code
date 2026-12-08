
import serial
import struct
import time
import threading
import sys
from datetime import datetime
import pynmea2


# ==========================================
# NEER DRISHTI - SENSOR CONFIGURATION
# ==========================================

# GPS configuration
GPS_PORT = "/dev/ttyUSB0"
GPS_BAUD = 9600

# ECTDS10 configuration
ECTDS_PORT = "/dev/ttyACM0"
ECTDS_BAUD = 9600
SLAVE_ID = 1

START_REGISTER = 0x0000
REGISTER_COUNT = 5

# Shared application state
lock = threading.Lock()
stop_event = threading.Event()

data = {
    "gps_connected": False,
    "gps_fix": False,
    "latitude": None,
    "longitude": None,
    "altitude": None,
    "satellites": None,
    "gps_raw": "",
    "gps_error": "Waiting for GPS",

    "ectds_connected": False,
    "temperature": None,
    "ec": None,
    "salinity": None,
    "tds": None,
    "raw_registers": None,
    "ectds_error": "Waiting for ECTDS10"
}


# ==========================================
# MODBUS CRC16
# ==========================================

def crc16(data_bytes):
    crc = 0xFFFF

    for byte in data_bytes:
        crc ^= byte

        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1

    return crc


# ==========================================
# ECTDS10 REGISTER READING
# ==========================================

def read_ectds(ser):

    # Function 04: Read Input Registers
    request = bytes([
        SLAVE_ID,
        0x04,
        0x00, 0x00,
        0x00, REGISTER_COUNT
    ])

    checksum = crc16(request)
    request += struct.pack("<H", checksum)

    ser.reset_input_buffer()
    ser.write(request)
    ser.flush()

    header = ser.read(3)

    if len(header) != 3:
        raise TimeoutError("No response from ECTDS10")

    if header[0] != SLAVE_ID:
        raise ValueError("Incorrect slave ID")

    if header[1] == 0x84:
        exception = ser.read(2)
        raise ValueError(
            "Modbus exception: " + exception.hex()
        )

    if header[1] != 0x04:
        raise ValueError("Unexpected function code")

    byte_count = header[2]

    if byte_count != REGISTER_COUNT * 2:
        raise ValueError("Unexpected response length")

    payload = ser.read(byte_count + 2)

    if len(payload) != byte_count + 2:
        raise TimeoutError("Incomplete Modbus response")

    response = header + payload

    received_crc = struct.unpack("<H", response[-2:])[0]
    calculated_crc = crc16(response[:-2])

    if received_crc != calculated_crc:
        raise ValueError("CRC verification failed")

    registers = struct.unpack(
        ">5H",
        response[3:-2]
    )

    return registers


# ==========================================
# GPS THREAD
# ==========================================

def gps_worker():

    while not stop_event.is_set():

        try:
            with serial.Serial(
                GPS_PORT,
                GPS_BAUD,
                timeout=1
            ) as gps:

                with lock:
                    data["gps_connected"] = True
                    data["gps_error"] = "Connected"

                while not stop_event.is_set():

                    raw = gps.readline().decode(
                        "ascii",
                        errors="replace"
                    ).strip()

                    if not raw:
                        continue

                    with lock:
                        data["gps_raw"] = raw

                    try:
                        msg = pynmea2.parse(raw)

                        # GGA contains position, altitude,
                        # satellite count and fix quality.
                        if msg.sentence_type == "GGA":

                            quality = int(msg.gps_qual or 0)

                            with lock:

                                if quality > 0:
                                    data["gps_fix"] = True
                                    data["latitude"] = msg.latitude
                                    data["longitude"] = msg.longitude
                                    data["altitude"] = msg.altitude
                                    data["satellites"] = msg.num_sats
                                    data["gps_error"] = "GPS fix available"

                                else:
                                    data["gps_fix"] = False
                                    data["gps_error"] = "Waiting for GPS fix"

                        # RMC provides another position and
                        # a valid/invalid navigation status.
                        elif msg.sentence_type == "RMC":

                            with lock:

                                if msg.status == "A":
                                    data["latitude"] = msg.latitude
                                    data["longitude"] = msg.longitude

                                elif msg.status == "V":
                                    data["gps_fix"] = False
                                    data["gps_error"] = "No GPS fix"

                    except (pynmea2.ParseError, ValueError, TypeError):
                        pass

        except serial.SerialException as error:

            with lock:
                data["gps_connected"] = False
                data["gps_error"] = str(error)

            stop_event.wait(3)

        except Exception as error:

            with lock:
                data["gps_connected"] = False
                data["gps_error"] = str(error)

            stop_event.wait(3)

    with lock:
        data["gps_connected"] = False


# ==========================================
# ECTDS10 THREAD
# ==========================================

def ectds_worker():

    while not stop_event.is_set():

        try:
            with serial.Serial(
                ECTDS_PORT,
                ECTDS_BAUD,
                bytesize=8,
                parity="N",
                stopbits=1,
                timeout=2
            ) as ser:

                with lock:
                    data["ectds_connected"] = True
                    data["ectds_error"] = "Connected"

                while not stop_event.is_set():

                    try:
                        values = read_ectds(ser)

                        # Register 0: signed temperature / 100
                        temperature_raw = struct.unpack(
                            ">h",
                            struct.pack(">H", values[0])
                        )[0]

                        temperature = temperature_raw / 100.0

                        # Preserve the register mapping
                        # from your tested ECTDS10 script.
                        ec = values[2]
                        salinity = values[3]
                        tds = values[4]

                        with lock:
                            data["temperature"] = temperature
                            data["ec"] = ec
                            data["salinity"] = salinity
                            data["tds"] = tds
                            data["raw_registers"] = values
                            data["ectds_error"] = "Reading successful"

                    except Exception as error:

                        with lock:
                            data["ectds_error"] = str(error)

                    stop_event.wait(2)

        except serial.SerialException as error:

            with lock:
                data["ectds_connected"] = False
                data["ectds_error"] = str(error)

            stop_event.wait(3)

        except Exception as error:

            with lock:
                data["ectds_connected"] = False
                data["ectds_error"] = str(error)

            stop_event.wait(3)

    with lock:
        data["ectds_connected"] = False


# ==========================================
# LIVE TERMINAL DASHBOARD
# ==========================================

def display_dashboard():

    while not stop_event.is_set():

        with lock:
            snapshot = data.copy()

        # Clear terminal screen
        sys.stdout.write("\033[2J\033[H")

        print("=" * 60)
        print("          NEER DRISHTI - SENSOR DASHBOARD")
        print("=" * 60)

        print("\nGPS SENSOR")
        print("-" * 60)

        print(
            "Connection :",
            "CONNECTED" if snapshot["gps_connected"] else "DISCONNECTED"
        )

        print(
            "GPS Fix    :",
            "VALID" if snapshot["gps_fix"] else "NO FIX"
        )

        print(
            "Latitude   :",
            snapshot["latitude"]
            if snapshot["latitude"] is not None else "Waiting..."
        )

        print(
            "Longitude  :",
            snapshot["longitude"]
            if snapshot["longitude"] is not None else "Waiting..."
        )

        print(
            "Altitude   :",
            str(snapshot["altitude"]) + " m"
            if snapshot["altitude"] is not None else "Waiting..."
        )

        print(
            "Satellites :",
            snapshot["satellites"]
            if snapshot["satellites"] is not None else "Waiting..."
        )

        print("GPS Status :", snapshot["gps_error"])

        print("\nECTDS10 SENSOR")
        print("-" * 60)

        print(
            "Connection :",
            "CONNECTED" if snapshot["ectds_connected"] else "DISCONNECTED"
        )

        print(
            "Temperature:",
            str(snapshot["temperature"]) + " °C"
            if snapshot["temperature"] is not None else "Waiting..."
        )

        print(
            "EC         :",
            str(snapshot["ec"]) + " µS/cm"
            if snapshot["ec"] is not None else "Waiting..."
        )

        print(
            "Salinity   :",
            str(snapshot["salinity"]) + " mg/L"
            if snapshot["salinity"] is not None else "Waiting..."
        )

        print(
            "TDS        :",
            str(snapshot["tds"]) + " mg/L"
            if snapshot["tds"] is not None else "Waiting..."
        )

        print("ECTDS Status:", snapshot["ectds_error"])

        print("\n" + "-" * 60)
        print("GPS Raw Data:")
        print(snapshot["gps_raw"] or "Waiting for NMEA data")

        print("\nECTDS Raw Registers:")
        print(snapshot["raw_registers"] or "Waiting for sensor data")

        print("\nUpdated:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        print("Press CTRL+C to stop both sensors.")

        sys.stdout.flush()
        stop_event.wait(1)


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    print("Starting NEER DRISHTI integrated sensor system...")

    gps_thread = threading.Thread(
        target=gps_worker,
        name="GPS-Thread",
        daemon=True
    )

    ectds_thread = threading.Thread(
        target=ectds_worker,
        name="ECTDS-Thread",
        daemon=True
    )

    gps_thread.start()
    ectds_thread.start()

    try:
        display_dashboard()

    except KeyboardInterrupt:
        pass

    finally:
        print("\n\nStopping sensor system...")

        stop_event.set()

        gps_thread.join(timeout=4)
        ectds_thread.join(timeout=4)

        print("NEER DRISHTI sensor system stopped safely.")


if __name__ == "__main__":
    main()
