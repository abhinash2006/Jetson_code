
import serial
import struct
import time

# ECTDS10 documented factory configuration
PORT = "/dev/ttyACM0"
BAUD = 9600
SLAVE_ID = 1

START_REGISTER = 0x0000
REGISTER_COUNT = 5


def crc16(data):
    crc = 0xFFFF

    for byte in data:
        crc ^= byte

        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1

    return crc


def read_ectds(ser):

    # Function 04: Read Input Registers
    request = bytes([
        SLAVE_ID,
        0x04,
        0x00, 0x00,
        0x00, 0x05
    ])

    checksum = crc16(request)
    request += struct.pack("<H", checksum)

    ser.reset_input_buffer()
    ser.write(request)
    ser.flush()

    # Response: slave + function + byte count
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


def main():

    print("======================================")
    print("       ECTDS10 REGISTER TEST")
    print("======================================")

    try:

        with serial.Serial(
            PORT,
            BAUD,
            bytesize=8,
            parity="N",
            stopbits=1,
            timeout=2
        ) as ser:

            print("Serial port:", PORT)
            print("Baud rate:", BAUD)
            print("Slave ID:", SLAVE_ID)
            print("Function code: 04")
            print("Reading registers 0x0000 to 0x0004")

            while True:

                try:

                    values = read_ectds(ser)

                    # Register 0: signed temperature / 100
                    temperature_raw = struct.unpack(
                        ">h",
                        struct.pack(">H", values[0])
                    )[0]

                    temperature = temperature_raw / 100.0

                    # Register 2: EC
                    ec = values[2]

                    # Register 3: Salinity
                    salinity = values[3]

                    # Register 4: TDS
                    tds = values[4]

                    print("\n------------- LIVE READINGS -------------")

                    print("Temperature:", temperature, "°C")
                    print("EC         :", ec, "µS/cm")
                    print("Salinity   :", salinity, "mg/L")
                    print("TDS        :", tds, "mg/L")

                    print("Raw registers:", values)

                    print("------------------------------------------")

                except Exception as e:

                    print("READ ERROR:", e)

                time.sleep(2)

    except Exception as e:

        print("CONNECTION ERROR:", e)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nECTDS testing stopped.")
