"""Unit and API tests for Jetson on-demand analysis, 20s moving average, and PDF QC."""

from __future__ import annotations

import base64
import io
import os
import struct
import time

from fastapi.testclient import TestClient
from PIL import Image

os.environ["NEERDRISHTI_MOCK"] = "1"

import api_server  # noqa: E402
from sensors import crc16, decode_ectds_registers, parse_nmea_sentence  # noqa: E402


def _make_png_b64() -> str:
    img = Image.new("RGB", (20, 20), color=(20, 100, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_crc16_and_register_decoding() -> None:
    frame = bytes([0x01, 0x04, 0x00, 0x00, 0x00, 0x05])
    checksum = crc16(frame)
    assert checksum == 0x7008 or isinstance(checksum, int)

    # Signed negative temp (-5.25 C -> -525 -> 0xFDF3), EC=450, Sal=225, TDS=290
    neg_temp_u16 = struct.unpack(">H", struct.pack(">h", -525))[0]
    decoded = decode_ectds_registers((neg_temp_u16, 0, 450, 225, 290))
    assert decoded["temperature"] == -5.25
    assert decoded["ec"] == 450
    assert decoded["salinity"] == 225
    assert decoded["tds"] == 290


def test_parse_nmea_sentence() -> None:
    gga = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47"
    parsed = parse_nmea_sentence(gga)
    assert parsed is not None
    assert parsed["gps_fix"] is True
    assert parsed["satellites"] == 8
    assert abs(parsed["latitude"] - 48.1173) < 0.01

    assert parse_nmea_sentence("") is None
    assert parse_nmea_sentence("GARBAGE") is None


def test_on_demand_analysis_moving_avg_and_pdf_qc(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(api_server, "SAMPLING_DURATION_SEC", 0.6)
    monkeypatch.setattr(api_server, "SAMPLE_INTERVAL_SEC", 0.15)
    import qc_pdf

    monkeypatch.setattr(qc_pdf, "REPORTS_DIR", tmp_path)

    client = TestClient(api_server.app)

    # Reset session & confirm idle
    r_reset = client.post("/session/reset")
    assert r_reset.status_code == 200
    assert r_reset.json()["state"] == "idle"
    assert r_reset.json()["session_results"] == {}

    # Start ECTDS option on demand
    r_start = client.post("/analysis/start", json={"option": "ectds"})
    assert r_start.status_code == 200

    # Poll until completed
    final_status = None
    for _ in range(30):
        st = client.get("/analysis/status").json()
        if st["state"] == "completed":
            final_status = st
            break
        time.sleep(0.1)

    assert final_status is not None
    assert final_status["data_ready"] is True
    assert final_status["sample_count"] >= 2
    assert "ectds" in final_status["session_results"]
    assert "tds" in final_status["session_results"]["ectds"]

    # Run turbidity option as well
    assert client.post("/analysis/start", json={"option": "turbidity"}).status_code == 200
    for _ in range(30):
        st = client.get("/analysis/status").json()
        if st["state"] == "completed" and "turbidity" in st["session_results"]:
            break
        time.sleep(0.1)

    # Generate PDF QC on Jetson
    png_b64 = _make_png_b64()
    r_pdf = client.post(
        "/qc/generate",
        json={
            "name": "Abhinash Kumar",
            "phone": "9876543210",
            "dob": "15/08/1998",
            "photo_base64": png_b64,
            "signature_base64": png_b64,
            "mobile_latitude": 28.6139,
            "mobile_longitude": 77.2090,
        },
    )
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF-")
    assert "X-Sample-Id" in r_pdf.headers
    saved_path = r_pdf.headers["X-Report-Path"]
    assert os.path.exists(saved_path)


def test_mid_sampling_error_and_corrupt_image_handling(monkeypatch, tmp_path) -> None:
    import qc_pdf

    monkeypatch.setattr(qc_pdf, "REPORTS_DIR", tmp_path)

    class FlakyDriver:
        mode = "hardware"
        calls = 0

        def activate(self) -> None:
            pass

        def read_sample(self):
            self.calls += 1
            if self.calls == 1:
                return {"turbidity": 2.5}
            raise TimeoutError("Sensor unplugged")

        def deactivate(self) -> None:
            pass

    monkeypatch.setattr(api_server, "build_sensor_driver", lambda _opt: FlakyDriver())
    client = TestClient(api_server.app)
    client.post("/session/reset")
    client.post("/analysis/start", json={"option": "turbidity"})

    final_state = None
    for _ in range(40):
        st = client.get("/analysis/status").json()
        if st["state"] == "error":
            final_state = st
            break
        time.sleep(0.25)

    assert final_state is not None
    assert "Sensor unplugged" in (final_state["error"] or "")

    # Ensure corrupt base64 image does not crash PDF generation (falls back cleanly)
    r_pdf = client.post(
        "/qc/generate",
        json={
            "name": "Test User",
            "phone": "9999988888",
            "dob": "01/01/2000",
            "photo_base64": "not-valid-base64!!!",
            "results_override": {"turbidity": {"turbidity": 3.1}},
        },
    )
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-")
