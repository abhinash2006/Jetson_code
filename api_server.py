"""FastAPI server for NeerDrishti Jetson edge: on-demand sensor analysis, 20s moving average, and PDF QC."""

from __future__ import annotations

import threading
import time
from typing import Any, Literal, Optional

import serial
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from qc_pdf import generate_qc_pdf
from sensors import (
    GPS_BAUD,
    GPS_PORT,
    build_sensor_driver,
    is_mock_mode,
    parse_nmea_sentence,
)

SAMPLING_DURATION_SEC = 20.0
SAMPLE_INTERVAL_SEC = 0.5
VALID_OPTIONS = ("ectds", "fluorescence", "turbidity")


class StartAnalysisRequest(BaseModel):
    option: Literal["ectds", "fluorescence", "turbidity"]


class QcGenerateRequest(BaseModel):
    name: str = Field(..., min_length=1)
    phone: str = Field(..., min_length=4)
    dob: str = Field(..., min_length=1)
    photo_base64: Optional[str] = None
    signature_base64: Optional[str] = None
    mobile_latitude: Optional[float] = None
    mobile_longitude: Optional[float] = None
    results_override: Optional[dict[str, dict[str, Any]]] = None


def compute_moving_average(samples: list[dict[str, float | int]]) -> dict[str, float | int]:
    """Compute per-field arithmetic moving average across the collected sample window."""
    if not samples:
        return {}
    keys = samples[0].keys()
    averaged: dict[str, float | int] = {}
    for key in keys:
        vals = [float(s[key]) for s in samples if key in s and s[key] is not None]
        if not vals:
            continue
        avg = sum(vals) / len(vals)
        averaged[key] = round(avg, 2)
    return averaged


class AnalysisManager:
    """Coordinates on-demand sensor/camera activation, synchronized 20s timer, and QC session state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gps_stop = threading.Event()
        self._gps_state: dict[str, Any] = {
            "gps_connected": False,
            "gps_fix": False,
            "latitude": None,
            "longitude": None,
            "satellites": None,
            "gps_error": "Waiting for GPS",
        }

        self._active_stop: Optional[threading.Event] = None
        self._active_thread: Optional[threading.Thread] = None
        self._run_id: int = 0

        self._option: Optional[str] = None
        self._state: str = "idle"  # idle | waiting_for_data | sampling | completed | error
        self._mode: Optional[str] = None
        self._error: Optional[str] = None
        self._data_ready: bool = False
        self._timer_started_at: Optional[float] = None
        self._samples: list[dict[str, float | int]] = []
        self._latest_reading: dict[str, float | int] = {}
        self._moving_average: dict[str, float | int] = {}
        self._session_results: dict[str, dict[str, Any]] = {}

    def start_gps_worker(self) -> None:
        threading.Thread(target=self._gps_loop, name="GPS-Worker", daemon=True).start()

    def _gps_loop(self) -> None:
        if is_mock_mode():
            with self._lock:
                self._gps_state.update(
                    {
                        "gps_connected": True,
                        "gps_fix": True,
                        "latitude": 28.6139,
                        "longitude": 77.2090,
                        "satellites": 9,
                        "gps_error": "Simulated GPS fix",
                    }
                )
            return

        while not self._gps_stop.is_set():
            try:
                with serial.Serial(GPS_PORT, GPS_BAUD, timeout=1) as gps:
                    with self._lock:
                        self._gps_state["gps_connected"] = True
                        self._gps_state["gps_error"] = "Connected"

                    while not self._gps_stop.is_set():
                        raw = gps.readline().decode("ascii", errors="replace").strip()
                        update = parse_nmea_sentence(raw)
                        if update is not None:
                            with self._lock:
                                self._gps_state.update(update)
                                self._gps_state["gps_error"] = (
                                    "GPS fix available"
                                    if self._gps_state.get("gps_fix")
                                    else "Waiting for GPS fix"
                                )
            except Exception as exc:
                with self._lock:
                    self._gps_state["gps_connected"] = False
                    self._gps_state["gps_fix"] = False
                    self._gps_state["gps_error"] = str(exc)
                self._gps_stop.wait(3)

    def start_analysis(self, option: str) -> dict[str, Any]:
        if option not in VALID_OPTIONS:
            raise ValueError(f"Unsupported option: {option}")

        self.stop_analysis(reset_to_idle=False)

        with self._lock:
            self._run_id += 1
            run_id = self._run_id
            stop_evt = threading.Event()
            self._active_stop = stop_evt
            self._option = option
            self._state = "waiting_for_data"
            self._mode = None
            self._error = None
            self._data_ready = False
            self._timer_started_at = None
            self._samples = []
            self._latest_reading = {}
            self._moving_average = {}

            worker = threading.Thread(
                target=self._sampling_worker,
                args=(run_id, option, stop_evt),
                name=f"Analysis-{option}-{run_id}",
                daemon=True,
            )
            self._active_thread = worker

        worker.start()
        return self.get_status()

    def stop_analysis(self, reset_to_idle: bool = True) -> dict[str, Any]:
        with self._lock:
            stop_evt = self._active_stop
            thread = self._active_thread
            self._active_stop = None
            self._active_thread = None

        if stop_evt is not None:
            stop_evt.set()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)

        if reset_to_idle:
            with self._lock:
                if self._state in ("waiting_for_data", "sampling"):
                    self._state = "idle"
                    self._data_ready = False
                    self._timer_started_at = None
        return self.get_status()

    def reset_session(self) -> dict[str, Any]:
        self.stop_analysis(reset_to_idle=True)
        with self._lock:
            self._option = None
            self._state = "idle"
            self._mode = None
            self._error = None
            self._data_ready = False
            self._timer_started_at = None
            self._samples = []
            self._latest_reading = {}
            self._moving_average = {}
            self._session_results = {}
        return self.get_status()

    def _sampling_worker(self, run_id: int, option: str, stop_evt: threading.Event) -> None:
        driver = build_sensor_driver(option)
        consecutive_errors = 0
        try:
            driver.activate()
            with self._lock:
                if run_id != self._run_id:
                    return
                self._mode = driver.mode

            while not stop_evt.is_set():
                try:
                    reading = driver.read_sample()
                    consecutive_errors = 0
                except Exception as exc:
                    consecutive_errors += 1
                    with self._lock:
                        if run_id != self._run_id:
                            return
                        self._error = str(exc)
                        if self._data_ready and consecutive_errors >= 5:
                            self._state = "error"
                            break
                        if not self._data_ready:
                            self._state = "waiting_for_data"
                    stop_evt.wait(0.8)
                    continue

                now = time.monotonic()
                with self._lock:
                    if run_id != self._run_id:
                        return
                    self._error = None
                    if not self._data_ready:
                        self._data_ready = True
                        self._timer_started_at = now
                        self._state = "sampling"

                    self._samples.append(reading)
                    self._latest_reading = dict(reading)
                    self._moving_average = compute_moving_average(self._samples)

                    assert self._timer_started_at is not None
                    elapsed = now - self._timer_started_at
                    if elapsed >= SAMPLING_DURATION_SEC:
                        self._state = "completed"
                        self._session_results[option] = {
                            **self._moving_average,
                            "sample_count": len(self._samples),
                            "mode": driver.mode,
                        }
                        break

                stop_evt.wait(SAMPLE_INTERVAL_SEC)
        except Exception as exc:
            with self._lock:
                if run_id == self._run_id:
                    self._state = "error"
                    self._error = str(exc)
        finally:
            driver.deactivate()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            elapsed = 0.0
            remaining = SAMPLING_DURATION_SEC
            if self._timer_started_at is not None:
                if self._state == "completed":
                    elapsed = SAMPLING_DURATION_SEC
                    remaining = 0.0
                elif self._state == "sampling":
                    elapsed = min(SAMPLING_DURATION_SEC, max(0.0, time.monotonic() - self._timer_started_at))
                    remaining = max(0.0, SAMPLING_DURATION_SEC - elapsed)

            return {
                "option": self._option,
                "state": self._state,
                "mode": self._mode,
                "error": self._error,
                "data_ready": self._data_ready,
                "duration_sec": SAMPLING_DURATION_SEC,
                "elapsed_sec": round(elapsed, 2),
                "remaining_sec": round(remaining, 2),
                "sample_count": len(self._samples),
                "latest_reading": dict(self._latest_reading),
                "moving_average": dict(self._moving_average),
                "session_results": {k: dict(v) for k, v in self._session_results.items()},
                "gps": dict(self._gps_state),
                "mock_mode": is_mock_mode(),
            }

    def get_legacy_telemetry(self) -> dict[str, Any]:
        """Thread-safe snapshot compatible with legacy GET /telemetry consumers."""
        with self._lock:
            ectds = self._session_results.get("ectds") or (
                self._moving_average if self._option == "ectds" else {}
            )
            return {
                "gps_connected": self._gps_state["gps_connected"],
                "latitude": self._gps_state["latitude"] or 0.0,
                "longitude": self._gps_state["longitude"] or 0.0,
                "satellites": self._gps_state["satellites"] or 0,
                "ectds_connected": bool(ectds),
                "temperature": ectds.get("temperature", 0.0),
                "ec": ectds.get("ec", 0),
                "salinity": ectds.get("salinity", 0),
                "tds": ectds.get("tds", 0),
            }

    def resolve_gps_string(self, mobile_lat: Optional[float], mobile_lon: Optional[float]) -> str:
        with self._lock:
            if self._gps_state.get("gps_fix") and self._gps_state.get("latitude") is not None:
                lat = float(self._gps_state["latitude"])
                lon = float(self._gps_state["longitude"])
                return f"{lat:.4f} deg, {lon:.4f} deg (Jetson GPS)"
        if mobile_lat is not None and mobile_lon is not None:
            return f"{mobile_lat:.4f} deg, {mobile_lon:.4f} deg (Mobile GPS)"
        return "Location Unavailable"


manager = AnalysisManager()
manager.start_gps_worker()

app = FastAPI(title="NeerDrishti Jetson QC API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Sample-Id", "X-Report-Path"],
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    status = manager.get_status()
    return {
        "status": "ok",
        "mock_mode": status["mock_mode"],
        "gps": status["gps"],
        "active_option": status["option"],
        "state": status["state"],
    }


@app.post("/analysis/start")
def start_analysis(req: StartAnalysisRequest) -> dict[str, Any]:
    return manager.start_analysis(req.option)


@app.post("/analysis/stop")
def stop_analysis() -> dict[str, Any]:
    return manager.stop_analysis(reset_to_idle=True)


@app.get("/analysis/status")
def get_analysis_status() -> dict[str, Any]:
    return manager.get_status()


@app.post("/session/reset")
def reset_session() -> dict[str, Any]:
    return manager.reset_session()


@app.post("/qc/generate")
def generate_qc_report(req: QcGenerateRequest) -> Response:
    status = manager.get_status()
    results = req.results_override or status["session_results"]
    if not results:
        raise HTTPException(
            status_code=400,
            detail="No completed analysis results available. Run at least one sensor test first.",
        )

    gps_text = manager.resolve_gps_string(req.mobile_latitude, req.mobile_longitude)
    pdf_bytes, saved_path, sample_id = generate_qc_pdf(
        name=req.name.strip(),
        phone=req.phone.strip(),
        dob=req.dob.strip(),
        gps_location=gps_text,
        session_results=results,
        photo_base64=req.photo_base64,
        signature_base64=req.signature_base64,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "X-Sample-Id": sample_id,
            "X-Report-Path": saved_path,
            "Content-Disposition": f'attachment; filename="{sample_id}.pdf"',
        },
    )


@app.get("/telemetry")
def get_telemetry() -> dict[str, Any]:
    return manager.get_legacy_telemetry()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
