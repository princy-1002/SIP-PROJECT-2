"""
Vercel Serverless Python Entrypoint (stdlib-only, zero heavy ML dependencies).
Exposes health, runtime configuration, and architecture metadata endpoints for
the Vercel frontend while the stateful Streamlit + ML backend runs on
Streamlit Community Cloud or Render.
"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse


SUPPORTED_FAULT_CLASSES = [
    "Normal",
    "Inverter_IGBT_Fault",
    "Feedback_Sensor_Fault",
    "Grid_Anomaly",
    "Array_Partial_Shading",
    "Array_Open_Circuit",
    "Controller_Gain_Fault",
    "Controller_TimeConst_Fault",
]


def _normalize_streamlit_url(raw_url: str) -> str:
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return ""
    if not (url.startswith("http://") or url.startswith("https://")):
        return ""
    return url


def build_response_payload(path: str) -> tuple[int, dict]:
    """Route API requests cleanly without external framework overhead."""
    streamlit_url = _normalize_streamlit_url(os.environ.get("STREAMLIT_APP_URL", ""))

    if path in ("/api", "/api/", "/api/index", "/api/health"):
        return 200, {
            "status": "ok",
            "runtime": "vercel-python",
            "service": "solar-pv-fault-detection-gateway",
            "streamlit_configured": bool(streamlit_url),
        }

    if path == "/api/config":
        return 200, {
            "projectTitle": "Machine Learning-Based Solar Photovoltaic Fault Detection & Classification",
            "streamlitUrl": streamlit_url,
            "deploymentMode": "vercel-frontend + streamlit-backend",
        }

    if path == "/api/info":
        return 200, {
            "project": "Machine Learning-Based Solar Photovoltaic Fault Detection and Classification",
            "dataset": "GPVS-Faults (MPPT & IPPT grid-connected PV experiments)",
            "supportedClasses": SUPPORTED_FAULT_CLASSES,
            "pipeline": [
                "Data ingestion & validation (src/data_loader.py, src/preprocessing.py)",
                "Electrical signal & FFT analysis (src/signal_analysis.py)",
                "Window feature extraction (src/feature_engineering.py)",
                "ML classification & evaluation (src/model_training.py)",
                "Interactive Streamlit dashboard (app.py)",
            ],
            "streamlitUrl": streamlit_url,
        }

    return 404, {
        "error": "Not Found",
        "path": path,
        "availableEndpoints": ["/api/health", "/api/config", "/api/info"],
    }


class handler(BaseHTTPRequestHandler):
    """Vercel Python serverless handler."""

    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_json(204, {})

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        status_code, payload = build_response_payload(parsed.path)
        self._send_json(status_code, payload)
