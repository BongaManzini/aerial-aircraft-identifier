#!/usr/bin/env python3
"""
AeroScan AI — Web Application & YOLO Inference Server.

Serves the AeroScan AI web interface (index.html) and exposes POST /api/detect
for real-time aircraft & aerial object detection using Ultralytics YOLO
trained/configured on the DOTA dataset.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
CUSTOM_YOLO_WEIGHTS = BASE_DIR / "models" / "aeroscan_yolo_dota.pt"
FALLBACK_OBB_WEIGHTS = BASE_DIR / "models" / "yolov8n-obb.pt"

_YOLO_MODEL = None
_YOLO_MODEL_NAME = ""


def get_yolo_model():
    """Lazy-load the Ultralytics YOLO model (custom DOTA weights or pretrained DOTA OBB)."""
    global _YOLO_MODEL, _YOLO_MODEL_NAME
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL, _YOLO_MODEL_NAME

    from ultralytics import YOLO

    if CUSTOM_YOLO_WEIGHTS.is_file():
        _YOLO_MODEL = YOLO(str(CUSTOM_YOLO_WEIGHTS))
        _YOLO_MODEL_NAME = f"YOLOv8-DOTA ({CUSTOM_YOLO_WEIGHTS.name})"
    elif FALLBACK_OBB_WEIGHTS.is_file():
        _YOLO_MODEL = YOLO(str(FALLBACK_OBB_WEIGHTS))
        _YOLO_MODEL_NAME = "YOLOv8n-OBB (DOTA pretrained)"
    else:
        # yolov8n-obb.pt is natively pretrained on DOTA-v1.0 (plane, helicopter, etc.)
        _YOLO_MODEL = YOLO("yolov8n-obb.pt")
        _YOLO_MODEL_NAME = "YOLOv8n-OBB (DOTA pretrained)"
    return _YOLO_MODEL, _YOLO_MODEL_NAME


def run_yolo_inference(img_rgb: np.ndarray, conf: float = 0.25) -> Dict[str, Any]:
    """Run Ultralytics YOLO detection on an RGB numpy image."""
    model, model_name = get_yolo_model()
    h, w = img_rgb.shape[:2]
    imgsz = 1024 if max(h, w) >= 1024 else 640

    t0 = time.perf_counter()
    results = model.predict(source=img_rgb, conf=conf, imgsz=imgsz, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    detections: List[Dict[str, Any]] = []
    if results:
        r = results[0]
        names = r.names
        if getattr(r, "obb", None) is not None and r.obb is not None and len(r.obb) > 0:
            xyxyxyxy = r.obb.xyxyxyxy.cpu().numpy()
            confs = r.obb.conf.cpu().numpy()
            clss = r.obb.cls.cpu().numpy().astype(int)
            for poly, c, cls_id in zip(xyxyxyxy, confs, clss):
                xs = poly[:, 0]
                ys = poly[:, 1]
                detections.append(
                    {
                        "class": str(names[cls_id]),
                        "confidence": round(float(c), 4),
                        "x1": round(float(xs.min()), 1),
                        "y1": round(float(ys.min()), 1),
                        "x2": round(float(xs.max()), 1),
                        "y2": round(float(ys.max()), 1),
                        "polygon": [[round(float(px), 1), round(float(py), 1)] for px, py in poly],
                    }
                )
        elif getattr(r, "boxes", None) is not None and r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            for box, c, cls_id in zip(xyxy, confs, clss):
                detections.append(
                    {
                        "class": str(names[cls_id]),
                        "confidence": round(float(c), 4),
                        "x1": round(float(box[0]), 1),
                        "y1": round(float(box[1]), 1),
                        "x2": round(float(box[2]), 1),
                        "y2": round(float(box[3]), 1),
                    }
                )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return {
        "model": model_name,
        "inference_ms": round(elapsed_ms, 1),
        "image_width": w,
        "image_height": h,
        "count": len(detections),
        "detections": detections,
    }


class AeroScanHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            _, model_name = get_yolo_model()
            self._send_json(200, {"status": "ok", "model": model_name})
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/detect":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))
            data_url = payload.get("image", "")
            if "," in data_url:
                data_url = data_url.split(",", 1)[1]
            img_bytes = base64.b64decode(data_url)
            img_rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
            conf = float(payload.get("conf", 0.25))
            result = run_yolo_inference(img_rgb, conf=conf)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), AeroScanHandler)
    print(f"AeroScan AI Web Server running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
