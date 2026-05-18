"""
JPMC Defect Scanner — FastAPI Server (Two-Stage Pipeline)
----------------------------------------------------------
Stage 1: Classifier   (best_classifier.pt) → good | bad
Stage 2: Segmentation (best_segment.pt)    → WV_M | WV_SS + mask polygons
          Only runs when Stage 1 = bad

Usage:
    python server.py

Requirements:
    pip install fastapi uvicorn ultralytics pillow python-dotenv
"""

import os
import io
import numpy as np
from dotenv import load_dotenv

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import uvicorn

load_dotenv()

# ---------------------------------------------------------------------------
# Model paths — update to your actual .pt locations or set via .env
# ---------------------------------------------------------------------------
CLS_MODEL_PATH = os.getenv(
    "CLS_MODEL_PATH",
    r"D:\School\OJT\DEFECT_SCANNER\best.pt"
)
SEG_MODEL_PATH = os.getenv(
    "SEG_MODEL_PATH",
    r"D:\School\OJT\DEFECT_SCANNER\best.pt"
)

# Stage 1 confidence threshold — below this, treat result as uncertain
CLS_CONF_THRESHOLD = float(os.getenv("CLS_CONF_THRESHOLD", "0.5"))

# ---------------------------------------------------------------------------
# Load models at startup
# ---------------------------------------------------------------------------
print(f"[SERVER] Loading Stage 1 classifier  : {CLS_MODEL_PATH}")
cls_model = YOLO(CLS_MODEL_PATH)

seg_model = None
if os.path.exists(SEG_MODEL_PATH):
    print(f"[SERVER] Loading Stage 2 segmentation: {SEG_MODEL_PATH}")
    seg_model = YOLO(SEG_MODEL_PATH)
    print("[SERVER] Both models loaded.\n")
else:
    print(f"[SERVER] WARNING: Segmentation model not found at: {SEG_MODEL_PATH}")
    print("[SERVER] Stage 2 will be skipped until model is available.\n")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="JPMC Defect Scanner", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "status"   : "JPMC Defect Scanner API is running",
        "pipeline" : "two-stage (classify → segment)",
        "stage1"   : CLS_MODEL_PATH,
        "stage2"   : SEG_MODEL_PATH if seg_model else "Not loaded",
        "version"  : "3.0",
    }


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """
    Two-stage inference endpoint.

    Response schema:
    {
        "status"       : "good" | "bad",
        "stage1_label" : "WV" | "defect" | ...,
        "confidence"   : 0.97,
        "defect_found" : false | true,
        "predictions"  : [
            {
                "class"      : "WV_M",
                "confidence" : 0.88,
                "x"          : 120,
                "y"          : 80,
                "width"      : 340,
                "height"     : 290,
                "mask"       : [[x1,y1],[x2,y2],...]
            }
        ],
        "image_width"  : 640,
        "image_height" : 480
    }
    """
    contents = await file.read()
    image    = Image.open(io.BytesIO(contents)).convert("RGB")
    img_w, img_h = image.size

    # ── Stage 1: Classify ────────────────────────────────────────
    cls_results = cls_model(image)[0]
    probs       = cls_results.probs
    top1_idx    = int(probs.top1)
    top1_conf   = float(probs.top1conf)
    top1_label  = cls_results.names[top1_idx]

    label_lower = top1_label.lower()
    is_good     = label_lower in ["good", "wv", "ok", "normal", "pass", "no_defect"]

    # Low-confidence → don't trigger Stage 2
    if top1_conf < CLS_CONF_THRESHOLD:
        is_good = True

    response = {
        "status"       : "good" if is_good else "bad",
        "stage1_label" : top1_label,
        "confidence"   : round(top1_conf, 4),
        "defect_found" : False,
        "predictions"  : [],
        "image_width"  : img_w,
        "image_height" : img_h,
    }

    if is_good:
        return response

    # ── Stage 2: Segmentation ────────────────────────────────────
    response["defect_found"] = True

    if seg_model is None:
        return response

    seg_results = seg_model(image, task="segment")[0]
    predictions = []
    boxes       = seg_results.boxes
    masks       = seg_results.masks   # None if no detections

    for i, box in enumerate(boxes):
        xyxy = box.xyxy[0].tolist()
        pred = {
            "class"      : seg_results.names[int(box.cls)],
            "confidence" : round(float(box.conf), 4),
            "x"          : round(xyxy[0], 1),
            "y"          : round(xyxy[1], 1),
            "width"      : round(xyxy[2], 1),
            "height"     : round(xyxy[3], 1),
            "mask"       : [],
        }

        if masks is not None and i < len(masks.xy):
            polygon = masks.xy[i]
            if polygon is not None and len(polygon) > 0:
                pred["mask"] = [
                    [round(float(pt[0]), 1), round(float(pt[1]), 1)]
                    for pt in polygon
                ]

        predictions.append(pred)

    predictions.sort(key=lambda p: p["confidence"], reverse=True)
    response["predictions"] = predictions

    return response


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
