import os
import io
import json
import numpy as np
import cv2

from fastapi import FastAPI, File, UploadFile, WebSocket, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from dotenv import load_dotenv

from backend.utils.inference import PPEDetector
from backend.utils.visualizer import frame_to_base64, resize_frame
from backend.api.websocket import websocket_stream

load_dotenv()

# ── App init ──
app = FastAPI(
    title="PPE Detection API",
    description="Real-time PPE compliance detection using YOLOv8",
    version="1.0.0"
)

# ── Load model once at startup ──
WEIGHTS_PATH = os.getenv("WEIGHTS_PATH", "model/weights/best.pt")
detector = None

@app.on_event("startup")
async def load_model():
    global detector
    if not os.path.exists(WEIGHTS_PATH):
        print(f"WARNING: weights not found at {WEIGHTS_PATH}")
        print("Place best.pt in model/weights/ and restart")
        return
    detector = PPEDetector(weights_path=WEIGHTS_PATH, conf_threshold=0.4)
    print("PPEDetector ready")

def get_detector():
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet. Add best.pt to model/weights/")
    return detector

# ── Routes ──

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": detector is not None,
        "weights_path": WEIGHTS_PATH
    }

@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """Upload an image, get back detections + compliance stats."""
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    det = get_detector()
    frame = resize_frame(frame, max_width=960)
    result = det.predict(frame)

    return JSONResponse({
        "stats": result["stats"],
        "detections": result["detections"],
        "annotated_frame": frame_to_base64(result["frame"])
    })

@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    """Upload a short video clip, get back per-frame stats summary."""
    contents = await file.read()
    tmp_path = f"/tmp/{file.filename}"

    with open(tmp_path, "wb") as f:
        f.write(contents)

    cap = cv2.VideoCapture(tmp_path)
    det = get_detector()

    frame_results = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % 5 == 0:  # process every 5th frame
            frame = resize_frame(frame, max_width=960)
            result = det.predict(frame)
            frame_results.append({
                "frame_idx": frame_idx,
                "stats": result["stats"]
            })
        frame_idx += 1

    cap.release()
    os.remove(tmp_path)

    if not frame_results:
        raise HTTPException(status_code=400, detail="Could not process video")

    # Aggregate stats
    avg_compliance = round(
        sum(r["stats"]["compliance_pct"] for r in frame_results) / len(frame_results), 1
    )
    total_violations = sum(r["stats"]["violation_count"] for r in frame_results)

    return JSONResponse({
        "frames_processed": len(frame_results),
        "avg_compliance_pct": avg_compliance,
        "total_violations_detected": total_violations,
        "frame_results": frame_results
    })

@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time webcam stream inference."""
    det = get_detector()
    await websocket_stream(websocket, det)

# ── Serve frontend ──
app.mount("/static", StaticFiles(directory="frontend/static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("frontend/static/index.html") as f:
        return f.read()
