import json
import base64
import numpy as np
import cv2
from fastapi import WebSocket, WebSocketDisconnect
from backend.utils.inference import PPEDetector
from backend.utils.visualizer import frame_to_base64, base64_to_frame, resize_frame

async def websocket_stream(websocket: WebSocket, detector: PPEDetector):
    """
    Handles a WebSocket connection for real-time PPE detection.

    Protocol:
      Client sends: JSON { "frame": "<base64 jpeg>" }
      Server sends: JSON { "frame": "<base64 annotated jpeg>", "stats": {...}, "detections": [...] }
    """
    await websocket.accept()
    print("WebSocket client connected")

    try:
        while True:
            # Receive frame from client
            data = await websocket.receive_text()
            payload = json.loads(data)

            if "frame" not in payload:
                await websocket.send_text(json.dumps({"error": "No frame in payload"}))
                continue

            # Decode frame
            frame = base64_to_frame(payload["frame"])
            frame = resize_frame(frame, max_width=960)

            # Run inference
            result = detector.predict(frame)

            # Encode annotated frame
            annotated_b64 = frame_to_base64(result["frame"])

            # Send back
            await websocket.send_text(json.dumps({
                "frame": annotated_b64,
                "stats": result["stats"],
                "detections": result["detections"]
            }))

    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")
        await websocket.close()
