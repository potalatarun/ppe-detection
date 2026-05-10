import cv2
import numpy as np
import base64

def frame_to_base64(frame: np.ndarray) -> str:
    """Convert a BGR numpy frame to base64 JPEG string for WebSocket streaming."""
    _, buffer = cv2.imencode(
        ".jpg", frame,
        [cv2.IMWRITE_JPEG_QUALITY, 80]  # 80% quality — good balance for streaming
    )
    return base64.b64encode(buffer).decode("utf-8")

def base64_to_frame(b64_string: str) -> np.ndarray:
    """Convert base64 string back to BGR numpy frame."""
    img_data = base64.b64decode(b64_string)
    np_arr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

def resize_frame(frame: np.ndarray, max_width: int = 640) -> np.ndarray:
    """Resize frame keeping aspect ratio — reduces WebSocket payload size."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h))
