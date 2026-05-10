# PPE Compliance Detection System

Real-time PPE (helmet) detection using fine-tuned YOLOv8s.

## Live Demo
https://ppe-detection-7505185148.asia-south1.run.app

## Features
- Fine-tuned YOLOv8s on 5000+ construction site images
- REST API for image upload detection
- Real-time webcam inference via WebSocket (15+ FPS)
- Compliance dashboard with live stats and violation alerts
- Dockerized and deployed on GCP Cloud Run

## Stack
YOLOv8 · FastAPI · WebSocket · Docker · GCP Cloud Run · OpenCV

## Run Locally
```bash
git clone https://github.com/potalatarun/ppe-detection
cd ppe-detection
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn backend.api.main:app --reload --port 8000
```

## Results
| Metric | Score |
|--------|-------|
| mAP50 | 0.642 |
| Precision | 0.620 |
| Recall | 0.597 |
