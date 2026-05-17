# VideoTruth AI — Real AI Deepfake Video Detection & Forensics Dashboard

VideoTruth AI is a full-stack real AI deepfake video detection and video forensics dashboard. It uses a practical frame-based AI pipeline where uploaded videos are sampled into frames, analyzed with a public Hugging Face image deepfake model, and aggregated into a video-level risk score.

The project also includes production-ready integration slots for dedicated video models such as XceptionNet, EfficientNet-LSTM, 3D CNN, Video Swin Transformer, and TimeSformer.

---

## Project Overview

VideoTruth AI is designed for synthetic-video risk scoring, suspicious frame review, forensic reporting, and AI-assisted deepfake analysis.

Current real AI pipeline:

```txt
Video upload
↓
OpenCV frame extraction
↓
Hugging Face frame-level deepfake detector
↓
Face detection and frame artifact analysis
↓
Temporal consistency and segment-level risk scoring
↓
Video-level ensemble risk score
↓
Forensics dashboard and downloadable report
```

---

## Features

### Real AI and Model Features

- Real AI frame-level inference using a public Hugging Face image deepfake detector
- Model selection before prediction
- Model registry for HF Frame Model, XceptionNet, EfficientNet-LSTM, 3D CNN, Video Swin Transformer, TimeSformer, and Ensemble mode
- Face detection and face-related frame analysis
- Facial landmark inconsistency proxy scoring
- Lip-sync consistency proxy scoring
- Audio-video mismatch proxy scoring
- Temporal consistency scoring across sampled frames
- Grad-CAM-style attention-map visualization for suspicious frames
- Ensemble prediction using frame, face, temporal, and audio-video risk signals
- Long-video segment-level risk scoring
- Confidence calibration display
- Model metric dashboard with Accuracy, Precision, Recall, F1-score, EER, and AUC
- Custom model upload endpoint for `.pth`, `.pt`, `.onnx`, `.pkl`, and `.joblib` checkpoints
- ONNX Runtime integration slot for future faster deployment

### Backend and Data

- Node.js + Express API gateway
- Python FastAPI AI microservice
- OpenCV-based video frame extraction
- Local JSON detection history
- Local JSON audit logs
- Reviewer workflow endpoint
- Upload rate limiting
- Stricter video validation and file-size limits
- Swagger-style API documentation endpoint
- Dockerfile for API service
- Dockerfile for AI service
- Docker Compose support
- Prepared slots for MongoDB/PostgreSQL, RBAC, refresh tokens, cloud storage, and background queues

### Frontend and UX

- Professional cinematic black/navy + red/cyan forensic UI
- Light/dark theme toggle
- Video analyzer page
- Video player with suspicious frame timeline markers
- Frame timeline scrubber-style marker bar
- Side-by-side original video and suspicious frame review panels
- Suspicious frame cards with frame score, timestamp, face detection, and landmark-risk details
- Attention-map visualization panel
- Full report and detection history page
- Downloadable text report
- Advanced filters for detection history
- Reviewer comments and case status workflow
- Model health monitoring page
- Deployment status widget
- Responsive mobile analyst layout

---

## Tech Stack

### Frontend

- React
- Vite
- TypeScript
- Recharts
- Framer Motion
- Lucide React

### Backend

- Node.js
- Express
- TypeScript
- Multer
- Socket.IO
- Local JSON persistence

### AI Service

- Python
- FastAPI
- OpenCV
- NumPy
- Pillow
- Hugging Face Transformers
- PyTorch

---

## Demo Login

Admin:

```txt
Email: admin@videotruth.ai
Password: password123
```

Video Analyst:

```txt
Email: analyst@videotruth.ai
Password: password123
```

Forensics Reviewer:

```txt
Email: reviewer@videotruth.ai
Password: password123
```

---

## Run Locally

Install frontend and backend dependencies:

```bash
npm install
npm run install:all
```

Install Python AI service dependencies:

```bash
cd ai-service
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cd ..
```

Run the full system:

```bash
npm run dev
```

Frontend:

```txt
http://localhost:5173
```

Backend API:

```txt
http://localhost:5000
```

AI service:

```txt
http://localhost:8000
```

Health checks:

```txt
http://localhost:5000/api/health
http://localhost:8000/health
```

API docs JSON:

```txt
http://localhost:5000/api/docs
```

---

## Docker Run

Build and start API + AI service:

```bash
docker compose up --build
```

The React client is still run locally with:

```bash
cd client
npm install
npm run dev
```

---

## Project Structure

```txt
videotruth-real-ai-edition/
├── ai-service/
│   ├── main.py
│   ├── requirements.txt
│   └── Dockerfile
├── client/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── main.tsx
│   │   └── styles.css
│   ├── package.json
│   └── vite.config.ts
├── server/
│   ├── src/
│   │   └── index.ts
│   ├── package.json
│   └── Dockerfile
├── docker-compose.yml
├── package.json
├── README.md
└── .gitignore
```

---

## Current AI Status

The project performs real frame-level AI inference using a public Hugging Face image deepfake detector. Video-level detection is produced by sampling video frames and aggregating frame, face, temporal, and audio-video proxy scores.

Current status:

```txt
Frontend dashboard: Working
Backend API gateway: Working
Python FastAPI AI service: Working
Video upload: Working
Frame extraction: Working
Real frame-level AI inference: Working
Video-level aggregation: Working
Attention-map style visualization: Working
Dedicated video-model checkpoints: Integration slots prepared
Production-ready forensic authority: No
Portfolio/research prototype: Yes
```

---

## Important Limitations

- The active model is a frame-level public image deepfake detector, not a dedicated end-to-end video transformer.
- Audio-video mismatch and lip-sync scores are proxy signals unless connected to specialized audio-visual models.
- Attention maps are visual explanation-style overlays and not true gradient-based Grad-CAM from the model internals.
- Results should be treated as AI-assisted decision support, not final forensic proof.
- Performance depends on video quality, compression, face visibility, sampling rate, and model domain coverage.

---

## Future Improvements

- Connect real XceptionNet, EfficientNet-LSTM, 3D CNN, Video Swin Transformer, and TimeSformer checkpoints
- Add true face-crop model inference
- Add true lip-sync detection using audio-visual synchronization models
- Add audio embedding extraction for voice-video mismatch detection
- Add real facial landmark tracking and inconsistency detection
- Add true model-gradient Grad-CAM for suspicious frames
- Add production batch inference queue
- Add MongoDB or PostgreSQL persistence
- Add secure password hashing, JWT refresh tokens, and RBAC
- Add secure file scanning before processing uploads
- Add cloud video and extracted-frame storage
- Add PDF report generation
- Add full Swagger/OpenAPI documentation
- Add CI/CD and deployment workflow

---

## Security Notice

This project is for educational, portfolio, and research-prototype purposes only. It should not be used as a production forensic system without real model validation, secure authentication, database persistence, privacy controls, audit logging, cloud storage hardening, and expert human review.

---

## GitHub Description

A full-stack real AI deepfake video detection and video forensics dashboard built with React, TypeScript, Express, FastAPI, OpenCV, Hugging Face Transformers, Recharts, and Framer Motion for frame analysis, face manipulation review, temporal scoring, segment-level risk analysis, and synthetic-video detection.
