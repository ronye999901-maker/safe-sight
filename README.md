# SafeSight 🛡️🚗
### AI-Based Traffic Near-Miss Prediction & Dynamic Risk Mapping System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

SafeSight is an end-to-end computer vision and temporal deep learning platform engineered to detect traffic near-misses, calculate surrogate safety metrics (Time-To-Collision, Post-Encroachment Time), forecast collision probability, and generate real-time dynamic risk maps for proactive urban transportation safety.

---

## 🌟 Key Architecture & Pipeline Flow

```
[ Dashcam / CCTV Video ]
          │
          ▼
[ 1. Object Detection (YOLO) & Multi-Object Tracking (ByteTrack) ]
          │
          ▼
[ 2. Kinematic & Trajectory Feature Extraction (Velocity, Acceleration, Headway) ]
          │
          ▼
[ 3. Surrogate Safety Metric Engine (TTC, PET, Closing Speed, Intersections) ]
          │
          ▼
[ 4. Temporal Sequence Modeling (LSTM / GRU / Temporal Transformer) ]
          │
          ▼
[ 5. Early Risk Prediction (0.5s - 1.5s Horizon) + SHAP/GradCAM Explainability ]
          │
          ▼
[ 6. Proactive Warnings & Dynamic GIS Hotspot Risk Mapping (FastAPI + Next.js) ]
```

---

## 📂 Repository Structure

```
safe-sight/
├── backend/            # FastAPI backend, async database ORM, REST API, Celery workers
├── frontend/           # Modern Next.js interactive risk analytics & GIS mapping dashboard
├── ml/                 # Machine Learning core: dataset adapters, safety metrics, models
│   ├── configs/        # Risk thresholds and pipeline configuration YAMLs
│   ├── datasets/       # Common Data Format adapters (Nexar, DoTA, DADA-2000, CCD)
│   ├── safety_metrics/ # Time-To-Collision (TTC), PET, and kinematic surrogate engines
│   ├── detection/      # Object detection wrappers & evaluation
│   ├── tracking/       # ByteTrack / BoT-SORT trajectory tracking
│   ├── features/       # Spatio-temporal feature extraction
│   └── models/         # Baseline, LSTM, GRU, Temporal Transformer architectures
├── data/               # Raw, processed, frame cache, and feature storage
├── experiments/        # Experiment tracking, checkpoints, ablation studies
├── scripts/            # CLI utilities for data prep, feature generation, train & eval
├── notebooks/          # Exploratory Data Analysis & research notebooks
├── docs/               # Scientific methodology, architecture, and API documentation
└── tests/              # Pytest automated test suites for Backend & ML
```

---

## 🚀 Quick Start (Development)

### 1. Environment Setup
```bash
# Clone and enter directory
cd E:\safe-sight

# Backend setup
cd backend
python -m venv venv
venv\Scripts\activate  # On Windows
pip install -r requirements.txt

# Run backend API
uvicorn app.main:app --reload --port 8000
```

### 2. Run Automated Tests
```bash
# Run backend health & schema tests
pytest tests/backend/

# Run ML surrogate safety metric tests
pytest tests/ml/
```

### 3. API Documentation
Once running, open `http://localhost:8000/docs` to view the interactive Swagger API documentation.

---

## 🔬 Scientific Methodology & Surrogate Safety Metrics
SafeSight relies on strict physical surrogate safety metrics:
- **Time-to-Collision (TTC)**: Expected time until two vehicles collide under current kinematic trajectory:
  $$TTC = \frac{d_{rel}}{v_{rel}}$$
- **Post-Encroachment Time (PET)**: Time interval between first vehicle departing conflict point and second vehicle entering it.

For detailed formulas, edge cases, and architectures, see [docs/methodology.md](docs/methodology.md).

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
