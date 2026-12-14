# SafeSight System Architecture Specification

## 1. Overview
SafeSight is a production-ready and research-grade computer vision and temporal deep learning platform designed for:
1. Continuous video ingestion (Dashcam / Fixed CCTV).
2. Deep Multi-Object Detection and Association Tracking.
3. Physical Surrogate Safety Metric computation (Time-To-Collision, Post-Encroachment Time).
4. Multi-Horizon Early Risk Probability Forecasting (0.5s, 1.0s, 1.5s).
5. Dynamic GIS Risk Hotspot Aggregation and Operator Dashboard.

---

## 2. Component Topology

```
                  ┌─────────────────────────────────────────┐
                  │          Dashcam / CCTV Stream          │
                  └────────────────────┬────────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │       Ingestion & Frame Processing       │
                  │         (OpenCV / FFmpeg Worker)        │
                  └────────────────────┬────────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │   Object Detection & Multi-Object Track │
                  │          (YOLOv8 + ByteTrack)           │
                  └────────────────────┬────────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │      Surrogate Safety Metric Engine     │
                  │   (TTC, PET, Closing Speed, Delta V)    │
                  └────────────────────┬────────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │    Temporal Sequence Deep Learning      │
                  │   (Bi-LSTM with Attention / ST-Trans)   │
                  └────────────────────┬────────────────────┘
                                       │
                     ┌─────────────────┴─────────────────┐
                     ▼                                   ▼
        ┌─────────────────────────┐         ┌─────────────────────────┐
        │  FastAPI Backend Engine │         │ Next.js GIS Risk Portal │
        │ (PostgreSQL, Celery)    │         │ (Hotspot maps, Replay)  │
        └─────────────────────────┘         └─────────────────────────┘
```

---

## 3. Database Schema Overview
- **Videos**: Ingested raw media metadata, duration, frame rates, and processing states.
- **Detections & Tracks**: Identified bounding boxes, class categories, track IDs, and spatial centers across time.
- **TrajectoryFeatures**: Relational pairwise kinematic properties (relative velocities, headings, distances).
- **RiskPredictions**: Frame-level predicted probabilities across multiple future horizons.
- **RiskEvents**: Aggregated near-misses and dangerous traffic conflict episodes.
- **Locations**: Geospatial hotspot records with dynamic risk indices.
