# SafeSight Backend REST API Reference

All endpoints are served with prefix `/api`.

### Endpoints:
- `GET /api/health` — System health and database/redis status.
- `POST /api/auth/login` — Authentication session endpoint.
- `GET /api/videos` — List uploaded video records.
- `POST /api/videos/upload` — Ingest dashcam video for asynchronous processing.
- `GET /api/videos/{id}` — Retrieve video analysis status and summary metrics.
- `GET /api/videos/{id}/predictions` — Retrieve frame-by-frame risk timeline.
- `GET /api/events` — Retrieve list of near-miss and critical conflict incidents.
- `GET /api/analytics/summary` — Aggregate safety KPIs (analyzed videos, near-misses, avg TTC).
- `GET /api/analytics/models/benchmark` — Performance metrics across ML architectures.
- `GET /api/risk-map/hotspots` — Geospatial coordinates and risk indices for GIS mapping.
