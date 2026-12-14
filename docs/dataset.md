# SafeSight Dataset Ingestion & Preprocessing Specification

## Supported Benchmark Datasets
1. **Nexar Collision Dataset**: Dashcam collision and normal driving events annotated with timestamp markers.
2. **DoTA (Detection of Traffic Anomalies)**: High-resolution dashcam videos with anomalous tracking bounding boxes.
3. **DADA-2000**: Comprehensive driver attention and traffic accident video dataset.
4. **CCD (Car Crash Dataset)**: Diverse weather and lighting traffic conflict captures.

---

## Common Data Format (CDF)
All dataset adapters normalize raw metadata to the unified structure:
- `video_id`: Unique string identifier
- `video_path`: Absolute or relative path to mp4 media
- `duration_sec`: Total duration in seconds
- `event_type`: Categorical label (`normal`, `near_miss`, `collision`)
- `event_time_sec`: Timestamp where incident peak occurs
- `is_collision`: Boolean indicator
