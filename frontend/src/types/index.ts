export interface HealthStatus {
  status: string;
  version: string;
  environment: string;
  services: {
    database: string;
    redis: string;
    ml_inference: string;
  };
  timestamp: string;
}

export interface AuthUser {
  id: number;
  email: string;
  full_name: string | null;
  role: string;
}

export interface AuthSession {
  access_token: string;
  token_type: string;
  user: AuthUser;
}

export interface VideoSummary {
  id: number;
  filename: string;
  duration_sec: number | null;
  fps: number;
  total_frames: number;
  status: string;
  uploaded_at: string;
  processed_at: string | null;
}

export interface VideoDetail extends VideoSummary {
  detections_count: number;
  tracks_count: number;
  risk_predictions_count: number;
  max_risk_score: number;
  critical_events_count: number;
}

export interface AnalyticsSummary {
  total_videos_analyzed: number;
  total_near_misses_detected: number;
  total_collisions_prevented: number;
  avg_system_ttc: number;
  risk_distribution: {
    LOW: number;
    MEDIUM: number;
    HIGH: number;
    CRITICAL: number;
  };
  hourly_trends: Array<{ hour: string; count: number; critical: number }>;
}

export interface RiskPredictionPoint {
  frame_number: number;
  timestamp_sec: number;
  horizon_ms: number;
  risk_score: number;
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  confidence: number;
  contributing_factors?: {
    min_ttc?: number;
    closing_speed_mps?: number;
    conflict_type?: string;
    active_actors?: number;
  };
}

export interface RiskHotspot {
  id: number;
  name: string;
  latitude: number;
  longitude: number;
  risk_index: number;
  incident_count: number;
  last_incident_at: string;
}

export interface RiskIncident {
  id: number;
  video_id: number | null;
  timestamp: string;
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  max_risk_score: number;
  min_ttc: number | null;
  latitude: number;
  longitude: number;
  address: string;
  resolved: boolean;
}

export interface ModelBenchmark {
  model_name: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  auc_roc: number;
  avg_ttc_error: number;
  latency_ms: number;
}

export interface DetectionBox {
  frame_number: number;
  track_id: number | null;
  class_name: string;
  confidence: number;
  bbox: [number, number, number, number];
}
