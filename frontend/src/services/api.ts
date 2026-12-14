import {
  AnalyticsSummary,
  AuthSession,
  AuthUser,
  DetectionBox,
  HealthStatus,
  ModelBenchmark,
  RiskHotspot,
  RiskIncident,
  RiskPredictionPoint,
  VideoDetail,
  VideoSummary,
} from '../types';

const API_HOST = typeof window !== 'undefined' ? window.location.hostname : 'localhost';
export const API_BASE = `http://${API_HOST}:8000/api`;

export async function fetchHealth(): Promise<HealthStatus | null> {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (res.ok) return await res.json();
  } catch {
    return null;
  }
  return null;
}

export async function fetchAnalyticsSummary(): Promise<AnalyticsSummary> {
  const res = await fetch(`${API_BASE}/analytics/summary`);
  if (!res.ok) throw new Error('Failed to fetch analytics summary');
  return await res.json();
}

export async function fetchHotspots(): Promise<RiskHotspot[]> {
  const res = await fetch(`${API_BASE}/risk-map/hotspots`);
  if (!res.ok) throw new Error('Failed to fetch hotspots');
  return await res.json();
}

export async function fetchIncidents(): Promise<RiskIncident[]> {
  const res = await fetch(`${API_BASE}/events/`);
  if (!res.ok) throw new Error('Failed to fetch incidents');
  return await res.json();
}

export async function resolveIncident(eventId: number, resolved: boolean): Promise<RiskIncident> {
  const res = await fetch(`${API_BASE}/events/${eventId}/resolve?resolved=${resolved}`, {
    method: 'PATCH',
  });
  if (!res.ok) throw new Error('Failed to update incident status');
  return await res.json();
}

export async function fetchModelBenchmarks(): Promise<ModelBenchmark[]> {
  const res = await fetch(`${API_BASE}/analytics/models/benchmark`);
  if (!res.ok) throw new Error('Failed to fetch model benchmarks');
  return await res.json();
}

export async function fetchVideos(): Promise<VideoSummary[]> {
  const res = await fetch(`${API_BASE}/videos/`);
  if (!res.ok) throw new Error('Failed to fetch videos');
  return await res.json();
}

export async function fetchVideoDetail(videoId: number): Promise<VideoDetail> {
  const res = await fetch(`${API_BASE}/videos/${videoId}`);
  if (!res.ok) throw new Error('Failed to fetch video detail');
  return await res.json();
}

export async function uploadVideo(file: File): Promise<VideoSummary> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/videos/upload`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error('Failed to upload video');
  return await res.json();
}

export function getVideoStreamUrl(videoId: number): string {
  return `${API_BASE}/videos/${videoId}/stream`;
}

export async function fetchRiskTimeline(videoId: number): Promise<RiskPredictionPoint[]> {
  const res = await fetch(`${API_BASE}/videos/${videoId}/predictions`);
  if (!res.ok) throw new Error('Failed to fetch risk timeline');
  return await res.json();
}

export async function fetchVideoDetections(videoId: number): Promise<DetectionBox[]> {
  const res = await fetch(`${API_BASE}/videos/${videoId}/detections`);
  if (!res.ok) return [];
  return await res.json();
}

export async function loginUser(email: string, password: string): Promise<AuthSession> {
  const res = await fetch(`${API_BASE}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Login failed' }));
    throw new Error(err.detail || 'Invalid credentials');
  }
  return await res.json();
}

export async function fetchCurrentUser(token: string): Promise<AuthUser | null> {
  try {
    const res = await fetch(`${API_BASE}/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.ok) return await res.json();
  } catch {
    return null;
  }
  return null;
}
