import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import {
  Play,
  Pause,
  AlertTriangle,
  Upload,
  Film,
  SkipBack,
  SkipForward,
  Crosshair,
  Eye,
  EyeOff,
  Gauge,
} from 'lucide-react';
import {
  fetchVideos,
  fetchVideoDetail,
  fetchRiskTimeline,
  fetchVideoDetections,
  uploadVideo,
  getVideoStreamUrl,
} from '../services/api';
import { DetectionBox, RiskPredictionPoint, VideoDetail, VideoSummary } from '../types';

interface VideoAnalysisStudioProps {
  initialVideoId?: number | null;
  onVideoProcessed?: () => void;
}

export const VideoAnalysisStudio: React.FC<VideoAnalysisStudioProps> = ({
  initialVideoId,
  onVideoProcessed,
}) => {
  const [videos, setVideos] = useState<VideoSummary[]>([]);
  const [selectedVideoId, setSelectedVideoId] = useState<number | null>(initialVideoId ?? null);
  const [videoDetail, setVideoDetail] = useState<VideoDetail | null>(null);
  const [timeline, setTimeline] = useState<RiskPredictionPoint[]>([]);
  const [detections, setDetections] = useState<DetectionBox[]>([]);
  const [showBoxes, setShowBoxes] = useState<boolean>(true);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1.0);
  const [currentIdx, setCurrentIdx] = useState<number>(0);
  const [uploading, setUploading] = useState<boolean>(false);
  const [uploadStatus, setUploadStatus] = useState<string>('');
  const [videoPlayable, setVideoPlayable] = useState<boolean>(true);
  const [clipSearch, setClipSearch] = useState<string>('');

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadVideos = useCallback(async (selectId?: number) => {
    const list = await fetchVideos();
    setVideos(list);
    if (selectId) {
      setSelectedVideoId(selectId);
    } else if (list.length > 0) {
      setSelectedVideoId((prev) => prev ?? list[0].id);
    }
  }, []);

  useEffect(() => {
    if (initialVideoId) {
      setSelectedVideoId(initialVideoId);
    }
  }, [initialVideoId]);

  const loadSelectedVideoData = useCallback(async (videoId: number) => {
    const [detail, preds, dets] = await Promise.all([
      fetchVideoDetail(videoId),
      fetchRiskTimeline(videoId),
      fetchVideoDetections(videoId),
    ]);
    setVideoDetail(detail);
    setTimeline(preds);
    setDetections(dets);
    setCurrentIdx(0);
    setIsPlaying(false);
    setVideoPlayable(true);
  }, []);

  useEffect(() => {
    loadVideos();
  }, [loadVideos]);

  useEffect(() => {
    if (selectedVideoId !== null) {
      loadSelectedVideoData(selectedVideoId);
    }
  }, [selectedVideoId, loadSelectedVideoData]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate, selectedVideoId]);

  // Poll while a newly uploaded video is still processing
  useEffect(() => {
    if (!videoDetail || (videoDetail.status !== 'uploaded' && videoDetail.status !== 'processing')) {
      return;
    }
    const timer = setInterval(async () => {
      const updated = await fetchVideoDetail(videoDetail.id);
      setVideoDetail(updated);
      if (updated.status === 'completed' || updated.status === 'failed') {
        await loadVideos(updated.id);
        await loadSelectedVideoData(updated.id);
        setUploadStatus(updated.status === 'completed' ? 'ML inference complete' : 'Processing failed');
        onVideoProcessed?.();
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [videoDetail, loadVideos, loadSelectedVideoData, onVideoProcessed]);

  // Fallback timer when HTML5 video element cannot play
  useEffect(() => {
    if (!isPlaying || timeline.length === 0) return;
    if (videoPlayable && videoRef.current && !videoRef.current.paused) return;

    const timer = setInterval(() => {
      setCurrentIdx((prev) => (prev + 1 >= timeline.length ? 0 : prev + 1));
    }, Math.round(120 / playbackRate));
    return () => clearInterval(timer);
  }, [isPlaying, timeline.length, videoPlayable, playbackRate]);

  const handleTogglePlay = () => {
    const next = !isPlaying;
    setIsPlaying(next);
    if (videoRef.current && videoPlayable) {
      if (next) {
        videoRef.current.playbackRate = playbackRate;
        videoRef.current.play().catch(() => setVideoPlayable(false));
      } else {
        videoRef.current.pause();
      }
    }
  };

  const handleVideoTimeUpdate = () => {
    if (!videoRef.current || timeline.length === 0) return;
    const dur = videoRef.current.duration || 1;
    const ratio = Math.min(1, Math.max(0, videoRef.current.currentTime / dur));
    const idx = Math.min(timeline.length - 1, Math.floor(ratio * timeline.length));
    setCurrentIdx(idx);
  };

  const handleScrub = (idx: number) => {
    const clamped = Math.max(0, Math.min(timeline.length - 1, idx));
    setCurrentIdx(clamped);
    if (videoRef.current && videoPlayable && timeline.length > 0 && videoRef.current.duration) {
      videoRef.current.currentTime = (clamped / timeline.length) * videoRef.current.duration;
    }
  };

  const handleJumpToPeak = () => {
    if (timeline.length === 0) return;
    let peakIdx = 0;
    for (let i = 1; i < timeline.length; i++) {
      if (timeline[i].risk_score > timeline[peakIdx].risk_score) {
        peakIdx = i;
      }
    }
    handleScrub(peakIdx);
  };

  const handleUploadChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadStatus(`Uploading ${file.name}...`);
    try {
      const created = await uploadVideo(file);
      setUploadStatus('Running YOLOv8n + ByteTrack + Spatial-Temporal Transformer...');
      await loadVideos(created.id);
      await loadSelectedVideoData(created.id);
      onVideoProcessed?.();
    } catch {
      setUploadStatus('Upload failed');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const currentPoint: RiskPredictionPoint = timeline[currentIdx] || {
    frame_number: 0,
    timestamp_sec: 0,
    horizon_ms: 1000,
    risk_score: 0,
    risk_level: 'LOW',
    confidence: 0,
    contributing_factors: { min_ttc: 10.0, closing_speed_mps: 0.0, conflict_type: 'following' },
  };

  // Match detections closest to current frame
  const activeBoxes = useMemo(() => {
    if (!showBoxes || detections.length === 0) return [];
    const targetFrame = currentPoint.frame_number;
    const exact = detections.filter((d) => d.frame_number === targetFrame);
    if (exact.length > 0) return exact;
    // Fallback to nearest frame within 5 frames
    let bestFrame = -1;
    let bestDiff = 6;
    for (const d of detections) {
      const diff = Math.abs(d.frame_number - targetFrame);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestFrame = d.frame_number;
      }
    }
    return bestFrame >= 0 ? detections.filter((d) => d.frame_number === bestFrame) : [];
  }, [detections, currentPoint.frame_number, showBoxes]);

  // SVG Risk Area Graph path
  const chartPaths = useMemo(() => {
    if (timeline.length < 2) return { line: '', area: '', peakIdx: 0 };
    const w = 640;
    const h = 90;
    let peakIdx = 0;
    const pts = timeline.map((pt, i) => {
      if (pt.risk_score > timeline[peakIdx].risk_score) peakIdx = i;
      const x = (i / (timeline.length - 1)) * w;
      const y = h - Math.min(1, Math.max(0, pt.risk_score)) * (h - 10) - 5;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const line = `M ${pts.join(' L ')}`;
    const area = `${line} L ${w},${h} L 0,${h} Z`;
    return { line, area, peakIdx };
  }, [timeline]);

  const filteredVideos = useMemo(() => {
    const q = clipSearch.trim().toLowerCase();
    if (!q) return videos;
    return videos.filter((v) => v.filename.toLowerCase().includes(q) || String(v.id).includes(q));
  }, [videos, clipSearch]);

  const isCritical = currentPoint.risk_level === 'CRITICAL';
  const isHigh = currentPoint.risk_level === 'HIGH';

  const minTtc = currentPoint.contributing_factors?.min_ttc ?? 10.0;
  const closingSpeed = currentPoint.contributing_factors?.closing_speed_mps ?? 0.0;
  const ttcWeight = minTtc < 2.0 ? 52 : minTtc < 4.0 ? 36 : 15;
  const speedWeight = closingSpeed > 12 ? 32 : closingSpeed > 6 ? 22 : 10;
  const geomWeight = currentPoint.contributing_factors?.conflict_type === 'left_turn_across_path' ? 28 : 12;
  const totalWeight = ttcWeight + speedWeight + geomWeight;
  const ttcPct = Math.round((ttcWeight / totalWeight) * 100);
  const speedPct = Math.round((speedWeight / totalWeight) * 100);
  const geomPct = Math.max(0, 100 - ttcPct - speedPct);

  const cursorX = timeline.length > 1 ? (currentIdx / (timeline.length - 1)) * 640 : 0;

  return (
    <div className="studio-grid">
      {/* Left: Video Player + Controls + Interactive Risk Timeline */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <h2 style={{ fontSize: '1.1rem', fontWeight: 700 }}>
                  {videoDetail ? videoDetail.filename : 'Select a Dashcam Stream'}
                </h2>
                <span className={`badge badge-${currentPoint.risk_level.toLowerCase()} ${isCritical ? 'pulse-critical-badge' : ''}`}>
                  {currentPoint.risk_level} RISK
                </span>
              </div>
              <div className="font-mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '2px' }}>
                {videoDetail
                  ? `Clip #${videoDetail.id} • ${videoDetail.fps} FPS • ${videoDetail.total_frames} frames • ${videoDetail.status.toUpperCase()}`
                  : 'Loading clip metadata...'}
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <button
                onClick={() => setShowBoxes((v) => !v)}
                className={`btn ${showBoxes ? 'btn-pill-active' : 'btn-ghost'}`}
                title="Toggle YOLOv8 detection boxes"
              >
                {showBoxes ? <Eye size={14} /> : <EyeOff size={14} />}
                <span>YOLOv8 Boxes</span>
              </button>

              <input
                ref={fileInputRef}
                type="file"
                accept="video/*"
                onChange={handleUploadChange}
                style={{ display: 'none' }}
              />
              <button
                onClick={() => fileInputRef.current?.click()}
                disabled={uploading}
                className="btn btn-primary"
              >
                <Upload size={14} />
                <span>{uploading ? 'Uploading...' : 'Upload Clip'}</span>
              </button>
            </div>
          </div>

          {uploadStatus && (
            <div style={{ fontSize: '0.78rem', color: '#93C5FD', background: 'rgba(59,130,246,0.12)', border: '1px solid rgba(59,130,246,0.28)', padding: '8px 12px', borderRadius: '8px' }}>
              {uploadStatus}
            </div>
          )}

          {/* Video Viewport + SVG YOLOv8 Detection Overlay */}
          <div
            style={{
              height: '430px',
              borderRadius: '10px',
              background: '#020617',
              position: 'relative',
              overflow: 'hidden',
              border: isCritical ? '2px solid #EF4444' : '1px solid var(--border-strong)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: isCritical ? '0 0 28px rgba(239, 68, 68, 0.28)' : 'none',
            }}
          >
            {selectedVideoId !== null && videoPlayable ? (
              <video
                ref={videoRef}
                key={selectedVideoId}
                src={getVideoStreamUrl(selectedVideoId)}
                onTimeUpdate={handleVideoTimeUpdate}
                onEnded={() => setIsPlaying(false)}
                onError={() => setVideoPlayable(false)}
                muted
                playsInline
                style={{ width: '100%', height: '100%', objectFit: 'contain' }}
              />
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '8px', color: 'var(--text-muted)' }}>
                <Film size={36} />
                <span style={{ fontSize: '0.84rem' }}>Telemetry Timeline Mode (Frame {currentPoint.frame_number})</span>
              </div>
            )}

            {/* YOLOv8 Bounding Box Overlay */}
            {showBoxes && activeBoxes.length > 0 && (
              <svg
                viewBox="0 0 1280 720"
                preserveAspectRatio="xMidYMid meet"
                style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
              >
                {activeBoxes.map((box, idx) => {
                  const [x1, y1, x2, y2] = box.bbox;
                  const bw = Math.max(4, x2 - x1);
                  const bh = Math.max(4, y2 - y1);
                  const stroke = box.class_name === 'pedestrian' ? '#F59E0B' : isCritical ? '#EF4444' : '#38BDF8';
                  return (
                    <g key={idx}>
                      <rect
                        x={x1}
                        y={y1}
                        width={bw}
                        height={bh}
                        fill={`${stroke}18`}
                        stroke={stroke}
                        strokeWidth="3"
                        rx="4"
                      />
                      <rect x={x1} y={Math.max(0, y1 - 22)} width={135} height={22} fill={stroke} rx="3" />
                      <text
                        x={x1 + 6}
                        y={Math.max(15, y1 - 6)}
                        fill="#070B12"
                        fontSize="13"
                        fontWeight="700"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {box.class_name} {Math.round(box.confidence * 100)}%
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}

            {/* Top-left HUD telemetry */}
            <div
              className="font-mono tabular-nums"
              style={{
                position: 'absolute',
                top: '12px',
                left: '12px',
                background: 'rgba(7, 11, 18, 0.78)',
                border: '1px solid var(--border-strong)',
                borderRadius: '8px',
                padding: '6px 10px',
                fontSize: '0.72rem',
                color: '#E2E8F0',
                display: 'flex',
                gap: '12px',
              }}
            >
              <span>FRAME {currentPoint.frame_number}</span>
              <span>ACTORS {currentPoint.contributing_factors?.active_actors ?? activeBoxes.length}</span>
              <span>TTC {minTtc}s</span>
            </div>

            {isCritical && (
              <div
                style={{
                  position: 'absolute',
                  top: '14px',
                  left: '50%',
                  transform: 'translateX(-50%)',
                  background: 'rgba(220, 38, 38, 0.92)',
                  color: '#FFFFFF',
                  padding: '7px 18px',
                  borderRadius: '8px',
                  fontWeight: 800,
                  fontSize: '0.85rem',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  boxShadow: '0 0 24px rgba(239, 68, 68, 0.65)',
                }}
              >
                <AlertTriangle size={17} />
                CRITICAL COLLISION WARNING (TTC: {minTtc}s)
              </div>
            )}
          </div>

          {/* Transport Bar */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
            <button onClick={handleTogglePlay} className="btn btn-primary" style={{ width: '40px', height: '38px', padding: 0 }}>
              {isPlaying ? <Pause size={17} /> : <Play size={17} />}
            </button>
            <button onClick={() => handleScrub(currentIdx - 1)} className="btn" title="Previous frame" style={{ padding: '8px 10px' }}>
              <SkipBack size={15} />
            </button>
            <button onClick={() => handleScrub(currentIdx + 1)} className="btn" title="Next frame" style={{ padding: '8px 10px' }}>
              <SkipForward size={15} />
            </button>

            <div style={{ flex: 1, minWidth: '180px' }}>
              <input
                type="range"
                min="0"
                max={Math.max(0, timeline.length - 1)}
                value={currentIdx}
                onChange={(e) => handleScrub(parseInt(e.target.value, 10))}
                style={{ width: '100%', accentColor: '#3B82F6', cursor: 'pointer' }}
              />
            </div>

            <button onClick={handleJumpToPeak} className="btn" title="Jump to highest predicted risk frame">
              <Crosshair size={14} color="#F87171" />
              <span>Peak Risk</span>
            </button>

            <button
              onClick={() => setPlaybackRate((r) => (r === 1.0 ? 0.5 : 1.0))}
              className="btn font-mono"
              title="Toggle playback speed"
            >
              <Gauge size={14} />
              <span>{playbackRate}x</span>
            </button>
          </div>

          {/* Interactive SVG Risk Timeline Chart */}
          <div style={{ background: 'rgba(7, 11, 18, 0.7)', borderRadius: '10px', padding: '10px 12px', border: '1px solid var(--border-color)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: '6px' }}>
              <span>Risk Probability Timeline (click chart to seek)</span>
              <span className="font-mono tabular-nums">
                {currentPoint.timestamp_sec.toFixed(2)}s • {timeline.length} samples
              </span>
            </div>
            <svg
              viewBox="0 0 640 90"
              style={{ width: '100%', height: '84px', cursor: 'crosshair', display: 'block' }}
              onClick={(e) => {
                if (timeline.length === 0) return;
                const rect = e.currentTarget.getBoundingClientRect();
                const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                handleScrub(Math.round(ratio * (timeline.length - 1)));
              }}
            >
              <defs>
                <linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#EF4444" stopOpacity="0.45" />
                  <stop offset="100%" stopColor="#3B82F6" stopOpacity="0.05" />
                </linearGradient>
              </defs>
              {/* 60% High Risk threshold guide */}
              <line x1="0" y1="37" x2="640" y2="37" stroke="rgba(245, 158, 11, 0.3)" strokeDasharray="4 4" strokeWidth="1" />
              {chartPaths.area && <path d={chartPaths.area} fill="url(#riskGrad)" />}
              {chartPaths.line && <path d={chartPaths.line} fill="none" stroke="#60A5FA" strokeWidth="2" />}
              <line x1={cursorX} y1="0" x2={cursorX} y2="90" stroke="#F8FAFC" strokeWidth="1.5" />
            </svg>
          </div>
        </div>
      </div>

      {/* Right Column: Telemetry, Explainability & Clip Selector */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <div className="glass-panel" style={{ padding: '20px' }}>
          <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '14px' }}>Kinematic & Surrogate Telemetry</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '6px' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Risk Probability (1.0s Horizon)</span>
                <span className="font-mono tabular-nums" style={{ fontWeight: 700, color: isCritical ? '#EF4444' : isHigh ? '#F59E0B' : '#60A5FA' }}>
                  {(currentPoint.risk_score * 100).toFixed(1)}%
                </span>
              </div>
              <div style={{ width: '100%', height: '8px', background: 'rgba(255,255,255,0.08)', borderRadius: '4px', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${currentPoint.risk_score * 100}%`,
                    height: '100%',
                    background: isCritical ? '#EF4444' : isHigh ? '#F59E0B' : '#3B82F6',
                    transition: 'width 0.1s',
                  }}
                />
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
              <div style={{ background: 'rgba(255,255,255,0.03)', padding: '12px', borderRadius: '10px', border: '1px solid var(--border-color)' }}>
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Min TTC</div>
                <div className="font-mono tabular-nums" style={{ fontSize: '1.2rem', fontWeight: 700, color: isCritical ? '#EF4444' : 'var(--text-primary)' }}>
                  {minTtc}s
                </div>
              </div>
              <div style={{ background: 'rgba(255,255,255,0.03)', padding: '12px', borderRadius: '10px', border: '1px solid var(--border-color)' }}>
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Closing Speed</div>
                <div className="font-mono tabular-nums" style={{ fontSize: '1.2rem', fontWeight: 700 }}>
                  {closingSpeed} m/s
                </div>
              </div>
            </div>

            <div style={{ background: 'rgba(255,255,255,0.03)', padding: '12px', borderRadius: '10px', border: '1px solid var(--border-color)' }}>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: '3px' }}>Conflict Geometry</div>
              <div style={{ fontSize: '0.86rem', fontWeight: 600, color: '#93C5FD' }}>
                {currentPoint.contributing_factors?.conflict_type === 'left_turn_across_path'
                  ? 'Left Turn Across Path (LTAP)'
                  : currentPoint.contributing_factors?.conflict_type === 'lane_change_cut_in'
                    ? 'Lane Change Cut-In'
                    : 'Lead Vehicle Deceleration (LVD)'}
              </div>
            </div>

            {videoDetail && (
              <div className="font-mono tabular-nums" style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                <span>Max Risk: {(videoDetail.max_risk_score * 100).toFixed(0)}%</span>
                <span>Tracks: {videoDetail.tracks_count}</span>
                <span>Boxes: {videoDetail.detections_count}</span>
              </div>
            )}
          </div>
        </div>

        {/* Explainability Visual Bars */}
        <div className="glass-panel" style={{ padding: '20px' }}>
          <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '12px' }}>Feature Attribution</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', fontSize: '0.78rem' }}>
            {[
              { label: 'TTC Degradation Rate', pct: ttcPct, color: '#EF4444' },
              { label: 'Relative Approach Velocity', pct: speedPct, color: '#F59E0B' },
              { label: 'Angular Trajectory Intersect', pct: geomPct, color: '#3B82F6' },
            ].map((item) => (
              <div key={item.label}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>{item.label}</span>
                  <span className="font-mono tabular-nums" style={{ color: item.color, fontWeight: 700 }}>+{item.pct}%</span>
                </div>
                <div style={{ height: '5px', borderRadius: '4px', background: 'rgba(255,255,255,0.06)', overflow: 'hidden' }}>
                  <div style={{ width: `${item.pct}%`, height: '100%', background: item.color }} />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Clip Queue Selector */}
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h3 style={{ fontSize: '0.95rem', fontWeight: 700 }}>Stream Library ({videos.length})</h3>
          </div>
          <input
            type="text"
            className="input-dark"
            placeholder="Filter clips by ID or filename..."
            value={clipSearch}
            onChange={(e) => setClipSearch(e.target.value)}
          />
          <div style={{ maxHeight: '220px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '6px' }}>
            {filteredVideos.map((v) => {
              const active = v.id === selectedVideoId;
              return (
                <button
                  key={v.id}
                  onClick={() => setSelectedVideoId(v.id)}
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    padding: '9px 11px',
                    borderRadius: '8px',
                    border: active ? '1px solid rgba(59,130,246,0.5)' : '1px solid var(--border-color)',
                    background: active ? 'rgba(59,130,246,0.14)' : 'rgba(255,255,255,0.02)',
                    color: 'var(--text-primary)',
                    fontFamily: 'inherit',
                    fontSize: '0.78rem',
                    cursor: 'pointer',
                    textAlign: 'left',
                  }}
                >
                  <span className="font-mono" style={{ fontWeight: active ? 700 : 500 }}>
                    #{v.id} {v.filename}
                  </span>
                  <span style={{ fontSize: '0.68rem', color: v.status === 'completed' ? '#34D399' : '#FBBF24' }}>
                    {v.status}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
