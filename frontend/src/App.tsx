import React, { useState, useEffect, useCallback } from 'react';
import { Video, ShieldAlert, CheckCircle2, Clock, ArrowRight, MapPin } from 'lucide-react';
import { SidebarRail, TopBar } from './components/Navbar';
import { MetricCard } from './components/MetricCard';
import { VideoAnalysisStudio } from './components/VideoAnalysisStudio';
import { GisRiskMap } from './components/GisRiskMap';
import { ModelBenchmarks } from './components/ModelBenchmarks';
import { IncidentFeed } from './components/IncidentFeed';
import { fetchAnalyticsSummary, fetchIncidents, fetchHotspots } from './services/api';
import { AnalyticsSummary, RiskHotspot, RiskIncident } from './types';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<string>('dashboard');
  const [selectedStudioVideoId, setSelectedStudioVideoId] = useState<number | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsSummary | null>(null);
  const [recentIncidents, setRecentIncidents] = useState<RiskIncident[]>([]);
  const [topHotspots, setTopHotspots] = useState<RiskHotspot[]>([]);
  const [error, setError] = useState<string | null>(null);

  const loadOverviewData = useCallback(async () => {
    try {
      const [summary, incidents, hotspots] = await Promise.all([
        fetchAnalyticsSummary(),
        fetchIncidents(),
        fetchHotspots(),
      ]);
      setAnalytics(summary);
      setRecentIncidents(incidents.slice(0, 4));
      setTopHotspots(hotspots.slice(0, 4));
      setError(null);
    } catch {
      setError('Backend API unreachable on port 8000.');
    }
  }, []);

  useEffect(() => {
    loadOverviewData();
  }, [loadOverviewData]);

  const handleInspectVideo = (videoId: number) => {
    setSelectedStudioVideoId(videoId);
    setActiveTab('studio');
  };

  const dist = analytics?.risk_distribution || { LOW: 0, MEDIUM: 0, HIGH: 0, CRITICAL: 0 };
  const totalPreds = Math.max(1, dist.LOW + dist.MEDIUM + dist.HIGH + dist.CRITICAL);
  const trends = analytics?.hourly_trends || [];
  const maxTrend = Math.max(1, ...trends.map((t) => t.count));

  return (
    <div className="app-shell">
      <SidebarRail
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        totalVideos={analytics?.total_videos_analyzed}
      />

      <div className="main-workspace">
        <TopBar activeTab={activeTab} />

        <main className="page-content">
          {error && (
            <div style={{ padding: '12px 16px', borderRadius: '10px', background: 'rgba(239,68,68,0.12)', border: '1px solid rgba(239,68,68,0.35)', color: '#FCA5A5', fontSize: '0.84rem' }}>
              {error} Ensure FastAPI is running (`uvicorn app.main:app --port 8000`).
            </div>
          )}

          {activeTab === 'dashboard' && (
            <>
              {/* KPI Strip */}
              <div className="kpi-grid">
                <MetricCard
                  title="Videos Analyzed"
                  value={analytics ? analytics.total_videos_analyzed.toLocaleString() : '...'}
                  subtitle="Real Kaggle dashcam clips"
                  icon={Video}
                  color="#3B82F6"
                  tag="YOLOv8n"
                />
                <MetricCard
                  title="Near-Miss Alerts"
                  value={analytics ? analytics.total_near_misses_detected.toLocaleString() : '...'}
                  subtitle="Flagged conflict episodes"
                  icon={ShieldAlert}
                  color="#EF4444"
                  tag="TTC < 2.5s"
                />
                <MetricCard
                  title="Resolved Incidents"
                  value={analytics ? analytics.total_collisions_prevented : '...'}
                  subtitle="Analyst-verified actions"
                  icon={CheckCircle2}
                  color="#10B981"
                />
                <MetricCard
                  title="Avg System TTC"
                  value={analytics ? `${analytics.avg_system_ttc}s` : '...'}
                  subtitle="Mean safety time margin"
                  icon={Clock}
                  color="#F59E0B"
                />
              </div>

              {/* Analytics Visuals */}
              <div className="overview-charts-grid">
                <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <h3 style={{ fontSize: '0.96rem', fontWeight: 700 }}>Frame Risk Distribution</h3>
                    <span className="font-mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                      {totalPreds.toLocaleString()} frames
                    </span>
                  </div>

                  {/* Proportional Stacked Bar */}
                  <div style={{ display: 'flex', height: '14px', borderRadius: '7px', overflow: 'hidden', background: 'rgba(255,255,255,0.06)' }}>
                    <div style={{ width: `${(dist.LOW / totalPreds) * 100}%`, background: '#10B981' }} title={`LOW: ${dist.LOW}`} />
                    <div style={{ width: `${(dist.MEDIUM / totalPreds) * 100}%`, background: '#3B82F6' }} title={`MEDIUM: ${dist.MEDIUM}`} />
                    <div style={{ width: `${(dist.HIGH / totalPreds) * 100}%`, background: '#F59E0B' }} title={`HIGH: ${dist.HIGH}`} />
                    <div style={{ width: `${(dist.CRITICAL / totalPreds) * 100}%`, background: '#EF4444' }} title={`CRITICAL: ${dist.CRITICAL}`} />
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px', marginTop: '4px' }}>
                    {[
                      { label: 'LOW', val: dist.LOW, color: '#10B981' },
                      { label: 'MEDIUM', val: dist.MEDIUM, color: '#3B82F6' },
                      { label: 'HIGH', val: dist.HIGH, color: '#F59E0B' },
                      { label: 'CRITICAL', val: dist.CRITICAL, color: '#EF4444' },
                    ].map((tier) => (
                      <div key={tier.label} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '8px 10px', borderRadius: '8px', background: 'rgba(255,255,255,0.025)', border: '1px solid var(--border-color)' }}>
                        <span style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.75rem', fontWeight: 600 }}>
                          <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: tier.color }} />
                          {tier.label}
                        </span>
                        <span className="font-mono tabular-nums" style={{ fontSize: '0.8rem', fontWeight: 700 }}>
                          {tier.val.toLocaleString()}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <h3 style={{ fontSize: '0.96rem', fontWeight: 700 }}>Hourly Incident Activity</h3>
                    <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Total vs Critical</span>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'flex-end', gap: '14px', height: '132px', paddingTop: '12px' }}>
                    {trends.map((bucket) => {
                      const totalH = Math.max(8, Math.round((bucket.count / maxTrend) * 96));
                      const critH = bucket.critical > 0 ? Math.max(6, Math.round((bucket.critical / maxTrend) * 96)) : 0;
                      return (
                        <div key={bucket.hour} style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '6px' }}>
                          <div style={{ display: 'flex', alignItems: 'flex-end', gap: '4px', height: '100px' }}>
                            <div
                              style={{ width: '14px', height: `${totalH}px`, borderRadius: '4px 4px 0 0', background: 'rgba(59, 130, 246, 0.7)' }}
                              title={`Total: ${bucket.count}`}
                            />
                            {critH > 0 && (
                              <div
                                style={{ width: '10px', height: `${critH}px`, borderRadius: '4px 4px 0 0', background: '#EF4444' }}
                                title={`Critical: ${bucket.critical}`}
                              />
                            )}
                          </div>
                          <span className="font-mono" style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>
                            {bucket.hour}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Actionable Bottom Row */}
              <div className="overview-bottom-grid">
                <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <h3 style={{ fontSize: '0.96rem', fontWeight: 700 }}>Recent High-Risk Alerts</h3>
                    <button onClick={() => setActiveTab('incidents')} className="btn btn-ghost" style={{ padding: '5px 10px', fontSize: '0.74rem' }}>
                      <span>View All</span>
                      <ArrowRight size={13} />
                    </button>
                  </div>

                  {recentIncidents.map((ev) => (
                    <div
                      key={ev.id}
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        padding: '10px 12px',
                        borderRadius: '9px',
                        background: 'rgba(255,255,255,0.02)',
                        border: '1px solid var(--border-color)',
                        gap: '10px',
                      }}
                    >
                      <div style={{ minWidth: 0 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                          <span className="font-mono" style={{ fontWeight: 700, fontSize: '0.82rem' }}>#{ev.id}</span>
                          <span className={`badge badge-${ev.risk_level.toLowerCase()}`}>{ev.risk_level}</span>
                        </div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '2px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {ev.address}
                        </div>
                      </div>

                      {ev.video_id !== null && (
                        <button onClick={() => handleInspectVideo(ev.video_id!)} className="btn btn-pill-active" style={{ padding: '6px 10px', fontSize: '0.74rem' }}>
                          Inspect
                        </button>
                      )}
                    </div>
                  ))}
                </div>

                <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <h3 style={{ fontSize: '0.96rem', fontWeight: 700 }}>Top Risk Hotspots</h3>
                    <button onClick={() => setActiveTab('map')} className="btn btn-ghost" style={{ padding: '5px 10px', fontSize: '0.74rem' }}>
                      <span>Open GIS Map</span>
                      <ArrowRight size={13} />
                    </button>
                  </div>

                  {topHotspots.map((spot) => {
                    const crit = spot.risk_index > 0.8;
                    return (
                      <div
                        key={spot.id}
                        onClick={() => setActiveTab('map')}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          padding: '10px 12px',
                          borderRadius: '9px',
                          background: 'rgba(255,255,255,0.02)',
                          border: '1px solid var(--border-color)',
                          cursor: 'pointer',
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                          <MapPin size={15} color={crit ? '#EF4444' : '#F59E0B'} />
                          <div>
                            <div style={{ fontSize: '0.82rem', fontWeight: 600 }}>{spot.name}</div>
                            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{spot.incident_count} interactions</div>
                          </div>
                        </div>
                        <span className="font-mono tabular-nums" style={{ fontWeight: 700, fontSize: '0.85rem', color: crit ? '#FCA5A5' : '#FCD34D' }}>
                          {Math.round(spot.risk_index * 100)}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          )}

          {activeTab === 'studio' && (
            <VideoAnalysisStudio
              initialVideoId={selectedStudioVideoId}
              onVideoProcessed={loadOverviewData}
            />
          )}
          {activeTab === 'map' && <GisRiskMap />}
          {activeTab === 'benchmarks' && <ModelBenchmarks />}
          {activeTab === 'incidents' && (
            <IncidentFeed
              onIncidentUpdated={loadOverviewData}
              onInspectVideo={handleInspectVideo}
            />
          )}
        </main>
      </div>
    </div>
  );
};

export default App;
