import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { AlertOctagon, Clock, MapPin, CheckCircle2, Video, Search } from 'lucide-react';
import { fetchIncidents, resolveIncident } from '../services/api';
import { RiskIncident } from '../types';

interface IncidentFeedProps {
  onIncidentUpdated?: () => void;
  onInspectVideo?: (videoId: number) => void;
}

type FilterMode = 'all' | 'unresolved' | 'critical' | 'resolved';

export const IncidentFeed: React.FC<IncidentFeedProps> = ({
  onIncidentUpdated,
  onInspectVideo,
}) => {
  const [incidents, setIncidents] = useState<RiskIncident[]>([]);
  const [updatingId, setUpdatingId] = useState<number | null>(null);
  const [filter, setFilter] = useState<FilterMode>('all');
  const [query, setQuery] = useState<string>('');

  const loadIncidents = useCallback(async () => {
    const data = await fetchIncidents();
    setIncidents(data);
  }, []);

  useEffect(() => {
    loadIncidents();
  }, [loadIncidents]);

  const handleToggleResolved = async (event: RiskIncident) => {
    setUpdatingId(event.id);
    try {
      const updated = await resolveIncident(event.id, !event.resolved);
      setIncidents((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
      onIncidentUpdated?.();
    } finally {
      setUpdatingId(null);
    }
  };

  const filteredIncidents = useMemo(() => {
    const q = query.trim().toLowerCase();
    return incidents.filter((ev) => {
      if (filter === 'unresolved' && ev.resolved) return false;
      if (filter === 'resolved' && !ev.resolved) return false;
      if (filter === 'critical' && ev.risk_level !== 'CRITICAL') return false;
      if (q && !(ev.address || '').toLowerCase().includes(q) && !String(ev.id).includes(q)) return false;
      return true;
    });
  }, [incidents, filter, query]);

  return (
    <div className="glass-panel" style={{ padding: '22px', display: 'flex', flexDirection: 'column', gap: '18px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
        <div>
          <h2 style={{ fontSize: '1.1rem', fontWeight: 700 }}>Near-Miss & Collision Alert Queue</h2>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            {filteredIncidents.length} of {incidents.length} persisted conflict events
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
          <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
            <Search size={14} color="#64748B" style={{ position: 'absolute', left: '10px', pointerEvents: 'none' }} />
            <input
              type="text"
              className="input-dark"
              placeholder="Search street or ID..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{ paddingLeft: '30px', width: '200px' }}
            />
          </div>

          {(['all', 'unresolved', 'critical', 'resolved'] as FilterMode[]).map((mode) => (
            <button
              key={mode}
              onClick={() => setFilter(mode)}
              className={`btn ${filter === mode ? 'btn-pill-active' : 'btn-ghost'}`}
              style={{ textTransform: 'capitalize' }}
            >
              {mode}
            </button>
          ))}
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
        {filteredIncidents.length === 0 ? (
          <div style={{ padding: '28px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.85rem' }}>
            No incidents match the current filter.
          </div>
        ) : (
          filteredIncidents.map((event) => {
            const isCritical = event.risk_level === 'CRITICAL';
            return (
              <div
                key={event.id}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: '14px',
                  padding: '14px 18px',
                  borderRadius: '12px',
                  background: 'rgba(255, 255, 255, 0.02)',
                  border: isCritical && !event.resolved
                    ? '1px solid rgba(239, 68, 68, 0.35)'
                    : '1px solid var(--border-color)',
                  opacity: event.resolved ? 0.78 : 1,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
                  <div
                    style={{
                      width: '38px',
                      height: '38px',
                      borderRadius: '9px',
                      background: event.resolved
                        ? 'rgba(16, 185, 129, 0.14)'
                        : isCritical
                          ? 'rgba(239, 68, 68, 0.14)'
                          : 'rgba(245, 158, 11, 0.14)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      flexShrink: 0,
                    }}
                  >
                    {event.resolved
                      ? <CheckCircle2 size={20} color="#10B981" />
                      : <AlertOctagon size={20} color={isCritical ? '#EF4444' : '#F59E0B'} />}
                  </div>

                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                      <span className="font-mono" style={{ fontWeight: 700, fontSize: '0.9rem' }}>Incident #{event.id}</span>
                      <span className={`badge badge-${event.risk_level.toLowerCase()}`}>{event.risk_level}</span>
                      {event.resolved && <span className="badge badge-low">RESOLVED</span>}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '14px', fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '4px', flexWrap: 'wrap' }}>
                      <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                        <MapPin size={13} /> {event.address}
                      </span>
                      <span className="font-mono" style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                        <Clock size={13} /> {new Date(event.timestamp).toLocaleTimeString()}
                      </span>
                    </div>
                  </div>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: '16px', flexWrap: 'wrap' }}>
                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>Min TTC</div>
                    <div className="font-mono tabular-nums" style={{ fontSize: '1.05rem', fontWeight: 700, color: isCritical ? '#EF4444' : '#F59E0B' }}>
                      {event.min_ttc ?? '—'}s
                    </div>
                  </div>

                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>Peak Risk</div>
                    <div className="font-mono tabular-nums" style={{ fontSize: '1.05rem', fontWeight: 700 }}>
                      {(event.max_risk_score * 100).toFixed(0)}%
                    </div>
                  </div>

                  {event.video_id !== null && onInspectVideo && (
                    <button
                      onClick={() => onInspectVideo(event.video_id!)}
                      className="btn btn-pill-active"
                      title="Open source clip in Video Studio"
                    >
                      <Video size={14} />
                      <span>Inspect Clip</span>
                    </button>
                  )}

                  <button
                    onClick={() => handleToggleResolved(event)}
                    disabled={updatingId === event.id}
                    className={`btn ${event.resolved ? 'btn-ghost' : 'btn-success'}`}
                  >
                    {updatingId === event.id ? 'Saving...' : event.resolved ? 'Reopen' : 'Mark Resolved'}
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
