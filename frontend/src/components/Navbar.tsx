import React, { useState, useEffect } from 'react';
import {
  Shield,
  MapPin,
  Video,
  BarChart3,
  Activity,
  Layers,
  LogIn,
  LogOut,
  X,
  Cpu,
} from 'lucide-react';
import { fetchHealth, loginUser, fetchCurrentUser } from '../services/api';
import { AuthUser, HealthStatus } from '../types';

interface SidebarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  totalVideos?: number;
}

const TOKEN_KEY = 'safesight_auth_token';

const TAB_TITLES: Record<string, { title: string; subtitle: string }> = {
  dashboard: { title: 'Operations Overview', subtitle: 'System-wide safety telemetry, severity mix, and active alerts' },
  studio: { title: 'Video Analysis Studio', subtitle: 'YOLOv8 detection, ByteTrack trajectories, and Transformer risk timeline' },
  map: { title: 'GIS Risk Hotspot Map', subtitle: 'Geospatial aggregation of traffic near-misses and intersection hazards' },
  benchmarks: { title: 'Model Benchmarks', subtitle: 'Quantitative ablation across heuristic, Bi-LSTM, and Transformer architectures' },
  incidents: { title: 'Live Incident Feed', subtitle: 'Automated near-miss alerts and analyst resolution queue' },
};

export const SidebarRail: React.FC<SidebarProps> = ({ activeTab, setActiveTab, totalVideos }) => {
  const navItems = [
    { id: 'dashboard', label: 'Overview', icon: BarChart3 },
    { id: 'studio', label: 'Video Studio', icon: Video },
    { id: 'map', label: 'GIS Risk Map', icon: MapPin },
    { id: 'benchmarks', label: 'Model Benchmarks', icon: Layers },
    { id: 'incidents', label: 'Incident Feed', icon: Activity },
  ];

  return (
    <aside className="sidebar-rail">
      <div>
        <div className="brand-lockup" onClick={() => setActiveTab('dashboard')}>
          <div className="brand-icon">
            <Shield size={20} color="#ffffff" />
          </div>
          <div>
            <div style={{ fontSize: '1.1rem', fontWeight: 800, letterSpacing: '-0.02em', display: 'flex', alignItems: 'center', gap: '6px' }}>
              SafeSight
              <span style={{ fontSize: '0.62rem', padding: '1px 6px', borderRadius: '4px', background: 'rgba(59,130,246,0.2)', color: '#93C5FD', border: '1px solid rgba(59,130,246,0.3)' }}>
                v1.0
              </span>
            </div>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Near-Miss AI Portal</div>
          </div>
        </div>

        <div className="nav-section-label">Workspace</div>
        <nav className="nav-list">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
              >
                <Icon size={17} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div
        style={{
          padding: '12px',
          borderRadius: '10px',
          background: 'rgba(255,255,255,0.025)',
          border: '1px solid var(--border-color)',
          display: 'flex',
          flexDirection: 'column',
          gap: '6px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.72rem', fontWeight: 700, color: '#93C5FD' }}>
          <Cpu size={14} />
          <span>Inference Stack</span>
        </div>
        <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', lineHeight: 1.4 }}>
          YOLOv8n • ByteTrack • ST-Transformer
          {typeof totalVideos === 'number' && totalVideos > 0 ? ` • ${totalVideos} clips` : ''}
        </div>
      </div>
    </aside>
  );
};

interface TopBarProps {
  activeTab: string;
}

export const TopBar: React.FC<TopBarProps> = ({ activeTab }) => {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [user, setUser] = useState<AuthUser | null>(null);
  const [showLogin, setShowLogin] = useState<boolean>(false);
  const [email, setEmail] = useState<string>('analyst@safesight.ai');
  const [password, setPassword] = useState<string>('safesight123');
  const [authError, setAuthError] = useState<string>('');
  const [submitting, setSubmitting] = useState<boolean>(false);

  useEffect(() => {
    let mounted = true;
    const checkHealth = async () => {
      const h = await fetchHealth();
      if (mounted) setHealth(h);
    };
    checkHealth();
    const timer = setInterval(checkHealth, 15000);

    const savedToken = localStorage.getItem(TOKEN_KEY);
    if (savedToken) {
      fetchCurrentUser(savedToken).then((u) => {
        if (mounted && u) setUser(u);
      });
    }
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError('');
    setSubmitting(true);
    try {
      const session = await loginUser(email, password);
      localStorage.setItem(TOKEN_KEY, session.access_token);
      setUser(session.user);
      setShowLogin(false);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Login failed');
    } finally {
      setSubmitting(false);
    }
  };

  const handleLogout = () => {
    localStorage.removeItem(TOKEN_KEY);
    setUser(null);
  };

  const meta = TAB_TITLES[activeTab] || TAB_TITLES.dashboard;
  const isOnline = health?.status === 'healthy';
  const dbConnected = health?.services?.database === 'connected';
  const statusColor = isOnline ? '#10B981' : health ? '#F59E0B' : '#EF4444';
  const statusTextColor = isOnline ? '#34D399' : health ? '#FBBF24' : '#F87171';
  const statusLabel = isOnline
    ? `API ONLINE • DB ${dbConnected ? 'CONNECTED' : 'ERR'}`
    : health
      ? 'API DEGRADED'
      : 'API OFFLINE';

  return (
    <>
      <header className="topbar">
        <div>
          <h1 style={{ fontSize: '1.05rem', fontWeight: 700, letterSpacing: '-0.01em' }}>{meta.title}</h1>
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{meta.subtitle}</div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '7px',
              padding: '5px 12px',
              borderRadius: '9999px',
              background: `${statusColor}18`,
              border: `1px solid ${statusColor}44`,
            }}
          >
            <span style={{ width: '7px', height: '7px', borderRadius: '50%', background: statusColor, boxShadow: `0 0 8px ${statusColor}` }} />
            <span className="font-mono" style={{ fontSize: '0.7rem', fontWeight: 600, color: statusTextColor }}>
              {statusLabel}
            </span>
          </div>

          {user ? (
            <button onClick={handleLogout} className="btn btn-ghost" title={`Signed in as ${user.email}`}>
              <span>{user.full_name || user.email}</span>
              <LogOut size={14} />
            </button>
          ) : (
            <button onClick={() => setShowLogin(true)} className="btn btn-pill-active">
              <LogIn size={14} />
              <span>Sign In</span>
            </button>
          )}
        </div>
      </header>

      {showLogin && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(2, 6, 23, 0.78)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 200,
          }}
        >
          <div className="glass-panel" style={{ width: '380px', padding: '24px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <h3 style={{ fontSize: '1.05rem', fontWeight: 700 }}>Analyst Sign In</h3>
              <button onClick={() => setShowLogin(false)} className="btn btn-ghost" style={{ padding: '4px' }}>
                <X size={16} />
              </button>
            </div>
            <form onSubmit={handleLogin} style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <input
                type="email"
                className="input-dark"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="Email"
                required
              />
              <input
                type="password"
                className="input-dark"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Password"
                required
              />
              {authError && <div style={{ color: '#F87171', fontSize: '0.8rem' }}>{authError}</div>}
              <button type="submit" disabled={submitting} className="btn btn-primary" style={{ padding: '10px' }}>
                {submitting ? 'Signing in...' : 'Sign In'}
              </button>
            </form>
          </div>
        </div>
      )}
    </>
  );
};
