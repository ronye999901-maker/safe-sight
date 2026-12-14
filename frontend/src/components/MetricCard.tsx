import React from 'react';
import { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  title: string;
  value: string | number;
  subtitle: string;
  icon: LucideIcon;
  color?: string;
  tag?: string;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  subtitle,
  icon: Icon,
  color = '#3B82F6',
  tag,
}) => {
  return (
    <div
      className="glass-panel"
      style={{
        padding: '20px 22px',
        display: 'flex',
        flexDirection: 'column',
        gap: '10px',
        borderTop: `2px solid ${color}80`,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
        <span style={{ fontSize: '0.74rem', fontWeight: 700, color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
          {title}
        </span>
        <div
          style={{
            width: '34px',
            height: '34px',
            borderRadius: '9px',
            background: `${color}1A`,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            border: `1px solid ${color}38`,
            flexShrink: 0,
          }}
        >
          <Icon size={18} color={color} />
        </div>
      </div>

      <div className="tabular-nums font-mono" style={{ fontSize: '2rem', fontWeight: 700, letterSpacing: '-0.03em', color: 'var(--text-primary)' }}>
        {value}
      </div>

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
        <span>{subtitle}</span>
        {tag && (
          <span style={{ color, fontWeight: 600, fontSize: '0.72rem' }}>
            {tag}
          </span>
        )}
      </div>
    </div>
  );
};
