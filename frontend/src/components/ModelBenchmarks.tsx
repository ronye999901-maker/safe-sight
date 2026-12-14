import React, { useState, useEffect, useMemo } from 'react';
import { Award, Zap, Target } from 'lucide-react';
import { fetchModelBenchmarks } from '../services/api';
import { ModelBenchmark } from '../types';

export const ModelBenchmarks: React.FC = () => {
  const [benchmarks, setBenchmarks] = useState<ModelBenchmark[]>([]);

  useEffect(() => {
    fetchModelBenchmarks().then((data) => setBenchmarks(data));
  }, []);

  const bestModel = useMemo(() => {
    if (benchmarks.length === 0) return null;
    return benchmarks.reduce((best, cur) => (cur.auc_roc >= best.auc_roc ? cur : best), benchmarks[0]);
  }, [benchmarks]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {bestModel && (
        <div className="kpi-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))' }}>
          <div className="glass-panel" style={{ padding: '18px 20px', borderTop: '2px solid #3B82F6' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.74rem', fontWeight: 700, color: '#93C5FD', textTransform: 'uppercase' }}>
              <Award size={15} />
              <span>Top AUROC Architecture</span>
            </div>
            <div style={{ fontSize: '1.05rem', fontWeight: 700, marginTop: '6px' }}>{bestModel.model_name}</div>
            <div className="font-mono tabular-nums" style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: '4px' }}>
              AUROC {bestModel.auc_roc.toFixed(3)} • Accuracy {(bestModel.accuracy * 100).toFixed(1)}%
            </div>
          </div>

          <div className="glass-panel" style={{ padding: '18px 20px', borderTop: '2px solid #10B981' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.74rem', fontWeight: 700, color: '#6EE7B7', textTransform: 'uppercase' }}>
              <Target size={15} />
              <span>Evaluation Dataset</span>
            </div>
            <div style={{ fontSize: '1.05rem', fontWeight: 700, marginTop: '6px' }}>Kaggle Nexar + YOLOv8n</div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: '4px' }}>
              40 balanced dashcam clips • 5,879 temporal windows
            </div>
          </div>

          <div className="glass-panel" style={{ padding: '18px 20px', borderTop: '2px solid #F59E0B' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.74rem', fontWeight: 700, color: '#FCD34D', textTransform: 'uppercase' }}>
              <Zap size={15} />
              <span>Inference Latency</span>
            </div>
            <div className="font-mono tabular-nums" style={{ fontSize: '1.35rem', fontWeight: 700, marginTop: '6px' }}>
              {bestModel.latency_ms} ms
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: '2px' }}>
              Per 30-frame rolling sequence window
            </div>
          </div>
        </div>
      )}

      <div className="glass-panel" style={{ padding: '22px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '18px', flexWrap: 'wrap', gap: '10px' }}>
          <div>
            <h2 style={{ fontSize: '1.1rem', fontWeight: 700 }}>Ablation & Model Benchmark Matrix</h2>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Comparing physical surrogate baseline vs. Bi-LSTM with Attention vs. Spatial-Temporal Transformer
            </div>
          </div>
          <span className="badge badge-medium">1000ms Horizon</span>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.84rem' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border-strong)', color: 'var(--text-muted)', fontSize: '0.74rem', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                <th style={{ padding: '12px 14px' }}>Model Architecture</th>
                <th style={{ padding: '12px 14px' }}>Accuracy</th>
                <th style={{ padding: '12px 14px' }}>Precision</th>
                <th style={{ padding: '12px 14px' }}>Recall</th>
                <th style={{ padding: '12px 14px' }}>F1-Score</th>
                <th style={{ padding: '12px 14px' }}>AUROC</th>
                <th style={{ padding: '12px 14px' }}>TTC MAE</th>
                <th style={{ padding: '12px 14px' }}>Latency</th>
              </tr>
            </thead>
            <tbody>
              {benchmarks.map((m, idx) => {
                const isBest = bestModel?.model_name === m.model_name;
                return (
                  <tr
                    key={idx}
                    style={{
                      borderBottom: '1px solid var(--border-color)',
                      background: isBest ? 'rgba(59, 130, 246, 0.08)' : 'transparent',
                    }}
                  >
                    <td style={{ padding: '15px 14px', fontWeight: isBest ? 700 : 500, color: isBest ? '#93C5FD' : 'var(--text-primary)' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        {isBest && <Award size={15} color="#60A5FA" />}
                        <span>{m.model_name}</span>
                      </div>
                    </td>
                    <td className="font-mono tabular-nums" style={{ padding: '15px 14px' }}>
                      {(m.accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="font-mono tabular-nums" style={{ padding: '15px 14px' }}>
                      {(m.precision * 100).toFixed(1)}%
                    </td>
                    <td className="font-mono tabular-nums" style={{ padding: '15px 14px' }}>
                      {(m.recall * 100).toFixed(1)}%
                    </td>
                    <td className="font-mono tabular-nums" style={{ padding: '15px 14px', color: '#34D399', fontWeight: 700 }}>
                      {(m.f1_score * 100).toFixed(1)}%
                    </td>
                    <td style={{ padding: '15px 14px', minWidth: '140px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span className="font-mono tabular-nums" style={{ color: '#60A5FA', fontWeight: 700 }}>
                          {m.auc_roc.toFixed(3)}
                        </span>
                        <div style={{ flex: 1, height: '5px', background: 'rgba(255,255,255,0.08)', borderRadius: '4px', overflow: 'hidden' }}>
                          <div style={{ width: `${Math.min(100, m.auc_roc * 100)}%`, height: '100%', background: '#3B82F6' }} />
                        </div>
                      </div>
                    </td>
                    <td className="font-mono tabular-nums" style={{ padding: '15px 14px' }}>
                      {m.avg_ttc_error.toFixed(2)}s
                    </td>
                    <td className="font-mono tabular-nums" style={{ padding: '15px 14px', color: 'var(--text-secondary)' }}>
                      {m.latency_ms} ms
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
