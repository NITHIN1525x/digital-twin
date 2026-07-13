import { SENSOR_LABELS, SENSOR_NAMES } from '../data/simulation';

export default function ImportanceChart({ importance, title = 'Integrated Gradients - Sensor Importance', sensorNames = SENSOR_NAMES }) {
  const data = sensorNames
    .map(s => ({ sensor: s, importance: importance[s] ?? 0, label: SENSOR_LABELS[s] ?? s }))
    .sort((a, b) => b.importance - a.importance);

  const maxVal = Math.max(...data.map(d => d.importance), 0.01);

  const getColor = (val) => {
    const ratio = val / maxVal;
    if (ratio > 0.7) return '#ef4444';
    if (ratio > 0.4) return '#f59e0b';
    return '#22d3ee';
  };

  return (
    <div className="panel">
      <div className="panel-title">
        <span className="panel-icon">XAI</span>
        {title}
      </div>
      <div style={{ height: 200, display: 'flex', flexDirection: 'column', gap: 3 }}>
        {data.map(d => (
          <div key={d.sensor} style={{ display: 'grid', gridTemplateColumns: '28px 1fr', alignItems: 'center', gap: 8, flex: 1 }}>
            <div style={{ color: '#6b8aaa', fontSize: 10, fontFamily: 'monospace' }}>{d.sensor}</div>
            <div title={`${d.sensor.toUpperCase()} ${d.label}: ${(d.importance * 100).toFixed(2)}%`} style={{ height: 10, background: '#0d2035', borderRadius: 3, overflow: 'hidden' }}>
              <div style={{ width: `${(d.importance / maxVal) * 100}%`, height: '100%', background: getColor(d.importance), borderRadius: 3 }} />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
