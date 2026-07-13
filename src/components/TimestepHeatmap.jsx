import { SENSOR_NAMES } from '../data/simulation';

function lerp(a, b, t) { return a + (b - a) * t; }

function valToColor(v) {
  // 0 = dark blue, 0.5 = cyan, 1 = red
  if (v < 0.5) {
    const t = v * 2;
    const r = Math.round(lerp(5, 0, t));
    const g = Math.round(lerp(20, 180, t));
    const b = Math.round(lerp(60, 220, t));
    return `rgb(${r},${g},${b})`;
  } else {
    const t = (v - 0.5) * 2;
    const r = Math.round(lerp(0, 239, t));
    const g = Math.round(lerp(180, 68, t));
    const b = Math.round(lerp(220, 68, t));
    return `rgb(${r},${g},${b})`;
  }
}

export default function TimestepHeatmap({ heatmap, sensorNames = SENSOR_NAMES }) {
  if (!heatmap?.length) return null;
  const cols = sensorNames.length;

  return (
    <div className="panel">
      <div className="panel-title">
        <span className="panel-icon">🗺️</span>
        Attention Rollout — Timestep × Sensor Heatmap
      </div>
      <div style={{ overflowX: 'auto' }}>
        <div style={{ display: 'grid', gridTemplateColumns: `36px repeat(${cols}, 1fr)`, gap: 1, minWidth: 480 }}>
          {/* Header row */}
          <div style={{ fontSize: 8, color: '#3d5a70', padding: '2px 0', textAlign: 'right', paddingRight: 4 }}>T↓</div>
          {sensorNames.map(s => (
            <div key={s} style={{ fontSize: 8, color: '#6b8aaa', textAlign: 'center', fontFamily: 'monospace', padding: '1px 0' }}>
              {s}
            </div>
          ))}
          {/* Data rows */}
          {heatmap.map((row, t) => (
            <div key={`row-${t}`} style={{ display: 'contents' }}>
              <div key={`t${t}`} style={{ fontSize: 8, color: '#3d5a70', display: 'flex', alignItems: 'center', justifyContent: 'flex-end', paddingRight: 4, fontFamily: 'monospace' }}>
                {t + 1}
              </div>
              {row.slice(0, cols).map((val, s) => (
                <div key={`${t}-${s}`} style={{
                  height: 10,
                  background: valToColor(val),
                  borderRadius: 1,
                  opacity: 0.85 + val * 0.15,
                }} title={`T${t+1} ${sensorNames[s]}: ${val.toFixed(3)}`} />
              ))}
            </div>
          ))}
        </div>
        {/* Legend */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 8, justifyContent: 'center' }}>
          <span style={{ fontSize: 9, color: '#3d5a70' }}>Low</span>
          <div style={{ width: 120, height: 8, borderRadius: 4, background: 'linear-gradient(to right, rgb(5,20,60), rgb(0,180,220), rgb(239,68,68))', boxShadow: '0 0 4px rgba(0,180,220,0.3)' }} />
          <span style={{ fontSize: 9, color: '#3d5a70' }}>High Importance</span>
        </div>
      </div>
    </div>
  );
}
