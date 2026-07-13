import { SENSOR_LABELS } from '../data/simulation';

const CustomTooltip = () => null;

export default function SensorChart({ sensorKey, data, color = '#00aaff', height = 90 }) {
  const label = SENSOR_LABELS[sensorKey] ?? sensorKey;
  const values = data.map(d => d.value).filter(v => isFinite(v));
  const min = values.length ? Math.min(...values) : 0;
  const max = values.length ? Math.max(...values) : 1;
  const pad = (max - min) * 0.15 || 0.1;
  const yMin = min - pad;
  const yMax = max + pad;
  const width = 300;
  const plotHeight = Math.max(20, height - 12);
  const points = data.map((d, i) => {
    const x = data.length > 1 ? (i / (data.length - 1)) * width : 0;
    const y = plotHeight - ((d.value - yMin) / (yMax - yMin || 1)) * plotHeight;
    return { x, y };
  });
  const pointString = points.map(point => `${point.x},${point.y}`).join(' ');
  const latestPoint = points[points.length - 1];

  return (
    <div className="sensor-chart-card">
      <div className="sensor-chart-label">
        <span className="sensor-key">{sensorKey.toUpperCase()}</span>
        <span className="sensor-name">{label}</span>
        {data.length > 0 && (
          <span className="sensor-current" style={{ color }}>
            {data[data.length - 1]?.value?.toFixed(2)}
          </span>
        )}
      </div>
      <div style={{ width: '100%', height }}>
        <svg viewBox={`0 0 ${width} ${plotHeight}`} width="100%" height={height} preserveAspectRatio="none">
          <defs>
            <linearGradient id={`grad-${sensorKey}`} x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor={color} stopOpacity={0.3} />
              <stop offset="100%" stopColor={color} stopOpacity={1} />
            </linearGradient>
          </defs>
          {[0.25, 0.5, 0.75].map(t => (
            <line key={t} x1="0" y1={plotHeight * t} x2={width} y2={plotHeight * t} stroke="#0d2035" strokeDasharray="3 3" />
          ))}
          {pointString && data.length > 1 && (
            <polyline
              points={pointString}
              fill="none"
              stroke={`url(#grad-${sensorKey})`}
              strokeWidth="1.8"
              vectorEffect="non-scaling-stroke"
            />
          )}
          {latestPoint && (
            <circle
              cx={latestPoint.x}
              cy={latestPoint.y}
              r={data.length > 1 ? 2.4 : 4}
              fill={color}
              opacity="0.95"
            />
          )}
        </svg>
      </div>
    </div>
  );
}

export { CustomTooltip };
