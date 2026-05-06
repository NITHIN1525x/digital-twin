export default function RULGauge({ rul, uncertainty, maxRUL = 125 }) {
  const pct = Math.max(0, Math.min(1, rul / maxRUL));
  const cx = 110, cy = 110, r = 85;

  // Arc path helper
  function polarToXY(angleDeg, radius) {
    const rad = ((angleDeg - 90) * Math.PI) / 180;
    return { x: cx + radius * Math.cos(rad), y: cy + radius * Math.sin(rad) };
  }
  function arcPath(startDeg, endDeg, radius) {
    const s = polarToXY(startDeg, radius);
    const e = polarToXY(endDeg, radius);
    const large = endDeg - startDeg > 180 ? 1 : 0;
    return `M ${s.x} ${s.y} A ${radius} ${radius} 0 ${large} 1 ${e.x} ${e.y}`;
  }

  const trackStart = -140 + 90; // offset by 90 because we rotate -90°
  const fillColor = pct > 0.6 ? '#22c55e' : pct > 0.3 ? '#f59e0b' : '#ef4444';

  // Needle
  const needleEnd = polarToXY(-140 + pct * 280, r - 10);
  const needleBase1 = polarToXY(-140 + pct * 280 - 90, 8);
  const needleBase2 = polarToXY(-140 + pct * 280 + 90, 8);

  // Uncertainty arc (mean ± std)
  const stdPct = uncertainty / maxRUL;
  const lo = Math.max(0, pct - stdPct), hi = Math.min(1, pct + stdPct);
  const loAngle = -140 + lo * 280, hiAngle = -140 + hi * 280;
  const loXY = polarToXY(loAngle, r - 4), hiXY = polarToXY(hiAngle, r - 4);
  const uncLarge = (hiAngle - loAngle) > 180 ? 1 : 0;

  return (
    <div className="rul-gauge">
      <svg viewBox="0 0 220 160" width="100%" style={{ overflow: 'visible' }}>
        {/* Track background */}
        <path d={arcPath(trackStart - 90 + 90, trackStart - 90 + 90 + 280, r)}
          fill="none" stroke="#1a2a3a" strokeWidth="14" strokeLinecap="round" />
        {/* Tick marks */}
        {[0, 0.25, 0.5, 0.75, 1].map(t => {
          const a = -140 + t * 280;
          const inner = polarToXY(a, r - 18);
          const outer = polarToXY(a, r - 7);
          return <line key={t} x1={inner.x} y1={inner.y} x2={outer.x} y2={outer.y} stroke="#334455" strokeWidth="2" />;
        })}
        {/* Colored arc: danger zone */}
        <path d={arcPath(-140, -140 + 0.3 * 280, r)} fill="none" stroke="#ef444430" strokeWidth="12" strokeLinecap="round" />
        {/* Warning zone */}
        <path d={arcPath(-140 + 0.3 * 280, -140 + 0.6 * 280, r)} fill="none" stroke="#f59e0b28" strokeWidth="12" strokeLinecap="round" />
        {/* Healthy zone */}
        <path d={arcPath(-140 + 0.6 * 280, 140, r)} fill="none" stroke="#22c55e28" strokeWidth="12" strokeLinecap="round" />
        {/* Fill arc */}
        <path d={arcPath(-140, -140 + pct * 280, r)} fill="none" stroke={fillColor} strokeWidth="12"
          strokeLinecap="round" style={{ filter: `drop-shadow(0 0 4px ${fillColor})` }} />
        {/* Uncertainty band */}
        {stdPct > 0 && (
          <path d={`M ${loXY.x} ${loXY.y} A ${r - 4} ${r - 4} 0 ${uncLarge} 1 ${hiXY.x} ${hiXY.y}`}
            fill="none" stroke="rgba(255,255,255,0.25)" strokeWidth="7" strokeLinecap="round" />
        )}
        {/* Needle */}
        <polygon
          points={`${needleEnd.x},${needleEnd.y} ${needleBase1.x},${needleBase1.y} ${needleBase2.x},${needleBase2.y}`}
          fill={fillColor}
          style={{ filter: `drop-shadow(0 0 3px ${fillColor})` }}
        />
        <circle cx={cx} cy={cy} r={7} fill="#0d1b2a" stroke={fillColor} strokeWidth="2" />
        {/* Center RUL text */}
        <text x={cx} y={cy + 30} textAnchor="middle" fill={fillColor} fontSize="26" fontWeight="bold" fontFamily="monospace">
          {Math.round(rul)}
        </text>
        <text x={cx} y={cy + 46} textAnchor="middle" fill="#6b8aaa" fontSize="10" fontFamily="monospace">
          cycles remaining
        </text>
        <text x={cx} y={cy + 60} textAnchor="middle" fill="rgba(255,255,255,0.4)" fontSize="9" fontFamily="monospace">
          ±{Math.round(uncertainty)} cycles (σ)
        </text>
        {/* Labels */}
        <text x={cx - 80} y={cy + 14} fill="#6b8aaa" fontSize="9" fontFamily="monospace">0</text>
        <text x={cx + 72} y={cy + 14} fill="#6b8aaa" fontSize="9" fontFamily="monospace">125</text>
      </svg>
    </div>
  );
}
