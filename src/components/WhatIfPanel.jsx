import { useState, useEffect } from 'react';
import { SENSOR_NAMES, SENSOR_LABELS, SENSOR_RANGES } from '../data/simulation';

export default function WhatIfPanel({ baseSensors, cycle, maxCycles, onUpdate, sensorNames = SENSOR_NAMES }) {
  const [overrides, setOverrides] = useState({});
  const [results, setResults] = useState(null);

  const getSensors = () => {
    const s = { ...baseSensors };
    for (const [k, v] of Object.entries(overrides)) s[k] = v;
    return s;
  };

  useEffect(() => {
    const sensors = getSensors();
    onUpdate(sensors);
  }, [overrides, baseSensors, cycle, sensorNames]);

  useEffect(() => {
    setOverrides({});
  }, [sensorNames]);

  useEffect(() => {
    const fallbackRul = Math.max(0, Math.min(125, maxCycles - cycle));
    setResults(prev => prev ?? { rul: fallbackRul, anomaly: 0.05, prob: 0.1 });
  }, [cycle, maxCycles]);

  const handleSlider = (s, v) => {
    setOverrides(prev => ({ ...prev, [s]: v }));
  };
  const reset = () => setOverrides({});

  useEffect(() => {
    const handler = (event) => {
      if (event.detail) setResults(event.detail);
    };
    window.addEventListener('whatif-results', handler);
    return () => window.removeEventListener('whatif-results', handler);
  }, []);

  return (
    <div className="panel whatif-panel">
      <div className="panel-title">
        <span className="panel-icon">What-If</span>
        What-If Simulation - Modify Sensor Values
        <button className="whatif-reset" onClick={reset}>Reset All</button>
      </div>

      {results && (
        <div className="whatif-results">
          <div className="whatif-result-item">
            <span>RUL</span>
            <strong style={{ color: results.rul > 50 ? '#22c55e' : results.rul > 20 ? '#f59e0b' : '#ef4444' }}>
              {Math.round(results.rul)} cycles
            </strong>
          </div>
          <div className="whatif-result-item">
            <span>Anomaly</span>
            <strong style={{ color: results.anomaly > 0.5 ? '#ef4444' : results.anomaly > 0.25 ? '#f59e0b' : '#22c55e' }}>
              {(results.anomaly * 100).toFixed(1)}%
            </strong>
          </div>
          <div className="whatif-result-item">
            <span>Failure Prob</span>
            <strong style={{ color: results.prob > 0.6 ? '#ef4444' : results.prob > 0.35 ? '#f59e0b' : '#22c55e' }}>
              {(results.prob * 100).toFixed(1)}%
            </strong>
          </div>
        </div>
      )}

      <div className="whatif-sliders">
        {sensorNames.map(s => {
          const [lo, hi] = SENSOR_RANGES[s];
          const base = baseSensors[s] ?? lo;
          const range30 = (hi - lo) * 0.5 + (hi - lo) * 0.1;
          const sliderMin = base - range30;
          const sliderMax = base + range30;
          const cur = overrides[s] ?? base;
          const changed = s in overrides;
          return (
            <div key={s} className={`whatif-row${changed ? ' changed' : ''}`}>
              <div className="whatif-sensor-id">{s.toUpperCase()}</div>
              <div className="whatif-sensor-name">{SENSOR_LABELS[s]?.split(' (')[0]}</div>
              <input
                type="range"
                min={sliderMin}
                max={sliderMax}
                step={(sliderMax - sliderMin) / 200}
                value={cur}
                onChange={e => handleSlider(s, parseFloat(e.target.value))}
                className="whatif-slider"
                style={changed ? { accentColor: '#f59e0b' } : {}}
              />
              <div className="whatif-value" style={{ color: changed ? '#f59e0b' : '#6b8aaa' }}>
                {cur.toFixed(2)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
