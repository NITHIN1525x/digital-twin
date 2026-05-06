export default function ExperimentTracker({ experiments = [], federatedResults }) {
  const runs = experiments;
  const results = federatedResults;
  const bestRmse = Math.min(...runs.map(r => r.valRmse));
  const benchData = [
    { name: 'SOTA\nBiLSTM-Att', rmse: results.sota.rmse, nasaScore: results.sota.nasaScore, fill: '#a855f7' },
    { name: 'Transformer\n(Centralized)', rmse: results.centralized.rmse, nasaScore: results.centralized.nasaScore, fill: '#22c55e' },
    { name: 'FedAvg\n(Federated)', rmse: results.federated.rmse, nasaScore: results.federated.nasaScore, fill: '#00aaff' },
  ];

  return (
    <div className="panel experiment-panel">
      <div className="panel-title">
        <span className="panel-icon">ðŸ“Š</span>
        MLflow Experiment Tracker â€” C-MAPSS FD001 Benchmarking
      </div>

      {/* Run Table */}
      <div className="exp-table-wrap">
        <table className="exp-table">
          <thead>
            <tr>
              <th>Run ID</th>
              <th>Model</th>
              <th>Val RMSE â†“</th>
              <th>NASA Score â†“</th>
              <th>Train Loss</th>
              <th>LR</th>
              <th>Window</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {runs.map(run => {
              const isBest = run.valRmse === bestRmse;
              const isSOTA = run.id === 'run_005';
              return (
                <tr key={run.id} className={isBest ? 'best-run' : isSOTA ? 'sota-run' : ''}>
                  <td style={{ fontFamily: 'monospace', color: '#6b8aaa', fontSize: 11 }}>{run.id}</td>
                  <td style={{ color: '#c8dff0', fontWeight: isBest ? 700 : 400 }}>{run.model}</td>
                  <td style={{ color: run.valRmse < 13 ? '#22c55e' : run.valRmse < 15 ? '#f59e0b' : '#ef4444', fontFamily: 'monospace', fontWeight: 700 }}>
                    {run.valRmse.toFixed(2)}
                  </td>
                  <td style={{ color: run.nasaScore < 260 ? '#22c55e' : run.nasaScore < 300 ? '#f59e0b' : '#ef4444', fontFamily: 'monospace', fontWeight: 700 }}>
                    {run.nasaScore.toFixed(1)}
                  </td>
                  <td style={{ fontFamily: 'monospace', color: '#6b8aaa', fontSize: 11 }}>
                    {run.trainLoss !== null ? run.trainLoss?.toFixed(4) : 'â€”'}
                  </td>
                  <td style={{ fontFamily: 'monospace', color: '#6b8aaa', fontSize: 11 }}>
                    {run.lr !== null ? run.lr?.toExponential(0) : 'â€”'}
                  </td>
                  <td style={{ fontFamily: 'monospace', color: '#6b8aaa', fontSize: 11 }}>{run.window}</td>
                  <td>
                    {isBest ? <span className="badge badge-best">â˜… BEST</span>
                      : isSOTA ? <span className="badge badge-sota">SOTA</span>
                      : <span className="badge badge-done">DONE</span>}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* RMSE Benchmark Chart */}
      <div className="exp-charts">
        <div className="exp-chart-block">
          <div className="exp-chart-title">RMSE Comparison (â†“ better)</div>
          <SimpleBars data={benchData} valueKey="rmse" max={22} />
        </div>
        <div className="exp-chart-block">
          <div className="exp-chart-title">NASA Asymmetric Score (â†“ better)</div>
          <SimpleBars data={benchData} valueKey="nasaScore" max={450} />
        </div>
      </div>

      {/* Federated vs Centralized info */}
      <div className="fed-info">
        <div className="fed-info-title">â›“ Federated Learning (FedAvg) â€” {results.federated.clients} Clients (FD001 + FD002 + FD004)</div>
        <div className="fed-info-grid">
          <div className="fed-stat">
            <span>Centralized RMSE</span>
            <strong style={{ color: '#22c55e' }}>{results.centralized.rmse}</strong>
          </div>
          <div className="fed-stat">
            <span>Federated RMSE</span>
            <strong style={{ color: '#00aaff' }}>{results.federated.rmse}</strong>
          </div>
          <div className="fed-stat">
            <span>SOTA RMSE</span>
            <strong style={{ color: '#a855f7' }}>{results.sota.rmse}</strong>
          </div>
          <div className="fed-stat">
            <span>Fed Overhead</span>
            <strong style={{ color: '#f59e0b' }}>+{((results.federated.rmse / results.centralized.rmse - 1) * 100).toFixed(1)}%</strong>
          </div>
        </div>
        <div style={{ fontSize: 11, color: '#3d5a70', marginTop: 6, lineHeight: 1.5 }}>
          No raw data shared across clients. Only model weights aggregated via FedAvg every round. Demonstrates privacy-preserving industrial ML without central data lake.
        </div>
      </div>
    </div>
  );
}

function SimpleBars({ data, valueKey, max }) {
  return (
    <div style={{ height: 140, display: 'flex', alignItems: 'flex-end', gap: 20, padding: '8px 12px', borderLeft: '1px solid #0d2035', borderBottom: '1px solid #0d2035' }}>
      {data.map(d => (
        <div key={d.name} style={{ flex: 1, height: '100%', display: 'flex', flexDirection: 'column', justifyContent: 'flex-end', alignItems: 'center', gap: 5 }}>
          <div title={`${d.name}: ${d[valueKey]}`} style={{ width: '55%', height: `${Math.max(4, (d[valueKey] / max) * 100)}%`, background: d.fill, borderRadius: '3px 3px 0 0' }} />
          <div style={{ color: '#6b8aaa', fontSize: 9, textAlign: 'center', whiteSpace: 'pre-line' }}>{d.name}</div>
        </div>
      ))}
    </div>
  );
}
