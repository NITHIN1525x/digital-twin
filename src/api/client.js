import axios from 'axios';
import { API_ORIGIN } from './config';

const api = axios.create({
  baseURL: API_ORIGIN,
});

export async function predictRUL(sensorWindow, dataset = 'FD001') {
  try {
    const response = await api.post('/predict/rul', { window: sensorWindow, dataset });
    return response.data;
  } catch (error) {
    console.error('predictRUL failed:', error);
    return null;
  }
}

export async function predictAnomaly(sensorWindow, dataset = 'FD001') {
  try {
    const response = await api.post('/predict/anomaly', { window: sensorWindow, dataset });
    return response.data;
  } catch (error) {
    console.error('predictAnomaly failed:', error);
    return null;
  }
}

export async function predictRisk(rulMean, anomalyScore) {
  try {
    const response = await api.post('/predict/risk', { rul_mean: rulMean, anomaly_score: anomalyScore });
    return response.data;
  } catch (error) {
    console.error('predictRisk failed:', error);
    return null;
  }
}

export async function explainSensors(sensorWindow, dataset = 'FD001') {
  try {
    const response = await api.post('/explain', { window: sensorWindow, dataset });
    return response.data;
  } catch (error) {
    console.error('explainSensors failed:', error);
    return null;
  }
}

export async function fetchHeatmap(sensorWindow, dataset = 'FD001') {
  try {
    const response = await api.post('/explain/heatmap', { window: sensorWindow, dataset });
    return response.data;
  } catch (error) {
    console.error('fetchHeatmap failed:', error);
    return null;
  }
}

export async function whatIfPredict(sensorWindow, modifiedSensors, dataset = 'FD001') {
  try {
    const response = await api.post('/whatif', { window: sensorWindow, modified_sensors: modifiedSensors, dataset });
    return response.data;
  } catch (error) {
    console.error('whatIfPredict failed:', error);
    return null;
  }
}

export async function fetchExperiments() {
  try {
    const response = await api.get('/experiments');
    return response.data;
  } catch (error) {
    console.error('fetchExperiments failed:', error);
    return null;
  }
}

export async function fetchFederatedResults() {
  try {
    const response = await api.get('/federated');
    return response.data;
  } catch (error) {
    console.error('fetchFederatedResults failed:', error);
    return null;
  }
}

export async function fetchInitialReading(engineId, dataset = 'FD001') {
  try {
    const response = await api.get('/stream/init', { params: { engine_id: engineId, dataset } });
    return response.data;
  } catch (error) {
    console.error('fetchInitialReading failed:', error);
    return null;
  }
}

export async function fetchStreamReading(engineId, cycle, dataset = 'FD001') {
  try {
    const response = await api.get('/stream/reading', { params: { engine_id: engineId, cycle, dataset } });
    return response.data;
  } catch (error) {
    console.error('fetchStreamReading failed:', error);
    return null;
  }
}
