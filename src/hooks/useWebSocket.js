import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchStreamReading } from '../api/client';
import { WS_ORIGIN } from '../api/config';

export default function useWebSocket(engineId, streamDelay, dataset) {
  const socketRef = useRef(null);
  const cycleRef = useRef(1);
  const runningRef = useRef(false);
  const [latestReading, setLatestReading] = useState(null);
  const [isConnected, setIsConnected] = useState(false);
  const [isPolling, setIsPolling] = useState(false);
  const [isRunning, setIsRunning] = useState(false);

  const sendMessage = useCallback((message) => {
    if (socketRef.current?.readyState === WebSocket.OPEN) {
      socketRef.current.send(JSON.stringify(message));
    }
  }, []);

  const startStream = useCallback(() => {
    runningRef.current = true;
    setIsRunning(true);
    sendMessage({ action: 'start', engine_id: engineId, delay_ms: streamDelay, dataset });
  }, [dataset, engineId, sendMessage, streamDelay]);

  const stopStream = useCallback(() => {
    runningRef.current = false;
    setIsRunning(false);
    sendMessage({ action: 'stop' });
  }, [sendMessage]);

  const resetStream = useCallback(() => {
    runningRef.current = false;
    setIsRunning(false);
    cycleRef.current = 1;
    sendMessage({ action: 'reset', engine_id: engineId, dataset });
    setLatestReading(null);
  }, [dataset, engineId, sendMessage]);

  useEffect(() => {
    runningRef.current = false;
    setIsRunning(false);
    cycleRef.current = 1;
    const socket = new WebSocket(`${WS_ORIGIN}/stream`);
    let intentionalClose = false;
    socketRef.current = socket;

    socket.onopen = () => {
      setIsConnected(true);
      setIsPolling(false);
    };

    socket.onmessage = (event) => {
      try {
        const reading = JSON.parse(event.data);
        cycleRef.current = Number(reading.cycle ?? cycleRef.current) + 1;
        setLatestReading(reading);
      } catch (error) {
        console.error('WebSocket message parse failed:', error);
      }
    };

    socket.onerror = (error) => {
      if (!intentionalClose) {
        console.warn('WebSocket stream unavailable. Make sure FastAPI is running on 127.0.0.1:8000.', error);
      }
      setIsConnected(false);
    };

    socket.onclose = () => {
      setIsConnected(false);
    };

    return () => {
      intentionalClose = true;
      socket.close();
      socketRef.current = null;
    };
  }, [dataset, engineId, streamDelay]);

  useEffect(() => {
    if (isConnected || !isRunning) {
      setIsPolling(false);
      return undefined;
    }

    let cancelled = false;
    setIsPolling(true);

    const tick = async () => {
      if (cancelled || !runningRef.current || socketRef.current?.readyState === WebSocket.OPEN) {
        return;
      }
      const reading = await fetchStreamReading(engineId, cycleRef.current, dataset);
      if (!reading || cancelled) {
        return;
      }
      setLatestReading(reading);
      const maxCycles = Number(reading.max_cycles ?? 1);
      cycleRef.current = Number(reading.cycle ?? cycleRef.current) >= maxCycles ? 1 : Number(reading.cycle ?? cycleRef.current) + 1;
    };

    tick();
    const intervalId = window.setInterval(tick, Math.max(100, Number(streamDelay)));
    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
      setIsPolling(false);
    };
  }, [dataset, engineId, isConnected, isRunning, streamDelay]);

  return { latestReading, isConnected, isStreaming: isRunning && (isConnected || isPolling), startStream, stopStream, resetStream };
}
