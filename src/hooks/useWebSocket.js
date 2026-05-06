import { useCallback, useEffect, useRef, useState } from 'react';

export default function useWebSocket(engineId, streamDelay) {
  const socketRef = useRef(null);
  const [latestReading, setLatestReading] = useState(null);
  const [isConnected, setIsConnected] = useState(false);

  const sendMessage = useCallback((message) => {
    if (socketRef.current?.readyState === WebSocket.OPEN) {
      socketRef.current.send(JSON.stringify(message));
    }
  }, []);

  const startStream = useCallback(() => {
    sendMessage({ action: 'start', engine_id: engineId, delay_ms: streamDelay });
  }, [engineId, sendMessage, streamDelay]);

  const stopStream = useCallback(() => {
    sendMessage({ action: 'stop' });
  }, [sendMessage]);

  const resetStream = useCallback(() => {
    sendMessage({ action: 'reset', engine_id: engineId });
    setLatestReading(null);
  }, [engineId, sendMessage]);

  useEffect(() => {
    const socket = new WebSocket('ws://localhost:8000/stream');
    socketRef.current = socket;

    socket.onopen = () => {
      setIsConnected(true);
      socket.send(JSON.stringify({ action: 'start', engine_id: engineId, delay_ms: streamDelay }));
    };

    socket.onmessage = (event) => {
      try {
        setLatestReading(JSON.parse(event.data));
      } catch (error) {
        console.error('WebSocket message parse failed:', error);
      }
    };

    socket.onerror = (error) => {
      console.error('WebSocket error:', error);
      setIsConnected(false);
    };

    socket.onclose = () => {
      setIsConnected(false);
    };

    return () => {
      socket.close();
      socketRef.current = null;
    };
  }, [engineId, streamDelay]);

  return { latestReading, isConnected, startStream, stopStream, resetStream };
}
