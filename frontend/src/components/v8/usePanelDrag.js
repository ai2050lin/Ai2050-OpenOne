import { useEffect, useRef } from 'react';

const STEPS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

export function usePanelDrag(enabled, place, position) {
  const drag = useRef(null);

  useEffect(() => {
    if (!enabled) drag.current = null;
  }, [enabled]);

  const end = event => {
    if (drag.current?.pointerId === event.pointerId) drag.current = null;
  };

  return {
    onPointerDown(event) {
      if (!enabled || event.button !== 0 || !event.isPrimary || drag.current) return;
      const start = place();
      if (!start) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      drag.current = { ...start, pointerId: event.pointerId, clientX: event.clientX, clientY: event.clientY };
    },
    onPointerMove(event) {
      const start = drag.current;
      if (start?.pointerId !== event.pointerId) return;
      position.current = place({
        x: start.x + event.clientX - start.clientX,
        y: start.y + event.clientY - start.clientY,
      });
    },
    onPointerUp: end,
    onPointerCancel: end,
    onLostPointerCapture: end,
    onKeyDown(event) {
      const direction = STEPS[event.key];
      if (!enabled || !direction) return;
      const start = place();
      if (!start) return;
      event.preventDefault();
      position.current = place({ x: start.x + direction[0] * 16, y: start.y + direction[1] * 16 });
    },
  };
}
