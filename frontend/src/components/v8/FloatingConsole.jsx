import {useCallback, useLayoutEffect, useRef} from 'react';

const MARGIN = 8;
const STEPS = {ArrowLeft: [-1,0], ArrowRight: [1,0], ArrowUp: [0,-1], ArrowDown: [0,1]};

export default function FloatingConsole({floating, closed, onClose, frameRef, surfaceRef, layerControl, children}) {
  const position = useRef(null);
  const drag = useRef(null);

  const place = useCallback((requested = position.current) => {
    const panel = frameRef.current;
    const surface = surfaceRef.current;
    if (!panel || !surface || !panel.offsetParent) return null;
    const area = surface.getBoundingClientRect();
    const origin = panel.offsetParent.getBoundingClientRect();
    const maxHeight = Math.max(0, Math.min(440, Math.max(215, area.height * 0.56), area.height - MARGIN * 2));
    panel.style.maxHeight = `${Math.floor(maxHeight)}px`;
    const size = panel.getBoundingClientRect();
    const right = Math.max(MARGIN, area.width - size.width - MARGIN);
    const bottom = Math.max(MARGIN, area.height - size.height - MARGIN);
    const x = Math.min(right, Math.max(MARGIN, requested?.x ?? MARGIN));
    const y = Math.min(bottom, Math.max(MARGIN, requested?.y ?? bottom));
    panel.style.left = `${area.left - origin.left + x}px`;
    panel.style.top = `${area.top - origin.top + y}px`;
    return {x,y};
  }, [frameRef,surfaceRef]);

  useLayoutEffect(() => {
    if (!floating || closed) return undefined;
    const panel = frameRef.current;
    const surface = surfaceRef.current;
    if (!panel || !surface) return undefined;
    const fit = () => place();
    fit();
    const resize = new ResizeObserver(fit);
    resize.observe(surface);
    resize.observe(panel);
    return () => {
      resize.disconnect();
      drag.current = null;
      panel.style.removeProperty('left');
      panel.style.removeProperty('top');
      panel.style.removeProperty('max-height');
    };
  }, [floating,closed,place,frameRef,surfaceRef]);

  const startDrag = event => {
    if (event.button !== 0 || !event.isPrimary) return;
    const start = place();
    if (!start) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = {id:event.pointerId, pointerX:event.clientX, pointerY:event.clientY, ...start};
  };
  const move = event => {
    const start = drag.current;
    if (start?.id !== event.pointerId) return;
    position.current = place({x:start.x + event.clientX - start.pointerX, y:start.y + event.clientY - start.pointerY});
  };
  const end = event => {if (drag.current?.id === event.pointerId) drag.current = null;};
  const moveByKey = event => {
    const direction = STEPS[event.key];
    if (!direction) return;
    event.preventDefault();
    const start = place();
    if (!start) return;
    position.current = place({x:start.x + direction[0] * 16, y:start.y + direction[1] * 16});
  };

  return <section id="ow-console" className={'v8-card aw-cons'+(floating?' ow-floating-console':'')} aria-label="控制台"
    ref={frameRef} hidden={floating&&closed}>
    {floating&&<header className="ow-floating-title">
      <button type="button" className="ow-floating-handle" aria-label="移动控制台" title="拖动标题栏，或用方向键移动"
        onPointerDown={startDrag} onPointerMove={move} onPointerUp={end} onPointerCancel={end}
        onLostPointerCapture={end} onKeyDown={moveByKey}>控制台</button>
      {layerControl}
      <button type="button" className="ow-floating-close" aria-label="关闭控制台" onClick={onClose}>×</button>
    </header>}
    {children}
  </section>;
}
