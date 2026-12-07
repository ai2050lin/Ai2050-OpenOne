import {useCallback, useLayoutEffect, useRef} from 'react';
import {usePanelDrag} from './usePanelDrag.js';

const MARGIN = 8;

export default function FloatingConsole({floating, closed, onClose, frameRef, surfaceRef, layerControl, children}) {
  const position = useRef(null);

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
      panel.style.removeProperty('left');
      panel.style.removeProperty('top');
      panel.style.removeProperty('max-height');
    };
  }, [floating,closed,place,frameRef,surfaceRef]);

  const dragHandle = usePanelDrag(floating && !closed, place, position);

  return <section id="ow-console" className={'v8-card aw-cons'+(floating?' ow-floating-console':'')} aria-label="控制台"
    ref={frameRef} hidden={floating&&closed}>
    {floating&&<header className="ow-floating-title">
      <button type="button" className="ow-floating-handle" aria-label="移动控制台" title="拖动标题栏，或用方向键移动"
        {...dragHandle}>控制台</button>
      {layerControl}
      <button type="button" className="ow-floating-close" aria-label="关闭控制台" onClick={onClose}>×</button>
    </header>}
    {children}
  </section>;
}
