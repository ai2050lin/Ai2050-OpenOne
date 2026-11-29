import {useId, useLayoutEffect, useRef, useState} from 'react';
import {createPortal} from 'react-dom';

export default function ConsoleHelp({label, children}) {
  const id = useId();
  const anchor = useRef(null);
  const tooltip = useRef(null);
  const [open, setOpen] = useState(false);

  useLayoutEffect(() => {
    if (!open || !children) return undefined;
    const position = () => {
      const button = anchor.current.getBoundingClientRect();
      const bubble = tooltip.current;
      const {width, height} = bubble.getBoundingClientRect();
      const padding = 8;
      const below = button.bottom + padding;
      bubble.style.left = `${Math.max(padding, Math.min(button.left, window.innerWidth - width - padding))}px`;
      bubble.style.top = `${below + height <= window.innerHeight - padding ? below : Math.max(padding, button.top - height - padding)}px`;
    };
    const close = () => setOpen(false);
    const dismiss = event => {
      if (event.key !== 'Escape') return;
      event.stopPropagation();
      close();
    };
    position();
    window.addEventListener('resize', position);
    window.addEventListener('scroll', close, true);
    document.addEventListener('keydown', dismiss, true);
    return () => {
      window.removeEventListener('resize', position);
      window.removeEventListener('scroll', close, true);
      document.removeEventListener('keydown', dismiss, true);
    };
  }, [open, children]);

  if (!children) return null;
  return <>
    <button ref={anchor} type="button" className="ow-console-help" aria-label={label} aria-describedby={open?id:undefined}
      onPointerEnter={event=>{if (event.pointerType !== 'touch') setOpen(true);}}
      onPointerLeave={event=>{if (event.pointerType !== 'touch') setOpen(false);}}
      onFocus={event=>{if (event.currentTarget.matches(':focus-visible')) setOpen(true);}}
      onBlur={()=>setOpen(false)} onClick={()=>setOpen(true)}>?</button>
    {open && createPortal(<span ref={tooltip} className="ow-console-tooltip" id={id} role="tooltip">{children}</span>, document.body)}
  </>;
}
