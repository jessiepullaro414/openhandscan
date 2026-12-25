/**
 * One camera's picture on the record-and-move page, with the place to bring the board to and the board's outline drawn
 * on it. Turned when the cameras are mounted upside down. The JPEG is set straight on the element, about 9 times a
 * second, outside React. No arrow here: the board moves in the picture against the scanner, whose way the hint's sign shows.
 */
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Spinner } from "../../../components/ui/Feedback";
import { outlineOf, sweepOf, type Region } from "../../../lib/sweep";
import { sideWord, TURN_CLASS } from "../../../lib/upsideDown";
import { cn } from "../../../lib/util";
import { useCalib } from "../../../store/calib";
import { useUpsideDown } from "../../../store/device";

export function SweepPicture({ side, region, className }: { side: "left" | "right"; region?: Region | null; className?: string }) {
  const camera = side === "left" ? "calib_left" : "calib_right";
  const box = useRef<HTMLDivElement>(null);
  const img = useRef<HTMLImageElement>(null);
  const has = useCalib((s) => !!s.previews[camera]);
  const w = useCalib((s) => s.live?.image_size?.[0] ?? 1280);
  const h = useCalib((s) => s.live?.image_size?.[1] ?? 800);
  const outline = useCalib((s) => (side === "left" ? (sweepOf(s.live)?.outline ?? null) : null));
  const turned = useUpsideDown();
  const [size, setSize] = useState({ w: 0, h: 0 });

  // as large as the room allows, at the picture's own shape
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const fit = () => {
      const fw = Math.floor(Math.min(el.clientWidth, (el.clientHeight * w) / h));
      setSize((s) => (s.w === fw ? s : { w: fw, h: Math.floor((fw * h) / w) }));
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(el);
    return () => ro.disconnect();
  }, [w, h]);

  const shown = size.w > 20;
  useEffect(() => {
    const show = (url: string | undefined) => {
      if (img.current && url && img.current.src !== url) img.current.src = url;
    };
    show(useCalib.getState().previews[camera]?.url);
    return useCalib.subscribe((s, p) => {
      if (s.previews[camera] !== p.previews[camera]) show(s.previews[camera]?.url);
    });
  }, [camera, shown]);

  const board = outlineOf(outline, [w, h], turned);
  const at = region ? { x: region[0] * w, y: region[1] * h, w: (region[2] - region[0]) * w, h: (region[3] - region[1]) * h } : null;
  const u = w / 1280; // one unit of the drawing, whatever the picture's size
  return (
    <div ref={box} className={cn("grid min-h-0 min-w-0 place-items-center", className)}>
      {shown ? (
        <figure className="relative overflow-hidden rounded-xl border border-line-strong bg-black shadow-md" style={{ width: size.w, height: size.h }} aria-label={`${sideWord(side, turned)} camera: live picture`}>
          <img ref={img} alt="" draggable={false} className={cn("absolute inset-0 h-full w-full object-fill", has ? "opacity-100" : "opacity-0", turned && TURN_CLASS)} />
          {has ? (
            <svg viewBox={`0 0 ${w} ${h}`} className="absolute inset-0 h-full w-full" aria-hidden>
              {at ? <rect x={at.x + 6 * u} y={at.y + 6 * u} width={at.w - 12 * u} height={at.h - 12 * u} rx={14 * u} fill="rgb(76 141 255 / 0.28)" stroke="#8fbcff" strokeWidth={9 * u} strokeDasharray={`${34 * u} ${20 * u}`} /> : null}
              {board ? <polygon points={board.join(" ")} fill="none" stroke="#46d369" strokeWidth={7 * u} strokeLinejoin="round" /> : null}
            </svg>
          ) : (
            <div className="absolute inset-0 grid place-items-center">
              <span className="flex flex-col items-center gap-2 text-xs text-white/60">
                <Spinner size={18} /> Waiting for the camera…
              </span>
            </div>
          )}
          <figcaption className="absolute left-2 top-2 rounded-md bg-black/60 px-1.5 py-0.5 text-[11px] font-medium text-white/90 backdrop-blur-sm">{sideWord(side, turned)} camera</figcaption>
        </figure>
      ) : null}
    </div>
  );
}
