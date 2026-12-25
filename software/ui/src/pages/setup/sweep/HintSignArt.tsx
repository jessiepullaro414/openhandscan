/** The sign beside the hint: which way the scanner goes (lib/sweep `hintSign`), readable from across the table. */
import type { HintSign } from "../../../lib/sweep";

export function HintSignArt({ sign: s }: { sign: HintSign }) {
  const line = { fill: "none", stroke: "currentColor", strokeWidth: 10, strokeLinecap: "round", strokeLinejoin: "round" } as const;
  return (
    <svg viewBox="0 0 100 100" width="100%" height="100%" aria-hidden>
      {s.sign === "move" ? (
        <path {...line} strokeWidth={13} d="M10 50 H88 M56 18 L89 50 L56 82" transform={`rotate(${s.angle} 50 50)`} />
      ) : s.sign === "tilt" ? (
        // the scanner from above; its thick side goes down
        <g transform={`rotate(${s.angle} 50 50)`}>
          <rect {...line} strokeWidth={5} x="12" y="12" width="76" height="76" rx="12" opacity="0.55" />
          <path {...line} strokeWidth={14} d="M88 20 V80" />
          <path {...line} strokeWidth={9} d="M26 50 H66 M50 33 L67 50 L50 67" />
        </g>
      ) : (
        // from the side: the scanner over the board
        <g {...line}>
          <path strokeWidth={9} d="M8 94 H92" />
          <rect strokeWidth={6} x="26" y={s.sign === "closer" ? 6 : 52} width="48" height="20" rx="6" opacity="0.55" />
          <path d={s.sign === "closer" ? "M50 38 V76 M32 60 L50 78 L68 60" : "M50 42 V8 M32 25 L50 7 L68 25"} />
        </g>
      )}
    </svg>
  );
}
