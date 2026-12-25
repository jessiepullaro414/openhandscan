/** What the recording has so far: ticks that fill. No numbers: the hint says what to do, this only shows it adds up. */
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Check, type LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import type { SweepProgress as Progress, Tick, TiltWay } from "../../../lib/sweep";
import { cn } from "../../../lib/util";

const ARROW: Record<TiltWay, LucideIcon> = { left: ArrowLeft, right: ArrowRight, towards: ArrowDown, away: ArrowUp };

/** A round tick that fills as `share` grows. */
function Ring({ share, done, icon: Icon }: Tick & { icon?: LucideIcon }) {
  const r = 11;
  const c = 2 * Math.PI * r;
  return (
    <span className={cn("relative grid h-[25px] w-[25px] shrink-0 place-items-center rounded-full", done ? "bg-ok text-white" : "text-muted")} aria-hidden>
      {done ? (
        <Check size={16} strokeWidth={3} />
      ) : (
        <>
          <svg viewBox="0 0 28 28" className="absolute inset-0 -rotate-90">
            <circle cx="14" cy="14" r={r} fill="none" stroke="var(--c-surface-3)" strokeWidth="4" />
            {share > 0 ? <circle cx="14" cy="14" r={r} fill="none" stroke="var(--c-ok)" strokeWidth="4" strokeDasharray={`${c * share} ${c}`} /> : null}
          </svg>
          {Icon ? <Icon size={12} strokeWidth={2.5} /> : null}
        </>
      )}
    </span>
  );
}

function Item({ tick, label, icon }: { tick: Tick; label: string; icon?: LucideIcon }) {
  return (
    <li className="flex min-w-0 items-center gap-2">
      <Ring share={tick.share} done={tick.done} icon={icon} />
      <span className={cn("truncate text-sm", tick.done ? "text-muted" : "text-fg")}>{label}</span>
      <span className="sr-only">{tick.done ? ": done" : ": not yet"}</span>
    </li>
  );
}

function Group({ title, children, className }: { title: string; children: ReactNode; className?: string }) {
  return (
    <section className={className} aria-label={title}>
      <h2 className="mb-1 text-xs font-semibold text-subtle">{title}</h2>
      {children}
    </section>
  );
}

const PLACE = ["top left", "top", "top right", "left", "middle", "right", "bottom left", "bottom", "bottom right"];

/** The 3 x 3 places of the picture; `wanted`: the one the hint asks for. */
function Places({ places, wanted }: { places: Tick[]; wanted: number | null }) {
  return (
    <ul className="grid h-[92px] w-[147px] grid-cols-3 grid-rows-3 gap-[3px]">
      {places.map((p, i) => (
        <li
          key={i}
          className={cn("relative grid place-items-center overflow-hidden rounded-[5px]", p.done ? "bg-ok text-white" : "bg-surface-3", wanted === i && "ring-[3px] ring-accent")}
        >
          {p.done ? <Check size={15} strokeWidth={3} aria-hidden /> : <span className="absolute inset-x-0 bottom-0 bg-ok/60" style={{ height: `${Math.round(p.share * 100)}%` }} aria-hidden />}
          <span className="sr-only">
            {PLACE[i]}: {p.done ? "done" : "not yet"}
          </span>
        </li>
      ))}
    </ul>
  );
}

export function SweepProgress({ progress: p, wanted }: { progress: Progress; wanted: number | null }) {
  return (
    <div className="space-y-2.5" role="group" aria-label="What the recording has so far">
      <div className="grid grid-cols-[auto_1fr] gap-x-6">
        <div className="space-y-2">
          <Group title="Places">
            <Places places={p.places} wanted={wanted} />
          </Group>
          {p.turning ? (
            <Group title="Turning (last)">
              <span className="block h-3 overflow-hidden rounded-full bg-surface-3" role="img" aria-label={p.turning.done ? "done" : "not yet"}>
                <span className="block h-full rounded-full bg-ok transition-[width] duration-300" style={{ width: `${Math.round(p.turning.share * 100)}%` }} />
              </span>
            </Group>
          ) : null}
        </div>
        <Group title="Tilts">
          <ul className="grid gap-y-1.5">
            {p.tilts.map((t) => (
              <Item key={t.key} tick={t} label={t.label} icon={ARROW[t.way]} />
            ))}
          </ul>
        </Group>
      </div>
      <Group title="Distances">
        <ul className="grid grid-cols-3 gap-2">
          {p.distances.map((d) => (
            <Item key={d.key} tick={d} label={d.label} />
          ))}
        </ul>
      </Group>
      {p.lasers.length ? (
        <Group title="Laser lines">
          <ul className="grid gap-y-0.5">
            {p.lasers.map((l) => (
              <li key={l.name} className="grid grid-cols-3 items-center gap-2">
                <span className={cn("truncate text-sm", l.near && l.far ? "text-muted" : "text-fg")} title={l.label}>
                  {l.label}
                </span>
                {([["Close", l.near], ["Far", l.far]] as const).map(([label, done]) => (
                  <span key={label} className="flex items-center gap-2 text-sm">
                    <Ring share={0} done={done} />
                    <span className={done ? "text-muted" : "text-fg"}>{label}</span>
                    <span className="sr-only">{done ? ": done" : ": not yet"}</span>
                  </span>
                ))}
              </li>
            ))}
          </ul>
        </Group>
      ) : null}
    </div>
  );
}
