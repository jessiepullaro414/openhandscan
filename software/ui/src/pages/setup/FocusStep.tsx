/**
 * Focus the lasers (`#/setup/focus`, FEATURE_PLAN X4m): one laser lit at a time while the builder turns its lens until
 * the line is as thin as it gets. The width now in big digits, the best so far, the engine's words for which way to
 * turn, and a tone whose pitch rises as the line gets thinner (turning the lens while listening, not looking).
 *
 * A hand crossing the beam reads "Line hidden", never an error. There is no pass/fail width. Every way out of the
 * running screen ends the step (cancel), so no laser stays lit: leaving the page, closing the window, Stop. A stop is
 * sent whatever else is in flight and tried again when it fails (lib/focusStop). The laser lit is the session's (the
 * engine's answer to a pick or Next); a live reading counts only for that laser and only since it was lit.
 * The screen never says by itself that the lasers are off: it shows the engine's ending notice, which says so only
 * when the control board confirmed it.
 * The engine's own notice says how the step ended and whether the board confirmed the lasers are off.
 */
import { ArrowRight, Check, Crosshair, Play, RotateCcw, SkipForward, Square, TriangleExclamationPoint, Volume2, VolumeX, Zap } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { CalibSession, FocusLaserSummary, FocusReading } from "../../api/types";
import { sentence } from "../../api/http";
import { Button, IconButton } from "../../components/ui/Button";
import { Skeleton } from "../../components/ui/Feedback";
import { Callout } from "../../components/ui/Layout";
import { fmtWidth, isLastLaser, laserHeading, laserTitle, readingLook, thinnerPct, toneHz } from "../../lib/focusLasers";
import { navigate, paths } from "../../lib/router";
import { STEP_META } from "../../lib/setup";
import { playFocusTone, unlockAudio } from "../../lib/sound";
import { cn, storage, useHotkeys } from "../../lib/util";
import { endingNotice } from "../../lib/focusStop";
import { isSessionActive, useCalib } from "../../store/calib";
import { useConnection } from "../../store/connection";
import { useDevice, useUpsideDown } from "../../store/device";
import { seenSide, TURN_CLASS } from "../../lib/upsideDown";
import { isLive, useSession } from "../../store/session";
import { useSetup } from "../../store/setup";
import { ErrorCallout, SimChip, StepFooter, StepHeader, StepPage } from "./common";

const SAFETY = "These are Class 3R lasers. Aim the scanner at a plain matte surface about 30 cm away, never at eyes or anything shiny.";

const HOW = [
  "Lay a sheet of plain white paper flat, or use a matte wall, about 30 cm in front of the scanner. Hold the scanner still and keep the paper where it is.",
  "One laser lights at a time. Turn the lens at the front of that laser slowly. Watch the width, or just listen: the tone rises as the line gets thinner.",
  "When it says you passed the best, turn back a little. Then press Next laser, or the trigger.",
  "After the last laser, fix each lens so it can't turn, and redo the Lasers step.",
];

const AFTER = [
  "Fix each focus ring so it can't turn: a small dab of hot glue or nail polish where the lens meets the laser.",
  "Focusing moves the lines a little, so redo the Lasers step before you scan.",
];

const TONE_KEY = "ohs.focusTone";

/** Set while the running screen is mounted; a cleanup stops only if no new mount took over (React's dev remount). */
let mounts = 0;
/** Set while the Focus page is mounted: a start answered after the page was left is stopped at once. */
let pageMounts = 0;
/** Each laser's direction once a reading said it ("horizontal": a level line), and when this window first saw the
 * session `seenFor` (the ending notice is looked for from then on). */
const seen: { seenFor: string | null; since: number; families: Record<string, string> } = { seenFor: null, since: 0, families: {} };
function familiesOf(id: string | null | undefined): Record<string, string> {
  if (seen.seenFor !== (id ?? null)) {
    seen.seenFor = id ?? null;
    seen.since = Date.now();
    seen.families = {};
  }
  return seen.families;
}

/** Start focusing; when the answer comes after the page was left, stop it again (no laser lit without its screen). */
async function startFocusing(): Promise<void> {
  unlockAudio();
  const ok = await useCalib.getState().start("focus");
  if (ok && pageMounts === 0) void useCalib.getState().focusStop();
}

// ------------------------------------------------------------------ before it starts
function Intro({ other }: { other: CalibSession | null }) {
  const device = useDevice((s) => s.device);
  const target = useSetup((s) => s.setup?.target);
  const startError = useCalib((s) => (s.startError?.kind === "focus" ? s.startError.err : null));
  const clearError = useCalib((s) => s.clearStartError);
  const action = useCalib((s) => s.action);
  const scanning = useSession((s) => isLive(s.session));
  const connected = !!device?.connected;
  const replay = device?.source === "replay";
  const sim = device?.source === "sim" || target === "sim";
  const noPico = device?.source === "camera" && !device.pico?.connected;
  const blocked = !connected || replay || scanning || !!other || noPico;

  useEffect(() => () => clearError(), [clearError]);

  const blockers: { title: string; text: string; to: string; label: string }[] = [];
  if (!connected) blockers.push({ title: "Connect the scanner first", text: "Focusing needs the scanner's camera and its control board.", to: paths.setup("connect"), label: "Go to Connect" });
  else if (replay) blockers.push({ title: "A replay is connected", text: "Focusing needs the scanner's camera.", to: paths.setup("connect"), label: "Go to Connect" });
  else if (noPico)
    blockers.push({ title: "Focusing needs the control board", text: "It lights one laser at a time through the control board (Pico or ESP32).", to: paths.setup("connect"), label: "Go to Connect" });
  if (scanning) blockers.push({ title: "A scan is running", text: "Stop the scan first: a scan and focusing never run together.", to: paths.scan(), label: "Open the Scan page" });
  if (other && other.kind && other.kind !== "focus")
    blockers.push({
      title: other.kind === "sweep" ? "The record-and-move calibration is still open" : `The ${STEP_META[other.kind].title} step is still open`,
      text: "One calibration runs at a time: finish it or cancel it first.",
      to: paths.setup(other.kind),
      label: "Open it",
    });

  return (
    <StepPage wide>
      <StepHeader page="focus" />
      <Callout tone="warn" icon={Zap} title="The lasers switch on, one at a time" className="mb-5">
        {SAFETY}
      </Callout>
      <div className="grid gap-5 lg:grid-cols-[1fr_1.1fr]">
        <div className="overflow-hidden rounded-xl border border-line bg-surface shadow-sm">
          <FocusArt />
        </div>
        <div className="rounded-xl border border-line bg-surface p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-fg">How it works</h2>
          <ol className="mt-3 space-y-2.5">
            {HOW.map((t, i) => (
              <li key={i} className="flex gap-3 text-sm text-fg">
                <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-accent-soft text-xs font-semibold text-accent">{i + 1}</span>
                <span className="pt-0.5">{t}</span>
              </li>
            ))}
          </ol>
          <p className="mt-4 border-t border-line pt-3 text-xs text-muted">
            <b className="font-medium text-fg">You need:</b> a sheet of plain paper and your fingers on each laser's lens. No calibration is needed first. About 1 minute a laser.
          </p>
        </div>
      </div>

      <div className="mt-5 space-y-3">
        {blockers.map((b) => (
          <Callout
            key={b.title}
            tone="warn"
            icon={TriangleExclamationPoint}
            title={b.title}
            actions={
              <Button size="sm" variant="primary" onClick={() => navigate(b.to)}>
                {b.label}
              </Button>
            }
          >
            {b.text}
          </Callout>
        ))}
        {sim && connected ? (
          <Callout tone="neutral" icon={Crosshair} title="The simulator draws every line at one width">
            The width never changes here. Try the step on the real scanner.
          </Callout>
        ) : null}
        {startError ? <ErrorCallout title="Couldn't start focusing" err={startError} here="focus" onRetry={() => void startFocusing()} onDismiss={clearError} /> : null}
      </div>

      <div className="mt-5 flex flex-wrap items-center gap-3 rounded-xl border border-line bg-surface p-5 shadow-sm">
        <Button
          variant="primary"
          size="xl"
          icon={Play}
          loading={action === "start"}
          disabled={blocked}
          onClick={() => void startFocusing()}
        >
          Start focusing
        </Button>
        <span className="text-sm text-muted">You can stop at any time: every laser switches off.</span>
      </div>
      <StepFooter page="focus" />
    </StepPage>
  );
}

/** A thick fuzzy line turning into a thin sharp one. */
function FocusArt() {
  return (
    <svg viewBox="0 0 320 180" className="h-auto w-full" aria-hidden>
      <rect width="320" height="180" rx="12" fill="#191c20" />
      <rect x="24" y="30" width="272" height="120" rx="4" fill="#eceae4" />
      <defs>
        <filter id="focus-blur" filterUnits="userSpaceOnUse" x="20" y="40" width="140" height="60">
          <feGaussianBlur stdDeviation="4" />
        </filter>
      </defs>
      <path d="M40 70 L140 70" stroke="#ff3322" strokeWidth="10" opacity="0.7" filter="url(#focus-blur)" />
      <path d="M180 70 L280 70" stroke="#ff3322" strokeWidth="2.5" />
      <path d="M150 70 L166 70" stroke="#6aa6ff" strokeWidth="2.5" strokeLinecap="round" />
      <path d="M162 64 L170 70 L162 76" stroke="#6aa6ff" strokeWidth="2.5" fill="none" strokeLinecap="round" strokeLinejoin="round" />
      <text x="90" y="112" textAnchor="middle" fontSize="15" fontFamily="ui-monospace, monospace" fill="#5b5f66">
        12.0 px
      </text>
      <text x="230" y="112" textAnchor="middle" fontSize="15" fontFamily="ui-monospace, monospace" fill="#1b1d20" fontWeight="600">
        4.0 px
      </text>
    </svg>
  );
}

// ------------------------------------------------------------------ running
function useToneSetting(): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState<boolean>(() => storage.get<boolean>(TONE_KEY, true));
  return [
    on,
    (v) => {
      storage.set(TONE_KEY, v);
      setOn(v);
      if (v) unlockAudio();
    },
  ];
}

function Preview() {
  const frame = useCalib((s) => s.previews.calib_left);
  const turned = useUpsideDown(); // cameras mounted upside down: the picture turns, and that camera is the right one
  return (
    <div className="relative grid min-h-0 flex-1 place-items-center overflow-hidden rounded-xl border border-line bg-black">
      {frame ? (
        <img src={frame.url} alt={`The ${seenSide("left", turned)} camera's picture`} className={cn("h-full w-full object-contain", turned && TURN_CLASS)} draggable={false} />
      ) : (
        <span className="text-sm text-muted">Waiting for the camera…</span>
      )}
    </div>
  );
}

function FocusScreen({ onEndedEarly }: { onEndedEarly: (lasers: FocusLaserSummary[]) => void }) {
  const session = useCalib((s) => s.session);
  const focusLive = useCalib((s) => (s.live?.kind === "focus" ? (s.live.focus ?? null) : null));
  const liveT = useCalib((s) => (s.live?.kind === "focus" ? s.live.t : 0));
  const action = useCalib((s) => s.action);
  const focusLaser = useCalib((s) => s.focusLaser);
  const focusNext = useCalib((s) => s.focusNext);
  const focusStop = useCalib((s) => s.focusStop);
  const stopping = useCalib((s) => s.focusStopping);
  const [tone, setTone] = useToneSetting();
  const families = familiesOf(session?.id);
  const [, bump] = useState(0);

  // The laser lit is the session's: the engine's answer to a pick or Next. A live message about another laser (sent
  // before the switch) is not this laser's.
  const current = session?.focus?.laser ?? null;
  const liveHere = !!focusLive && !!current && focusLive.laser === current;
  const lasers: FocusLaserSummary[] = (liveHere ? focusLive?.lasers : null) ?? session?.focus?.lasers ?? [];
  const index = Math.max(0, lasers.findIndex((l) => l.name === current));
  const summary = lasers.find((l) => l.name === current) ?? null;
  const last = isLastLaser(lasers, current);

  // This visit of the lit laser: its last reading (a picture that was not measured carries none: the last one stays)
  // and its last width read. Lighting a laser starts a new visit, so nothing of an earlier one shows.
  const visit = useRef<{ laser: string | null; reading: FocusReading | null; width: number | null }>({ laser: current, reading: null, width: null });
  if (visit.current.laser !== current) visit.current = { laser: current, reading: null, width: null };
  const reading = visit.current.reading;
  const look = readingLook(reading);

  // Each live message for the lit laser: keep its reading, and sound the tone for a width.
  useEffect(() => {
    const r = focusLive?.reading;
    const name = focusLive?.laser;
    const lit = useCalib.getState().session?.focus?.laser ?? null;
    if (!r || !name || name !== lit || visit.current.laser !== lit) return;
    visit.current.reading = r;
    if (r.found && r.width_px !== null) visit.current.width = r.width_px;
    if (r.family) familiesOf(useCalib.getState().session?.id)[name] = r.family;
    bump((n) => n + 1);
    if (tone && r.found && r.width_px !== null && !r.flooded) playFocusTone(toneHz(r.width_px));
  }, [liveT]);

  // Every way out ends the step: leaving the page (unless React mounts it again at once), or closing the window.
  useEffect(() => {
    mounts++;
    const onHide = () => {
      if (useCalib.getState().session?.state === "focusing") navigator.sendBeacon?.("/api/calibration/cancel");
    };
    window.addEventListener("pagehide", onHide);
    return () => {
      window.removeEventListener("pagehide", onHide);
      const mine = --mounts;
      setTimeout(() => {
        if (mounts === 0 && mine === 0 && useCalib.getState().session?.state === "focusing") void useCalib.getState().focusStop();
      }, 0);
    };
  }, []);

  const finishNow = async () => {
    const snap = lasers;
    if (await focusStop()) onEndedEarly(snap);
  };
  const next = () => {
    unlockAudio();
    void focusNext();
  };

  useHotkeys({ enter: next, escape: () => void finishNow() }, true);

  const family = current ? (families[current] ?? reading?.family ?? null) : null;
  const width = reading && reading.found ? reading.width_px : null;
  const shownWidth = width ?? visit.current.width; // a hidden line keeps the last width of this visit, dimmed
  const best = summary?.best_px ?? reading?.best_px ?? null;

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-12 shrink-0 items-center gap-3 border-b border-line bg-panel px-4">
        <Crosshair size={17} className="shrink-0 text-accent" aria-hidden />
        <h1 className="shrink-0 text-sm font-semibold text-fg">Focus the lasers</h1>
        <span className="hidden min-w-0 flex-1 truncate text-xs text-muted md:block" title={session?.guidance}>
          {session?.guidance ? sentence(session.guidance) : null}
        </span>
        <span className="flex-1 md:hidden" />
        <SimChip />
        <IconButton icon={tone ? Volume2 : VolumeX} label={tone ? "Mute the tone" : "Sound the tone"} size="sm" active={tone} onClick={() => setTone(!tone)} />
      </header>
      <div className="flex items-center gap-2 border-b border-warn/30 bg-warn-soft px-4 py-1.5 text-xs text-fg" role="note">
        <Zap size={13} className="shrink-0 text-warn" aria-hidden />
        <span className="font-medium">{SAFETY}</span>
      </div>
      <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col p-4">
          <Preview />
        </div>
        <aside className="flex w-[340px] shrink-0 flex-col border-l border-line bg-panel 2xl:w-[380px]" aria-label="Focusing panel">
          <div className="min-h-0 flex-1 overflow-y-auto p-4">
            <div className="text-sm font-semibold text-fg">{lasers.length ? laserHeading(index, lasers.length, family) : "Lighting the first laser…"}</div>
            {summary && !family ? <div className="text-xs text-subtle">Setting: {summary.label}</div> : null}

            <div className="mt-4 rounded-xl border border-line bg-surface p-4" aria-live="polite">
              <div className="text-xs font-medium text-subtle">Width now</div>
              <div className={cn("flex items-baseline gap-2 font-mono tnum", look.kind === "width" ? "text-fg" : "text-subtle")}>
                <span className="text-7xl font-semibold leading-none tracking-tight">{fmtWidth(shownWidth)}</span>
                <span className="text-lg">px</span>
              </div>
              <div className="mt-2 flex items-baseline gap-4 text-sm text-muted">
                <span>
                  Best <b className="font-mono font-semibold text-fg tnum">{fmtWidth(best)}</b> px
                </span>
                {summary?.first_px ? (
                  <span>
                    First <span className="font-mono tnum">{fmtWidth(summary.first_px)}</span> px
                  </span>
                ) : null}
              </div>
              <div
                className={cn(
                  "mt-3 rounded-lg px-3 py-2 text-base font-semibold",
                  look.tone === "ok" ? "bg-ok-soft text-ok" : look.tone === "warn" ? "bg-warn-soft text-fg" : "bg-surface-2 text-fg",
                )}
              >
                {look.text}
              </div>
              {look.detail ? <div className="mt-1.5 text-xs text-muted">{sentence(look.detail)}</div> : null}
            </div>

            <h2 className="mt-5 text-xs font-medium text-subtle">The lasers</h2>
            <ul className="mt-1.5 space-y-1">
              {lasers.map((l, i) => {
                const on = l.name === current;
                return (
                  <li key={l.name}>
                    <button
                      type="button"
                      disabled={on || !!action}
                      onClick={() => {
                        unlockAudio();
                        void focusLaser(l.name);
                      }}
                      className={cn(
                        "flex w-full items-center gap-3 rounded-lg border px-3 py-2 text-left text-sm transition-colors",
                        on ? "border-accent bg-accent-soft" : "border-line bg-surface hover:bg-surface-2",
                      )}
                      aria-current={on ? "true" : undefined}
                      title={on ? "Lit now" : "Light this laser instead"}
                    >
                      <span
                        className={cn(
                          "grid h-6 w-6 shrink-0 place-items-center rounded-full border text-[11px] font-semibold",
                          l.accepted ? "border-ok bg-ok text-white" : on ? "border-accent text-accent" : "border-line-strong text-muted",
                        )}
                        aria-hidden
                      >
                        {l.accepted ? <Check size={13} strokeWidth={3} /> : i + 1}
                      </span>
                      <span className="min-w-0 flex-1 truncate text-fg">{laserTitle(l, families[l.name])}</span>
                      <span className="font-mono text-xs text-muted tnum">{l.best_px ? `best ${fmtWidth(l.best_px)} px` : on ? "lit" : ""}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
          <div className="space-y-2 border-t border-line p-4">
            <Button variant="primary" size="lg" className="w-full" icon={last ? Check : SkipForward} loading={action === "focus_next"} onClick={next}>
              {last ? "Finish" : "Next laser"}
            </Button>
            <Button variant="ghost" className="w-full" icon={Square} loading={stopping} onClick={() => void finishNow()}>
              Stop: every laser off
            </Button>
            <p className="text-center text-xs text-subtle">The trigger does the same as Next laser. Enter: next, Esc: stop.</p>
          </div>
        </aside>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ after
/** The engine's ending notice, as it said it: "The lasers are off." only when the control board confirmed it. */
function OffNotice() {
  const logs = useConnection((s) => s.logs);
  const notice = endingNotice(logs, seen.since);
  if (!notice)
    return (
      <Callout tone="neutral" icon={Zap} title="Check that the lasers are off" className="mb-5">
        The scanner's word on it has not reached this window yet. If a laser still shines, unplug the scanner's USB cable.
      </Callout>
    );
  return notice.confirmed ? (
    <Callout tone="ok" icon={Check} title="The scanner confirmed the lasers are off" className="mb-5">
      {sentence(notice.text)}
    </Callout>
  ) : (
    <Callout tone="danger" icon={TriangleExclamationPoint} title="The lasers may still be on" className="mb-5">
      {sentence(notice.text)}
    </Callout>
  );
}

function Done({ lasers, families, stopped }: { lasers: FocusLaserSummary[]; families: Record<string, string>; stopped: boolean }) {
  const focusStop = useCalib((s) => s.focusStop);
  const action = useCalib((s) => s.action);
  const stopping = useCalib((s) => s.focusStopping);
  // An ended session is only kept for this summary: clear it on the way out.
  const close = async () => {
    const st = useCalib.getState().session?.state;
    if (st === "finished" || st === "stopped") await focusStop();
  };
  return (
    <StepPage>
      <StepHeader
        page="focus"
        title={stopped ? "Focusing stopped" : "Focusing is over"}
        why={stopped ? "What was reached so far is below." : "Each laser's first and best width is below."}
      />
      <OffNotice />
      <div className="rounded-xl border border-line bg-surface shadow-sm">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-line text-left text-xs text-subtle">
              <th className="px-4 py-2 font-medium">Laser</th>
              <th className="px-4 py-2 text-right font-medium">First</th>
              <th className="px-4 py-2 text-right font-medium">Best</th>
              <th className="px-4 py-2 text-right font-medium">Thinner by</th>
            </tr>
          </thead>
          <tbody>
            {lasers.map((l, i) => {
              const pct = thinnerPct(l);
              return (
                <tr key={l.name} className="border-b border-line last:border-0">
                  <td className="px-4 py-2 text-fg">
                    <span className="inline-flex items-center gap-2">
                      {l.accepted ? <Check size={14} className="text-ok" aria-label="Done" /> : <span className="w-3.5" />}
                      {i + 1}. {laserTitle(l, families[l.name])}
                    </span>
                  </td>
                  <td className="px-4 py-2 text-right font-mono text-muted tnum">{l.first_px ? `${fmtWidth(l.first_px)} px` : "–"}</td>
                  <td className="px-4 py-2 text-right font-mono font-semibold text-fg tnum">{l.best_px ? `${fmtWidth(l.best_px)} px` : "–"}</td>
                  <td className="px-4 py-2 text-right font-mono text-muted tnum">{pct !== null ? `${pct} %` : "–"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-5 rounded-xl border border-line bg-surface p-5 shadow-sm">
        <h2 className="text-sm font-semibold text-fg">Before you scan</h2>
        <ol className="mt-3 space-y-2.5">
          {AFTER.map((t, i) => (
            <li key={i} className="flex gap-3 text-sm text-fg">
              <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-accent-soft text-xs font-semibold text-accent">{i + 1}</span>
              <span className="pt-0.5">{t}</span>
            </li>
          ))}
        </ol>
      </div>
      <div className="mt-5 flex flex-wrap items-center gap-3">
        <Button
          variant="primary"
          size="lg"
          iconRight={ArrowRight}
          onClick={async () => {
            await close();
            navigate(paths.setup("lasers"));
          }}
        >
          Go to the Lasers step
        </Button>
        <Button
          variant="secondary"
          icon={RotateCcw}
          loading={action === "start" || stopping}
          onClick={async () => {
            unlockAudio();
            await close();
            await startFocusing();
          }}
        >
          Focus again
        </Button>
      </div>
      <div className="min-h-8 flex-1" aria-hidden />
    </StepPage>
  );
}

export function FocusStep() {
  const session = useCalib((s) => s.session);
  const loaded = useCalib((s) => s.loaded);
  // Stop pressed before the last laser: the session is gone (idle), so the screen keeps what it had for the summary.
  const [early, setEarly] = useState<{ lasers: FocusLaserSummary[]; families: Record<string, string> } | null>(null);
  const st = session?.state ?? "idle";
  const mine = session?.kind === "focus";

  useEffect(() => {
    if (mine && st === "focusing") setEarly(null);
  }, [mine, st]);

  useEffect(() => {
    pageMounts++;
    return () => {
      pageMounts--;
    };
  }, []);

  if (!loaded) {
    return (
      <StepPage wide>
        <Skeleton className="h-8 w-72" />
        <Skeleton className="mt-6 h-64 w-full" />
      </StepPage>
    );
  }
  if (mine && st === "focusing")
    return (
      <FocusScreen
        onEndedEarly={(lasers) => setEarly({ lasers, families: { ...seen.families } })}
      />
    );
  if (mine && (st === "finished" || st === "stopped") && session?.focus)
    return <Done lasers={session.focus.lasers} families={familiesOf(session.id)} stopped={st === "stopped"} />;
  if (early && !isSessionActive(session)) return <Done lasers={early.lasers} families={early.families} stopped />;
  return <Intro other={!mine && isSessionActive(session) ? session : null} />;
}
