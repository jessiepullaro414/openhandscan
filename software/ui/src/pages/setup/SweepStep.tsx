/**
 * Calibrate in one recording (`#/setup/sweep`, "record and move"): the board lies flat, the person presses Record and
 * moves the scanner slowly over it, one hint at a time; cameras, lasers and motion sensor come from the same pictures.
 *
 * Everything the engine says is shown as it says it, and the hint is read aloud too (sweep/useHintVoice). No laser stays
 * lit without its screen (lib/sweep): leaving the page while recording stops the recording and works it out, leaving it
 * armed with nothing recorded ends the step, closing the window ends it; what is worked out and a result stay to come
 * back to. The page says that the lasers are off only when the control board confirmed it (sweep/LasersNotice).
 */
import { Info, Play, TriangleExclamationPoint, Zap } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { CalibSession } from "../../api/types";
import { sentence } from "../../api/http";
import { Button } from "../../components/ui/Button";
import { ProgressBar, Skeleton, Spinner } from "../../components/ui/Feedback";
import { Callout } from "../../components/ui/Layout";
import { navigate, paths } from "../../lib/router";
import { STEP_META } from "../../lib/setup";
import { unlockAudio } from "../../lib/sound";
import { closeSweep, sweepOf } from "../../lib/sweep";
import { cueOf } from "../../lib/sweepVoice";
import { isSessionActive, useCalib } from "../../store/calib";
import { useDevice } from "../../store/device";
import { isActive, useJobs } from "../../store/jobs";
import { isLive, useSession } from "../../store/session";
import { ErrorCallout, StepHeader, StepPage } from "./common";
import { LasersNotice, LasersOff } from "./sweep/LasersNotice";
import { Armed, Recording } from "./sweep/SweepLiveScreens";
import { SweepResult } from "./sweep/SweepResult";
import { useHintVoice } from "./sweep/useHintVoice";

const SAFETY = "These are Class 3R lasers. Keep the scanner pointed at the board, never at eyes or anything shiny.";

const HOW = [
  "Lay the printed board flat on the table, with good light on it.",
  "Press Record and hold the scanner quite still over the board for 2 seconds.",
  "Move it slowly and do what the hint says. It stops by itself when it has enough.",
];

/** Set while the page is mounted; a cleanup acts only if no new mount took over (React's dev remount). */
let mounts = 0;
/** When this window started the step or its last recording: the engine's word on the lasers is looked for from then on. */
let since: number | null = null;
/** The engine's word on how the step ended is shown on the start page this long. */
const ENDED_MS = 10 * 60_000;

/** After an answer that came when the page was left already: end what must not go on without it. */
const endIfLeft = () => {
  if (mounts === 0) void useCalib.getState().sweepLeave(() => mounts === 0);
};
async function startStep(): Promise<void> {
  unlockAudio();
  since = Date.now();
  await useCalib.getState().start("sweep");
  endIfLeft();
}
async function record(): Promise<void> {
  if (useCalib.getState().action) return;
  unlockAudio();
  since = Date.now();
  await useCalib.getState().sweepRecord();
  endIfLeft();
}

// ------------------------------------------------------------------ before it starts
function Intro({ other }: { other: CalibSession | null }) {
  const device = useDevice((s) => s.device);
  const startError = useCalib((s) => (s.startError?.kind === "sweep" ? s.startError.err : null));
  const clearError = useCalib((s) => s.clearStartError);
  const action = useCalib((s) => s.action);
  const scanning = useSession((s) => isLive(s.session));
  const connected = !!device?.connected;
  const replay = device?.source === "replay";
  const noBoard = connected && device?.source === "camera" && !device.pico?.connected;
  const [endedSince] = useState(() => (since === null ? null : Math.max(since, Date.now() - ENDED_MS)));

  useEffect(() => () => clearError(), [clearError]);

  const blockers: { title: string; text: string; to: string; label: string }[] = [];
  if (!connected) blockers.push({ title: "Connect the scanner first", text: "Calibration needs the camera, or the simulator.", to: paths.setup("connect"), label: "Go to Connect" });
  else if (replay) blockers.push({ title: "A replay is connected", text: "Calibration needs the camera or the simulator.", to: paths.setup("connect"), label: "Go to Connect" });
  if (scanning) blockers.push({ title: "A scan is running", text: "A scan and a calibration never run together: stop the scan first.", to: paths.scan(), label: "Open the Scan page" });
  if (other?.kind)
    blockers.push({ title: `The ${STEP_META[other.kind].title} step is still open`, text: "One calibration runs at a time: finish it or cancel it first.", to: paths.setup(other.kind), label: "Open it" });

  return (
    <StepPage>
      <StepHeader page="sweep" />
      <LasersNotice since={endedSince} className="mb-4" />
      <ol className="grid gap-3 md:grid-cols-3">
        {HOW.map((t, i) => (
          <li key={i} className="flex gap-3 rounded-xl border border-line bg-surface p-4 text-base text-fg shadow-sm">
            <span className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-accent-soft text-lg font-semibold text-accent">{i + 1}</span>
            <span className="pt-1">{t}</span>
          </li>
        ))}
      </ol>
      <div className="mt-4 space-y-3">
        {noBoard ? (
          <Callout tone="neutral" icon={Info} title="Without the control board only the cameras are calibrated">
            To calibrate the lasers and the motion sensor too, plug the control board in, then press Connect in Setup.
          </Callout>
        ) : (
          <Callout tone="warn" icon={Zap} title="The lasers flash on and off while you record">
            {SAFETY}
          </Callout>
        )}
        {blockers.map((b) => (
          <Callout
            key={b.title}
            tone="warn"
            icon={TriangleExclamationPoint}
            title={b.title}
            actions={
              <Button size="sm" onClick={() => navigate(b.to)}>
                {b.label}
              </Button>
            }
          >
            {b.text}
          </Callout>
        ))}
        {startError ? <ErrorCallout title="Couldn't start" err={startError} here="sweep" onDismiss={clearError} /> : null}
      </div>
      <div className="mt-5 flex flex-wrap items-center gap-4 pb-8">
        <Button variant="primary" size="xl" icon={Play} loading={action === "start"} disabled={blockers.length > 0} onClick={() => void startStep()}>
          Start
        </Button>
        <span className="text-sm text-muted">Start only shows the pictures. Your saved calibration stays until you save a new one.</span>
      </div>
    </StepPage>
  );
}

// ------------------------------------------------------------------ working it out
function Solving() {
  const jobId = useCalib((s) => s.session?.job_id ?? null);
  const job = useJobs((s) => (jobId ? s.jobs[jobId] : undefined));
  const cancelJob = useJobs((s) => s.cancel);
  const [cancelling, setCancelling] = useState(false);
  const running = !!job && job.state !== "queued";
  return (
    <StepPage>
      <StepHeader page="sweep" />
      <LasersNotice since={since} className="mb-4" />
      <div className="rounded-2xl border border-line-strong bg-panel p-8 shadow-sm">
        <div className="flex items-center gap-4" role="status" aria-live="polite">
          <Spinner size={30} className="text-accent" />
          <div className="min-w-0 flex-1">
            <h2 className="font-display text-2xl font-semibold text-fg">Working it out</h2>
            <p className="text-base text-muted">{job?.message ? sentence(job.message) : "One moment…"}</p>
            <LasersOff className="mt-0.5" />
          </div>
          {running ? <span className="font-mono text-2xl text-fg tnum">{Math.round(job.progress * 100)}%</span> : null}
        </div>
        <ProgressBar className="mt-5" value={running ? job.progress : null} label="Working it out" />
        <div className="mt-5 flex flex-wrap items-center gap-3">
          <p className="min-w-0 flex-1 text-sm text-muted">You can put the scanner down. This takes a few minutes, and goes on when you leave this page.</p>
          {job && isActive(job) ? (
            <Button
              variant="ghost"
              loading={cancelling}
              onClick={async () => {
                setCancelling(true);
                await cancelJob(job.id);
                setCancelling(false);
              }}
            >
              Cancel
            </Button>
          ) : null}
        </div>
      </div>
    </StepPage>
  );
}

// ------------------------------------------------------------------ the page
/** Leaving the page or closing the window ends what must not go on without it (lib/sweep `leaveSweep`, `closeSweep`). */
function useLeaving() {
  useEffect(() => {
    mounts++;
    const onHide = () => {
      const how = closeSweep(useCalib.getState().session);
      if (how) navigator.sendBeacon?.(how === "stop" ? "/api/calibration/sweep/stop" : "/api/calibration/cancel");
    };
    window.addEventListener("pagehide", onHide);
    return () => {
      window.removeEventListener("pagehide", onHide);
      mounts--;
      setTimeout(endIfLeft, 0);
    };
  }, []);
}

export function SweepStep() {
  const session = useCalib((s) => s.session);
  const loaded = useCalib((s) => s.loaded);
  const fetchError = useCalib((s) => s.fetchError);
  const cue = useCalib((s) => cueOf(s.session, sweepOf(s.live)?.hint)?.text ?? "");
  const voice = useHintVoice();
  const mine = session?.kind === "sweep";
  const st = mine ? session.state : "idle";
  useLeaving();

  // a recording started by the trigger: the engine's word on the lasers counts from there
  const before = useRef(st);
  if (before.current !== st) {
    if (st === "recording") since = Date.now();
    before.current = st;
  }

  return (
    <>
      {/* one live region for the whole page, so that a screen reader hears each new hint; the big one is for the eyes */}
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {cue}
      </div>
      {!loaded ? (
        <StepPage>
          <Skeleton className="h-8 w-72" />
          <Skeleton className="mt-6 h-64 w-full" />
        </StepPage>
      ) : fetchError && !session ? (
        <StepPage>
          <StepHeader page="sweep" />
          <ErrorCallout title="Couldn't read the calibration session" err={fetchError} here="sweep" onRetry={() => void useCalib.getState().fetch()} />
        </StepPage>
      ) : st === "armed" ? (
        <Armed voice={voice} since={since} onRecord={() => void record()} />
      ) : st === "recording" ? (
        <Recording voice={voice} />
      ) : st === "solving" ? (
        <Solving />
      ) : (st === "result" || st === "saved") && session ? (
        <SweepResult since={since} onRecord={() => void record()} onAgain={() => void startStep()} />
      ) : (
        <Intro other={!mine && isSessionActive(session) ? session : null} />
      )}
    </>
  );
}
