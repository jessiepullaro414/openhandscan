/**
 * Record and move, with the camera on: armed (Record can be pressed) and recording. The person holds the scanner and
 * looks at the board, so the one hint is by far the biggest thing on the page and every word grows with the window.
 * Everything fits without scrolling.
 */
import { Circle, CircleCheck, Gauge, Hand, LocateFixed, Move, MoveVertical, Orbit, Play, Rotate3d, ScanEye, Square, Sun, TriangleExclamationPoint, Usb, Volume2, VolumeX, X, Zap, type LucideIcon } from "lucide-react";
import { useState, type ReactNode } from "react";
import type { SweepHint } from "../../../api/types";
import { sentence } from "../../../api/http";
import { Button, IconButton } from "../../../components/ui/Button";
import { ConfirmDialog } from "../../../components/ui/Dialog";
import { Spinner } from "../../../components/ui/Feedback";
import { STEP_META } from "../../../lib/setup";
import { clock, failedSweep, fixNow, hintPlace, hintSign, progressOf, splitHint, sweepOf } from "../../../lib/sweep";
import { paneOrder } from "../../../lib/upsideDown";
import { cn, useHotkeys, useTicker } from "../../../lib/util";
import { useCalib } from "../../../store/calib";
import { useUpsideDown } from "../../../store/device";
import { SimChip } from "../common";
import { HintSignArt } from "./HintSignArt";
import { LasersNotice, LasersOff } from "./LasersNotice";
import { SweepPicture } from "./SweepPicture";
import { SweepProgress } from "./SweepProgress";
import type { HintVoice } from "./useHintVoice";

/** A length that grows with the window, so the hint is as large as it can be (1 px at 1280 x 720). */
const unit = (n: number) => `calc(min(100vh / 720, 100vw / 1280) * ${n})`;

const HINT_ICON: Record<string, LucideIcon> = {
  slower: Gauge,
  board: ScanEye,
  lighting: Sun,
  sensor: Usb,
  place: LocateFixed,
  tilt: Rotate3d,
  distance: MoveVertical,
  laser: Zap,
  still: Hand,
  turning: Orbit,
  done: CircleCheck,
};

/** The one thing to do, its first words the biggest. */
function BigHint({ hint, turned }: { hint: SweepHint | null; turned: boolean }) {
  const sign = hintSign(hint, turned);
  const { head, rest } = splitHint(hint ? sentence(hint.text) : "Waiting for the camera…");
  const warn = !!hint && fixNow(hint.what);
  const Icon = hint ? (HINT_ICON[hint.what] ?? Move) : null;
  const long = head.length + rest.length > 150;
  return (
    <div
      className={cn("flex shrink-0 items-center overflow-hidden rounded-2xl border-2", warn ? "border-warn bg-warn-soft" : "border-accent-line bg-accent-soft")}
      style={{ height: unit(212), gap: unit(26), paddingInline: unit(28) }}
      aria-hidden
    >
      <span className={cn("grid shrink-0 place-items-center", warn ? "text-warn" : "text-accent")} style={{ width: unit(84), height: unit(84) }}>
        {sign ? <HintSignArt sign={sign} /> : Icon ? <Icon size="100%" strokeWidth={1.8} /> : <Spinner size={44} />}
      </span>
      <span className="min-w-0 flex-1 text-fg">
        <span className="block font-display font-bold tracking-[-0.02em]" style={{ fontSize: unit(head.length <= 26 ? 74 : head.length <= 60 ? 50 : 38), lineHeight: 1.1, textWrap: "balance" }}>
          {head}
        </span>
        {rest ? (
          <span className="block font-medium" style={{ fontSize: unit(long ? 25 : 32), lineHeight: 1.2, marginTop: unit(6) }}>
            {rest}
          </span>
        ) : null}
      </span>
    </div>
  );
}

function MuteButton({ voice }: { voice: HintVoice }) {
  const label = voice.on ? "Mute the hints" : "Read the hints aloud";
  return (
    <IconButton
      icon={voice.on ? Volume2 : VolumeX}
      label={label}
      title={voice.on && !voice.hasVoice ? `${label} (this PC has no English voice of its own, so a soft tone marks each new hint)` : label}
      size="sm"
      active={voice.on}
      onClick={(e) => {
        voice.setOn(!voice.on);
        if (e.detail > 0) e.currentTarget.blur(); // clicked: Space stays Record and Stop
      }}
    />
  );
}

function Frame({ voice, children }: { voice: HintVoice; children: ReactNode }) {
  const emitters = useCalib((s) => s.session?.emitters ?? "");
  const lasers = useCalib((s) => !!s.session?.sweep?.parts.includes("lasers"));
  const Icon = STEP_META.sweep.icon;
  return (
    <div className="flex h-full flex-col">
      <header className="flex h-11 shrink-0 items-center gap-3 border-b border-line bg-panel px-4">
        <Icon size={17} className="shrink-0 text-accent" aria-hidden />
        <h1 className="shrink-0 text-sm font-semibold text-fg">{STEP_META.sweep.title}</h1>
        <span className="flex-1" />
        <SimChip />
        <MuteButton voice={voice} />
      </header>
      {emitters ? (
        <div className={cn("flex shrink-0 items-center gap-2 border-b px-4 py-1 text-xs", lasers ? "border-warn/30 bg-warn-soft text-fg" : "border-line bg-panel text-muted")} role="note">
          <Zap size={13} className={cn("shrink-0", lasers && "text-warn")} aria-hidden />
          <span className="font-medium">{sentence(emitters)}</span>
          <LasersOff className="ml-auto" />
        </div>
      ) : null}
      {children}
    </div>
  );
}

/** The live hint, or null when no picture has come for a moment: an old hint would be wrong. */
function useFreshHint(): SweepHint | null {
  useTicker(1000);
  const hint = useCalib((s) => sweepOf(s.live)?.hint ?? null);
  return performance.now() - useCalib.getState().liveAt < 3000 ? hint : null;
}

export function Armed({ voice, since, onRecord }: { voice: HintVoice; since: number | null; onRecord: () => void }) {
  const session = useCalib((s) => s.session)!;
  const action = useCalib((s) => s.action);
  const solve = useCalib((s) => s.solve);
  const cancel = useCalib((s) => s.cancel);
  const turned = useUpsideDown();
  const hint = useFreshHint();
  const [ask, setAsk] = useState(false);
  const say = session.sweep?.say ?? null;
  const head = failedSweep(session);
  const canSolve = !!session.sweep?.can_solve;
  const warn = !!hint && fixNow(hint.what);
  useHotkeys({ space: onRecord });

  return (
    <Frame voice={voice}>
      <div className="flex min-h-0 flex-1 flex-col gap-3 p-4">
        <LasersNotice since={since} />
        {say ? (
          <div className="flex shrink-0 items-start gap-3 rounded-xl border border-warn/40 bg-warn-soft px-5 py-3" aria-hidden>
            <TriangleExclamationPoint size={24} className="mt-0.5 shrink-0 text-warn" />
            <div className="min-w-0">
              {head ? <div className="text-xl font-semibold text-fg">{sentence(head)}</div> : null}
              <p className={cn("text-fg", head ? "text-lg" : "text-xl font-medium")}>{sentence(say)}</p>
            </div>
          </div>
        ) : null}
        {!say || warn ? (
          <p className={cn("shrink-0 rounded-xl border px-5 py-3 font-display text-2xl font-semibold text-fg", warn ? "border-warn bg-warn-soft" : "border-accent-line bg-accent-soft")} aria-hidden>
            {hint ? sentence(hint.text) : "Waiting for the camera…"}
          </p>
        ) : null}
        <div className="grid min-h-0 flex-1 grid-cols-2 gap-3">
          {paneOrder(turned).map((cam) => (
            <SweepPicture key={cam} side={cam === "calib_left" ? "left" : "right"} />
          ))}
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-4">
          <Button variant="ghost" size="lg" icon={X} loading={action === "cancel"} disabled={action !== null} onClick={() => (canSolve ? setAsk(true) : void cancel())}>
            Close
          </Button>
          <span className="flex-1 text-right text-sm text-muted">
            Space or the scanner's trigger does the same.{" "}
            {!voice.on ? "The hints are muted." : voice.hasVoice ? "The hints are read aloud." : "A soft tone marks each new hint."}
          </span>
          {canSolve ? (
            <Button size="lg" className="!h-16 !px-6 !text-lg" icon={Play} loading={action === "solve"} disabled={action !== null} onClick={() => void solve()}>
              Work it out
            </Button>
          ) : null}
          <Button variant="primary" size="xl" className="!h-16 !px-12 !text-2xl [&_svg]:fill-current" icon={Circle} loading={action === "sweep_record"} disabled={action !== null} onClick={onRecord}>
            Record
          </Button>
        </div>
      </div>
      <ConfirmDialog open={ask} onClose={() => setAsk(false)} title="Close without working it out?" confirmLabel="Close" tone="danger" onConfirm={() => cancel()}>
        Your recording stays on the disk, but the app cannot work it out later. To use it, press Work it out.
      </ConfirmDialog>
    </Frame>
  );
}

export function Recording({ voice }: { voice: HintVoice }) {
  const stop = useCalib((s) => s.sweepStop);
  const stopping = useCalib((s) => s.sweepStopping);
  const live = useCalib((s) => sweepOf(s.live));
  const turned = useUpsideDown();
  const hint = useFreshHint();
  const place = hintPlace(hint, turned);
  const progress = progressOf(live, turned);
  const wanted = place.region ? Math.round(place.region[1] * 3) * 3 + Math.round(place.region[0] * 3) : null;
  const end = () => void stop();
  useHotkeys({ space: end, escape: end }, !stopping);

  return (
    <Frame voice={voice}>
      <div className="flex min-h-0 flex-1 flex-col gap-3 p-3">
        <LasersNotice since={null} />
        <BigHint hint={hint} turned={turned} />
        <div className="flex min-h-0 flex-1 gap-4">
          <SweepPicture side={place.camera} region={place.region} className="flex-1" />
          <div className="w-[342px] shrink-0 overflow-y-auto pl-1 2xl:w-[404px]">
            {progress ? <SweepProgress progress={progress} wanted={wanted} /> : <p className="pt-1 text-sm text-muted">The ticks fill here as you move.</p>}
          </div>
          <div className="flex w-[176px] shrink-0 flex-col justify-end gap-3">
            <div className="text-center" role="timer" aria-label="Recorded">
              <span className="inline-flex items-center gap-2.5 font-mono text-4xl font-semibold text-fg tnum">
                <span className="h-3.5 w-3.5 animate-rec rounded-full bg-rec" aria-hidden />
                {clock(live?.seconds ?? 0)}
              </span>
            </div>
            <Button variant="danger" className="!h-24 w-full !rounded-2xl !text-3xl [&_svg]:fill-current" icon={Square} loading={stopping} onClick={end}>
              Stop
            </Button>
            <p className="text-center text-xs text-muted">Space or the trigger stops too. It stops by itself when it has enough.</p>
          </div>
        </div>
      </div>
    </Frame>
  );
}
