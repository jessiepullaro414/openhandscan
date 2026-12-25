/**
 * The record-and-move calibration's screen ("sweep": cameras, lasers and motion sensor from one recording), the pure
 * part: how a hint is set out, the ticks that fill, the cameras mounted upside down, and what leaving the page does.
 * The words are the engine's and come as the person needs them; places, directions and counts come as the camera sees
 * them and are turned here.
 *
 * Plain TypeScript (no React, no icons) so `npm test` can check it.
 */
import type { CalibLive, CalibSession, SweepHint, SweepLive, SweepTilt } from "../api/types";
import { stopFocusing } from "./focusStop.ts";
import { turnCells, turnFlat, turnRegion } from "./upsideDown.ts";

// ------------------------------------------------------------------ the hint
/** The hint's first words, shown the biggest, and the rest: every word and mark is kept, in its order. */
export function splitHint(text: string): { head: string; rest: string } {
  const at = /[:,.] /.exec(text);
  return at ? { head: text.slice(0, at.index + 1), rest: text.slice(at.index + 2) } : { head: text, rest: "" };
}

const FIX_NOW = new Set(["slower", "board", "lighting", "sensor"]);
/** The hint is about something wrong right now (too fast, the board out of the picture...), not the next thing to do. */
export const fixNow = (what: string): boolean => FIX_NOW.has(what);

export type Region = [number, number, number, number];
/** The camera whose picture is shown with this hint, and the place in it where the board is wanted, as it is shown. */
export function hintPlace(hint: SweepHint | null | undefined, turned: boolean): { camera: "left" | "right"; region: Region | null } {
  const r = hint?.region ?? null;
  return { camera: r && hint?.picture === "right" ? "right" : "left", region: r ? (turned ? turnRegion(r) : r) : null };
}

/** The sign beside the hint: the way the scanner goes. `angle` in degrees as drawn on the screen: 0 to the person's right,
 * 90 (down) towards the person, 180 left, -90 away. */
export type HintSign = { sign: "move" | "tilt"; angle: number } | { sign: "closer" | "farther" };
const WAY_ANGLE: Record<TiltWay, number> = { right: 0, towards: 90, left: 180, away: -90 };

/** From the hint's fields, never from its sentence; null when they give no direction (the middle, a middle distance, the
 * turning). The board is wanted at the left of the picture: the scanner goes to the right; at its top (the far side):
 * towards the person. A tilt: the side that goes down. */
export function hintSign(hint: SweepHint | null | undefined, turned: boolean): HintSign | null {
  if (!hint) return null;
  const w = hint.where;
  if (hint.what === "place" && Array.isArray(w) && w.length === 2) {
    const [x, y] = turned ? [w[0] - 1, w[1] - 1] : [1 - w[0], 1 - w[1]];
    return x || y ? { sign: "move", angle: Math.round((Math.atan2(y, x) * 180) / Math.PI) } : null;
  }
  if (hint.what === "tilt" && typeof w === "string" && w in WAY) return { sign: "tilt", angle: WAY_ANGLE[scannerWay(w as SweepTilt, turned)] };
  const to = hint.what === "distance" ? w : hint.what === "laser" ? hint.distance : null;
  return to === "near" ? { sign: "closer" } : to === "far" ? { sign: "farther" } : null;
}

/** The board's outline (left picture) as [u0, v0, u1, v1, ...], as the picture is shown. */
export function outlineOf(outline: number[][] | null | undefined, size: [number, number], turned: boolean): number[] | null {
  if (!outline || outline.length < 3) return null;
  const flat = outline.flat();
  return turned ? turnFlat(flat, size[0], size[1]) : flat;
}

/** The sweep's part of the live message, when it is one. */
export const sweepOf = (live: CalibLive | null | undefined): SweepLive | null => (live?.kind === "sweep" ? (live.sweep ?? null) : null);

// ------------------------------------------------------------------ the ticks
export type Tick = { share: number; done: boolean };
export type TiltWay = "left" | "right" | "towards" | "away";
export type SweepProgress = {
  /** The 3 x 3 places of the picture as it is shown, rows from the top. */
  places: Tick[];
  tilts: (Tick & { key: SweepTilt; way: TiltWay; label: string })[];
  distances: (Tick & { key: string; label: string })[];
  lasers: { name: string; label: string; near: boolean; far: boolean }[];
  turning: Tick | null;
};

const tick = (have: number, want: number): Tick => {
  const done = have >= want;
  return { share: done ? 1 : Math.max(0, have / want), done };
};

/** The engine names a tilt by where the board's printed face points in the picture; the person tilts the scanner the
 * other way (the hint's words: "left" is "Tilt the scanner to the right"). */
const WAY: Record<SweepTilt, TiltWay> = { left: "right", right: "left", up: "towards", down: "away" };
const TURNED: Record<SweepTilt, SweepTilt> = { left: "right", right: "left", up: "down", down: "up" };
const scannerWay = (tilt: SweepTilt, turned: boolean): TiltWay => WAY[turned ? TURNED[tilt] : tilt];
const WAY_LABEL: Record<TiltWay, string> = { left: "Left", right: "Right", towards: "Towards you", away: "Away from you" };
const WAYS = Object.keys(WAY_LABEL) as TiltWay[];
const DISTANCES = [["near", "Close"], ["middle", "Middle"], ["far", "Far"]] as const;

/** What the recordings show so far, as ticks that fill; null before the first count. */
export function progressOf(s: SweepLive | null, turned: boolean): SweepProgress | null {
  if (!s?.map || !s.tilts || !s.distances) return null;
  const { left, right, want } = s.map;
  const places = left.map((l, i) => tick(Math.min(l, right[i] ?? 0), want));
  const tilts = (Object.keys(WAY) as SweepTilt[]).map((key) => {
    const way = scannerWay(key, turned);
    return { ...tick(s.tilts![key].have, s.tilts![key].want), key, way, label: WAY_LABEL[way] };
  });
  return {
    places: turned ? (turnCells(places as unknown as number[]) as unknown as Tick[]) : places,
    tilts: tilts.sort((a, b) => WAYS.indexOf(a.way) - WAYS.indexOf(b.way)),
    distances: DISTANCES.map(([key, label]) => ({ ...tick(s.distances![key].have, s.distances![key].want), key, label })),
    lasers: (s.lasers ?? []).map((l) => ({ name: l.name, label: l.label.charAt(0).toUpperCase() + l.label.slice(1), near: l.near, far: l.far })),
    turning: s.turning ? tick(s.turning.have, s.turning.want) : null,
  };
}

/** Seconds as "1:05". */
export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

// ------------------------------------------------------------------ leaving the page
/** The session is this page's, and the camera's pictures are on it. */
export const sweepSessionOpen = (s: CalibSession | null | undefined): boolean =>
  s?.kind === "sweep" && (s.state === "armed" || s.state === "recording");

/**
 * What leaving the page does: no laser stays lit without its screen, and nothing recorded is thrown away. A recording is
 * stopped and worked out ("stop"; `endSweep` ends the step when it was too short). Armed with nothing recorded, the step
 * ends ("cancel"). A recording not worked out yet, the working out and a result stay, to come back to (null).
 */
export function leaveSweep(s: CalibSession | null | undefined): "cancel" | "stop" | null {
  if (!sweepSessionOpen(s)) return null;
  return s!.state === "recording" ? "stop" : s!.sweep?.can_solve ? null : "cancel";
}

/** What closing the window does: the step ends, but a result that can still be saved stays. */
export function closeSweep(s: CalibSession | null | undefined): "cancel" | "stop" | null {
  if (!sweepSessionOpen(s)) return null;
  return s!.state === "recording" && s!.sweep?.waiting ? "stop" : "cancel";
}

/** A recording began while its page is not open (the scanner's trigger starts one whenever the step is armed, also after
 * a working out that ended without a result): the page is opened. `pending`: Record was pressed here and the page left before the answer,
 * which `leaveSweep` stops. */
export function opensPage(before: CalibSession | null, now: CalibSession | null, onPage: boolean, pending: boolean): boolean {
  return !onPage && !pending && now?.kind === "sweep" && now.state === "recording" && !!before && before.id === now.id && before.state !== "recording";
}

export type EndSweep = {
  how: "cancel" | "stop";
  /** The page was left, and still is: then a stop after which there is nothing to come back to ends the step. */
  leaving?: () => boolean;
  cancel: () => Promise<CalibSession>;
  stop: () => Promise<CalibSession>;
  fetch: () => Promise<CalibSession>;
  sleep?: (ms: number) => Promise<void>;
  tries?: number;
};

/** End the recording ("stop") or the step ("cancel"), trying again; the session after it, or null when the engine was
 * not reached. A stop that is refused because the recording had stopped by itself leaves everything as it is; one that
 * fails while it still records ends in a cancel: the lasers come before the result. */
export async function endSweep({ how, leaving, cancel, stop, fetch, sleep, tries }: EndSweep): Promise<CalibSession | null> {
  if (how === "stop") {
    const s = await stopFocusing({
      send: async () => {
        try {
          return await stop();
        } catch (e) {
          const now = await fetch();
          if (now.state === "recording") throw e;
          return now;
        }
      },
      sleep,
      tries,
    });
    if (s && !(leaving?.() && s.state === "armed" && !s.sweep?.can_solve)) return s;
  }
  return stopFocusing({ send: cancel, sleep, tries });
}

/** The control board's word on the lasers, as the session has it: "off" (confirmed; never while recording), "unsure" (it
 * did not confirm), null (not known, or none). */
export function lasersWord(s: CalibSession | null | undefined): "off" | "unsure" | null {
  const off = s?.kind === "sweep" ? s.sweep?.lasers_off : null;
  return off === false ? "unsure" : off === true && s!.state !== "recording" ? "off" : null;
}

/** The headline of a result that could not be saved: the step is back at "armed", and `say` tells why. */
export const failedSweep = (s: CalibSession | null | undefined): string | null => (s?.state === "armed" && s.result ? s.result.headline : null);
