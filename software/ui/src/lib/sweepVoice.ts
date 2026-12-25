/**
 * The record-and-move calibration's hint read aloud, the pure part: which voice, which words, and when. The person looks
 * at the board, not at the screen.
 *
 * Only a voice that is on this PC (`localService`): the browser sends the text of any other one to the internet. The
 * words are English, so the voice must read English. Without one a soft tone says that there is a new hint.
 *
 * Plain TypeScript (no React) so `npm test` can check it.
 */
import type { CalibSession, SweepHint } from "../api/types";
import { fixNow } from "./sweep.ts";

export type VoiceLike = { name: string; lang: string; localService: boolean; default: boolean };

/** The voice to read with, or null (then the tone alone). */
export function pickVoice<V extends VoiceLike>(voices: readonly V[]): V | null {
  const own = voices.filter((v) => v.localService === true && /^en\b/i.test(v.lang.replace("_", "-")));
  return own.find((v) => v.default) ?? own.find((v) => /^en-us/i.test(v.lang.replace("_", "-"))) ?? own[0] ?? null;
}

export type Cue = { what: string; text: string };

/** The words as they are said: too fast is one word, and "(10 in)" is "10 inches". */
export function spoken(cue: Cue): string {
  if (cue.what === "slower") return "Slower";
  return cue.text.replace(/\s*\((\d+(?:\.\d+)?) in\)(\s*,)?/g, ", $1 inches,");
}

/** The same words are not said again within this time. */
export const AGAIN_MS = 8000;

export type VoiceMem = { now: string | null; last: string | null; at: Record<string, number>; heard: boolean };
export const freshVoice = (): VoiceMem => ({ now: null, last: null, at: {}, heard: false });

export type VoiceDo = {
  /** Cut off what is being said. */
  stop: boolean;
  say: string | null;
  sound: "hint" | "done" | null;
};

/**
 * What to do with the voice for the hint as it is at `t` (ms); called with every live message. A new hint cuts the old
 * one off. The same words come again only after 8 s, and only when another hint came between, or when something is
 * wrong right now and stays so ("Slower"). The end of the recording has its own sound.
 */
export function voiceStep(m: VoiceMem, cue: Cue | null, t: number): VoiceDo {
  const quiet: VoiceDo = { stop: false, say: null, sound: null };
  if (!cue || cue.what === "done") {
    const stop = m.now !== null;
    const done = !!cue && m.heard;
    m.now = m.last = null;
    if (cue) m.heard = false;
    return done ? { stop: true, say: null, sound: "done" } : { ...quiet, stop };
  }
  m.heard = true;
  const changed = m.now !== cue.text;
  m.now = cue.text;
  const free = t - (m.at[cue.text] ?? -Infinity) >= AGAIN_MS;
  if (free && (m.last !== cue.text || fixNow(cue.what))) {
    m.at[cue.text] = t;
    m.last = cue.text;
    return { stop: true, say: spoken(cue), sound: "hint" };
  }
  return { ...quiet, stop: changed };
}

/** What there is to say: the hint while armed or recording; before it why the step is back here (`say`). */
export function cueOf(s: CalibSession | null | undefined, hint: SweepHint | null | undefined): Cue | null {
  if (!s || s.kind !== "sweep") return null;
  if (s.state === "solving") return { what: "done", text: "" };
  const say = s.sweep?.say ? { what: "say", text: s.sweep.say } : null;
  if (s.state === "recording") return hint ?? null;
  if (s.state === "armed") return hint && fixNow(hint.what) ? hint : (say ?? hint ?? null);
  return s.state === "result" ? say : null;
}
