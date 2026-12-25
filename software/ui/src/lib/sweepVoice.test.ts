/**
 * Checks for the hint read aloud (`npm test`): only a voice that is on this PC, a new hint cuts the old one off, the same
 * one is not said again within 8 s, and the end has a sound of its own.
 */
import { cueOf, freshVoice, pickVoice, spoken, voiceStep, type Cue, type VoiceLike } from "./sweepVoice.ts";
import type { CalibSession, SweepHint } from "../api/types.ts";

let checks = 0;
function check(ok: boolean, what: string): void {
  checks++;
  if (!ok) throw new Error(`sweepVoice.test: ${what}`);
}
const eq = (a: unknown, b: unknown, what: string) => check(JSON.stringify(a) === JSON.stringify(b), `${what}: ${JSON.stringify(a)}`);

// ------------------------------------------------------------------ the voice
const v = (name: string, lang: string, localService: boolean, dflt = false): VoiceLike => ({ name, lang, localService, default: dflt });
eq(pickVoice([v("Online Natural", "en-US", false, true), v("David", "en-US", true)])?.name, "David", "never a voice from the internet, not even the default one");
eq(pickVoice([v("Online Natural", "en-US", false, true)]), null, "none on the PC: none");
eq(pickVoice([v("Hedda", "de-DE", true, true), v("Hazel", "en-GB", true)])?.name, "Hazel", "the words are English: a voice that reads English");
eq(pickVoice([v("Hedda", "de-DE", true, true)]), null, "a German voice would not be understood");
eq(pickVoice([v("Hazel", "en-GB", true), v("Zira", "en-US", true)])?.name, "Zira", "en-US before other English");
eq(pickVoice([v("Zira", "en-US", true), v("Hazel", "en_GB", true, true)])?.name, "Hazel", "the PC's own choice first");
eq(pickVoice([]), null, "no voice");

// ------------------------------------------------------------------ the words said
eq(spoken({ what: "slower", text: "Slower: move the scanner about half as fast." }), "Slower", "too fast: one word");
eq(spoken({ what: "distance", text: "Go closer: about 25 cm (10 in) from the board." }), "Go closer: about 25 cm, 10 inches, from the board.", "inches said as such");
eq(spoken({ what: "still", text: "Hold the scanner quite still for 2 seconds: rest your elbows on the table." }), "Hold the scanner quite still for 2 seconds: rest your elbows on the table.", "else the sentence as it comes");

// ------------------------------------------------------------------ when
const A: Cue = { what: "place", text: "Move the scanner to the left." };
const B: Cue = { what: "tilt", text: "Tilt the scanner." };
const SLOW: Cue = { what: "slower", text: "Slower: move the scanner about half as fast." };
const DONE: Cue = { what: "done", text: "That is enough. One moment." };
const no = { stop: false, say: null, sound: null };
{
  const m = freshVoice();
  eq(voiceStep(m, A, 0), { stop: true, say: A.text, sound: "hint" }, "a new hint is said");
  eq(voiceStep(m, A, 100), no, "and once");
  eq(voiceStep(m, A, 60_000), no, "a hint that only stands there does not nag");
  eq(voiceStep(m, B, 60_100), { stop: true, say: B.text, sound: "hint" }, "the next one cuts it off");
}
{
  const m = freshVoice();
  voiceStep(m, A, 0);
  voiceStep(m, B, 3000);
  eq(voiceStep(m, A, 5000), { stop: true, say: null, sound: null }, "back within 8 s: not said again, but the other one ends");
  eq(voiceStep(m, A, 7900), no, "still not");
  eq(voiceStep(m, A, 8000), { stop: true, say: A.text, sound: "hint" }, "after 8 s, still the thing to do: said");
  eq(voiceStep(m, A, 30_000), no, "and once");
}
{
  const m = freshVoice();
  eq(voiceStep(m, SLOW, 0).say, "Slower", "slower");
  eq(voiceStep(m, SLOW, 7999), no, "not within 8 s");
  eq(voiceStep(m, SLOW, 8000).say, "Slower", "still too fast: said again");
}
{
  const m = freshVoice();
  eq(voiceStep(m, DONE, 0), no, "coming to a page that is working it out already: silent");
  voiceStep(m, A, 1000);
  eq(voiceStep(m, DONE, 2000), { stop: true, say: null, sound: "done" }, "the end: its own sound");
  eq(voiceStep(m, DONE, 2100), no, "once");
  eq(voiceStep(m, null, 3000), no, "nothing to say");
  voiceStep(m, B, 4000);
  eq(voiceStep(m, DONE, 9000).sound, "done", "the next recording's end too");
}
{
  const m = freshVoice();
  voiceStep(m, A, 0);
  eq(voiceStep(m, null, 500), { stop: true, say: null, sound: null }, "nothing to do any more: the voice stops");
  eq(voiceStep(m, null, 600), no, "once");
}

// ------------------------------------------------------------------ what is there to say
const ses = (state: string, say: string | null = null) => ({ kind: "sweep", state, sweep: { say } }) as unknown as CalibSession;
const h = (what: string): SweepHint => ({ what, text: `(${what})` });
eq(cueOf(ses("armed"), h("ready"))?.what, "ready", "armed: what to press");
eq(cueOf(ses("armed", "Too short."), h("ready")), { what: "say", text: "Too short." }, "why it stopped comes first");
eq(cueOf(ses("armed", "Too short."), h("lighting"))?.what, "lighting", "but the light is wrong right now");
eq(cueOf(ses("recording"), h("place"))?.what, "place", "recording: the hint");
eq(cueOf(ses("recording"), null), null, "none");
eq(cueOf(ses("solving"), null)?.what, "done", "the recording is over");
eq(cueOf(ses("result"), h("place")), null, "a result is read on the screen");
eq(cueOf(ses("result", "Stopped. The result is still here."), null)?.what, "say", "unless something went wrong on the way to it");
eq(cueOf(null, h("place")), null, "no session");
console.log(`sweepVoice.test: ${checks} checks passed`);
