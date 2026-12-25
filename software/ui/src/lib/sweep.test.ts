/**
 * Checks for the record-and-move calibration's screen (`npm test`): how a hint is set out, what the ticks show, the
 * cameras mounted upside down, and what leaving the page does. Plain TypeScript that Node runs as it is.
 */
import type { CalibSession, SweepHint, SweepLive } from "../api/types.ts";
import { clock, closeSweep, endSweep, failedSweep, fixNow, hintPlace, hintSign, lasersWord, leaveSweep, opensPage, outlineOf, progressOf, splitHint, sweepSessionOpen } from "./sweep.ts";

let checks = 0;
function check(ok: boolean, what: string): void {
  checks++;
  if (!ok) throw new Error(`sweep.test: ${what}`);
}
const eq = (a: unknown, b: unknown, what: string) => check(JSON.stringify(a) === JSON.stringify(b), `${what}: ${JSON.stringify(a)}`);

// ------------------------------------------------------------------ the hint: its first words big, every word kept
const SPLIT: [string, string, string][] = [
  ["Slower: move the scanner about half as fast.", "Slower:", "move the scanner about half as fast."],
  ["Go closer: about 25 cm (10 in) from the board.", "Go closer:", "about 25 cm (10 in) from the board."],
  ["Tilt the scanner to the left, its left side down, by about 30°.", "Tilt the scanner to the left,", "its left side down, by about 30°."],
  ["Move the scanner to the left and towards you, until the board is at the top-right corner of the picture.", "Move the scanner to the left and towards you,", "until the board is at the top-right corner of the picture."],
  ["Hold the scanner over the middle of the board.", "Hold the scanner over the middle of the board.", ""],
  ["Hold the scanner quite still for 2 seconds: rest your elbows on the table.", "Hold the scanner quite still for 2 seconds:", "rest your elbows on the table."],
  ["Move slowly so that the vertical laser line crosses the white paper around the pattern. If that line is not there at all, press Stop and check that the laser lights.",
    "Move slowly so that the vertical laser line crosses the white paper around the pattern.", "If that line is not there at all, press Stop and check that the laser lights."],
];
for (const [text, head, rest] of SPLIT) {
  eq(splitHint(text), { head, rest }, text);
  check(`${head} ${rest}`.trim() === text, `nothing of the sentence is lost: ${text}`);
}
check(["slower", "board", "lighting", "sensor"].every(fixNow) && !["place", "tilt", "still", "turning", "ready", "more"].some(fixNow), "what is wrong right now, and what is only next");

// ------------------------------------------------------------------ where the board is wanted
const hint = (p: Partial<SweepHint>): SweepHint => ({ text: "", what: "place", ...p });
eq(hintPlace(hint({ picture: "left", region: [0, 0, 0.3333, 0.3333] }), false), { camera: "left", region: [0, 0, 0.3333, 0.3333] }, "the camera's own picture");
eq(hintPlace(hint({ picture: "left", region: [0, 0, 0.3333, 0.3333] }), true), { camera: "left", region: [0.6667, 0.6667, 1, 1] }, "upside down: the place turns with the picture");
eq(hintPlace(hint({ picture: "right", region: [0, 0, 0.3333, 0.3333] }), false).camera, "right", "a place in the right picture is shown on the right picture");
eq(hintPlace(hint({ what: "tilt", picture: null, region: null }), true), { camera: "left", region: null }, "no place");
eq(hintPlace(null, false), { camera: "left", region: null }, "no hint");
eq(outlineOf([[0, 0], [10, 0], [10, 5], [0, 5]], [100, 50], false), [0, 0, 10, 0, 10, 5, 0, 5], "the outline as it comes");
eq(outlineOf([[0, 0], [10, 0], [10, 5], [0, 5]], [100, 50], true), [99, 49, 89, 49, 89, 44, 99, 44], "and turned");
eq(outlineOf(null, [100, 50], true), null, "no board");

// ------------------------------------------------------------------ the sign beside the hint: which way the SCANNER goes
const at = (c: number, r: number, turned = false) => hintSign(hint({ where: [c, r] }), turned);
// against the engine's words (calib_sweep_live._place_words): right 0, towards the person (down) 90, left 180, away -90
const WORDS: Record<string, number> = { "to the right": 0, "to the right and towards you": 45, "towards you": 90, "to the left and towards you": 135, "to the left": 180, "to the left and away from you": -135, "away from you": -90, "to the right and away from you": -45 };
for (const turned of [false, true])
  for (const c of [0, 1, 2])
    for (const r of [0, 1, 2]) {
      const [x, y] = turned ? [2 - c, 2 - r] : [c, r];
      const said = [["to the right", "", "to the left"][x], ["towards you", "", "away from you"][y]].filter(Boolean).join(" and ");
      eq(at(c, r, turned), said ? { sign: "move", angle: WORDS[said] } : null, `place ${c},${r} turned ${turned}: ${said}`);
    }
eq([hintSign(hint({ what: "tilt", where: "left" }), false), hintSign(hint({ what: "tilt", where: "left" }), true)], [{ sign: "tilt", angle: 0 }, { sign: "tilt", angle: 180 }], "the side that goes down, as the hint and the ticks say it");
eq([hintSign(hint({ what: "tilt", where: "up" }), false), hintSign(hint({ what: "tilt", where: "down" }), false)], [{ sign: "tilt", angle: 90 }, { sign: "tilt", angle: -90 }], "towards you, away from you");
eq([hintSign(hint({ what: "distance", where: "near" }), false), hintSign(hint({ what: "distance", where: "far" }), false), hintSign(hint({ what: "distance", where: "middle" }), false)], [{ sign: "closer" }, { sign: "farther" }, null], "the distance; the middle may be either way");
eq([hintSign(hint({ what: "laser", where: "vertical", distance: "near" }), false), hintSign(hint({ what: "laser", where: "vertical", distance: "far" }), true), hintSign(hint({ what: "laser", where: "vertical", distance: null }), false)], [{ sign: "closer" }, { sign: "farther" }, null], "a laser's ends");
eq([hintSign(hint({ what: "slower" }), false), hintSign(hint({ what: "turning", where: "x" }), false), hintSign(hint({ what: "place", where: null }), false), hintSign(null, false)], [null, null, null, null], "no direction: none is made up");

// ------------------------------------------------------------------ the board's word on the lasers
const las = (state: string, off?: boolean | null) => ({ kind: "sweep", state, sweep: { lasers_off: off } }) as unknown as CalibSession;
eq([lasersWord(las("armed", true)), lasersWord(las("solving", true)), lasersWord(las("result", false))], ["off", "off", "unsure"], "as the board confirmed it");
eq([lasersWord(las("recording", true)), lasersWord(las("recording", false))], [null, "unsure"], "never “off” while recording");
eq([lasersWord(las("armed", null)), lasersWord(las("armed")), lasersWord(null)], [null, null, null], "not known: nothing is said");

// ------------------------------------------------------------------ the ticks
const live = (p: Partial<SweepLive> = {}): SweepLive =>
  ({
    map: { left: [0.6, 0.3, 0, 0, 0, 0, 0, 0, 1], right: [0.9, 0.6, 0.6, 0, 0, 0, 0, 0, 0.59], want: 0.6 },
    tilts: { left: { have: 3, want: 3 }, right: { have: 1, want: 3 }, up: { have: 0, want: 3 }, down: { have: 9, want: 3 } },
    distances: { near: { have: 2, want: 4 }, middle: { have: 4, want: 4 }, far: { have: 0, want: 4 } },
    lasers: [{ name: "vertical", label: "vertical", near: true, far: false }],
    turning: { have: 4, want: 16 },
    ...p,
  }) as SweepLive;
const p = progressOf(live(), false)!;
eq(p.places.map((x) => x.done), [true, false, false, false, false, false, false, false, false], "a place counts when both pictures have it");
eq(p.places[1].share, 0.5, "the poorer picture of the two");
check(p.places[8].share < 1, "almost is not all of it");
eq(progressOf(live(), true)!.places.map((x) => x.done), [false, false, false, false, false, false, false, false, true], "upside down: the map turns with the picture");
// the camera's names say where the board's face points; the person tilts the scanner (the server's words, calib_sweep_live TILT_WORDS)
const tilt = (turned: boolean, k: string) => progressOf(live(), turned)!.tilts.find((t) => t.key === k)!;
eq([tilt(false, "left").way, tilt(false, "right").way, tilt(false, "up").way, tilt(false, "down").way], ["right", "left", "towards", "away"], "the scanner's tilt, as the hint says it");
eq([tilt(true, "left").way, tilt(true, "right").way, tilt(true, "up").way, tilt(true, "down").way], ["left", "right", "away", "towards"], "and upside down");
eq(progressOf(live(), false)!.tilts.map((t) => t.way), ["left", "right", "towards", "away"], "always in the same order");
eq(progressOf(live(), true)!.tilts.map((t) => t.way), ["left", "right", "towards", "away"], "also upside down");
eq([tilt(false, "left").done, tilt(false, "right").done, tilt(false, "down").share], [true, false, 1], "ticks fill, never over");
eq(p.distances.map((d) => [d.label, d.done, d.share]), [["Close", false, 0.5], ["Middle", true, 1], ["Far", false, 0]], "the distances");
eq(p.lasers, [{ name: "vertical", label: "Vertical", near: true, far: false }], "the lasers");
eq(p.turning, { share: 0.25, done: false }, "the turning");
eq(progressOf(live({ turning: null, lasers: [] }), false)!.turning, null, "no motion sensor: no turning");
eq(progressOf(live({ map: undefined }), false), null, "nothing to show before the first count");
eq([clock(0), clock(9.7), clock(65), clock(240)], ["0:00", "0:09", "1:05", "4:00"], "the time");

// ------------------------------------------------------------------ leaving the page
const s = (state: string, waiting = false, kind = "sweep", can_solve = false) => ({ kind, state, id: "a", sweep: { waiting, can_solve } }) as unknown as CalibSession;
eq(leaveSweep(s("armed")), "cancel", "armed: the step ends");
eq(leaveSweep(s("recording")), "stop", "recording: it is stopped and worked out, no laser lit without its screen");
eq(leaveSweep(s("armed", false, "sweep", true)), null, "armed with a recording not worked out: it stays, to come back to");
eq([closeSweep(s("armed")), closeSweep(s("armed", false, "sweep", true)), closeSweep(s("recording")), closeSweep(s("recording", true)), closeSweep(s("solving"))], ["cancel", "cancel", "cancel", "stop", null], "closing the window: the step ends, but not a result that can be saved");
// the trigger starts a recording from "armed", also when its page is not open: the page opens
check(opensPage(s("armed"), s("recording"), false, false), "a recording began without its page");
check(!opensPage(s("armed"), s("recording"), true, false) && !opensPage(s("recording"), s("recording"), false, false), "not when it is open, nor for one that was there already");
check(!opensPage(s("result"), s("recording"), false, true), "not for a Record pressed here just before leaving: that one is stopped");
check(!opensPage(null, s("recording"), false, false) && !opensPage(s("armed"), s("recording", false, "imu"), false, false), "nor another session's");
eq(leaveSweep(s("recording", true)), "stop", "recording on top of a result that can be saved: the recording ends, the result stays");
for (const st of ["solving", "result", "saved", "idle"]) eq(leaveSweep(s(st)), null, `${st}: it stays`);
eq(leaveSweep(s("recording", false, "imu")), null, "another step's recording is not this page's");
eq(leaveSweep(null), null, "nothing there");
check(sweepSessionOpen(s("recording")) && !sweepSessionOpen(s("recording", false, "imu")) && !sweepSessionOpen(s("solving")), "whose pictures are shown");

const noSleep = async () => {};
{
  let sent = 0;
  const r = await endSweep({ how: "cancel", cancel: async () => { if (++sent < 3) throw new Error("network"); return s("idle"); }, stop: async () => s("x"), fetch: async () => s("recording"), sleep: noSleep });
  check(sent === 3 && r?.state === "idle", "a cancel that failed is sent again");
}
{
  const did: string[] = [];
  const r = await endSweep({ how: "stop", cancel: async () => (did.push("cancel"), s("idle")), stop: async () => (did.push("stop"), s("solving")), fetch: async () => s("recording"), sleep: noSleep });
  eq([did, r?.state], [["stop"], "solving"], "stop: never a cancel, the result there would be lost");
}
{
  const did: string[] = [];
  const r = await endSweep({ how: "stop", cancel: async () => (did.push("cancel"), s("idle")), stop: async () => { did.push("stop"); throw new Error("409 nothing is being recorded"); }, fetch: async () => s("solving"), sleep: noSleep });
  eq([did, r?.state], [["stop"], "solving"], "it had stopped by itself: left as it is");
}
{
  const did: string[] = [];
  const r = await endSweep({ how: "stop", cancel: async () => (did.push("cancel"), s("idle")), stop: async () => { did.push("stop"); throw new Error("500"); }, fetch: async () => s("recording"), sleep: noSleep, tries: 3 });
  eq([did, r?.state], [["stop", "stop", "stop", "cancel"], "idle"], "still recording after every try: cancelled, the lasers come first");
}
{
  const did: string[] = [];
  const end = (after: CalibSession, back = false) => endSweep({ how: "stop", leaving: () => !back, cancel: async () => (did.push("cancel"), s("idle")), stop: async () => after, fetch: async () => after, sleep: noSleep });
  eq([(await end(s("armed")))?.state, did.length], ["idle", 1], "left, and too short to use: the step ends");
  eq([(await end(s("armed", false, "sweep", true)))?.state, (await end(s("result")))?.state, (await end(s("solving")))?.state, did.length], ["armed", "result", "solving", 1], "left, but something is there: it stays");
  eq([(await end(s("armed"), true))?.state, did.length], ["armed", 1], "the person came back meanwhile: it stays");
  await endSweep({ how: "stop", cancel: async () => (did.push("cancel"), s("idle")), stop: async () => s("armed"), fetch: async () => s("armed"), sleep: noSleep });
  eq(did.length, 1, "Stop on the page never ends the step");
}
{
  const down = async () => { throw new Error("down"); };
  eq(await endSweep({ how: "stop", cancel: down, stop: down, fetch: down, sleep: noSleep }), null, "the engine is gone: said by the caller");
}

// ------------------------------------------------------------------ a result that cannot be saved comes with "armed"
const armed = (result: unknown) => ({ kind: "sweep", state: "armed", result, sweep: { say: "The left and right cameras are swapped: cancel." } }) as unknown as CalibSession;
eq(failedSweep(armed({ headline: "Left and right cameras are swapped", grade: "failed" })), "Left and right cameras are swapped", "its headline");
eq(failedSweep(armed(null)), null, "none");
console.log(`sweep.test: ${checks} checks passed`);
