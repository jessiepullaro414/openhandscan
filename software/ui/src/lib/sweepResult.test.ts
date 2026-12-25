/** Checks for the record-and-move result (`npm test`): which buttons there are, what they name, and what they warn of. */
import type { CalibResult, CalibSession, SweepPart } from "../api/types.ts";
import { cardLook, closeAsks, partRows, resultButtons, saveAnywayText, savedTitle, spareText } from "./sweepResult.ts";

let checks = 0;
function check(ok: boolean, what: string): void {
  checks++;
  if (!ok) throw new Error(`sweepResult.test: ${what}`);
}
const eq = (a: unknown, b: unknown, what: string) => check(JSON.stringify(a) === JSON.stringify(b), `${what}: ${JSON.stringify(a)}`);

type G = "good" | "usable" | "poor" | "failed";
const res = (g: Partial<Record<SweepPart, G>>, saves: { now: SweepPart[]; anyway: SweepPart[]; kept?: SweepPart[] }, more: Partial<CalibResult> = {}): CalibResult =>
  ({
    kind: "sweep", ok: Object.values(g).every((x) => x === "good"), grade: "good", can_save: true, verdict: "V.", missing: [], notes: [],
    parts: Object.fromEntries(Object.entries(g).map(([k, x]) => [k, { grade: x, ok: x === "good", text: x === "good" ? "Good." : `${k} text` }])),
    saves: { kept: [], ...saves }, ...more,
  }) as unknown as CalibResult;

const all = res({ cameras: "good", lasers: "good", imu: "good" }, { now: ["cameras", "lasers", "imu"], anyway: ["cameras", "lasers", "imu"] });
eq(resultButtons(all), { save: "Save", anyway: false, recordFirst: false }, "everything good: Save");
const part = res({ cameras: "good", lasers: "good", imu: "poor" }, { now: ["cameras", "lasers"], anyway: ["cameras", "lasers", "imu"], kept: [] });
eq(resultButtons(part), { save: "Save the cameras and lasers", anyway: true, recordFirst: false }, "a part is not good: Save names what it saves");
const kept = res({ cameras: "good", lasers: "good", imu: "poor" }, { now: ["cameras", "lasers"], anyway: ["cameras", "lasers"], kept: ["imu"] });
eq(resultButtons(kept), { save: "Save the cameras and lasers", anyway: false, recordFirst: false }, "Save anyway would write no more: not offered");
const adds = { missing: [{ part: "lasers" as const, what: "laser", text: "lasers text" }], next: { anew: false, redo: [] } };
const end = res({ cameras: "good", lasers: "usable", imu: "good" }, { now: ["cameras", "imu"], anyway: ["cameras", "lasers", "imu"] }, adds);
eq(resultButtons(end), { save: "Save the cameras and motion sensor", anyway: true, recordFirst: true }, "something is missing and the next recording adds it: Record again first, Save beside it");
eq(resultButtons({ ...part, missing: [{ part: "imu", what: "again", text: "x" }], next: { anew: false, redo: ["imu"] } }).recordFirst, false, "a part is measured anew: Save first");
eq(resultButtons({ ...end, next: { anew: false, redo: ["imu"] } }).recordFirst, false, "a laser's end is missing and the motion sensor is measured anew: Save first");
eq(resultButtons({ ...end, next: { anew: true, redo: [] } }).recordFirst, false, "all of it anew: Save first");
eq(resultButtons({ ...end, missing: [{ part: "lasers", what: "again", text: "This laser cannot measure depth" }] }).recordFirst, false, "a fault no recording mends (`again`, nothing to redo): Save first");
eq(resultButtons({ ...all, next: { anew: false, redo: [] } }).recordFirst, false, "nothing missing: Save first");
const only = res({ cameras: "usable", lasers: "good", imu: "good" }, { now: [], anyway: ["cameras", "lasers", "imu"] });
eq(resultButtons(only), { save: null, anyway: true, recordFirst: true }, "nothing to save as it is: Record again first");
eq(resultButtons(res({ cameras: "good" }, { now: ["cameras"], anyway: ["cameras"] })).save, "Save", "no control board: the cameras are all of it");
eq(resultButtons(res({ cameras: "good", lasers: "poor", imu: "poor" }, { now: ["cameras"], anyway: ["cameras"] })).save, "Save the cameras", "one part");
eq(resultButtons({ ...all, saves: undefined }), { save: null, anyway: false, recordFirst: true }, "an answer without `saves`: nothing is promised");

// Save anyway says what it does: how good each part is, and what older one goes
eq(saveAnywayText(part), "It saves the cameras, lasers and motion sensor. The motion sensor is only poor, so scans may come out worse.", "what is not good is named");
const over = res({ cameras: "good", lasers: "usable", imu: "poor" }, { now: ["cameras"], anyway: ["cameras", "lasers"], kept: ["lasers", "imu"] });
eq(saveAnywayText(over), "It saves the cameras and lasers. The lasers are only usable, so scans may come out worse. They take the place of your older calibration of the lasers, which Save would keep.", "the older one that goes");
eq(saveAnywayText(only), "It saves the cameras, lasers and motion sensor. The cameras are only usable, so scans may come out worse.", "the cameras");

// the card's colour: "The cameras and lasers are good" is not said on red, with "Poor" above it
eq(cardLook(part), { grade: "usable", badge: false }, "something good can be saved: amber, the rows say the grades");
eq(cardLook({ ...only, grade: "poor" }), { grade: "poor", badge: true }, "nothing good to save: the engine's grade");
eq(cardLook(all), { grade: "good", badge: true }, "all good");

// the rows
eq(partRows(part).map((r) => [r.name, r.word, r.text]), [["Cameras", "Good", null], ["Lasers", "Good", null], ["Motion sensor", "Poor", "imu text"]], "a row per part; “Good.” is not said twice");
eq(partRows(res({ cameras: "failed" }, { now: [], anyway: [] }))[0].word, "Not worked out", "failed");
eq(partRows(res({ lasers: "good", cameras: "good" }, { now: [], anyway: [] }, { worse: ["lasers"] })).map((r) => [r.part, r.worse]), [["cameras", false], ["lasers", true]], "always in the same order; worse than the one in use");

// said once: the comparison is in the verdict already, what is missing beyond the rows in the details
eq(spareText({ ...all, compared: "The cameras are better." , verdict: "Fine. The cameras are better." }).compared, null, "in the verdict already");
eq(spareText({ ...all, compared: "The cameras are better." }).compared, "The cameras are better.", "else on its own");
const more = res({ cameras: "good", lasers: "usable" }, { now: ["cameras"], anyway: ["cameras", "lasers"] }, {
  missing: [{ part: "lasers", what: "laser", text: "lasers text" }, { part: "lasers", what: "laser", text: "And the other end." }, { part: "lasers", what: "laser", text: "And the other end." }],
});
eq(spareText(more).missing, ["And the other end."], "every sentence once");

// after Save, and Close
eq(savedTitle(["cameras", "lasers", "imu"]), "Saved: the cameras, lasers and motion sensor", "what was saved");
eq(savedTitle(undefined), "Saved", "an answer without `parts`");
const s = (state: string, result: CalibResult | null) => ({ kind: "sweep", state, result }) as unknown as CalibSession;
check(closeAsks(s("result", all)) && closeAsks(s("result", only)), "a result that can be saved is not given up unasked");
check(!closeAsks(s("result", { ...only, can_save: false, saves: { now: [], anyway: [], kept: [] } })) && !closeAsks(s("saved", all)) && !closeAsks(null), "nothing to lose: no question");
console.log(`sweepResult.test: ${checks} checks passed`);
