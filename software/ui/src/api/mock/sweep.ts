/**
 * Mock record-and-move calibration (kind "sweep"): a made-up hand moves the virtual scanner over the board on the table
 * and does what the hints ask, so the ticks fill; then a job "works it out". The sentences are the engine's own
 * (`ohs/server/calib_sweep_live.py`, `calib_sweep_session.py`, `calib_sweep_result.py`).
 *
 * `?sweep=` picks how it goes: `good` (default); `laser` (one laser's far end is missing, Record again mends it); `imu`
 * (the motion sensor does not match the pictures, both times); `short` (the first recording is too short); `safety` (the
 * control board switches the lasers off for safety, once); `lost` (the control board goes away while recording); `notoff`
 * (the board does not confirm that the lasers are off).
 */
import type { CalibMetric, CalibResult, CalibSession, SweepDistance, SweepHint, SweepLive, SweepPart, SweepSessionInfo, SweepTilt } from "../types";
import type { MockSweepCase } from "../backend";
import { laserWords } from "../../lib/laserSet";
import {
  CalibRenderer,
  IMG_H,
  IMG_W,
  LENS_RAW_L,
  LENS_RAW_R,
  PREV_H,
  PREV_W,
  distanceOf,
  outlineUv,
  poseAt,
  rightPose,
  tiltOf,
  toJpeg,
  visibleCorners,
  type BoardPose,
} from "./board";
import { HttpError, nowIso, uid, type MockHost } from "./host";
import type { MockSetup } from "./setup";

const READY = "Point the scanner at the board on the table from about 35 cm (14 in), then press Record.";
const GUIDANCE =
  "Lay the board flat on the table. Press Record, hold still for 2 seconds, then move the scanner slowly over the board and do what the hint says. It stops by itself when it has enough.";
const SHORT = "That was too short to use. Press Record and move for about a minute.";
const EARLIER = "The result before it is still here and can still be saved.";
const NOT_OFF = "The app could not confirm that the lasers are off: unplug the scanner's USB cable and look at it.";
const SAFETY = "The recording stopped: the control board switched the lasers off for safety.";
const SAFETY_THEN = "Press Record to go on; if it happens again, check its USB cable.";
const CANCELLED_SOLVE = "The working out was cancelled. Your recording is kept: press Work it out, or Record to add to it.";
const IMU_WRONG = "The motion sensor does not match the pictures. Check that it sits tight on the scanner.";
const IMU_ANEW = "Then press Record again: only the motion sensor is measured anew.";
const IMU_TWICE = "This is the second time: use the Motion sensor (IMU) step in Setup instead.";

const PLACE_NAMES = [
  "the top-left corner", "the top edge", "the top-right corner",
  "the left edge", "the middle", "the right edge",
  "the bottom-left corner", "the bottom edge", "the bottom-right corner",
];
const TILT_TEXT: Record<SweepTilt, string> = {
  left: "Tilt the scanner to the right, its right side down",
  right: "Tilt the scanner to the left, its left side down",
  up: "Tilt the scanner towards you, its near side down",
  down: "Tilt the scanner away from you, its far side down",
};
const TURNED: Record<SweepTilt, SweepTilt> = { left: "right", right: "left", up: "down", down: "up" };

type Spot = { u: number; v: number; dist: number; yaw: number; pitch: number };
const REST: Spot = { u: 640, v: 400, dist: 350, yaw: 4, pitch: -4 };
type Seg = {
  hint: (turned: boolean) => SweepHint;
  s: number;
  spot: Partial<Spot>;
  /** What this stretch fills, called with its share done (0..1). */
  fill?: (c: Counts, x: number) => void;
  stage?: SweepLive["stage"];
  fast?: boolean;
};
type Counts = { left: number[]; right: number[]; tilt: Record<SweepTilt, number>; dist: Record<SweepDistance, number>; ends: Record<string, { near: number; far: number }>; turning: number };

const WANT = { place: 0.6, tilt: 3, dist: 4, turn: 16 };
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const say = (what: string, text: string, more: Partial<SweepHint> = {}): SweepHint => ({ what, text, part: "cameras", where: null, distance: null, picture: null, have: null, want: null, region: null, ...more });

function place(c: number, r: number, picture: "left" | "right" = "left"): Seg {
  const i = r * 3 + c;
  return {
    s: 3,
    spot: { u: ((c + 0.5) / 3) * IMG_W, v: ((r + 0.5) / 3) * IMG_H, dist: 380 },
    fill: (n, x) => {
      n[picture][i] = Math.max(n[picture][i], x);
      if (picture === "left") n.right[i] = Math.max(n.right[i], c === 2 ? x * 0.5 : x);
    },
    hint: (turned) => {
      const [cc, rr] = turned ? [2 - c, 2 - r] : [c, r];
      const ways = [["to the right", "", "to the left"][cc], ["towards you", "", "away from you"][rr]].filter(Boolean);
      return say("place", `Move the scanner ${ways.join(" and ")}, until the board is at ${PLACE_NAMES[rr * 3 + cc]} of the picture.`, {
        where: [c, r], picture, region: [c / 3, r / 3, (c + 1) / 3, (r + 1) / 3],
      });
    },
  };
}
const tilt = (w: SweepTilt): Seg => ({
  s: 2.4,
  spot: { yaw: w === "left" ? -30 : w === "right" ? 30 : 0, pitch: w === "up" ? -30 : w === "down" ? 30 : 0 },
  fill: (n, x) => (n.tilt[w] = Math.max(n.tilt[w], x * WANT.tilt)),
  hint: (turned) => say("tilt", `${TILT_TEXT[turned ? TURNED[w] : w]}, by about 30°.`, { where: w }),
});
const distance = (w: SweepDistance, mm: number, text: string): Seg => ({
  s: 2.4,
  spot: { dist: mm },
  fill: (n, x) => (n.dist[w] = Math.max(n.dist[w], x * WANT.dist)),
  hint: () => say("distance", text, { where: w }),
});
const laser = (name: string, end: "near" | "far"): Seg => ({
  s: 2.8,
  spot: { dist: end === "near" ? 205 : 420, u: 700, v: 440 },
  fill: (n, x) => (n.ends[name][end] = x),
  hint: () =>
    say("laser", `${end === "near" ? "Go closer, about 20 cm (8 in)" : "Go farther away, about 42 cm (16 in)"} from the board, with the ${laserWords(name).replace(/^the /, "")} laser line on the white paper around the pattern.`, {
      part: "lasers", where: name, distance: end,
    }),
});
const STILL: Seg = { s: 2, spot: {}, stage: "still", hint: () => say("still", "Hold the scanner quite still for 2 seconds: rest your elbows on the table.", { part: "imu" }) };
const TURN: Seg = {
  s: 7,
  spot: {},
  stage: "turning",
  fill: (n, x) => (n.turning = Math.max(n.turning, x * WANT.turn)),
  hint: () => say("turning", "Now turn the scanner quicker, in all directions, for a few seconds. Keep the board in the picture.", { part: "imu" }),
};

/** The whole course; `imu`: with the turning at the end. */
function course(lasers: string[], imu: boolean): Seg[] {
  return [
    STILL,
    { s: 1.6, spot: { u: 660 }, hint: () => say("more", "Keep moving slowly over the board."), fill: (n, x) => ((n.left[4] = x), (n.right[4] = x)) },
    place(0, 0), place(2, 0),
    { s: 2, spot: { u: 900, v: 300 }, fast: true, hint: () => say("slower", "Slower: move the scanner about half as fast.") },
    place(2, 2), place(0, 2),
    { s: 2, spot: { u: -340, v: 420 }, hint: () => say("board", "Point the scanner at the board, so that the whole board is in both pictures.") },
    place(2, 0, "right"),
    tilt("left"), tilt("right"), tilt("up"), tilt("down"),
    distance("near", 250, "Go closer: about 25 cm (10 in) from the board."),
    ...lasers.map((n) => laser(n, "near")),
    distance("far", 450, "Go farther away: about 45 cm (18 in) from the board."),
    ...lasers.map((n) => laser(n, "far")),
    place(2, 2, "right"),
    ...(imu ? [TURN] : []),
  ];
}

const metric = (label: string, value: string, ok: boolean | null, help: string): CalibMetric => ({ label, value, ok, help });

export type SweepHooks = {
  session: () => CalibSession;
  setSession: (p: Partial<CalibSession>) => void;
  /** The session is over: the lasers' levels back, the simulator back to its scene. */
  end: () => void;
  idle: () => void;
  lasers: () => string[];
  paper: () => [number, number];
};

export class MockSweep {
  private host: MockHost;
  private setup: MockSetup;
  private on: SweepHooks;
  private how: MockSweepCase;
  private renderL = new CalibRenderer(3);
  private renderR = new CalibRenderer(7);
  private rendering = false;
  private t = 0;
  private acc = 0;
  private seconds = 0;
  private segs: Seg[] = [];
  private k = 0;
  private segT = 0;
  private spot: Spot = { ...REST };
  private n: Counts = this.zero();
  private solves = 0;
  private stops = 0;
  private info: SweepSessionInfo = this.fresh([]);
  private keptResult: CalibResult | null = null;

  constructor(host: MockHost, setup: MockSetup, how: MockSweepCase, on: SweepHooks) {
    this.host = host;
    this.setup = setup;
    this.how = how;
    this.on = on;
  }

  private zero(): Counts {
    const o = () => new Array<number>(9).fill(0);
    return { left: o(), right: o(), tilt: { left: 0, right: 0, up: 0, down: 0 }, dist: { near: 0, middle: 0, far: 0 }, ends: Object.fromEntries((this.on?.lasers() ?? []).map((l) => [l, { near: 0, far: 0 }])), turning: 0 };
  }
  private fresh(parts: SweepPart[]): SweepSessionInfo {
    return { parts, stage: null, say: null, recordings: [], used: 0, min_s: 40, max_s: 240, anew: false, redo: [], waiting: false, can_record: true, can_solve: false, lasers_off: null };
  }
  private turned() {
    return this.host.settings.camera.upside_down === true;
  }
  private put(p: Partial<CalibSession>, sweep: Partial<SweepSessionInfo> = {}) {
    const state = p.state ?? this.on.session().state;
    this.info = { ...this.info, ...sweep, can_record: state === "armed" || state === "result", lasers_off: !this.has("lasers") || state === "recording" ? null : !(this.how === "notoff" && this.stops > 0) };
    this.on.setSession({ ...p, sweep: this.info });
  }
  private has(p: SweepPart) {
    return this.info.parts.includes(p);
  }

  /** The fields of a new session, for `MockCalib.start`. */
  start(): Partial<CalibSession> {
    const dev = this.host.device();
    const board = dev.source === "sim" || !!dev.pico?.connected;
    this.info = { ...this.fresh(board ? ["cameras", "lasers", "imu"] : ["cameras"]), lasers_off: board ? true : null };
    this.solves = this.stops = 0;
    this.keptResult = null;
    this.n = this.zero();
    this.spot = { ...REST };
    if (!board) this.host.log("warn", "There is no control board, so only the cameras are calibrated: no lasers and no motion sensor.");
    return {
      state: "armed",
      guidance: GUIDANCE,
      emitters: !board ? "Lasers off: room light only" : dev.source === "sim" ? "Simulated line lasers, on and off in turn while recording" : "Line lasers on and off in turn while recording: Class 3R, never look into the beams",
      recording: null,
      sweep: this.info,
    };
  }

  record(): CalibSession {
    const s = this.on.session();
    if (s.state !== "armed" && s.state !== "result")
      throw new HttpError(409, s.state === "recording" ? "It is recording already." : "The last recording is still being worked out.", s.state === "recording" ? "Press Stop first." : "Wait until it has finished.");
    const again = this.solves > 0;
    this.segs = again
      ? this.how === "imu" ? [STILL, TURN] : [STILL, ...this.on.lasers().slice(-1).map((l) => laser(l, "far")), TURN]
      : course(this.has("lasers") ? this.on.lasers() : [], this.has("imu"));
    if (!again) this.n = this.zero();
    else this.n.turning = this.how === "imu" ? 0 : this.n.turning;
    this.k = this.segT = this.seconds = 0;
    const path = `~/OpenHandScan/scans/calibration/sweep-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "")}`;
    this.put(
      { state: "recording", result: null, recording: path },
      { stage: "still", say: null, waiting: this.keptResult !== null, min_s: again ? 10 : 40, recordings: [...this.info.recordings, path] },
    );
    return this.on.session();
  }

  stop(why: "user" | "done" | "safety" = "user"): CalibSession {
    const s = this.on.session();
    if (s.state !== "recording") throw new HttpError(409, "Nothing is being recorded.", "Press Record first.");
    this.stops++;
    if (this.how === "notoff") this.host.log("warn", NOT_OFF);
    const short = why !== "done" && (this.seconds < 3 || (this.how === "short" && this.stops === 1));
    if (why === "safety" || short) {
      const text = why === "safety" ? `${SAFETY} ${SAFETY_THEN}` : SHORT;
      this.host.log(why === "safety" ? "warn" : "info", text);
      this.settle(text, short ? {} : { can_solve: true, used: this.info.used + 1 });
      return this.on.session();
    }
    if (why === "done") this.host.log("info", "That was enough: the recording stopped by itself.");
    this.put({}, { used: this.info.used + 1 });
    this.solve();
    return this.on.session();
  }

  /** Back to the last result that can be saved, else armed. */
  private settle(text: string | null, sweep: Partial<SweepSessionInfo> = {}) {
    if (this.keptResult) this.put({ state: "result", result: this.keptResult, job_id: null }, { ...sweep, stage: null, waiting: false, say: text ? `${text} ${EARLIER}` : null });
    else this.put({ state: "armed", result: null, job_id: null }, { ...sweep, stage: null, say: text });
  }

  solve() {
    const s = this.on.session();
    if (s.state !== "recording" && !((s.state === "armed" || s.state === "result") && this.info.can_solve)) throw new HttpError(409, "There is nothing to work out now.", "Press Record first.");
    const job = this.host.startJob("calibrate", {
      seconds: 9,
      message: (p) =>
        p < 0.03 ? "Writing the recording to the disk…" : p < 0.55 ? `Looking through the recording: ${Math.round((100 * p) / 0.55)} %` : p < 0.8 ? "Working out the cameras…" : p < 0.92 ? "Working out the lasers…" : p < 0.95 ? "Working out the motion sensor…" : "Checking the result…",
      done: () => {
        const sn = this.on.session();
        if (sn.state !== "solving" || sn.kind !== "sweep") return null;
        const r = this.result();
        this.solves++;
        this.keptResult = r;
        this.put({ state: "result", result: r, job_id: null }, { stage: null, say: null, waiting: false, can_solve: false, anew: false, redo: r.next?.redo ?? [] });
        this.host.log(r.ok ? "info" : "warn", `${r.headline}: ${r.verdict}`);
        return { kind: "sweep", grade: r.grade };
      },
    });
    this.put({ state: "solving", job_id: job.id, result: null }, { stage: null, say: null, can_solve: false });
    return job;
  }

  jobCancelled() {
    this.settle(CANCELLED_SOLVE, { can_solve: true });
  }

  private result(): CalibResult {
    const parts = this.info.parts;
    const first = this.solves === 0;
    const far = this.how === "laser" && first && this.has("lasers") ? this.on.lasers().slice(-1)[0] : null;
    const imu = this.how === "imu" && this.has("imu");
    const old = this.setup.state().calibration;
    const kept: SweepPart[] = imu && old.parts.imu ? ["imu"] : [];
    const farText = far ? laser(far, "far").hint(false).text : "";
    const imuText = `${IMU_WRONG} ${first ? IMU_ANEW : IMU_TWICE}`;
    const names = parts.length === 1 ? "cameras are" : "cameras, lasers and motion sensor are";
    const compared = old.exists ? "Against the calibration in use, on the same pictures, the cameras are better and the lasers are as good or better." : null;
    const [grade, headline, verdict] = far
      ? (["usable", "Almost there", `The cameras and motion sensor are good. Press Record again, it adds to what is there. ${farText}`] as const)
      : imu
        ? (["poor", "The cameras and lasers are good", `Press Save to keep them${kept.length ? "; your older calibration of the motion sensor stays with them" : ""}. ${imuText}`] as const)
        : (["good", "Good calibration", `The ${names} calibrated. Press Save to use it.`] as const);
    const ok = grade === "good";
    const good = parts.filter((p) => !(far && p === "lasers") && !(imu && p === "imu"));
    const bad = far ? { part: "lasers" as const, what: "laser", text: farText } : imu ? { part: "imu" as const, what: "again", text: imuText } : null;
    const cap1 = (n: string) => `${cap(laserWords(n).replace(/^the /, ""))} laser line`;
    return {
      kind: "sweep",
      ok,
      grade,
      headline,
      verdict: compared ? `${verdict} ${compared}` : verdict,
      metrics: [
        metric("How well the corners fit", "0.21 px (want < 0.5 px)", true, "On pictures this calibration was not made from. Lower is better."),
        metric("Left/right height mismatch", "0.09 px (want < 0.3 px)", true, "The same point must sit at the same height in the left and the right picture."),
        metric("Scale error", "0.06 % (want < 0.5 %)", true, "The board's size measured by the cameras against its printed size, at the worst distance."),
        metric("Pictures used", "58 of 1,214 good ones", null, "The app picks a varied set."),
        ...(this.has("lasers") ? this.on.lasers().map((n) => metric(cap1(n), n === far ? "0.18 mm (want < 0.15 mm)" : "0.05 mm (want < 0.15 mm)", n !== far, "How far its points lie from its flat sheet of light, on pictures it was not made from.")) : []),
        ...(this.has("imu") ? [metric("Motion sensor against the pictures", imu ? "1.42° (want < 0.15°)" : "0.06° (want < 0.15°)", !imu, "How far the turning it measured is from the turning the pictures show.")] : []),
      ],
      advice: bad ? [{ text: bad.text, action: "add_views" }] : [],
      per_view: [],
      sim_truth: null,
      can_save: true,
      report_url: "/api/calibration/report.json",
      parts: Object.fromEntries(parts.map((p) => [p, bad?.part === p ? { grade: far ? "usable" : "poor", ok: false, text: bad.text } : { grade: "good", ok: true, text: "Good." }])),
      missing: bad ? [bad] : [],
      compared,
      worse: [],
      saves: { now: good, anyway: imu && kept.length ? good : parts, kept },
      next: { anew: false, redo: imu ? ["imu"] : [] },
    };
  }

  save(force: boolean) {
    const s = this.on.session();
    const r = s.result;
    if (s.state !== "result" || !r?.saves) throw new HttpError(409, "There is no calibration result to save.", "Press Record first.");
    const parts = force ? r.saves.anyway : r.saves.now;
    if (!parts.length) throw new HttpError(409, "The cameras are only usable, so this is not saved unless you ask for it.", "Record again to make it better, or press Save anyway.");
    const saved = this.setup.recordSweep(parts, r, s.id, this.on.lasers());
    this.on.end();
    this.put({ state: "saved", saved: { ...saved, parts } });
    return { session: this.on.session(), setup: this.setup.state() };
  }

  /** The step is over before Save: what the engine says then. */
  ended(what: string) {
    const off = !this.has("lasers") ? "" : this.how === "notoff" ? ` ${NOT_OFF}` : " The lasers are off.";
    this.host.log("info", `${what}${off}${this.info.recordings.length ? " What was recorded is kept on disk." : ""}`);
  }

  // ---------------------------------------------------------------- the made-up hand
  step(dt: number) {
    const st = this.on.session().state;
    this.t += dt;
    let hint: SweepHint | null = st === "armed" ? { text: READY, what: "ready" } : null;
    let seg: Seg | null = null;
    if (st === "recording") {
      this.seconds += dt;
      seg = this.segs[Math.min(this.k, this.segs.length - 1)];
      const s = seg.s * (this.host.fast ? 0.4 : 1);
      this.segT += dt;
      seg.fill?.(this.n, Math.min(1, this.segT / s));
      // the places and distances passed on the way fill too
      for (const i of [1, 3, 5, 7]) for (const side of ["left", "right"] as const) this.n[side][i] = Math.min(1, this.n[side][i] + dt * 0.03 * i * (this.host.fast ? 2.5 : 1));
      this.n.dist.middle = Math.min(WANT.dist, this.n.dist.middle + dt * 0.4);
      this.info = { ...this.info, stage: seg.stage ?? "moving" };
      hint = seg.hint(this.turned());
      if (this.segT >= s) {
        this.k++;
        this.segT = 0;
      }
      if (this.how === "safety" && this.stops === 0 && this.seconds > 6) return void this.stop("safety");
      if (this.how === "lost" && this.seconds > 6) return this.lose();
      if (this.k >= this.segs.length) return void this.stop("done");
    }
    const to = { ...REST, ...(seg?.spot ?? {}) };
    const k = 1 - Math.exp(-dt * (seg?.fast ? 9 : 2.4));
    for (const f of Object.keys(to) as (keyof Spot)[]) this.spot[f] += (to[f] - this.spot[f]) * k;
    const shake = seg?.stage === "turning" ? 16 : seg?.stage === "still" ? 0 : 1.4;
    const pose = poseAt(LENS_RAW_L, this.spot.u, this.spot.v, this.spot.dist, this.spot.yaw + shake * Math.sin(this.t * 2.3), this.spot.pitch + shake * Math.sin(this.t * 1.7 + 1), 3 + shake * Math.sin(this.t * 2.9));
    this.acc += dt;
    if (this.acc < 0.1) return;
    this.acc = 0;
    const lit = st === "recording" && this.has("lasers") && seg?.stage === undefined && Math.floor(this.t / 0.35) % 2 === 0;
    this.host.send(this.message(pose, hint, lit));
    void this.pictures(pose, lit);
  }

  private lose() {
    this.ended("The calibration ended because the scanner was disconnected.");
    const dev = this.host.device();
    this.on.end();
    this.on.idle();
    if (dev.pico) this.host.patchDevice({ pico: { ...dev.pico, connected: false } });
  }

  private message(pose: BoardPose, hint: SweepHint | null, lit: boolean): Record<string, unknown> {
    const st = this.on.session().state;
    const l = visibleCorners(LENS_RAW_L, pose).uv.length / 2;
    const r = visibleCorners(LENS_RAW_R, rightPose(pose)).uv.length / 2;
    const seen = l >= 6;
    const flat = outlineUv(LENS_RAW_L, pose);
    const sweep: SweepLive = {
      stage: this.info.stage,
      seconds: st === "recording" ? this.seconds : 0,
      min_s: this.info.min_s,
      max_s: this.info.max_s,
      hint,
      board: { left: l, right: r, seen },
      distance_mm: seen ? Math.round(distanceOf(pose)) : null,
      tilt_deg: seen ? Math.round(tiltOf(pose)) : null,
      speed_px_s: null,
      too_fast: hint?.what === "slower",
      lasers_on: lit,
      outline: seen ? [0, 1, 2, 3].map((i) => [flat[2 * i], flat[2 * i + 1]]) : null,
    };
    if (st === "recording") {
      const n = this.n;
      Object.assign(sweep, {
        to_go: this.segs.length - this.k,
        pictures: Math.round(this.seconds * 9),
        map: { left: [...n.left], right: [...n.right], want: WANT.place },
        tilts: Object.fromEntries(Object.entries(n.tilt).map(([k, v]) => [k, { have: Math.floor(v), want: WANT.tilt }])),
        distances: Object.fromEntries(Object.entries(n.dist).map(([k, v]) => [k, { have: Math.floor(v), want: WANT.dist }])),
        lasers: this.has("lasers") ? this.on.lasers().map((x) => ({ name: x, label: laserWords(x).replace(/^the /, ""), near: n.ends[x].near >= 1, far: n.ends[x].far >= 1 })) : [],
        turning: this.has("imu") ? { have: n.turning, want: WANT.turn } : null,
      });
    }
    return { type: "calib", t: Date.now() / 1000, kind: "sweep", state: st, image_size: [IMG_W, IMG_H], fps: 10, frame_t: this.t, sweep };
  }

  private async pictures(pose: BoardPose, lit: boolean) {
    if (this.rendering || !this.host.wantsPreviews()) return;
    this.rendering = true;
    try {
      const paper = this.on.paper();
      const lasers = lit ? this.on.lasers() : false;
      this.renderL.draw({ lens: LENS_RAW_L, pose, paper, lasers });
      this.renderR.draw({ lens: LENS_RAW_R, pose: rightPose(pose), paper, lasers });
      const [l, r] = await Promise.all([toJpeg(this.renderL.canvas, 0.8), toJpeg(this.renderR.canvas, 0.8)]);
      this.host.sendPreview("calib_left", l, PREV_W, PREV_H);
      this.host.sendPreview("calib_right", r, PREV_W, PREV_H);
    } catch (e) {
      console.warn("mock record-and-move previews failed", e);
    } finally {
      this.rendering = false;
    }
  }

  /** The report of the last result (`report.json`). */
  report(): Record<string, unknown> {
    const s = this.on.session();
    return { kind: "sweep", when: nowIso(), id: uid("rep-"), engine: "OpenHandScan demo (in-browser mock)", result: s.result, recordings: this.info.recordings };
  }
}
