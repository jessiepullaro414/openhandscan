/**
 * Mock calibration session (APP_API.md "M2"). A simulated person holds the printed board in
 * front of the virtual scanner and follows the wizard's own hints: travel to the next spot,
 * hold still (steady rises, auto-capture fires), occasionally slip (the board leaves one
 * camera's view, or a laser line misses the white margin) and recover. Everything the UI gets
 * is computed from that motion with the pinhole model in board.ts: corners in both raw images,
 * the board outline, the page outline and laser lines (lasers / check), coverage, diversity,
 * hints, `steady`, readiness and its reason. The IMU step holds still, then rotates with a
 * synthesized gyro rate. Solving is a job with plausible plain-language results (with advice
 * and, on the simulator, the comparison against the true calibration); saving merges into the
 * target's calibration like `ohs calibrate`.
 */
import type {
  CalibAdvice,
  CalibCheck,
  CalibCoverage,
  CalibDiversity,
  CalibGrade,
  CalibHint,
  CalibHintTilt,
  CalibImuLive,
  CalibKind,
  CalibLaserRow,
  CalibLines,
  CalibLive,
  CalibMetric,
  CalibPlaneRow,
  CalibResult,
  CalibSession,
  CalibTarget,
  CalibView,
} from "../types";
import {
  CORNERS,
  CalibRenderer,
  IMG_H,
  IMG_W,
  LENS_RAW_L,
  LENS_RAW_R,
  LENS_RECT,
  PAPER_MM,
  PREV_H,
  PREV_W,
  angleBetween,
  boardCentre,
  distanceOf,
  laserCross,
  laserLines,
  mul3,
  outlineUv,
  pageUv,
  poseAt,
  project,
  rightPose,
  rotX,
  rotY,
  rotZ,
  tiltOf,
  toJpeg,
  turnCamera,
  visibleCorners,
  type BoardPose,
  type Lens,
  type LineInfo,
} from "./board";
import { rng } from "./geom";
import { HttpError, json, nowIso, uid, type MockHost } from "./host";
import type { MockSetup } from "./setup";
import { MockSweep } from "./sweep";
import type { MockSweepCase } from "../backend";
import { TWO_LASERS, laserFamilies, laserWords, type LaserFamily } from "../../lib/laserSet";
import { CALIB_VERDICT, CHECK_ADVICE_LASERS_NOT_CHECKED, CHECK_HEADLINE_FAILED, CHECK_HEADLINE_LASERS_NOT_CHECKED, CHECK_STATE } from "../../lib/calibWords"; // U10 / U31: the server's words

const FAMS = ["vertical", "horizontal"] as const;
/**
 * Where the two vertical sheets meet in the demo's 4-laser build (geom.ts LASERS_4), mm from the
 * scanner. The two horizontal sheets do not meet inside the working range.
 */
const MEET_MM = 254;
const MEETS: readonly LaserFamily[] = ["vertical"];

/** The configured lasers (settings `lasers.lines`), default the two standard ones. */
export function mockLaserNames(settings: Record<string, unknown>): string[] {
  const l = (settings.lasers as { lines?: unknown } | undefined)?.lines;
  return Array.isArray(l) && l.length ? l.map(String) : [...TWO_LASERS];
}

const isStandard = (names: readonly string[]) => names.length === 2 && names[0] === "vertical" && names[1] === "horizontal";

const TARGET: Record<CalibKind, [number, number]> = { stereo: [15, 25], lasers: [5, 10], imu: [1, 1], check: [3, 5] };
const MIN_VIEWS: Record<CalibKind, number> = { stereo: 4, lasers: 3, imu: 1, check: 1 };
const RANGE: Record<CalibKind, [number, number]> = { stereo: [200, 500], lasers: [150, 450], imu: [150, 600], check: [150, 450] };
const GUIDANCE: Record<CalibKind, string> = {
  // the engine's words (ohs/server/calibration.py GUIDANCE; R20: "at each view", not "pose")
  stereo: "Hold the board 200–500 mm from the scanner in 15–25 different views: cover the corners and edges of both pictures and tilt it 20–45° in different directions. Hold still for half a second at each view.",
  lasers: "Two views near (about 200 mm, 8 in) and far (about 420 mm, 16 in) at different tilts up to ±30°, one between, both laser lines crossing the white page margin",
  imu: "Hold still 2 s, then rotate about all three axes for 20–60 s, keeping the board in view",
  check: "3–5 views at different distances, both laser lines on the white margin",
};
const REGION_NAMES = [
  "top-left corner",
  "top edge",
  "top-right corner",
  "left edge",
  "centre",
  "right edge",
  "bottom-left corner",
  "bottom edge",
  "bottom-right corner",
];
/** Emptiest first; ties in this order (start in the middle, then the corners, then the edges). */
const REGION_ORDER = [4, 0, 2, 8, 6, 1, 5, 7, 3];
const GRID = 8;
const LINE_MIN = 15;
const STEADY_S = 0.5;

type Spot = { u: number; v: number; dist: number; yaw: number; pitch: number; roll: number };
type TiltBin = "flat" | "tilt_left" | "tilt_right" | "tilt_up" | "tilt_down";
type DistBin = "near" | "mid" | "far";
const TILT_DIRS = ["left", "right", "up", "down"] as const;

/** How long the mock's live camera fit takes after a capture or delete (the server: 0.1 to 0.4 s, more on a slow PC). */
const FIT_MS = 1200;

type ViewRec = {
  view: CalibView;
  R: number[];
  cellsL: number[];
  cellsR: number[];
  centre: [number, number];
  distance: number;
  tiltBin: TiltBin;
  distBin: DistBin;
  region: number;
  blurred: boolean;
  /** The demo's one view with glare: flagged by the solve until it is deleted. */
  glare: boolean;
  /** lasers / check: every configured line crossed the margin. */
  linesOk: boolean;
};

type Frame = {
  lens: Lens;
  pose: BoardPose;
  spot: Spot;
  left: { uv: number[]; seen: Uint8Array };
  right: { uv: number[]; seen: Uint8Array } | null;
  common: number | null;
  found: boolean;
  distance: number | null;
  tilt: number | null;
  centre: [number, number] | null;
  lines: Record<string, LineInfo> | null; // per configured laser
};

/** A frame's laser lines as the engine reports them (APP_API.md CalibLines). */
type LineCounts = {
  fam: Record<LaserFamily, number>;
  uv: Record<LaserFamily, number[]>;
  points: Record<string, number | null>;
  found: Record<string, number[]>;
  lineUv: Record<string, number[]>;
  /** What misses the margin, in plain words; empty when every line crosses it. */
  missing: { text: string; fam: LaserFamily; name: string | null }[];
};

type Plan = { text: string; region: number | null; tilt: CalibHintTilt | null; distance: "closer" | "farther" | null; bin: DistBin | null };

const idleSession = (target: CalibTarget, lasers: readonly string[] = TWO_LASERS): CalibSession => ({
  state: "idle",
  kind: null,
  target,
  id: null,
  started: null,
  auto: true,
  views: [],
  target_views: [0, 0],
  min_views: 0,
  guidance: "",
  emitters: "",
  job_id: null,
  result: null,
  recording: null,
  saved: null,
  lasers: [...lasers],
});

const smooth = (x: number) => x * x * (3 - 2 * x);
const r1 = (x: number) => Math.round(x * 10) / 10;
const r2 = (x: number) => Math.round(x * 100) / 100;
const START: Spot = { u: 660, v: 420, dist: 340, yaw: 4, pitch: -3, roll: 2 };
const IMU_SPOT: Spot = { u: 650, v: 410, dist: 390, yaw: 9, pitch: -7, roll: 3 };
const I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

function regionOf(u: number, v: number): number {
  const rx = Math.min(2, Math.max(0, Math.floor((u / IMG_W) * 3)));
  const ry = Math.min(2, Math.max(0, Math.floor((v / IMG_H) * 3)));
  return ry * 3 + rx;
}
const regionRect = (i: number): [number, number, number, number] => {
  const rx = i % 3,
    ry = Math.floor(i / 3);
  return [r2(rx / 3), r2(ry / 3), r2((rx + 1) / 3), r2((ry + 1) / 3)];
};
function cellsOf(uv: number[]): number[] {
  const s = new Set<number>();
  for (let i = 0; i < uv.length; i += 2) {
    const cx = Math.min(GRID - 1, Math.max(0, Math.floor((uv[i] / IMG_W) * GRID)));
    const cy = Math.min(GRID - 1, Math.max(0, Math.floor((uv[i + 1] / IMG_H) * GRID)));
    s.add(cy * GRID + cx);
  }
  return [...s];
}
function tiltBinOf(s: Spot): TiltBin {
  if (Math.hypot(s.yaw, s.pitch) < 12) return "flat";
  if (Math.abs(s.yaw) >= Math.abs(s.pitch)) return s.yaw > 0 ? "tilt_right" : "tilt_left";
  return s.pitch < 0 ? "tilt_up" : "tilt_down";
}
function distBinOf(kind: CalibKind, d: number): DistBin {
  if (kind === "stereo") return d < 290 ? "near" : d < 390 ? "mid" : "far";
  if (kind === "lasers") return d < 220 ? "near" : d < 380 ? "mid" : "far"; // the engine's (X4r-11 3b)
  return d < 220 ? "near" : d < 330 ? "mid" : "far";
}

export class MockCalib {
  private host: MockHost;
  private setup: MockSetup;
  session: CalibSession = idleSession("device");
  private recs: ViewRec[] = [];
  // the camera step's live fit, as the server: rows are estimates ("pending") until the fit of exactly these views,
  // which takes a moment after each capture or delete (FIT_MS here)
  private fitKey = "";
  private fitSince = 0;
  private nextIndex = 0;
  private frame: Frame | null = null;
  private prevPos: Float32Array | null = null;
  private still = 0;
  private motion = 99;
  private cooldown = 0;
  private clock = 0;
  private op = { phase: "dwell" as "travel" | "dwell", from: START, to: START, t: 0, dur: 1.4, dwell: 2.4, moves: 0, capturedAt: -1, mistake: false };
  private imu = { recording: false, done: false, elapsed: 0, gyro: 0, seen: 0, frames: 0, prevRc: I3 };
  private renderL = new CalibRenderer(3);
  private renderR = new CalibRenderer(7);
  private rendering = false;
  private liveAcc = 0;
  private previewAcc = 0;
  private rand = rng(99);
  private report: Record<string, unknown> | null = null;
  private lastStep = performance.now();
  private autoSolveSeq = 0;
  /** Record and move (kind "sweep"). */
  private sweep: MockSweep;

  constructor(host: MockHost, setup: MockSetup, sweep: MockSweepCase = "good") {
    this.host = host;
    this.setup = setup;
    this.sweep = new MockSweep(host, setup, sweep, {
      session: () => this.session,
      setSession: (p) => this.setSession(p),
      end: () => this.endSession(),
      idle: () => {
        this.session = idleSession(this.setup.target(), this.names());
        this.broadcast();
      },
      lasers: () => this.lasers(),
      paper: () => this.paper(),
    });
    setInterval(() => this.step(), 50);
  }

  active() {
    return this.session.state !== "idle" && this.session.state !== "saved";
  }
  private streaming() {
    const s = this.session.state;
    return s === "capturing" || s === "armed" || s === "recording";
  }
  private kind(): CalibKind {
    const k = this.session.kind;
    return k && k !== "focus" && k !== "sweep" ? k : "stereo"; // the mock has no laser focusing; record and move: sweep.ts
  }
  /** The configured lasers (settings `lasers.lines`). */
  names(): string[] {
    return mockLaserNames(this.host.settings);
  }
  /** The lasers of the session (as they were when it started). */
  private lasers(): string[] {
    return this.session.lasers?.length ? this.session.lasers : this.names();
  }
  /** Can the lines of a family be told apart? With one laser always; with several, once the target's calibration has their planes. */
  private named(fam: LaserFamily): boolean {
    const members = laserFamilies(this.lasers())[fam];
    if (members.length <= 1) return true;
    const planes = this.setup.planes();
    return members.every((m) => planes.includes(m));
  }
  /** A frame's lines per family and per laser, and what misses the margin (like the engine's capture rules). */
  private counts(lines: Record<string, LineInfo>): LineCounts {
    const names = this.lasers();
    const groups = laserFamilies(names);
    const out: LineCounts = { fam: { vertical: 0, horizontal: 0 }, uv: { vertical: [], horizontal: [] }, points: {}, found: {}, lineUv: {}, missing: [] };
    for (const f of FAMS) {
      const members = groups[f];
      if (!members.length) continue;
      const named = this.named(f);
      const counts = members.map((m) => lines[m]?.count ?? 0);
      out.fam[f] = counts.reduce((a, b) => a + b, 0);
      out.uv[f] = members.flatMap((m) => lines[m]?.uv ?? []);
      out.found[f] = counts.filter((c) => c > 0).sort((a, b) => b - a);
      members.forEach((m, k) => {
        out.points[m] = named ? counts[k] : null;
        if (named && members.length > 1) out.lineUv[m] = lines[m]?.uv ?? [];
      });
      if (named) {
        members.forEach((m, k) => {
          if (counts[k] < LINE_MIN) out.missing.push({ text: `The ${laserWords(m)} laser line misses the white margin`, fam: f, name: m });
        });
      } else {
        const ok = counts.filter((c) => c >= LINE_MIN).length;
        if (ok < members.length)
          out.missing.push({ text: `Only ${ok} of the ${members.length} ${f} laser lines cross${ok === 1 ? "es" : ""} the white margin`, fam: f, name: null });
      }
    }
    return out;
  }
  private paper(): [number, number] {
    return this.host.settings.board.paper === "a4" ? PAPER_MM.a4 : PAPER_MM.letter;
  }
  private imuTimes() {
    return { still: 2, min: this.host.fast ? 5 : 20, max: this.host.fast ? 12 : 60 };
  }

  broadcast() {
    this.host.send({ type: "calib_session", ...this.session });
  }
  private setSession(p: Partial<CalibSession>) {
    this.session = { ...this.session, ...p };
    this.broadcast();
  }
  private syncViews() {
    this.session = { ...this.session, views: this.recs.map((r) => r.view) };
  }

  // ---------------------------------------------------------------- routes
  route(method: string, seg: string[], body: Record<string, unknown>): Response | undefined {
    const [a, b, c, d] = seg;
    if (a !== "calibration") return undefined;
    const is = (m: string, n: number) => method === m && seg.length === n;
    if (is("GET", 1)) return json(200, this.session);
    if (this.session.kind === "sweep" && this.active()) {
      if (["capture", "views", "auto", "imu", "continue", "focus"].includes(b ?? "")) throw new HttpError(409, "This calibration records while you move: there are no views to capture.", "Press Record, or Stop when you have moved everywhere.");
      if (b === "solve" && is("POST", 2)) return json(200, this.sweep.solve());
      if (b === "save" && is("POST", 2)) return json(200, this.sweep.save(body.force === true));
      if (b === "report.json" && is("GET", 2)) return json(200, this.sweep.report());
    }
    if (b === "sweep" && method === "POST" && seg.length === 3) {
      if (this.session.kind !== "sweep" || !this.active()) throw new HttpError(409, "The record-and-move calibration is not running.", "Start it in Setup first.");
      return json(200, c === "stop" ? this.sweep.stop() : this.sweep.record());
    }
    if (b === "start" && is("POST", 2)) return json(200, this.start(body.kind));
    if (b === "capture" && is("POST", 2)) {
      const view = this.manualCapture();
      return json(200, { view, session: this.session });
    }
    if (b === "views" && c && is("DELETE", 3)) return json(200, this.deleteView(Number(c)));
    if (b === "views" && c && d === "thumb.jpg" && is("GET", 4))
      throw new HttpError(404, "In the demo, view thumbnails are inline images", "Use the view's thumb_url.");
    if (b === "auto" && is("POST", 2)) {
      this.setSession({ auto: !!body.enabled });
      return json(200, this.session);
    }
    if (b === "imu" && c === "start" && is("POST", 3)) return json(200, this.imuStart());
    if (b === "imu" && c === "stop" && is("POST", 3)) {
      if (this.session.state !== "recording" || this.kind() !== "imu")
        throw new HttpError(409, "The motion sensor is not recording.", "Press Start first.");
      this.stopImu(false);
      return json(200, this.session);
    }
    if (b === "solve" && is("POST", 2)) return json(200, this.solve());
    if (b === "continue" && is("POST", 2)) return json(200, this.continueCapture());
    if (b === "save" && is("POST", 2)) return json(200, this.save(body.force === true));
    if (b === "cancel" && is("POST", 2)) return json(200, this.cancel());
    if (b === "report.json" && is("GET", 2)) {
      if (!this.report) throw new HttpError(404, "There's no calibration report yet", "Finish & calibrate first.");
      return new Response(JSON.stringify(this.report, null, 1), { status: 200, headers: { "content-type": "application/json" } });
    }
    return undefined;
  }

  // ---------------------------------------------------------------- session control
  private start(kindIn: unknown): CalibSession {
    const sweep = kindIn === "sweep";
    const kind = (sweep ? "stereo" : kindIn) as CalibKind; // record and move needs what the camera step needs
    if (!["stereo", "lasers", "imu", "check"].includes(kind))
      throw new HttpError(400, "The app does not know this calibration step.", "Pick Cameras, Lasers, Motion sensor (IMU) or the Calibration check in Setup.");
    const dev = this.host.device();
    if (!dev.connected) throw new HttpError(409, "No device is connected", "Connect the scanner or the simulator in the Connect step first.");
    if (dev.source === "replay")
      throw new HttpError(409, "Calibration needs the camera or the simulator, not a replay", "Connect the camera or the simulator in the Connect step.");
    if (this.host.scanning()) throw new HttpError(409, "A scan is running", "Stop the scan on the Scan page first: a scan and a calibration never run together.");
    if (this.active()) {
      if (this.session.kind === kindIn) return this.session;
      throw new HttpError(409, `A ${this.session.kind} calibration is in progress`, "Finish it or cancel it first.");
    }
    const target = this.setup.target();
    if (dev.source === "camera") {
      const idx = this.setup.connectedIndex;
      if (idx === 0)
        throw new HttpError(409, "This camera doesn't deliver side-by-side pictures.", "In the Connect step, choose the camera marked “Looks like the scanner's cameras”, then connect again.");
    }
    if (kind !== "stereo" && !this.setup.hasStereo(target))
      throw new HttpError(409, `The ${kind === "check" ? "check" : kind === "imu" ? "motion sensor (IMU)" : "laser"} calibration needs the cameras calibrated first.`, "Calibrate the cameras first (the Cameras step in Setup).");
    const pico = dev.source === "camera" && !!dev.pico?.connected;
    if (kind === "imu" && dev.source === "camera" && !pico)
      throw new HttpError(
        409,
        "The motion sensor calibration needs the motion sensor on the control board (Pico or ESP32), and it sends nothing.",
        "Connect the control board with a USB cable that carries data, then connect the camera again.",
      );
    let emitters = dev.source === "sim" ? "Lasers and dots off: room light only (simulated)" : "Lasers and dots off: room light only";
    if (kind === "lasers" || kind === "check") {
      if (dev.source === "sim") emitters = "Simulated line lasers on";
      else if (pico) emitters = "Line lasers on: Class 3R, never look into the beams";
      else {
        emitters = "No control board (Pico or ESP32): the line lasers stay off, so switch them on another way (Class 3R, never look into the beams)";
        this.host.log(
          "warn",
          "No control board (Pico or ESP32): the line lasers cannot be switched on by the app. Switch them on another way, or connect the control board and start again. Class 3R lasers: never look into the beams.",
        );
      }
    }
    if (pico) {
      const prof = (this.host.settings.emitters as { profiles?: Record<string, number[]> } | undefined)?.profiles?.[kind] ?? [0, 0, 0];
      this.host.patchDevice({ pico: { ...dev.pico!, emitters: { vertical: prof[0], horizontal: prof[1], dots: prof[2] } } });
    }
    if (dev.source === "sim") this.host.patchDevice({ sim_scene: sweep ? "calib_sweep" : `calib_${kind}` });
    this.recs = [];
    this.nextIndex = 0;
    this.clock = 0;
    this.still = 0;
    this.cooldown = 0;
    this.prevPos = null;
    this.frame = null;
    this.op = { phase: "dwell", from: START, to: START, t: 0, dur: 1.4, dwell: 1.2, moves: 0, capturedAt: -1, mistake: false };
    this.imu = { recording: false, done: false, elapsed: 0, gyro: 0, seen: 0, frames: 0, prevRc: I3 };
    const id = uid("cal-");
    this.session = {
      state: kind === "imu" ? "armed" : "capturing",
      kind,
      target,
      id,
      started: nowIso(),
      auto: true,
      views: [],
      target_views: TARGET[kind],
      min_views: MIN_VIEWS[kind],
      guidance: this.guidance(kind),
      emitters,
      job_id: null,
      result: null,
      recording: `~/OpenHandScan/scans/calibration/${kind}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "")}`,
      saved: null,
      lasers: this.names(),
    };
    if (sweep) this.session = { ...this.session, kind: "sweep", target_views: [0, 0], min_views: 0, ...this.sweep.start() };
    this.broadcast();
    return this.session;
  }

  private guidance(kind: CalibKind): string {
    const names = this.names();
    if ((kind !== "lasers" && kind !== "check") || isStandard(names)) return GUIDANCE[kind];
    const n = names.length;
    if (kind === "check") return `3–5 views at different distances, all ${n} laser lines on the white margin`;
    const pairs = MEETS.filter((f) => laserFamilies(names)[f].length > 1);
    return (
      `Two views near (about 200 mm, 8 in) and far (about 420 mm, 16 in) at different tilts up to ±30°, one between, all ${n} laser lines crossing the white page margin` +
      (pairs.length ? `. If the two ${pairs.join(" and the two ")} lines run into each other on the board, hold it a little nearer or farther away` : "")
    );
  }

  private endSession() {
    const dev = this.host.device();
    if (dev.connected && dev.source === "sim") this.host.patchDevice({ sim_scene: "demo" });
    if (dev.connected && dev.source === "camera" && dev.pico?.connected)
      this.host.patchDevice({ pico: { ...dev.pico, emitters: { vertical: 0, horizontal: 0, dots: 0 } } });
  }

  private cancel(): CalibSession {
    const had = this.active();
    const sweep = this.session.kind === "sweep";
    if (had && sweep) this.sweep.ended("Calibration cancelled.");
    this.endSession();
    this.session = idleSession(this.setup.target(), this.names());
    this.recs = [];
    this.broadcast();
    if (had && !sweep) this.host.log("info", "Calibration cancelled: the captured views are kept on disk");
    return this.session;
  }

  /** An idle session names the current target (the simulator connected or left). */
  broadcastTarget(t: CalibTarget) {
    if (this.session.state === "idle" && this.session.target !== t) {
      this.session = idleSession(t, this.names());
      this.broadcast();
    }
  }

  /** The device went away: the session is cancelled, the views stay on disk. */
  onDeviceLost() {
    if (!this.active()) {
      if (this.session.state === "saved") this.session = idleSession("device", this.names());
      return;
    }
    const sweep = this.session.kind === "sweep";
    if (sweep) this.sweep.ended("The calibration ended because the scanner was disconnected.");
    this.session = idleSession("device", this.names());
    this.recs = [];
    this.broadcast();
    if (!sweep) this.host.log("warn", "The device disconnected: the calibration session was cancelled. The captured views are kept on disk.");
  }

  private continueCapture(): CalibSession {
    const s = this.session.state;
    if (s !== "result" && !(s === "capturing" && this.session.result)) {
      if (s === "capturing") return this.session;
      throw new HttpError(409, "There's no result to go back from", "Capture views, then Finish & calibrate.");
    }
    if (this.kind() === "imu") {
      this.imu = { recording: false, done: false, elapsed: 0, gyro: 0, seen: 0, frames: 0, prevRc: I3 };
      this.setSession({ state: "armed", result: null });
    } else this.setSession({ state: "capturing", result: null });
    this.cooldown = 0.6;
    return this.session;
  }

  private deleteView(index: number): CalibSession {
    if (this.session.state !== "capturing") throw new HttpError(409, "Views can only be deleted while capturing", "Press “Add more views” first.");
    const i = this.recs.findIndex((r) => r.view.index === index);
    if (i < 0) throw new HttpError(404, `There's no view ${index + 1}`, "It may be deleted already.");
    this.recs.splice(i, 1);
    this.syncViews();
    this.broadcast();
    return this.session;
  }

  private save(force: boolean) {
    const s = this.session;
    if (s.state !== "result" || !s.result) throw new HttpError(409, "There's nothing to save yet", "Finish & calibrate first.");
    const r = s.result;
    if (r.kind === "sweep") return this.sweep.save(force);
    if (r.kind === "check") throw new HttpError(409, "A check only reports: there's nothing to save", "Its verdict is kept in Setup.");
    if (!r.can_save) throw new HttpError(409, "This calibration failed: there's nothing to save", "Add views and calibrate again.");
    if (r.ok !== true && !force) throw new HttpError(409, "This calibration is below the quality bar", "Save it anyway (force), or add views and calibrate again.");
    const saved = this.setup.recordSave(r.kind, r, s.id);
    this.endSession();
    this.setSession({ state: "saved", saved });
    return { session: this.session, setup: this.setup.state() };
  }

  // ---------------------------------------------------------------- capture
  private manualCapture(): CalibView {
    if (this.session.state !== "capturing" || this.kind() === "imu")
      throw new HttpError(409, "Not capturing right now", this.kind() === "imu" ? "The motion sensor step records all the time: use Start and Stop." : "Start the step first.");
    const f = this.frame;
    if (!f) throw new HttpError(409, "No camera image yet", "Wait a moment for the camera.");
    const rd = this.readiness(f);
    if (!rd.ready) throw new HttpError(409, rd.reason ?? "This view can't be used", rd.hint);
    return this.capture(false);
  }

  private capture(auto: boolean): CalibView {
    const f = this.frame!;
    const kind = this.kind();
    const steady = Math.min(1, this.still / STEADY_S);
    const [lo, hi] = RANGE[kind];
    const warnings: string[] = [];
    const dist = f.distance ?? 0;
    if (dist < lo || dist > hi) warnings.push(`Board at ${Math.round(dist)} mm (aim for ${lo}–${hi} mm)`);
    if (!auto && steady < 0.6) warnings.push("Captured while moving: it may be blurred");
    const lc = f.lines ? this.counts(f.lines) : null;
    if (f.lines && lc) {
      if (isStandard(this.lasers())) {
        const miss = FAMS.filter((n) => (f.lines![n]?.count ?? 0) < LINE_MIN);
        if (miss.length) warnings.push(`The ${miss.join(" and ")} line${miss.length > 1 ? "s miss" : " misses"} the white margin`);
      } else warnings.push(...lc.missing.map((m) => m.text));
    }
    // a fresh picture for the thumbnail
    this.renderL.draw({ lens: f.lens, pose: f.pose, paper: this.paper(), lasers: f.lines ? this.lasers() : false });
    const view: CalibView = {
      index: this.nextIndex++,
      t: r2(this.clock),
      auto,
      corners_left: f.left.uv.length / 2,
      corners_right: f.right ? f.right.uv.length / 2 : null,
      distance_mm: f.distance !== null ? r1(f.distance) : null,
      tilt_deg: f.tilt !== null ? r1(f.tilt) : null,
      lines: lc ? { vertical: lc.fam.vertical, horizontal: lc.fam.horizontal } : null,
      line_points: lc ? lc.points : null,
      lines_found: lc ? lc.found : null,
      thumb_url: this.renderL.thumbnail(),
      error_px: null,
      bad: false,
      warnings,
    };
    const centre = f.centre ?? [IMG_W / 2, IMG_H / 2];
    this.recs.push({
      view,
      R: f.pose.R,
      cellsL: cellsOf(f.left.uv),
      cellsR: f.right ? cellsOf(f.right.uv) : [],
      centre,
      distance: dist,
      tiltBin: tiltBinOf(f.spot),
      distBin: distBinOf(kind, dist),
      region: regionOf(centre[0], centre[1]),
      blurred: steady < 0.6,
      glare: kind === "stereo" && view.index === 6,
      linesOk: !!lc && lc.missing.length === 0,
    });
    this.cooldown = 1.0;
    this.op.capturedAt = this.clock;
    this.syncViews();
    this.broadcast();
    return view;
  }

  private readiness(f: Frame): { ready: boolean; reason: string | null; hint: string | null } {
    const kind = this.kind();
    if (kind === "imu") return { ready: false, reason: null, hint: null };
    if (!f.found)
      return kind === "stereo"
        ? { ready: false, reason: "Show the board to both cameras", hint: "Hold it 200–500 mm in front of the scanner." }
        : { ready: false, reason: "Show the whole board to the camera", hint: "Hold it 150–450 mm in front of the scanner." };
    if (kind === "stereo" && (f.common ?? 0) < 8)
      return { ready: false, reason: `Show the whole board to both cameras (${f.common} common corners, need 8)`, hint: "Move it towards the middle of the image." };
    if (f.lines && isStandard(this.lasers())) {
      const v = f.lines.vertical.count >= LINE_MIN,
        h = f.lines.horizontal.count >= LINE_MIN;
      if (!v || !h)
        return {
          ready: false,
          reason: !v && !h ? "Both laser lines miss the white margin" : `The ${!v ? "vertical" : "horizontal"} laser line misses the white margin`,
          hint: "Each line must cross the white paper around the squares.",
        };
    } else if (f.lines) {
      const miss = this.counts(f.lines).missing;
      if (miss.length) return { ready: false, reason: miss[0].text, hint: "Each line must cross the white paper around the squares." };
    }
    if (this.motion > 6) return { ready: false, reason: "Hold still: the board is moving", hint: "Wait until the ring fills, or keep auto-capture on." };
    if (this.cooldown > 0 && this.recs.length)
      return { ready: false, reason: `View ${this.recs[this.recs.length - 1].view.index + 1} captured: move the board to a new spot`, hint: null };
    const sim = this.similarTo(f);
    if (sim) return { ready: false, reason: `Too close to view ${sim.view.index + 1}: move, tilt or change the distance`, hint: "Each view should add something new." };
    return { ready: true, reason: null, hint: null };
  }

  private similarTo(f: Frame): ViewRec | null {
    if (!f.centre || f.distance === null) return null;
    for (const r of this.recs) {
      const moved = Math.hypot(f.centre[0] - r.centre[0], f.centre[1] - r.centre[1]) > 0.12 * IMG_W;
      const dd = Math.abs(f.distance - r.distance) / Math.max(1, r.distance) > 0.1;
      const turned = angleBetween(f.pose.R, r.R) > 8;
      if (!moved && !dd && !turned) return r;
    }
    return null;
  }

  /** [camera] upside_down (the demo's setting): the words say places and directions as the turned picture shows them. */
  private seen(dir: "left" | "right" | "up" | "down"): string {
    if (this.host.settings.camera.upside_down !== true) return dir;
    return { left: "right", right: "left", up: "down", down: "up" }[dir];
  }

  // ---------------------------------------------------------------- the simulated person
  private plan(): Plan {
    const kind = this.kind();
    const n = this.recs.length;
    const [tmin] = TARGET[kind];
    const plan = (text: string, p: Partial<Plan> = {}): Plan => ({ text, region: null, tilt: null, distance: null, bin: null, ...p });
    const div = this.diversity();
    const leastRegion = () => {
      const counts = new Array(9).fill(0);
      for (const r of this.recs) counts[r.region]++;
      let best = REGION_ORDER[0];
      for (const i of REGION_ORDER) if (counts[i] < counts[best]) best = i;
      return { best, counts };
    };
    if (kind === "stereo") {
      const { best, counts } = leastRegion();
      if (counts[best] === 0) return plan(`Move the board to the ${REGION_NAMES[this.host.settings.camera.upside_down === true ? 8 - best : best]}`, { region: best });
      for (const dir of TILT_DIRS) if (div[`tilt_${dir}` as const] === 0) return plan(`Tilt the board ${this.seen(dir)}, 20–45°`, { tilt: dir, region: best });
      if (div.near === 0) return plan("Bring the board closer: about 230 mm", { distance: "closer" });
      if (div.far === 0) return plan("Move the board farther away: about 450 mm", { distance: "farther" });
      if (n < tmin) return plan(`Good: ${tmin - n} more view${tmin - n === 1 ? "" : "s"}, at new spots and tilts`, { region: best });
      return plan("That's plenty: press Enter to calibrate");
    }
    if (kind === "lasers") {
      // the engine's per-laser ends (X4r-11 3b): the demo's lines all cross the margin together, so one row says it
      const e = this.laserEnds()[0];
      const again = ", at another tilt or place than the view there";
      if (e && e.mid < 1) return plan("Hold the board: about 300 mm (12 in) from the scanner", { bin: "mid" });
      if (e && e.near < 2) return plan(`Move the board closer: about 200 mm (8 in) from the scanner${e.near ? again : ""}`, { distance: "closer", bin: "near" });
      if (e && e.far < 2) return plan(`Move the board farther away: about 420 mm (16 in) from the scanner${e.far ? again : ""}`, { distance: "farther", bin: "far" });
      for (const dir of TILT_DIRS) if (div[`tilt_${dir}` as const] === 0) return plan(`Tilt the board ${this.seen(dir)}, up to 30°`, { tilt: dir });
      return plan("That's enough: press Enter to calibrate");
    }
    // check
    if (div.near === 0) return plan("Bring the board closer: under 220 mm", { distance: "closer", bin: "near" });
    if (div.far === 0) return plan("Move the board farther away: over 330 mm", { distance: "farther", bin: "far" });
    if (div.mid === 0) return plan("Hold the board at a middle distance: about 280 mm", { bin: "mid" });
    if (n < tmin) return plan(`Good: ${tmin - n} more view${tmin - n === 1 ? "" : "s"} at other distances or tilts`);
    return plan(kind === "check" ? "That's enough: press Enter to run the check" : "That's enough: press Enter to calibrate");
  }

  private hint(f: Frame): CalibHint {
    const kind = this.kind();
    const centreRect = regionRect(4);
    if (!f.found) return { text: kind === "stereo" ? "Show the board to the cameras" : "Show the whole board to the camera", region: centreRect, tilt: null, distance: null };
    if (kind === "stereo" && (f.common ?? 0) < 8) return { text: "Bring the whole board back into view of both cameras", region: centreRect, tilt: null, distance: null };
    if (f.lines && f.distance !== null && f.centre && isStandard(this.lasers())) {
      const [lu, lv] = laserCross(f.distance);
      if (f.lines.vertical.count < LINE_MIN)
        return { text: `The vertical line misses the white margin: move the board ${this.seen(f.centre[0] < lu ? "right" : "left")}`, region: null, tilt: null, distance: null };
      if (f.lines.horizontal.count < LINE_MIN)
        return { text: `The horizontal line misses the white margin: move the board ${this.seen(f.centre[1] < lv ? "down" : "up")}`, region: null, tilt: null, distance: null };
    } else if (f.lines && f.found) {
      const miss = this.counts(f.lines).missing[0];
      if (miss) {
        const where = miss.fam === "vertical" ? "above or below the pattern" : "left or right of the pattern";
        return { text: `${miss.text}: move or turn the board so ${miss.name ? "it crosses" : "each one crosses"} the margin ${where}`, region: null, tilt: null, distance: null };
      }
    }
    const p = this.plan();
    return { text: p.text, region: p.region !== null ? regionRect(p.region) : null, tilt: p.tilt, distance: p.distance };
  }

  private planNext() {
    const o = this.op;
    const kind = this.kind();
    const r = this.rand;
    const p = this.plan();
    o.from = this.currentSpot();
    o.moves++;
    o.capturedAt = -1;
    o.t = 0;
    o.phase = "travel";
    o.mistake = false;
    const tiltDir: CalibHintTilt | null = p.tilt ?? (r() < 0.35 ? TILT_DIRS[Math.floor(r() * 4)] : null);
    let yaw = (r() - 0.5) * 12,
      pitch = (r() - 0.5) * 12;
    const amount = kind === "stereo" ? 25 + r() * 13 : 18 + r() * 9;
    if (tiltDir === "left") yaw = -amount;
    else if (tiltDir === "right") yaw = amount;
    else if (tiltDir === "up") pitch = -amount;
    else if (tiltDir === "down") pitch = amount;
    else if (tiltDir === "more") yaw = (yaw < 0 ? -1 : 1) * amount;
    let to: Spot;
    if (kind === "stereo") {
      const region = p.region ?? REGION_ORDER[Math.floor(r() * 9)];
      const rx = region % 3,
        ry = Math.floor(region / 3);
      let dist = p.distance === "closer" ? 215 + r() * 40 : p.distance === "farther" ? 430 + r() * 50 : 290 + r() * 130;
      if (region !== 4 && !p.distance) dist = Math.max(dist, 360 + r() * 90);
      to = {
        u: ((rx + 0.5) / 3) * IMG_W + (r() - 0.5) * 110,
        v: ((ry + 0.5) / 3) * IMG_H + (r() - 0.5) * 60,
        dist,
        yaw,
        pitch,
        roll: (r() - 0.5) * 16,
      };
      if (this.recs.length >= 3 && o.moves % 6 === 5) {
        // a slip: too far to one side, so the right camera loses most of the board
        o.mistake = true;
        to = { ...to, u: r() < 0.5 ? 70 : IMG_W - 40, v: IMG_H / 2, dist: 255, yaw: 0, pitch: 0 };
      }
    } else {
      const bins: DistBin[] = ["near", "mid", "far"];
      const bin = p.bin ?? bins[Math.floor(r() * 3)];
      const dist = bin === "near" ? 185 + r() * 30 : bin === "mid" ? 238 + r() * 80 : 385 + r() * 55; // inside the lasers' ends too (220 / 380)
      const [lu, lv] = laserCross(dist);
      to = { u: lu + (r() - 0.5) * 110, v: lv + (r() - 0.5) * 70, dist, yaw, pitch, roll: (r() - 0.5) * 10 };
      if (this.recs.length >= 2 && o.moves % 5 === 4) {
        // a slip: the board drifts left, the vertical line falls off the page
        o.mistake = true;
        to = { ...to, u: to.u - 390 * (300 / dist), yaw: 0, pitch: 0 };
      }
    }
    o.to = to;
    const span = Math.hypot(to.u - o.from.u, to.v - o.from.v) / IMG_W + Math.abs(to.dist - o.from.dist) / 300;
    o.dur = 0.9 + span * 1.1 + r() * 0.4;
  }

  private currentSpot(): Spot {
    const o = this.op;
    if (o.phase === "travel") {
      const s = smooth(Math.min(1, o.t / o.dur));
      const arc = Math.sin(s * Math.PI);
      const lerp = (a: number, b: number) => a + (b - a) * s;
      return {
        u: lerp(o.from.u, o.to.u),
        v: lerp(o.from.v, o.to.v) - 26 * arc,
        dist: lerp(o.from.dist, o.to.dist) + 18 * arc,
        yaw: lerp(o.from.yaw, o.to.yaw),
        pitch: lerp(o.from.pitch, o.to.pitch),
        roll: lerp(o.from.roll, o.to.roll) + 3 * arc,
      };
    }
    // a hand is never perfectly still
    const t = this.clock;
    return {
      u: o.to.u + 0.25 * Math.sin(t * 7.3),
      v: o.to.v + 0.2 * Math.sin(t * 6.1 + 1),
      dist: o.to.dist + 0.05 * Math.sin(t * 5.2),
      yaw: o.to.yaw + 0.012 * Math.sin(t * 4.4),
      pitch: o.to.pitch + 0.012 * Math.sin(t * 3.7 + 2),
      roll: o.to.roll + 0.01 * Math.sin(t * 5.9),
    };
  }

  private stepOperator(dt: number) {
    const o = this.op;
    o.t += dt;
    if (o.phase === "travel") {
      if (o.t >= o.dur) {
        o.phase = "dwell";
        o.t = 0;
        o.dwell = o.mistake ? 1.9 : this.session.auto ? 2.6 : 4.2;
      }
      return;
    }
    const sinceCapture = o.capturedAt >= 0 ? this.clock - o.capturedAt : -1;
    if (sinceCapture > 0.55 || o.t >= o.dwell) this.planNext();
  }

  // ---------------------------------------------------------------- IMU
  private imuRc(): number[] {
    const im = this.imu;
    const { still } = this.imuTimes();
    const t = this.clock;
    if (!im.recording) return mul3(rotX(0.5 * Math.sin(t * 0.9)), rotY(0.7 * Math.sin(t * 0.7 + 1)));
    const tau = im.elapsed - still;
    if (tau <= 0) return mul3(rotX(0.03 * Math.sin(t * 9)), rotY(0.03 * Math.sin(t * 7)));
    const ramp = Math.min(1, tau / 1.5);
    const w = 2 * Math.PI;
    return mul3(rotX(ramp * 24 * Math.sin(w * 0.42 * tau)), mul3(rotY(ramp * 20 * Math.sin(w * 0.55 * tau + 1)), rotZ(ramp * 16 * Math.sin(w * 0.33 * tau + 2))));
  }

  private stepImu(dt: number) {
    const im = this.imu;
    if (im.recording) {
      im.elapsed += dt;
      const Rc = this.imuRc();
      const inst = angleBetween(im.prevRc, Rc) / Math.max(1e-3, dt) + this.rand() * 0.4;
      im.gyro = 0.65 * im.gyro + 0.35 * inst;
      im.prevRc = Rc;
      const { still, max } = this.imuTimes();
      if (im.elapsed - still >= max) this.stopImu(true);
    } else {
      im.prevRc = this.imuRc();
      im.gyro = 0.65 * im.gyro + 0.35 * (1.5 + this.rand() * 1.5);
    }
  }

  private imuStart(): CalibSession {
    if (this.kind() !== "imu" || (this.session.state !== "armed" && this.session.state !== "capturing"))
      throw new HttpError(409, "The motion sensor step isn't ready", "Start the motion sensor step first.");
    this.imu = { recording: true, done: false, elapsed: 0, gyro: this.imu.gyro, seen: 0, frames: 0, prevRc: this.imuRc() };
    this.setSession({ state: "recording", result: null });
    return this.session;
  }

  private stopImu(auto: boolean) {
    const im = this.imu;
    im.recording = false;
    im.done = true;
    const { still } = this.imuTimes();
    if (auto) this.host.log("info", `The motion sensor recording stopped after ${Math.round(im.elapsed - still)} s: press Finish & calibrate`);
    this.setSession({ state: "capturing" });
  }

  private imuLive(): CalibImuLive {
    const im = this.imu;
    const { still, min, max } = this.imuTimes();
    const phase = this.session.state === "armed" ? "armed" : im.recording ? (im.elapsed < still ? "still" : "rotate") : im.done ? "done" : "armed";
    return {
      phase,
      elapsed_s: r1(im.elapsed),
      still_s: still,
      // like the engine: seconds since the first recorded frame (the hold-still time included)
      min_s: still + min,
      max_s: still + max,
      gyro_dps: r1(im.gyro),
      board_pct: im.frames ? Math.round((100 * im.seen) / im.frames) : 0,
    };
  }

  // ---------------------------------------------------------------- the frame loop
  private step() {
    const now = performance.now();
    const dt = Math.min(0.2, (now - this.lastStep) / 1000);
    this.lastStep = now;
    if (!this.streaming()) return;
    if (this.session.kind === "sweep") return this.sweep.step(dt);
    this.clock += dt;
    if (this.cooldown > 0) this.cooldown -= dt;
    const kind = this.kind();
    if (kind === "imu") this.stepImu(dt);
    else this.stepOperator(dt);
    const f = this.computeFrame();
    this.frame = f;
    this.updateMotion(dt);
    if (kind === "imu" && this.imu.recording) {
      this.imu.frames++;
      if (f.found) this.imu.seen++;
    }
    if (kind !== "imu" && this.session.auto && this.session.state === "capturing" && this.recs.length < TARGET[kind][1]) {
      if (this.readiness(f).ready && this.still >= STEADY_S) this.capture(true);
    }
    if (!this.streaming()) return; // auto-stop of the IMU recording
    this.liveAcc += dt;
    if (this.liveAcc >= 0.1) {
      this.liveAcc = 0;
      this.host.send(this.live(f) as unknown as Record<string, unknown>);
    }
    this.previewAcc += dt;
    if (this.previewAcc >= 0.1 && !this.rendering) {
      this.previewAcc = 0;
      void this.sendPreviews(f);
    }
  }

  private computeFrame(): Frame {
    const kind = this.kind();
    const spot = kind === "imu" ? IMU_SPOT : this.currentSpot();
    const lens = kind === "stereo" ? LENS_RAW_L : LENS_RECT;
    let pose = poseAt(lens, spot.u, spot.v, spot.dist, spot.yaw, spot.pitch, spot.roll);
    if (kind === "imu") pose = turnCamera(pose, this.imuRc());
    const left = visibleCorners(lens, pose);
    const right = kind === "stereo" ? visibleCorners(LENS_RAW_R, rightPose(pose)) : null;
    let common: number | null = null;
    if (right) {
      common = 0;
      for (let k = 0; k < left.seen.length; k++) if (left.seen[k] && right.seen[k]) common++;
    }
    const found = left.uv.length / 2 >= 6;
    const c = project(lens, boardCentre(pose));
    const lines = kind === "lasers" || kind === "check" ? laserLines(pose, this.paper(), this.lasers()) : null;
    return {
      lens,
      pose,
      spot,
      left,
      right,
      common,
      found,
      distance: found ? distanceOf(pose) : null,
      tilt: found ? tiltOf(pose) : null,
      centre: c,
      lines,
    };
  }

  private updateMotion(dt: number) {
    const f = this.frame!;
    const pos = new Float32Array(CORNERS.length * 2).fill(NaN);
    let j = 0;
    for (let k = 0; k < f.left.seen.length; k++) {
      if (!f.left.seen[k]) continue;
      pos[k * 2] = f.left.uv[j * 2];
      pos[k * 2 + 1] = f.left.uv[j * 2 + 1];
      j++;
    }
    let maxD = 0,
      n = 0;
    const prev = this.prevPos;
    if (prev) {
      for (let k = 0; k < CORNERS.length; k++) {
        const a = pos[k * 2],
          b = prev[k * 2];
        if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
        maxD = Math.max(maxD, Math.hypot(a - b, pos[k * 2 + 1] - prev[k * 2 + 1]));
        n++;
      }
    }
    this.motion = n >= 4 ? maxD : 99;
    this.prevPos = pos;
    this.still = this.motion < 1 ? this.still + dt : 0;
  }

  private coverage(): CalibCoverage {
    const stereo = this.kind() === "stereo";
    const left = new Array<number>(GRID * GRID).fill(0);
    const right = stereo ? new Array<number>(GRID * GRID).fill(0) : null;
    for (const r of this.recs) {
      for (const c of r.cellsL) left[c]++;
      if (right) for (const c of r.cellsR) right[c]++;
    }
    const pct = (a: number[]) => Math.round((100 * a.filter((x) => x > 0).length) / a.length);
    return { cols: GRID, rows: GRID, left, right, left_pct: pct(left), right_pct: right ? pct(right) : null };
  }

  /** Lasers (X4r-11 3b): per laser, its views at each end (once per tilt and place) and a made-up depth error that
   * shrinks as the ends fill; none under 4 views. The demo's lines all cross the margin together. */
  private laserEnds(): CalibLaserRow[] {
    const need = { near: 2, mid: 1, far: 2 };
    const ok = this.recs.filter((r) => r.linesOk);
    const n = (b: DistBin) => Math.min(new Set(ok.filter((r) => r.distBin === b).map((r) => `${r.tiltBin}:${r.region}`)).size, need[b]);
    const ends = { near: n("near"), mid: n("mid"), far: n("far") };
    return this.lasers().map((name, i) => {
      const mm = ok.length < 4 ? null : r2(0.25 + 0.1 * i + 1.2 / (1 + ends.near + ends.far));
      return {
        name, label: laserWords(name).replace(/^the /, ""), ...ends, need, depth_mm: mm,
        depth_text: mm === null ? null : mm < 0.05 ? "under 0.1 mm at 300 mm" : `about ${mm.toFixed(1)} mm at 300 mm`,
        depth_grade: mm === null ? null : mm <= 0.5 ? "good" : mm <= 0.8 ? "fair" : "weak",
        depth_note: mm === null ? "depth error after 4 views with its line" : null,
      };
    });
  }

  private diversity(): CalibDiversity {
    const d: CalibDiversity = { flat: 0, tilt_left: 0, tilt_right: 0, tilt_up: 0, tilt_down: 0, near: 0, mid: 0, far: 0 };
    for (const r of this.recs) {
      d[r.tiltBin]++;
      d[r.distBin]++;
    }
    return d;
  }

  private live(f: Frame): CalibLive {
    const kind = this.kind();
    const imu = kind === "imu";
    const rd = this.readiness(f);
    return {
      type: "calib",
      t: r2(this.clock),
      kind,
      state: this.session.state,
      image_size: [IMG_W, IMG_H],
      fps: r1(19.4 + this.rand() * 0.8),
      left: { corners: f.left.uv },
      right: f.right ? { corners: f.right.uv } : null,
      common: f.common,
      board_found: f.found,
      distance_mm: f.distance !== null ? r1(f.distance) : null,
      tilt_deg: f.tilt !== null ? r1(f.tilt) : null,
      outline: f.found ? outlineUv(f.lens, f.pose) : null,
      page: f.lines && f.found ? pageUv(f.lens, f.pose) : null,
      lines: f.lines ? this.liveLines(f.lines) : null,
      ready: rd.ready,
      reason: imu ? (this.session.state === "armed" ? "Press Start, then hold still for 2 s" : null) : rd.reason,
      steady: !imu && rd.ready ? r2(Math.min(1, this.still / STEADY_S)) : 0,
      auto: this.session.auto,
      hint: imu ? null : this.hint(f),
      coverage: imu ? null : this.coverage(),
      diversity: imu ? null : this.diversity(),
      ...(kind === "lasers" ? { lasers: this.laserEnds() } : {}),
      views: this.recs.length,
      target_views: TARGET[kind],
      imu: imu ? this.imuLive() : null,
      // the mock's readiness is false for a view too close to a captured one already
      new: !imu && rd.ready ? true : null,
      ...(kind === "stereo" ? { checklist: this.stereoChecklist(), cut_off: null } : {}),
    };
  }

  /** The camera step's live checklist (the server's calib_results.stereo_checks rows), made up from the views. */
  private stereoChecklist(): CalibCheck[] {
    const n = this.recs.length;
    const cov = this.coverage();
    const div = this.diversity();
    const tilted = TILT_DIRS.some((d) => div[`tilt_${d}` as const] > 0);
    const fit = n >= 4 ? r2(0.15 + 0.9 / n + Math.max(0, 60 - Math.min(cov.left_pct, cov.right_pct ?? 0)) / 220) : null;
    const key = this.recs.map((r) => r.view.index).join(",");
    if (key !== this.fitKey) {
      this.fitKey = key;
      this.fitSince = performance.now();
    }
    const pending = n < 4 || performance.now() - this.fitSince < FIT_MS;
    const row = (key: CalibCheck["key"], label: string, value: string, ok: boolean | null, help: string): CalibCheck => ({ key, label, value, ok, help, pending });
    return [
      row("fit", "How well the corners fit", fit === null ? "after 4 views" : `${fit.toFixed(2)} px (want < 0.5 px)`, fit === null ? null : fit < 0.5, "How far the detected corners are from where the calibration puts them. Lower is better."),
      row("coverage_left", "Coverage, left camera", n ? `${cov.left_pct} % of the image (want > 60 %)` : "no view yet", n ? cov.left_pct > 60 : null, "How much of the picture the board corners reached."),
      row("coverage_right", "Coverage, right camera", n ? `${cov.right_pct ?? 0} % of the image (want > 60 %)` : "no view yet", n ? (cov.right_pct ?? 0) > 60 : null, "The same for the right camera."),
      row("views", "Views used", `${n} of ${n} (aim for 15–25)`, n >= 12, "Views where both cameras saw enough of the board."),
      row("tilt", "Largest tilt", n ? (tilted ? "30° (want 20–45°)" : "12° (want 20–45°)") : "no view yet", n ? tilted : null, "Tilted views fix the focal length; flat views alone cannot."),
      row("height", "Left/right height mismatch", fit === null ? "after 4 views" : `${r2(fit * 0.42).toFixed(2)} px (want < 0.3 px)`, fit === null ? null : fit * 0.42 < 0.3, "The same point must sit at the same height in the left and the right picture."),
      row("scale", "Scale error", fit === null ? "after 4 views" : "+0.05 % (want within ±0.5 %)", fit === null ? null : true, "The board size measured by the cameras against its printed size."),
    ];
  }

  private liveLines(lines: Record<string, LineInfo>): CalibLines {
    const c = this.counts(lines);
    const meet: Record<string, number> = {};
    for (const f of MEETS) if (laserFamilies(this.lasers())[f].length === 2 && this.named(f)) meet[f] = MEET_MM;
    return {
      vertical: c.fam.vertical,
      horizontal: c.fam.horizontal,
      vertical_uv: c.uv.vertical,
      horizontal_uv: c.uv.horizontal,
      points: c.points,
      found: c.found,
      line_uv: c.lineUv,
      meet_mm: meet,
    };
  }

  private async sendPreviews(f: Frame) {
    if (!this.host.wantsPreviews()) return;
    this.rendering = true;
    try {
      const kind = this.kind();
      const paper = this.paper();
      this.renderL.draw({ lens: f.lens, pose: f.pose, paper, lasers: kind === "lasers" || kind === "check" ? this.lasers() : false });
      const jobs = [toJpeg(this.renderL.canvas, 0.8)];
      if (kind === "stereo") {
        this.renderR.draw({ lens: LENS_RAW_R, pose: rightPose(f.pose), paper, lasers: false });
        jobs.push(toJpeg(this.renderR.canvas, 0.8));
      }
      const [l, r] = await Promise.all(jobs);
      if (!this.streaming()) return;
      this.host.sendPreview("calib_left", l, PREV_W, PREV_H);
      if (r) this.host.sendPreview("calib_right", r, PREV_W, PREV_H);
    } catch (e) {
      console.warn("mock calibration previews failed", e);
    } finally {
      this.rendering = false;
    }
  }

  // ---------------------------------------------------------------- solving
  private solve() {
    const s = this.session;
    const kind = this.kind();
    if (s.state === "solving") throw new HttpError(409, "Already calibrating", "Wait for the result.");
    if (s.state !== "capturing") throw new HttpError(409, "Nothing to calibrate yet", "Start the step and capture views first.");
    if (kind === "imu") {
      if (!this.imu.done) throw new HttpError(409, "Record the motion first", "Press Start, hold still for 2 s, then rotate the scanner.");
    } else if (this.recs.length < MIN_VIEWS[kind]) {
      throw new HttpError(409, `Needs at least ${MIN_VIEWS[kind]} views (${this.recs.length} so far)`, `Aim for ${TARGET[kind][0]}–${TARGET[kind][1]}.`);
    }
    const steps: [number, string][] =
      kind === "stereo"
        ? [
            [0.2, `Detecting corners in ${this.recs.length} views…`],
            [0.45, "Calibrating the left lens…"],
            [0.65, "Calibrating the right lens…"],
            [0.85, "Solving the two cameras together…"],
            [1, "Checking that left and right match in height…"],
          ]
        : kind === "lasers"
          ? [
              [0.3, `Finding the laser lines in ${this.recs.length} views…`],
              [0.7, "Fitting the two laser lines…"],
              [1, "Checking the fit against the board…"],
            ]
          : kind === "imu"
            ? [
                [0.25, "Reading the motion sensor…"],
                [0.6, "Working out how the motion sensor sits in the scanner…"],
                [1, "Estimating the clock offset…"],
              ]
            : [
                [0.4, "Measuring how well left and right match in height…"],
                [0.8, "Checking the laser lines against the board…"],
                [1, "Writing the verdict…"],
              ];
    const seq = ++this.autoSolveSeq;
    const job = this.host.startJob("calibrate", {
      seconds: kind === "stereo" ? 5 : kind === "check" ? 3 : 4,
      message: (p) => (steps.find(([e]) => p < e) ?? steps[steps.length - 1])[1],
      done: () => {
        if (seq !== this.autoSolveSeq || this.session.state !== "solving") return { cancelled: true };
        const result = this.result(kind);
        // per-view errors on the views themselves
        for (const pv of result.per_view) {
          const rec = this.recs.find((r) => r.view.index === pv.index);
          if (rec) rec.view = { ...rec.view, error_px: pv.error_px, bad: pv.bad };
        }
        this.syncViews();
        this.report = {
          kind,
          when: nowIso(),
          engine: "OpenHandScan demo (in-browser mock)",
          target: this.session.target,
          recording: this.session.recording,
          views: this.recs.map((r) => ({ ...r.view, thumb_url: undefined })),
          result: { ...result, report_url: undefined },
        };
        if (kind === "check") this.setup.recordCheck(result);
        if (result.grade === "failed") this.setSession({ state: kind === "imu" ? "armed" : "capturing", result, job_id: null });
        else this.setSession({ state: "result", result, job_id: null });
        return { kind, grade: result.grade, ok: result.ok };
      },
    });
    this.setSession({ state: "solving", job_id: job.id, result: null });
    return job;
  }

  /** The solve job was cancelled: back to capturing with the views kept. */
  jobCancelled(jid: string) {
    if (this.session.job_id !== jid) return;
    this.autoSolveSeq++;
    if (this.session.kind === "sweep") return this.sweep.jobCancelled();
    this.setSession({ state: "capturing", job_id: null });
  }

  private result(kind: CalibKind): CalibResult {
    const base = { per_view: [] as CalibResult["per_view"], sim_truth: null as CalibMetric[] | null, report_url: "/api/calibration/report.json" };
    const r = kind === "stereo" ? this.stereoResult() : kind === "lasers" ? this.lasersResult() : kind === "imu" ? this.imuResult() : this.checkResult();
    return { ...base, ...r, kind };
  }

  private sim() {
    return this.session.target === "sim";
  }

  private stereoResult(): Omit<CalibResult, "kind"> {
    const n = this.recs.length;
    const cov = this.coverage();
    const covMin = Math.min(cov.left_pct, cov.right_pct ?? cov.left_pct);
    const div = this.diversity();
    const seenTilts = TILT_DIRS.filter((d) => div[`tilt_${d}` as const] > 0);
    const missing = TILT_DIRS.filter((d) => div[`tilt_${d}` as const] === 0);
    const r = this.rand;
    const fmtList = (a: readonly string[]) => (a.length <= 1 ? a.join("") : `${a.slice(0, -1).join(", ")} and ${a[a.length - 1]}`);
    if (n < 5 || covMin < 12) {
      return {
        ok: false,
        grade: "failed",
        headline: "Not yet: the views can't pin down the lenses",
        verdict: `${n} views covering ${covMin} % of the image aren't enough to tell the focal length from the lens distortion. Your views are kept: add views at the image corners and with tilts, then calibrate again.`,
        metrics: [
          { label: "Views", value: `${n} (aim for 15–25)`, ok: false, help: "Each view adds corners at new places and angles. Fewer than about 10 leaves the lens model guessing." },
          { label: "Coverage", value: `left ${cov.left_pct} % · right ${cov.right_pct ?? 0} %`, ok: false, help: "The share of each image that had board corners in at least one view. Aim for more than 60 %." },
        ],
        advice: [{ text: "Add views with the board in the corners and along the edges of the image, tilted 20–45°.", action: "add_views" }],
        per_view: [],
        sim_truth: null,
        can_save: false,
        report_url: "/api/calibration/report.json",
      };
    }
    const base = 0.15 + 0.9 / n + Math.max(0, 60 - covMin) / 220 + (seenTilts.length < 2 ? 0.1 : 0) + r() * 0.03;
    const errs = this.recs.map((rec) => (rec.blurred ? base * 3.1 + 0.3 : rec.glare && n >= 10 ? base * 2.9 + 0.12 : base * (0.65 + 0.7 * r())));
    const rms = Math.sqrt(errs.reduce((a, e) => a + e * e, 0) / errs.length);
    const sorted = [...errs].sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    const perView = this.recs.map((rec, i) => ({ index: rec.view.index, error_px: r2(errs[i]), bad: errs[i] > Math.max(0.6, 2.3 * median) }));
    const bad = perView.filter((p) => p.bad);
    const grade: CalibGrade = rms < 0.3 && covMin >= 60 && n >= 12 ? "excellent" : rms < 0.5 && covMin >= 45 ? "good" : rms < 0.8 ? "usable" : "poor";
    const baseline = 60.04 + (r() - 0.5) * 0.05 * (1 + rms);
    const rowErr = rms * 0.42;
    const metrics: CalibMetric[] = [
      {
        label: "How well the corners fit", // R12: the engine's words (calib_results.py)
        value: `${rms.toFixed(2)} px (want < 0.5 px)`,
        ok: rms < 0.5,
        help: "How far the detected corners are from where the calibration puts them. Lower is better.",
      },
      {
        label: "Coverage",
        value: `left ${cov.left_pct} % · right ${cov.right_pct ?? 0} % (want > 60 %)`,
        ok: covMin >= 60,
        help: "The share of each image that had board corners in at least one view. The lens edges distort the most, so they need views too.",
      },
      {
        label: "Views",
        value: `${n} (aim for 15–25)`,
        ok: n >= 15 ? true : n >= 10 ? null : false,
        help: "More varied views average out detection noise. Past about 25, extra views add little.",
      },
      {
        label: "Tilts",
        value: missing.length ? `${seenTilts.length ? fmtList(seenTilts) : "none"}; missing ${fmtList(missing)}` : "left, right, up and down",
        ok: seenTilts.length >= 3,
        help: "Tilted views pin down the focal length and the principal point. Without them the scale of depth can drift.",
      },
      {
        label: "Distance between the cameras",
        value: `${baseline.toFixed(2)} mm`,
        ok: null,
        help: "About 60 mm on the OpenHandScan head.",
      },
      {
        label: "Left/right height mismatch",
        value: `${rowErr.toFixed(2)} px (want < 0.3 px)`,
        ok: rowErr < 0.3,
        help: "The same point must sit at the same height in the left and the right picture.",
      },
    ];
    const advice: CalibAdvice[] = [];
    if (bad.length)
      advice.push({
        text: `${bad.length === 1 ? `View ${bad[0].index + 1} is` : `Views ${fmtList(bad.map((b) => String(b.index + 1)))} are`} off by ${fmtList(bad.map((b) => `${b.error_px.toFixed(2)} px`))}: probably motion blur or glare. Drop ${bad.length === 1 ? "it" : "them"} and calibrate again.`,
        action: "remove_bad_views",
      });
    if (covMin < 60) advice.push({ text: `Coverage is ${covMin} %: add views with the board in the image corners and along the edges.`, action: "add_views" });
    if (seenTilts.length < 3) advice.push({ text: `Add views tilted ${fmtList(missing)} (20–45°): tilts pin down the focal length.`, action: "add_views" });
    if (grade === "poor") {
      advice.push({ text: "If it stays poor, check that the board is glued perfectly flat and printed at 100 %.", action: "check_board" });
      advice.push({ text: "Or start over with fresh views, holding still for each one.", action: "start_over" });
    }
    if (!this.sim() && !this.setup.state().print_check?.ok)
      advice.push({ text: "The print scale check isn't done: a print that is slightly off-size scales every measurement.", action: "reprint" });
    const verdicts: Record<CalibGrade, string> = {
      excellent: `${rms.toFixed(2)} px average error over ${n} views, with ${covMin} % of each image covered. ${CALIB_VERDICT.stereoExcellent}`,
      good: `${rms.toFixed(2)} px average error over ${n} views. ${CALIB_VERDICT.stereoGood} More views in the corners would make it excellent.`,
      usable: `${rms.toFixed(2)} px average error. It works, but scans near the image edges will be less accurate. Follow the advice, then calibrate again.`,
      poor: `${rms.toFixed(2)} px average error is high: scans would be visibly distorted. Follow the advice below, then calibrate again.`,
      failed: "",
    };
    return {
      ok: grade !== "poor",
      grade,
      headline: `${grade === "excellent" ? "Excellent" : grade === "good" ? "Good" : grade === "usable" ? "Usable" : "Poor"} camera calibration`,
      verdict: verdicts[grade],
      metrics,
      advice,
      per_view: perView,
      sim_truth: this.sim()
        ? [
            { label: "Focal length vs truth", value: `${(722.4 * (1 + (r() - 0.5) * 0.004 * rms)).toFixed(2)} px (true 722.40)`, ok: true, help: "The estimated focal length of the left lens against the virtual scanner's true one." },
            { label: "Image centre vs truth", value: `${(0.2 + rms * 1.1).toFixed(2)} px`, ok: rms * 1.1 < 1.5, help: "Where the optical axis meets the image. Under 1.5 px off is fine." },
            { label: "Camera distance vs truth", value: `${baseline - 60.04 >= 0 ? "+" : "−"}${Math.abs(baseline - 60.04).toFixed(3)} mm`, ok: Math.abs(baseline - 60.04) < 0.1, help: "The estimated lens spacing against the true 60.04 mm." },
            { label: "Distortion k1", value: `${(-0.061 + (r() - 0.5) * 0.004).toFixed(4).replace(/^-/, "−")} (true −0.0610)`, ok: true, help: "The main radial distortion term of the left lens." },
          ]
        : null,
      can_save: true,
      report_url: "/api/calibration/report.json",
    };
  }

  private lasersResult(): Omit<CalibResult, "kind"> {
    const names = this.lasers();
    if (!isStandard(names)) return this.lasersResultAny(names);
    const r0 = this.lasersResultTwo();
    return { ...r0, planes: this.planeRows(names, r0.grade === "failed" ? null : names.map(() => null)) };
  }

  /** CalibResult.planes: `fits` the median fit per laser (null entries: not shown), or null when none was calibrated. */
  private planeRows(names: string[], fits: (number | null)[] | null): CalibPlaneRow[] {
    const ok = fits !== null;
    const views = this.recs.filter((r) => r.linesOk).length;
    return names.map((name, k) => ({
      name,
      label: laserWords(name).charAt(0).toUpperCase() + laserWords(name).slice(1),
      calibrated: ok,
      median_mm: ok && fits[k] !== null ? Math.round((fits[k] as number) * 10000) / 10000 : null,
      p95_mm: ok && fits[k] !== null ? Math.round((fits[k] as number) * 26000) / 10000 : null,
      views: ok ? views : null,
      points: ok ? 40 * views : null,
      where: ok ? "margin" : null,
      reason: ok ? null : "Too few views with this line on the white margin",
    }));
  }

  /** Any laser set but the two standard lasers: one plane per laser. */
  private lasersResultAny(names: string[]): Omit<CalibResult, "kind"> {
    const n = this.recs.length;
    const all = this.recs.filter((r) => r.linesOk).length;
    const dists = this.recs.map((r) => r.distance);
    const lo = Math.round(Math.min(...dists)),
      hi = Math.round(Math.max(...dists));
    const spread = hi - lo;
    const r = this.rand;
    const report = "/api/calibration/report.json";
    const word = (m: string) => laserWords(m).charAt(0).toUpperCase() + laserWords(m).slice(1);
    if (n < 3 || all < 3) {
      return {
        ok: false,
        grade: "failed",
        headline: "Laser calibration failed",
        verdict: `Only ${all} of ${n} views had all ${names.length} laser lines on the white margin; each line needs at least 3. Your views are kept: add views where every line crosses the paper around the squares.`,
        metrics: [{ label: "Views with every line", value: `${all} of ${n}`, ok: false, help: "Lines on the black-and-white squares are biased, so only the white margin counts." }],
        advice: [{ text: `Add views with all ${names.length} laser lines crossing the white margin.`, action: "add_views" }],
        per_view: [],
        sim_truth: null,
        can_save: false,
        report_url: report,
        planes: this.planeRows(names, null),
      };
    }
    // the grade follows the spread of distances; views on both sides of where two lines meet are not needed
    const grade: CalibGrade = spread >= 150 && n >= 5 ? "excellent" : spread >= 90 ? "good" : spread >= 50 ? "usable" : "poor";
    const advice: CalibAdvice[] = [];
    if (grade === "poor") advice.push({ text: "All views are at a similar distance: start over with two views near (about 200 mm) and two far (about 420 mm).", action: "start_over" });
    const fits = names.map(() => 0.028 + 0.09 / n + r() * 0.012);
    return {
      ok: grade !== "poor",
      grade,
      headline: `${grade === "excellent" ? "Excellent" : grade === "good" ? "Good" : grade === "usable" ? "Usable" : "Poor"} laser calibration`,
      verdict:
        grade === "poor"
          ? `The views span only ${spread} mm of distance, so the angles of the laser lines are uncertain.`
          : `${CALIB_VERDICT.lasersGoodAny(names.length)} Their points fit the board within ${Math.max(...fits).toFixed(3)} mm over ${n} views from ${lo} to ${hi} mm.`,
      metrics: [
        ...names.map((m, k) => ({
          label: `${word(m)} laser: fit`,
          value: `${fits[k].toFixed(3)} mm median (want < 0.15 mm)`,
          ok: fits[k] < 0.15,
          help: "How far the laser points lie from where the calibration puts them.",
        })),
        { label: "Views", value: `${n} (aim for two near, two far and one between)`, ok: n >= 5 ? true : null, help: "Each view adds line segments on the margin." },
        { label: "Distance spread", value: `${lo}–${hi} mm (want 150 mm or more)`, ok: spread >= 150 ? true : spread >= 90 ? null : false, help: "Views near and far pin down the angle of each laser line." },
        { label: "Every line on the margin", value: `${all} of ${n} views`, ok: all === n ? true : null, help: "Views where a line missed the margin only help the other lines." },
      ],
      advice,
      per_view: this.recs.map((rec) => ({ index: rec.view.index, error_px: r2(0.18 + r() * 0.2), bad: false })),
      sim_truth: this.sim()
        ? names.map((m) => ({ label: `${word(m)} line`, value: `${(0.02 + r() * 0.05).toFixed(2)}° and ${(0.01 + r() * 0.03).toFixed(2)} mm from the truth`, ok: true, help: "The calibrated line against the virtual laser's true line." }))
        : null,
      can_save: true,
      report_url: report,
      planes: this.planeRows(names, fits),
    };
  }

  private lasersResultTwo(): Omit<CalibResult, "kind"> {
    const n = this.recs.length;
    const both = this.recs.filter((r) => r.view.lines && Math.min(r.view.lines.vertical, r.view.lines.horizontal) >= LINE_MIN).length;
    const dists = this.recs.map((r) => r.distance);
    const lo = Math.round(Math.min(...dists)),
      hi = Math.round(Math.max(...dists));
    const spread = hi - lo;
    const div = this.diversity();
    const r = this.rand;
    const report = "/api/calibration/report.json";
    if (n < 3 || both < 3) {
      return {
        ok: false,
        grade: "failed",
        headline: "Not yet: too few views with both lines on the margin",
        verdict: `Only ${both} of ${n} views had both laser lines on the white margin; the lines need at least 3. Your views are kept: add views where both lines cross the paper around the squares.`,
        metrics: [{ label: "Views with both lines", value: `${both} of ${n}`, ok: false, help: "Lines on the black-and-white squares are biased, so only the white margin counts." }],
        advice: [{ text: "Add views with both laser lines crossing the white margin.", action: "add_views" }],
        per_view: [],
        sim_truth: null,
        can_save: false,
        report_url: report,
      };
    }
    const rmsV = 0.028 + 0.09 / n + r() * 0.01,
      rmsH = 0.033 + 0.09 / n + r() * 0.01;
    const grade: CalibGrade = spread >= 150 && n >= 5 ? "excellent" : spread >= 90 ? "good" : spread >= 50 ? "usable" : "poor";
    const advice: CalibAdvice[] = [];
    if (div.near === 0) advice.push({ text: "Add a view closer than 220 mm: near and far views pin down the angles of the laser lines.", action: "add_views" });
    if (div.far === 0) advice.push({ text: "Add a view farther than 330 mm.", action: "add_views" });
    if (grade === "poor") advice.push({ text: "All views are at a similar distance: start over with two views near (about 200 mm) and two far (about 420 mm).", action: "start_over" });
    return {
      ok: grade !== "poor",
      grade,
      headline: `${grade === "excellent" ? "Excellent" : grade === "good" ? "Good" : grade === "usable" ? "Usable" : "Poor"} laser calibration`,
      verdict:
        grade === "poor"
          ? `The views span only ${spread} mm of distance, so the angles of the laser lines are uncertain. Laser points far from that range would be off.`
          : `${CALIB_VERDICT.lasersGood} Their points fit the board within ${Math.max(rmsV, rmsH).toFixed(3)} mm over ${n} views from ${lo} to ${hi} mm.`,
      metrics: [
        { label: "Vertical laser line fit", value: `${rmsV.toFixed(3)} mm typical (want < 0.1 mm)`, ok: rmsV < 0.1, help: "How far the vertical line's points are from where the calibration puts them, typically." },
        { label: "Horizontal laser line fit", value: `${rmsH.toFixed(3)} mm typical (want < 0.1 mm)`, ok: rmsH < 0.1, help: "How far the horizontal line's points are from where the calibration puts them, typically." },
        { label: "Views", value: `${n} (aim for two near, two far and one between)`, ok: n >= 5 ? true : null, help: "Each view adds two line segments on the margin." },
        { label: "Distance spread", value: `${lo}–${hi} mm (want 150 mm or more)`, ok: spread >= 150 ? true : spread >= 90 ? null : false, help: "Views near and far pin down the angle of each laser line." },
        { label: "Both lines on the margin", value: `${both} of ${n} views`, ok: both === n ? true : null, help: "Views where a line missed the margin only help the other line." },
      ],
      advice,
      per_view: this.recs.map((rec) => ({ index: rec.view.index, error_px: r2(0.18 + r() * 0.2), bad: false })),
      sim_truth: this.sim()
        ? [
            { label: "Vertical line", value: `${(0.02 + r() * 0.04).toFixed(2)}° and ${(0.01 + r() * 0.03).toFixed(2)} mm from the truth`, ok: true, help: "The calibrated line against the virtual laser's true line." },
            { label: "Horizontal line", value: `${(0.02 + r() * 0.05).toFixed(2)}° and ${(0.01 + r() * 0.03).toFixed(2)} mm from the truth`, ok: true, help: "The calibrated line against the virtual laser's true line." },
          ]
        : null,
      can_save: true,
      report_url: report,
    };
  }

  private imuResult(): Omit<CalibResult, "kind"> {
    const im = this.imu;
    const { still, min } = this.imuTimes();
    const rot = Math.max(0, im.elapsed - still);
    const seen = im.frames ? Math.round((100 * im.seen) / im.frames) : 0;
    const r = this.rand;
    const report = "/api/calibration/report.json";
    if (rot < Math.min(8, min)) {
      return {
        ok: false,
        grade: "failed",
        headline: "Not yet: too little rotation",
        verdict: `Only ${Math.round(rot)} s of rotation were recorded: the motion sensor's mounting needs at least ${min} s. Record again and keep rotating until the timer passes ${min} s.`,
        metrics: [{ label: "Rotation recorded", value: `${Math.round(rot)} s (want ${min}–60 s)`, ok: false, help: "Rotation about all three axes is what the fit uses." }],
        advice: [{ text: "Record again: hold still for 2 s, then rotate slowly about all three axes.", action: "start_over" }],
        per_view: [],
        sim_truth: null,
        can_save: false,
        report_url: report,
      };
    }
    const grade: CalibGrade = seen < 60 ? "poor" : rot >= min && seen >= 90 ? "excellent" : rot >= min && seen >= 80 ? "good" : "usable";
    const residual = 0.12 + (100 - seen) / 300 + r() * 0.05;
    const advice: CalibAdvice[] = [];
    if (seen < 80) advice.push({ text: "Keep the board in view while rotating: smaller, slower turns. Then record again.", action: "start_over" });
    return {
      ok: grade !== "poor",
      grade,
      headline: `${grade === "excellent" ? "Excellent" : grade === "good" ? "Good" : grade === "usable" ? "Usable" : "Poor"} motion sensor calibration`,
      verdict:
        grade === "poor"
          ? `The board was in view in only ${seen} % of the frames, so the motion sensor's mounting is uncertain.`
          : `${Math.round(rot)} s of rotation with the board in view ${seen} % of the time. ${CALIB_VERDICT.imuGood}`,
      metrics: [
        { label: "Reading at rest", value: `${(0.18 + r() * 0.08).toFixed(2)} °/s`, ok: true, help: "What the motion sensor reads while it is still, taken off every sample." },
        { label: "Motion sensor mounting", value: `${residual.toFixed(2)}° (want < 0.5°)`, ok: residual < 0.5, help: "How well the motion sensor's turns match the camera's. It tells tracking how the motion sensor sits in the scanner." },
        { label: "Clock offset", value: `+${(3.6 + r() * 1.4).toFixed(1)} ms`, ok: null, help: "The delay between the camera's clock and the motion sensor's clock." },
        { label: "Rotation recorded", value: `${Math.round(rot)} s (want ${min}–60 s)`, ok: rot >= min, help: "Rotation about all three axes is what the fit uses." },
        { label: "Board seen", value: `${seen} % of frames (want > 80 %)`, ok: seen >= 80, help: "The app compares the motion sensor with the board's movement, so the board must stay in view." },
      ],
      advice,
      per_view: [],
      sim_truth: this.sim()
        ? [
            { label: "Motion sensor mounting vs truth", value: `${(0.06 + r() * 0.1).toFixed(2)}° from the truth`, ok: true, help: "Against the virtual scanner's true motion sensor mounting." },
            { label: "Clock offset", value: `${(0.1 + r() * 0.4).toFixed(1)} ms from the truth`, ok: true, help: "Against the simulated timestamp delay." },
          ]
        : null,
      can_save: true,
      report_url: report,
    };
  }

  private checkResult(): Omit<CalibResult, "kind"> {
    const n = this.recs.length;
    const r = this.rand;
    const drift = this.setup.launch?.state === "drift";
    const dv = drift ? 1.31 + r() * 0.1 : 0.13 + r() * 0.08;
    const lasers = this.setup.state().calibration.lasers.length > 0;
    const dl = drift ? 0.31 : 0.035 + r() * 0.02;
    const ok = dv < 0.6;
    const grade: CalibGrade = dv < 0.3 ? "excellent" : dv < 0.6 ? "good" : "poor";
    if (ok && lasers && this.host.nolines) {
      // the cameras passed, no laser point was measured: neither a pass nor a failure (the server's third outcome)
      return {
        ok: null,
        grade: "usable",
        headline: CHECK_HEADLINE_LASERS_NOT_CHECKED,
        verdict: `The cameras passed the check: left and right match in height to ${dv.toFixed(2)} px. The lasers were not checked: no laser line was seen on the board's white margin.`,
        metrics: [
          { label: "Left/right height mismatch", value: `${dv.toFixed(2)} px (want < 0.3 px)`, ok: true, help: "The same board corner must sit at the same height in the left and the right picture." },
          { label: "Lasers", value: "not checked", ok: null, help: "No laser line was seen on the board's white margin." },
          { label: "Views", value: `${n} (aim for 3–5)`, ok: n >= 3 ? true : null, help: "Views at different distances make the check more reliable." },
        ],
        advice: [{ text: CHECK_ADVICE_LASERS_NOT_CHECKED, action: "add_views" }],
        per_view: this.recs.map((rec) => ({ index: rec.view.index, error_px: r2(dv * (0.8 + r() * 0.4)), bad: false })),
        sim_truth: null,
        can_save: false,
        report_url: "/api/calibration/report.json",
      };
    }
    return {
      ok,
      grade,
      headline: ok ? CHECK_STATE.ok : CHECK_HEADLINE_FAILED,
      verdict: ok
        ? `The check passed: left and right match in height to ${dv.toFixed(2)} px${lasers ? ` and the laser points lie within ${dl.toFixed(2)} mm of their lines` : ""}. Nothing to do: scan away.`
        : `The left and right pictures no longer line up (${dv.toFixed(2)} px apart in height; under 0.3 px is wanted): calibrate the cameras again (step 4). The lasers and the motion sensor are kept when they still fit.`,
      metrics: [
        { label: "Left/right height mismatch", value: `${dv.toFixed(2)} px (want < 0.3 px)`, ok, help: "The same board corner must sit at the same height in the left and the right picture." },
        { label: "How well the corners fit", value: `${(0.22 + r() * 0.08 + (drift ? 0.5 : 0)).toFixed(2)} px`, ok: !drift, help: "How well the saved lens model explains the board corners in these views." },
        lasers
          ? { label: "Laser lines", value: `${dl.toFixed(2)} mm from the board (want < 0.2 mm)`, ok: dl < 0.2, help: "How far the laser points on the margin are from where the saved calibration puts them." }
          : { label: "Laser lines", value: "not calibrated", ok: null, help: "Run the Lasers step to check them too." },
        { label: "Views", value: `${n} (aim for 3–5)`, ok: n >= 3 ? true : null, help: "Views at different distances make the check more reliable." },
      ],
      advice: ok ? [] : [{ text: "Recalibrate the cameras (step 4): they may have moved.", action: "recalibrate_stereo" }],
      per_view: this.recs.map((rec) => ({ index: rec.view.index, error_px: r2(dv * (0.8 + r() * 0.4)), bad: false })),
      sim_truth: null,
      can_save: false,
      report_url: "/api/calibration/report.json",
    };
  }
}
