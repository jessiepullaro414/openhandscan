/**
 * Typed REST client for the ohs backend (software/docs/APP_API.md).
 *
 * All requests go through one swappable `fetch`: the real one, or the in-browser mock
 * backend (`?mock=1`), which answers with real `Response` objects, so every code path is
 * the same in both modes. Errors become `ApiError` carrying the API's `detail` and `hint`.
 */
import type {
  AlignAllRequest,
  AlignRequest,
  CadBoundary,
  CadFile,
  CadSummary,
  CalibSessionKind,
  CalibSession,
  CameraSettingsBody,
  CaptureReply,
  ProcessSettingsBody,
  LaserSettingsBody,
  CheckResult,
  CheckWhy,
  Comparison,
  ComparisonAlignAnswer,
  ComparisonAlignRequest,
  ComparisonState,
  ImportUnit,
  RefDeviation,
  RefDeviationInfo,
  ReferenceList,
  ReferenceModel,
  ToleranceAnswer,
  ConnectBody,
  DeviceState,
  Deviation,
  DeviationInfo,
  DevicesProbe,
  EditBody,
  Emitters,
  FeatureFaces,
  FeatureOutline,
  FeatureSet,
  FitRequest,
  FitResult,
  Health,
  KeptFeature,
  KeptFit,
  KeptMeasurement,
  KeptRelation,
  NewFeature,
  MoveChoice,
  NewMeasurement,
  NewNominal,
  NominalAnswer,
  NewRelation,
  NewFrame,
  PairRelation,
  PartFrameView,
  RefitResult,
  KeptSection,
  KeptSections,
  NewSection,
  SectionAnswer,
  SectionFile,
  SectionFitAsk,
  SectionPlaneDef,
  SectionRequest,
  SectionRowAnswer,
  SectionRowRequest,
  FlushAnswer,
  FlushRequest,
  KeptSeam,
  KeptSeams,
  NewSeam,
  ReportFile,
  ReportRequest,
  HoleOutline,
  Job,
  KeepMode,
  LaserInfo,
  LaserMap,
  MergeRequest,
  NewRecipeBody,
  NewPresetBody,
  Preset,
  ScanPreset,
  ScanPresetBody,
  OpenFolderReply,
  Paper,
  Printables,
  PrintCheck,
  ProcessQuality,
  ProcessState,
  Project,
  ProjectDiskUse,
  TrashEmptied,
  TrashItem,
  TrashList,
  TrashRestored,
  ProjectKeepPlan,
  ProjectKeepResult,
  ProjectSummary,
  Recipe,
  RecipeScope,
  SaveReply,
  Scan,
  ScanKeepPlan,
  ScanKeepResult,
  SessionState,
  Settings,
  SetupState,
  PassCompare,
  PassView,
  StartBody,
  TablePreview,
  TrajectoryView, WallOffer, WallReading, WallRequest, HoleImagesOffer, HoleImagesReading, HoleImagesRequest,
  LightAnswer,
  LightenBody,
  StressBody,
  StressCheckView,
  StressFace,
  StressMap,
  StressMaterialList,
  StressPickBody,
  StressQuantity } from "./types";
import { processBody } from "../lib/autoMesh.ts";

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

let fetchImpl: FetchLike = (input, init) => fetch(input, init);

/** Route every API request through `f` (used by the mock backend). */
export function setFetch(f: FetchLike): void {
  fetchImpl = f;
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly hint: string | null;
  readonly path: string;
  /** The answer's other fields beside detail and hint (UX_PLAN R21: a rename's `suggestion`). */
  readonly extra: Record<string, unknown>;

  constructor(status: number, detail: string, hint: string | null, path: string, extra: Record<string, unknown> = {}) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.hint = hint;
    this.path = path;
    this.extra = extra;
  }

  /** The engine could not be reached at all (not running, or the dev proxy has no target). */
  get unreachable(): boolean {
    return this.status === 0 || this.status === 502 || this.status === 503 || this.status === 504;
  }
}

export const UNREACHABLE_HINT = "Start the engine with `ohs app` (it listens on 127.0.0.1:8765), or open the demo with ?mock=1.";

function detailText(detail: unknown): string | null {
  if (typeof detail === "string") return detail;
  // FastAPI validation errors: [{loc: [...], msg: "...", type: "..."}]
  if (Array.isArray(detail)) {
    const parts = detail
      .map((d) => {
        if (d && typeof d === "object" && "msg" in d) {
          const loc = Array.isArray((d as { loc?: unknown }).loc)
            ? ((d as { loc: unknown[] }).loc.filter((x) => x !== "body").join(".") as string)
            : "";
          return loc ? `${loc}: ${String((d as { msg: unknown }).msg)}` : String((d as { msg: unknown }).msg);
        }
        return null;
      })
      .filter(Boolean);
    return parts.length ? parts.join("; ") : null;
  }
  return null;
}

async function toApiError(res: Response, path: string): Promise<ApiError> {
  let detail: string | null = null;
  let hint: string | null = null;
  let extra: Record<string, unknown> = {};
  const text = await res.text().catch(() => "");
  if (text) {
    try {
      const body = JSON.parse(text) as { detail?: unknown; hint?: unknown };
      detail = detailText(body.detail);
      hint = typeof body.hint === "string" ? body.hint : null;
      if (body && typeof body === "object" && !Array.isArray(body)) {
        const { detail: _d, hint: _h, ...rest } = body as Record<string, unknown>;
        extra = rest;
      }
    } catch {
      /* not JSON: a proxy or server error page */
    }
  }
  if (!detail) {
    if (res.status >= 502 && res.status <= 504 && !text) {
      // The Vite dev proxy answers 502 with an empty body when the engine is not running (a gateway's 503 / 504 too).
      return new ApiError(502, "Can't reach the OpenHandScan engine", UNREACHABLE_HINT, path);
    }
    if (res.status >= 500 && !text) {
      // the engine itself answered: it was reached, and failed on this request (ENGINE_PLAN SR7)
      return new ApiError(res.status, `The engine failed on this request (status ${res.status}).`, null, path, extra);
    }
    detail = `${res.status} ${res.statusText || "error"} (${path})`;
  }
  return new ApiError(res.status, detail, hint, path, extra);
}

export type RawResponse<T> = { status: number; data: T };

/** The query of `GET .../nominal`: "?value=radius&with_bias=true", or "" for the defaults. */
export function nominalQuery(value?: "diameter" | "radius", withBias = false): string {
  const q = [value ? `value=${value}` : "", withBias ? "with_bias=true" : ""].filter(Boolean);
  return q.length ? `?${q.join("&")}` : "";
}

/** A section's plane as the downloads' query: "kind=fit&fit=f-1&offset_mm=2", points as "x,y,z" (three points: nine
 * numbers). The engine reads the same names as in a body. */
export function sectionQuery(def: SectionPlaneDef): string {
  const q = new URLSearchParams({ kind: def.kind });
  if (def.kind === "fit") {
    q.set("fit", def.fit);
    if (def.offset_mm) q.set("offset_mm", String(def.offset_mm));
  } else if (def.kind === "frame") {
    q.set("axis", def.axis);
    q.set("value_mm", String(def.value_mm));
  } else if (def.kind === "point_normal") {
    q.set("point", def.point.join(","));
    q.set("normal", def.normal.join(","));
  } else q.set("points", def.points.flat().join(","));
  return q.toString();
}

/** Lines and arcs asked for in a query (FEATURE_PLAN X2): "fitted=true", with "&tolerance_mm=0.2" when one is given;
 * "" when not asked (the query is then today's). */
export function fitQuery(fit?: SectionFitAsk | null): string {
  if (!fit) return "";
  return fit.tolerance_mm === null ? "fitted=true" : `fitted=true&tolerance_mm=${fit.tolerance_mm}`;
}

/** A row of sections' download query: the plane, the spacing, the first and last distance when given, and the fit. */
export function sectionRowQuery(req: SectionRowRequest): string {
  const q = new URLSearchParams(sectionQuery(req));
  q.set("spacing_mm", String(req.spacing_mm));
  if (req.first_mm !== undefined) q.set("first_mm", String(req.first_mm));
  if (req.last_mm !== undefined) q.set("last_mm", String(req.last_mm));
  const f = req.fitted ? fitQuery({ tolerance_mm: req.tolerance_mm ?? null }) : "";
  return f ? `${q.toString()}&${f}` : q.toString();
}

const withQuery = (url: string, q: string) => (q ? `${url}${url.includes("?") ? "&" : "?"}${q}` : url);

async function send<T>(method: string, path: string, body?: unknown): Promise<RawResponse<T>> {
  let res: Response;
  try {
    res = await fetchImpl(path, {
      method,
      headers: body === undefined ? { Accept: "application/json" } : { "Content-Type": "application/json", Accept: "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "Can't reach the OpenHandScan engine", UNREACHABLE_HINT, path);
  }
  if (!res.ok) throw await toApiError(res, path);
  if (res.status === 204) return { status: 204, data: undefined as T };
  const text = await res.text();
  if (!text) return { status: res.status, data: undefined as T };
  try {
    return { status: res.status, data: JSON.parse(text) as T };
  } catch {
    throw new ApiError(res.status, `The engine sent an unreadable reply to ${path}`, "Check the engine log.", path);
  }
}

const get = async <T>(path: string) => (await send<T>("GET", path)).data;
const post = async <T>(path: string, body?: unknown) => (await send<T>("POST", path, body ?? {})).data;
const patch = async <T>(path: string, body: unknown) => (await send<T>("PATCH", path, body)).data;
const put = async <T>(path: string, body: unknown) => (await send<T>("PUT", path, body)).data;
const del = async (path: string) => {
  await send<void>("DELETE", path);
};
const delJson = async <T>(path: string) => (await send<T>("DELETE", path)).data;

/** The same requests for API modules kept in their own file (`api/assist.ts`). */
export const request = { get, post, delJson };

/**
 * A per-vertex map of the current mesh, served as two files: `{base}.json` (its statistics, with the
 * mesh `version` and the number of `vertices`) and `{base}.bin` (one float32 per vertex). They are read
 * one after the other: when the array does not fit the statistics (another length, or the
 * `X-OHS-Mesh-Version` header differs from their version) the mesh changed in between, and both are
 * read once more; a second mismatch is a 409. `what` names the map in that error ("deviation").
 */
async function vertexMap<I extends { version: number; vertices: number }>(base: string, what: string, signal?: AbortSignal): Promise<{ info: I; values: Float32Array }> {
  for (let attempt = 0; ; attempt++) {
    const info = await get<I>(`${base}.json`);
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    let res: Response;
    try {
      res = await fetchImpl(`${base}.bin`, { signal });
    } catch (e) {
      if ((e as { name?: string }).name === "AbortError") throw e;
      throw new ApiError(0, "Can't reach the OpenHandScan engine", UNREACHABLE_HINT, `${base}.bin`);
    }
    if (!res.ok) throw await toApiError(res, `${base}.bin`);
    const buf = await res.arrayBuffer();
    const version = Number(res.headers.get("X-OHS-Mesh-Version") ?? NaN);
    if (buf.byteLength === info.vertices * 4 && version === info.version) return { info, values: new Float32Array(buf) };
    if (attempt >= 1) throw new ApiError(409, `The mesh changed while its ${what} was being read`, "Try again in a moment.", `${base}.bin`);
  }
}

const enc = encodeURIComponent;
const scanPath = (pid: string, sid: string) => `/api/projects/${enc(pid)}/scans/${enc(sid)}`;

/** Result of `POST /api/device/connect`: 200 with the device, or 202 with the job building the demo. */
export type ConnectResult = { kind: "connected"; device: DeviceState } | { kind: "job"; job: Job };

export type ProgressFn = (loaded: number, total: number | null) => void;

export const api = {
  health: () => get<Health>("/api/health"),

  device: () => get<DeviceState>("/api/device"),
  connect: async (body: ConnectBody): Promise<ConnectResult> => {
    const r = await send<DeviceState | { job: Job }>("POST", "/api/device/connect", body);
    if (r.status === 202 || (r.data && typeof r.data === "object" && "job" in r.data)) {
      return { kind: "job", job: (r.data as { job: Job }).job };
    }
    return { kind: "connected", device: r.data as DeviceState };
  },
  disconnect: () => post<DeviceState>("/api/device/disconnect"),
  setEmitters: (e: Partial<Emitters>) => post<DeviceState>("/api/device/emitters", e),

  projects: () => get<ProjectSummary[]>("/api/projects"),
  createProject: (name: string) => post<Project>("/api/projects", { name }),
  project: (pid: string) => get<Project>(`/api/projects/${enc(pid)}`),
  renameProject: (pid: string, name: string) => patch<Project>(`/api/projects/${enc(pid)}`, { name }),
  deleteProject: (pid: string) => del(`/api/projects/${enc(pid)}`),
  /** U7, U50: rename a scan (its id and folder stay). */
  renameScan: (pid: string, sid: string, name: string) => patch<Scan>(scanPath(pid, sid), { name }),
  /** U7: the scan's folder moves to the trash; `dependentsOk` once the user saw what depends on it. */
  trashScan: (pid: string, sid: string, dependentsOk = false) =>
    delJson<{ item: TrashItem }>(`${scanPath(pid, sid)}${dependentsOk ? "?dependents_ok=true" : ""}`),
  /** U39, U12, U34: open one of the app's own folders (by what it is, never a path). */
  openFolder: (what: "settings" | "logs" | "project", projectId?: string) =>
    post<{ opened: boolean; what: string }>("/api/open-folder", { what, ...(projectId ? { project_id: projectId } : {}) }),
  /** U34: the app's log as a text file, for a bug report. */
  logFileUrl: "/api/log/file",
  /** U7: the trash (deleted projects and scans), restore, and deleting for good the items the page listed. */
  trash: () => get<TrashList>("/api/trash"),
  restoreFromTrash: (id: string) => post<TrashRestored>(`/api/trash/${enc(id)}/restore`),
  emptyTrash: (items: string[]) => post<TrashEmptied>("/api/trash/empty", { confirm: true, items }),
  /** R1: what the project's folder takes on disk (walks the folder: ask after the page has painted). */
  projectDisk: (pid: string) => get<ProjectDiskUse>(`/api/projects/${enc(pid)}/disk`),
  /** R2: what moving a scan (or every scan of a project) to a lighter mode would free; changes nothing. */
  /** R3: `thin` (with "engineering") also removes the frames Standard quality skips. */
  keepPlan: (pid: string, sid: string, mode: KeepMode, thin = false) =>
    get<ScanKeepPlan>(`${scanPath(pid, sid)}/keep?mode=${mode}${thin ? "&thin=true" : ""}`),
  keep: (pid: string, sid: string, mode: KeepMode, confirm = false, thin = false) =>
    post<ScanKeepResult>(`${scanPath(pid, sid)}/keep`, thin ? { mode, confirm, thin } : { mode, confirm }),
  projectKeepPlan: (pid: string, mode: KeepMode, thin = false) =>
    get<ProjectKeepPlan>(`/api/projects/${enc(pid)}/keep?mode=${mode}${thin ? "&thin=true" : ""}`),
  projectKeep: (pid: string, mode: KeepMode, confirm = false, thin = false) =>
    post<ProjectKeepResult>(`/api/projects/${enc(pid)}/keep`, thin ? { mode, confirm, thin } : { mode, confirm }),

  session: () => get<SessionState>("/api/scan"),
  startScan: (body: StartBody) => post<SessionState>("/api/scan/start", body),
  pauseScan: () => post<SessionState>("/api/scan/pause"),
  resumeScan: () => post<SessionState>("/api/scan/resume"),
  rewindScan: (seconds: number) => post<SessionState>("/api/scan/rewind", { seconds }),
  stopScan: () => post<{ scan: Scan }>("/api/scan/stop"),

  /** `quality` undefined: the scan's preset's on the engine, else Standard. `fineWalls` (ENGINE_PLAN X5 step 2): the scan's choice of "Make only the thin walls finer", stored for later Make
   * mesh; left out, the stored choice stays. */
  processScan: (pid: string, sid: string, quality: ProcessQuality | undefined, fineWalls?: boolean) =>
    post<Job>(`/api/projects/${enc(pid)}/scans/${enc(sid)}/process`, processBody(quality, fineWalls)),

  jobs: () => get<Job[]>("/api/jobs"),
  job: (jid: string) => get<Job>(`/api/jobs/${enc(jid)}`),
  cancelJob: (jid: string) => post<Job>(`/api/jobs/${enc(jid)}/cancel`),

  settings: () => get<Settings>("/api/settings"),

  // ---------------------------------------------------------------- M2: setup
  setup: () => get<SetupState>("/api/setup"),
  dismissSetup: (dismissed: boolean) => post<SetupState>("/api/setup/dismiss", { dismissed }),
  /** Job (kind `selftest`); while it runs, `job.message` is the instruction for the user. */
  runSelftest: () => post<Job>("/api/setup/selftest"),
  devices: () => get<DevicesProbe>("/api/setup/devices"),
  /** Written to the config file; takes effect on the next connect. */
  setCamera: (body: CameraSettingsBody) => post<Settings>("/api/settings/camera", body),
  /** Written to the config file; the next Make mesh uses it. */
  setProcess: (body: ProcessSettingsBody) => post<Settings>("/api/settings/process", body),
  /** The build's line lasers, their wiring and brightness, written to the config file (422 for a bad laser set;
   * 409 during a calibration, and during a scan unless only the brightness changes). */
  setLasers: (body: LaserSettingsBody) => post<Settings>("/api/settings/lasers", body),
  printables: () => get<Printables>("/api/setup/printables"),
  /** Job (kind `printables`, result `Printables`). A paper change is saved to `board.paper`. */
  generatePrintables: (paper?: Paper) => post<Job>("/api/setup/printables", paper ? { paper } : {}),
  printableUrl: (name: string) => `/api/setup/printables/files/${enc(name)}`,
  openPrintables: () => post<OpenFolderReply>("/api/setup/printables/open"),
  printCheck: (measured_mm: number, apply?: boolean) =>
    post<PrintCheck>("/api/setup/print-check", apply ? { measured_mm, apply: true } : { measured_mm }),

  // ---------------------------------------------------------------- M2: calibration session
  calibration: () => get<CalibSession>("/api/calibration"),
  calibStart: (kind: CalibSessionKind) => post<CalibSession>("/api/calibration/start", { kind }),
  /** 409 with the plain reason when the current view can't be used. */
  calibCapture: () => post<CaptureReply>("/api/calibration/capture"),
  calibDeleteView: (index: number) => delJson<CalibSession>(`/api/calibration/views/${enc(String(index))}`),
  calibAuto: (enabled: boolean) => post<CalibSession>("/api/calibration/auto", { enabled }),
  calibImuStart: () => post<CalibSession>("/api/calibration/imu/start"),
  calibImuStop: () => post<CalibSession>("/api/calibration/imu/stop"),
  /** Job (kind `calibrate`): the session goes to `solving`, then `result`. */
  calibSolve: () => post<Job>("/api/calibration/solve"),
  calibContinue: () => post<CalibSession>("/api/calibration/continue"),
  /** `force` is needed when `result.ok` is false; 409 for `check` and `failed` results. */
  calibSave: (force?: boolean) => post<SaveReply>("/api/calibration/save", force ? { force: true } : {}),
  calibCancel: () => post<CalibSession>("/api/calibration/cancel"),
  /** Laser focusing: light this laser alone. */
  calibFocusLaser: (name: string) => post<CalibSession>("/api/calibration/focus/laser", { name }),
  /** Laser focusing: this laser is done, the next one is lit; after the last one the step ends ("finished"). */
  calibFocusNext: () => post<CalibSession>("/api/calibration/focus/next"),
  /** Record and move: start a recording, or another one that adds to those there. */
  calibSweepRecord: () => post<CalibSession>("/api/calibration/sweep/record"),
  /** Record and move: the recording is over; it is worked out, or was too short. */
  calibSweepStop: () => post<CalibSession>("/api/calibration/sweep/stop"),
  calibThumbUrl: (index: number) => `/api/calibration/views/${enc(String(index))}/thumb.jpg`,
  calibReportUrl: () => "/api/calibration/report.json",

  // ---------------------------------------------------------------- M3: processing studio
  /** `ProcessState` of a scan: its stages, base mesh, edits and current mesh. */
  processState: (pid: string, sid: string) => get<ProcessState>(`${scanPath(pid, sid)}/process`),
  /** Job (kind `process_track`): tracking and fusion again, at this quality. */
  processTrack: (pid: string, sid: string, quality: ProcessQuality) => post<Job>(`${scanPath(pid, sid)}/process/track`, { quality }),
  /** Job (kind `process_straighten`): loop closure, then a fuse at the corrected poses. */
  processStraighten: (pid: string, sid: string) => post<Job>(`${scanPath(pid, sid)}/process/straighten`, {}),
  /** Job (kind `process_spacetime`): measure the base mesh against the recording's frames (a trial build). */
  processSpacetime: (pid: string, sid: string) => post<Job>(`${scanPath(pid, sid)}/process/spacetime`, {}),
  /** Job (kind `process_refine`): pull the base mesh onto the scan's laser points. */
  processRefine: (pid: string, sid: string) => post<Job>(`${scanPath(pid, sid)}/process/refine`, {}),
  /** Job (kind `process_fuse`): the mesh again from the current poses at this voxel size. */
  processFuse: (pid: string, sid: string, voxel_mm: number) => post<Job>(`${scanPath(pid, sid)}/process/fuse`, { voxel_mm }),
  /** Job (kind `mesh_edit`). Redo steps after the cursor are dropped first. */
  processEdit: (pid: string, sid: string, body: EditBody) => post<Job>(`${scanPath(pid, sid)}/process/edits`, body),
  processUndo: (pid: string, sid: string) => post<ProcessState>(`${scanPath(pid, sid)}/process/undo`),
  processRedo: (pid: string, sid: string) => post<ProcessState>(`${scanPath(pid, sid)}/process/redo`),
  /** ENGINE_PLAN X5: put the thin-parts hint away for this scan (it stays away, also after Make mesh again). */
  dismissThinParts: (pid: string, sid: string) => post<ProcessState>(`${scanPath(pid, sid)}/process/hints/thin-parts/dismiss`),
  /** UX_PLAN R23: the mesh an edit was applied to (`before`) or made (`after`), at any later time (binary PLY). */
  editStepUrl: (pid: string, sid: string, editId: string, which: "before" | "after") => `${scanPath(pid, sid)}/process/edits/${enc(editId)}/${which}.ply`,
  processRecipe: (pid: string, sid: string, recipe_id: string, scope: RecipeScope) =>
    post<Job>(`${scanPath(pid, sid)}/process/recipe`, { recipe_id, scope }),
  processHoles: (pid: string, sid: string) => get<HoleOutline[]>(`${scanPath(pid, sid)}/process/holes.json`),
  /**
   * The faces "Remove the table" would remove from the current mesh (`version`: the one the page
   * shows; 409 when it changed), and what the engine found. Nothing changes; a 422 is the
   * engine's refusal in its own words.
   */
  processTablePreview: (pid: string, sid: string, body: { margin_mm?: number; version?: number; keep?: number[][] }) =>
    post<TablePreview>(`${scanPath(pid, sid)}/process/remove-table/preview`, body),
  processTrajectory: (pid: string, sid: string) => get<TrajectoryView>(`${scanPath(pid, sid)}/process/trajectory.json`),

  // ---------------------------------------------------------------- M5: the deviation map
  /**
   * How far each vertex of the current mesh has moved from the base mesh: the statistics (deviation.json)
   * and one float32 per vertex of mesh.ply (deviation.bin, NaN = new surface). 409 before there is a mesh.
   * The two files are read one after the other: when the array does not fit the statistics (another
   * length, or the `X-OHS-Mesh-Version` header differs from their version) the mesh changed in between,
   * and both are read once more; a second mismatch is a 409. Made once per mesh version, so the first
   * request can take a few seconds on a big mesh.
   */
  deviation: (pid: string, sid: string, signal?: AbortSignal): Promise<Deviation> =>
    vertexMap<DeviationInfo>(`${scanPath(pid, sid)}/process/deviation`, "deviation", signal),

  // ---------------------------------------------------------------- M5: where the lasers and the mesh disagree
  /**
   * How far the scan's laser points lie from the current mesh: the statistics (lasers.json) and one
   * float32 per vertex of mesh.ply (lasers.bin: + = the lasers see the surface further out than the mesh,
   * NaN = no laser point came near). 409 before there is a mesh. `available` false: the scan has no laser
   * points, and every value is NaN. Read like the deviation (the same check that both files are of one
   * mesh version). Made once per mesh version, in about a second.
   */
  lasers: (pid: string, sid: string, signal?: AbortSignal): Promise<LaserMap> =>
    vertexMap<LaserInfo>(`${scanPath(pid, sid)}/process/lasers`, "laser comparison", signal),

  // ---------------------------------------------------------------- M5: fitted shapes
  /** A plane, cylinder or hole where the user clicked the current mesh (read-only, quick). 409 before
   * there is a mesh, and when `version` is given and the mesh changed since (reload it, click again); 422
   * for a face outside the mesh or when no such shape is there (the detail says why, the hint what to
   * try). `faces` stays base64: decode it once with `decodeFaces` (lib/fits.ts). */
  fit: (pid: string, sid: string, body: FitRequest) => post<FitResult>(`${scanPath(pid, sid)}/fit`, body),
  /** ENGINE_PLAN X16: whether the wall-thickness reading is offered for this scan, and why not. */
  wallOffer: (pid: string, sid: string) => get<WallOffer>(`${scanPath(pid, sid)}/wall`),
  /** A thin wall's thickness read from the scan's camera frames at a click: "at most" (one-sided), the mesh's own
   * reading beside it. Takes a few seconds (the matcher runs again on the frames that see the wall). 409 when the
   * mesh changed since the click; 422 with the reason in words (not offered, no wall seen from both sides here, one
   * side not seen, too few frames, the sides not parallel, too thick for this reading). */
  wall: (pid: string, sid: string, body: WallRequest) => post<WallReading>(`${scanPath(pid, sid)}/wall`, body),
  /** ENGINE_PLAN X15 step 2: whether the hole reading from the camera images is offered for this scan, and why not. */
  holeImagesOffer: (pid: string, sid: string) => get<HoleImagesOffer>(`${scanPath(pid, sid)}/hole-images`),
  /** The Hole tool's second answer: the diameter of the hole's entrance rim read from the scan's camera images at a
   * click on the face beside it. Takes 5 to 15 s. 409 when the mesh changed since the click; 422 when not offered,
   * or refused in the engine's words (the detail; the hint says what to do; no diameter). */
  holeImages: (pid: string, sid: string, body: HoleImagesRequest) => post<HoleImagesReading>(`${scanPath(pid, sid)}/hole-images`, body),

  // ---------------------------------------------------------------- kept features (fits, measurements, relations)
  /** The scan's kept set; each fit and measurement made on another mesh version is marked `stale`. */
  features: (pid: string, sid: string) => get<FeatureSet>(`${scanPath(pid, sid)}/features`),
  /** Fit as `fit` does and keep it with the scan (the same 409 / 422 answers). */
  keepFit: (pid: string, sid: string, body: NewFeature) => post<KeptFit>(`${scanPath(pid, sid)}/features`, body),
  keepMeasurement: (pid: string, sid: string, body: NewMeasurement) => post<KeptMeasurement>(`${scanPath(pid, sid)}/features/measurements`, body),
  /** 422 unless `a` and `b` are two different kept fits. */
  keepRelation: (pid: string, sid: string, body: NewRelation) => post<KeptRelation>(`${scanPath(pid, sid)}/features/relations`, body),
  /** A new name for a fit, measurement or relation (1 to 80 characters). */
  renameFeature: (pid: string, sid: string, id: string, name: string) =>
    patch<KeptFeature | KeptMeasurement | KeptRelation>(`${scanPath(pid, sid)}/features/${enc(id)}`, { name }),
  /** A fit takes its relations with it. */
  deleteFeature: (pid: string, sid: string, id: string) => del(`${scanPath(pid, sid)}/features/${enc(id)}`),
  /** A kept fit's region, valid on the mesh version it says. */
  featureFaces: (pid: string, sid: string, id: string) => get<FeatureFaces>(`${scanPath(pid, sid)}/features/${enc(id)}/faces`),
  /** A kept fit's whole outline (a plane's loops, a hole's long edge), valid on the mesh version it says; 404 for a
   * cylinder and for a fit kept before outlines were measured. */
  featureOutline: (pid: string, sid: string, id: string) => get<FeatureOutline>(`${scanPath(pid, sid)}/features/${enc(id)}/outline`),
  /** How two kept fits relate, worked out by the engine (as a kept relation shows it), without keeping it. */
  relateFeatures: (pid: string, sid: string, a: string, b: string) =>
    get<PairRelation>(`${scanPath(pid, sid)}/features/relate?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`),
  /** Fit the stale fits again on the current mesh, from their saved clicks; those that can't be stay marked. Fits kept
   * before their extent was measured are fitted again too (on their own mesh, from their own click). */
  refitFeatures: (pid: string, sid: string, ids?: string[]) => post<RefitResult>(`${scanPath(pid, sid)}/features/refit`, ids ? { ids } : {}),
  /** Build the part's frame from three kept fits and keep it (replaces one kept before). 422 with the engine's
   * words when the fits can't make a frame (the detail says why), 409 for a fit made on an earlier mesh. */
  buildFrame: (pid: string, sid: string, body: NewFrame) => post<PartFrameView>(`${scanPath(pid, sid)}/features/frame`, body),
  /** Forget the part's frame. */
  removeFrame: (pid: string, sid: string) => del(`${scanPath(pid, sid)}/features/frame`),
  /** URL of the current mesh turned into the part's frame (`mesh.ply` or `mesh.stl`); 404 without a frame. */
  frameMeshUrl: (pid: string, sid: string, name: "mesh.ply" | "mesh.stl") => `${scanPath(pid, sid)}/features/frame/${name}`,
  /** What the kept fits' CAD files would hold (counts, frame, the writer's notes, warnings, sizes); read-only. With
   * no kept fits `reason` says so. */
  cadSummary: (pid: string, sid: string, boundary: CadBoundary = "rectangle", measuredOnly = false) =>
    get<CadSummary>(`${scanPath(pid, sid)}/features/cad?boundary=${boundary}${measuredOnly ? "&measured_only=true" : ""}`),
  /** URL of the kept fits as a STEP file or a FreeCAD macro (in the part's frame when there is one); 409 with no kept
   * fits. Approved nominal sizes are used unless `measuredOnly`. */
  cadFileUrl: (pid: string, sid: string, name: CadFile, boundary: CadBoundary = "rectangle", measuredOnly = false) =>
    `${scanPath(pid, sid)}/features/cad/${name}?boundary=${boundary}${measuredOnly ? "&measured_only=true" : ""}`,
  /** What is offered as a nominal value for a kept fit (its diameter, or `value` "radius") or relation (each of its
   * values), with its approvals; a plane has no offers. `withBias`: also the values only a known bias allows (each
   * marked so); without it those are left out (each offer's `bias_only` names them). */
  nominal: (pid: string, sid: string, id: string, value?: "diameter" | "radius", withBias = false) =>
    get<NominalAnswer>(`${scanPath(pid, sid)}/features/${enc(id)}/nominal${nominalQuery(value, withBias)}`),
  /** Approve a nominal value: the one offered (`source` "suggested", 422 when it isn't offered now) or one typed
   * ("entered", 422 when it makes no sense for that value). Replaces an approval of the same value. `with_bias` is
   * kept as the approval's rule; a relation's `move` can be chosen with it. */
  approveNominal: (pid: string, sid: string, id: string, body: NewNominal) => post<NominalAnswer>(`${scanPath(pid, sid)}/features/${enc(id)}/nominal`, body),
  /** Which of a kept relation's two fits moves to suit its approved values in the CAD export ("listed": none, the
   * default). Returns the relation as `GET .../features` shows it. */
  setRelationMove: (pid: string, sid: string, id: string, move: MoveChoice) => put<KeptRelation>(`${scanPath(pid, sid)}/features/${enc(id)}/move`, { move }),
  /** Forget an approval (404 when there is none). */
  removeNominal: (pid: string, sid: string, id: string, value: string) => del(`${scanPath(pid, sid)}/features/${enc(id)}/nominal/${enc(value)}`),

  // ---------------------------------------------------------------- sections (FEATURE_PLAN I1)
  /** The current mesh cut by a plane (APP_API.md "Sections"). The viewer asks `compact` (2D points to the micrometre,
   * at most `max_points`, 20,000 by default). 409 before there is a mesh, 422 for a plane that isn't one, 404 for an
   * unknown fit. */
  section: (pid: string, sid: string, body: SectionRequest) => post<SectionAnswer>(`${scanPath(pid, sid)}/section`, body),
  /** URL of a cut's DXF or SVG (1:1, mm), the plane in the query. */
  sectionFileUrl: (pid: string, sid: string, def: SectionPlaneDef, name: SectionFile, fit?: SectionFitAsk | null) =>
    withQuery(`${scanPath(pid, sid)}/section/${name}?${sectionQuery(def)}`, fitQuery(fit)),
  /** A row of sections (FEATURE_PLAN X2): numbers per cut, the planes that miss the part; with `fitted`, the counts. */
  sectionRow: (pid: string, sid: string, body: SectionRowRequest) => post<SectionRowAnswer>(`${scanPath(pid, sid)}/section-row`, body),
  /** URL of a row of sections as one DXF (each cut at its own height). */
  sectionRowFileUrl: (pid: string, sid: string, req: SectionRowRequest) => `${scanPath(pid, sid)}/section-row.dxf?${sectionRowQuery(req)}`,
  /** The kept sections, each with `mesh_changed`. */
  sections: (pid: string, sid: string) => get<KeptSections>(`${scanPath(pid, sid)}/sections`),
  /** Keep a section (its plane as numbers, the current mesh version). */
  keepSection: (pid: string, sid: string, body: NewSection) => post<KeptSection>(`${scanPath(pid, sid)}/sections`, body),
  /** A kept section cut again on the current mesh (compact), with `kept` (and a warning when the mesh has changed). */
  keptSection: (pid: string, sid: string, id: string, fit?: SectionFitAsk | null) => get<SectionAnswer>(withQuery(`${scanPath(pid, sid)}/sections/${enc(id)}?compact=true`, fitQuery(fit))),
  /** Rename a kept section, and/or mark it as cut on the current mesh (`recut`). */
  updateSection: (pid: string, sid: string, id: string, body: { name?: string; recut?: boolean }) => patch<KeptSection>(`${scanPath(pid, sid)}/sections/${enc(id)}`, body),
  deleteSection: (pid: string, sid: string, id: string) => del(`${scanPath(pid, sid)}/sections/${enc(id)}`),
  /** URL of a kept section's DXF or SVG, cut on the current mesh. */
  keptSectionFileUrl: (pid: string, sid: string, id: string, name: SectionFile, fit?: SectionFitAsk | null) => withQuery(`${scanPath(pid, sid)}/sections/${enc(id)}/${name}`, fitQuery(fit)),

  // ---------------------------------------------------------------- flush along a seam (FEATURE_PLAN I4)
  /** The flush along the seam between the panels of two clicks, on the current mesh (APP_API.md "Flush along a seam"). */
  flush: (pid: string, sid: string, body: FlushRequest) => post<FlushAnswer>(`${scanPath(pid, sid)}/flush`, body),
  /** URL of the stations as CSV for two clicks. */
  flushStationsUrl: (pid: string, sid: string, body: FlushRequest) =>
    `${scanPath(pid, sid)}/flush/stations.csv?a=${enc(body.a.join(","))}&b=${enc(body.b.join(","))}`,
  /** The kept seams, each with `mesh_changed`. */
  seams: (pid: string, sid: string) => get<KeptSeams>(`${scanPath(pid, sid)}/seams`),
  /** Keep a seam (its two clicks, the current mesh version). */
  keepSeam: (pid: string, sid: string, body: NewSeam) => post<KeptSeam>(`${scanPath(pid, sid)}/seams`, body),
  /** A kept seam measured again on the current mesh, with `kept` (and a warning when the mesh has changed). */
  keptSeam: (pid: string, sid: string, id: string) => get<FlushAnswer>(`${scanPath(pid, sid)}/seams/${enc(id)}`),
  /** Rename a kept seam, and/or mark it as measured on the current mesh. */
  updateSeam: (pid: string, sid: string, id: string, body: { name?: string; mark_current?: boolean }) => patch<KeptSeam>(`${scanPath(pid, sid)}/seams/${enc(id)}`, body),
  deleteSeam: (pid: string, sid: string, id: string) => del(`${scanPath(pid, sid)}/seams/${enc(id)}`),
  /** URL of a kept seam's stations as CSV, measured on the current mesh. */
  keptSeamStationsUrl: (pid: string, sid: string, id: string) => `${scanPath(pid, sid)}/seams/${enc(id)}/stations.csv`,

  // ---------------------------------------------------------------- the report (FEATURE_PLAN I3)
  /** The scan's report as a file made on request (APP_API.md "The report"): the HTML page, or the kept features as
   * CSV or JSON. A POST (it carries the pictures), so the file comes back here and the caller saves it. */
  async reportFile(pid: string, sid: string, name: ReportFile, body: ReportRequest): Promise<{ blob: Blob; filename: string }> {
    const path = `${scanPath(pid, sid)}/report/${name}`;
    let res: Response;
    try {
      res = await fetchImpl(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    } catch {
      throw new ApiError(0, "Can't reach the OpenHandScan engine", UNREACHABLE_HINT, path);
    }
    if (!res.ok) throw await toApiError(res, path);
    const cd = res.headers.get("content-disposition") ?? "";
    const m = /filename="([^"]+)"/.exec(cd);
    return { blob: await res.blob(), filename: m ? m[1] : name };
  },

  // ---------------------------------------------------------------- a reference model and the comparison with it (FEATURE_PLAN I2)
  /** The project's reference models, oldest first. */
  references: (pid: string) => get<ReferenceList>(`/api/projects/${enc(pid)}/references`),
  /**
   * Add a reference to the project: the file's bytes are the request body and its name goes in the query (its
   * extension says the format; only its last part is kept). 422 for another format (in the engine's words: a STEP
   * file must be exported as STL first), an empty or broken file; 413 above the size limit. Reading a large file takes
   * some seconds.
   */
  uploadReference: async (pid: string, file: Blob, name: string): Promise<ReferenceModel> => {
    const path = `/api/projects/${enc(pid)}/references?name=${enc(name)}`;
    let res: Response;
    try {
      res = await fetchImpl(path, { method: "POST", headers: { "Content-Type": "application/octet-stream", Accept: "application/json" }, body: file });
    } catch {
      throw new ApiError(0, "Can't reach the OpenHandScan engine", UNREACHABLE_HINT, path);
    }
    if (!res.ok) throw await toApiError(res, path);
    return (await res.json()) as ReferenceModel;
  },
  /**
   * Import a scan made by another scanner (PLY, OBJ or STL) into the project, sent as a reference model is: the file's
   * bytes as the body, its name and unit in the query. Answers the new scan (processed, `imported` set). 422 for another
   * format, an empty or broken file, or one without geometry; 413 above the size limit. A point cloud takes some seconds.
   */
  importScan: async (pid: string, file: Blob, name: string, unit: ImportUnit): Promise<Scan> => {
    const path = `/api/projects/${enc(pid)}/scans/import?name=${enc(name)}&unit=${enc(unit)}`;
    let res: Response;
    try {
      res = await fetchImpl(path, { method: "POST", headers: { "Content-Type": "application/octet-stream", Accept: "application/json" }, body: file });
    } catch {
      throw new ApiError(0, "Can't reach the OpenHandScan engine", UNREACHABLE_HINT, path);
    }
    if (!res.ok) throw await toApiError(res, path);
    return (await res.json()) as Scan;
  },
  renameReference: (pid: string, rid: string, name: string) => patch<ReferenceModel>(`/api/projects/${enc(pid)}/references/${enc(rid)}`, { name }),
  /** Also removes the comparisons of the project's scans that use it. */
  deleteReference: (pid: string, rid: string) => del(`/api/projects/${enc(pid)}/references/${enc(rid)}`),
  /** URL of the reference's display copy (binary PLY, in its own numbers; decimated when large). */
  referenceMeshUrl: (pid: string, rid: string) => `/api/projects/${enc(pid)}/references/${enc(rid)}/mesh.ply`,
  /** The scan's kept comparison (null when it has none) and the current mesh version. */
  comparison: (pid: string, sid: string) => get<ComparisonState>(`${scanPath(pid, sid)}/comparison`),
  /** Compare the scan with a reference of its project (replaces a kept comparison). The answer carries the units
   * finding: a "pending" one waits for `comparisonUnits`. 409 before there is a mesh. */
  startComparison: (pid: string, sid: string, reference_id: string, tolerance_mm?: number) =>
    post<Comparison>(`${scanPath(pid, sid)}/comparison`, tolerance_mm === undefined ? { reference_id } : { reference_id, tolerance_mm }),
  /** Apply the units factor (the finding's, or `factor`) or keep the reference's numbers as mm. Drops a kept alignment. */
  comparisonUnits: (pid: string, sid: string, action: "apply" | "keep", factor?: number) =>
    post<Comparison>(`${scanPath(pid, sid)}/comparison/units`, factor === undefined ? { action } : { action, factor }),
  /** Align the scan with the reference: a best fit (from the shapes, or from picked points refined) is a job of kind
   * "reference_align" (result `ReferenceAlignResult`); on the datums, or from points as they are, the answer comes at
   * once. 409 while the units wait, and for a part frame that is out of date; 422 without a frame, for bad pairs. */
  alignComparison: (pid: string, sid: string, body: ComparisonAlignRequest) => post<ComparisonAlignAnswer>(`${scanPath(pid, sid)}/comparison/align`, body),
  /**
   * The deviation of the current mesh from the reference at the kept pose: the numbers (deviation.json) and, per vertex
   * of mesh.ply, a float32 (mm, + outside the reference, NaN where not compared) then a state byte (deviation.bin). Read
   * like the edits' deviation map: both files are checked to be of one mesh version, else read once more (a second
   * mismatch is a 409). 409 before it is aligned.
   */
  comparisonDeviation: async (pid: string, sid: string, signal?: AbortSignal): Promise<RefDeviation> => {
    const base = `${scanPath(pid, sid)}/comparison/deviation`;
    for (let attempt = 0; ; attempt++) {
      const info = await get<RefDeviationInfo>(`${base}.json`);
      if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
      let res: Response;
      try {
        res = await fetchImpl(`${base}.bin`, { signal });
      } catch (e) {
        if ((e as { name?: string }).name === "AbortError") throw e;
        throw new ApiError(0, "Can't reach the OpenHandScan engine", UNREACHABLE_HINT, `${base}.bin`);
      }
      if (!res.ok) throw await toApiError(res, `${base}.bin`);
      const buf = await res.arrayBuffer();
      const version = Number(res.headers.get("X-OHS-Mesh-Version") ?? NaN);
      const n = info.vertices;
      if (buf.byteLength === n * 5 && version === info.version) return { info, values: new Float32Array(buf, 0, n), states: new Uint8Array(buf, n * 4, n) };
      if (attempt >= 1) throw new ApiError(409, "The mesh changed while its comparison was being read", "Try again in a moment.", `${base}.bin`);
    }
  },
  /** The answer at a tolerance (kept with the comparison): shares by area, the areas outside it. Fast once the deviation is made. */
  comparisonTolerance: (pid: string, sid: string, tolerance_mm: number) => post<ToleranceAnswer>(`${scanPath(pid, sid)}/comparison/tolerance`, { tolerance_mm }),
  /** Forget the comparison (404 when there is none). */
  removeComparison: (pid: string, sid: string) => del(`${scanPath(pid, sid)}/comparison`),

  // ---------------------------------------------------------------- FEATURE_PLAN X5b: the stress check and lighter parts
  /** The printed materials and their typical values (always answered, whether the setting is on or not). */
  stressMaterials: () => get<StressMaterialList>("/api/stress/materials"),
  /** The face a picked point grows to: its triangles of mesh.ply and its area. 409 when the setting is off. */
  stressFace: (pid: string, sid: string, body: StressPickBody) => post<StressFace>(`${scanPath(pid, sid)}/stress/face`, body),
  /** Job (kind "stress_check", result `StressCheckResult`) on the current mesh. 422 in words for a bad body, 409 when the
   * setting is off; a mesh that is not closed fails the job in words. Nothing of the scan changes. */
  startStress: (pid: string, sid: string, body: StressBody) => post<Job>(`${scanPath(pid, sid)}/stress`, body),
  /** The last check (kept in the engine's memory with the mesh version it ran on); 404 before one. */
  stressCheck: (pid: string, sid: string) => get<StressCheckView>(`${scanPath(pid, sid)}/stress`),
  /**
   * One colour map of the last check: a float32 per vertex of mesh.ply, with the mesh version it was made on (the
   * `X-OHS-Mesh-Version` header). 409 when the mesh changed since the check. The caller checks the vertex count.
   */
  stressMap: async (pid: string, sid: string, which: StressQuantity, signal?: AbortSignal): Promise<StressMap> => {
    const url = `${scanPath(pid, sid)}/stress/${which}.bin`;
    let res: Response;
    try {
      res = await fetchImpl(url, { signal });
    } catch (e) {
      if ((e as { name?: string }).name === "AbortError") throw e;
      throw new ApiError(0, "Can't reach the OpenHandScan engine", UNREACHABLE_HINT, url);
    }
    if (!res.ok) throw await toApiError(res, url);
    const buf = await res.arrayBuffer();
    const version = Number(res.headers.get("X-OHS-Mesh-Version") ?? NaN);
    if (buf.byteLength % 4 !== 0 || !Number.isFinite(version)) throw new ApiError(500, "The engine sent an unreadable stress map", "Run the stress check again.", url);
    return { version, values: new Float32Array(buf) };
  },
  /** Job (kind "stress_lighten", result `LightAnswer`): a solid skin and a lattice inside, written as a new STL file
   * beside the scan. 409 when the mesh changed since the check, 404 before a check. */
  startLighten: (pid: string, sid: string, body: LightenBody) => post<Job>(`${scanPath(pid, sid)}/stress/lighten`, body),
  /** The last lighter part's answer; 404 before one. */
  lighter: (pid: string, sid: string) => get<LightAnswer>(`${scanPath(pid, sid)}/stress/lighter`),
  /** The lighter part's file (binary STL). */
  lighterUrl: (pid: string, sid: string) => `${scanPath(pid, sid)}/stress/lighter.stl`,

  // ---------------------------------------------------------------- M5: areas that need another pass
  /** Which parts of the current mesh miss a tolerance (above 0, at most 100 mm): the share of the surface
   * that meets it and the areas that don't, largest first (read-only, about half a second on 2M triangles).
   * 409 before there is a mesh, 422 for a bad tolerance. `has_sigma` false: the mesh has no confidence
   * values, so there is nothing to check against. Each area's `faces` stays base64: decode the ones that
   * are shown with `decodeFaces` (lib/fits.ts). */
  check: (pid: string, sid: string, tolerance_mm: number) => post<CheckResult>(`${scanPath(pid, sid)}/check`, { tolerance_mm }),
  /** FEATURE_PLAN N1: why each area of that answer is weak, the pose to scan it from (or why there is none) and a
   * plan of up to 3 poses, for the same tolerance and mesh version (409 when the version changed). A few seconds
   * the first time on a mesh version, then kept; ask after `check`, so the areas show first. */
  /** N2: a second pass: its link, its steps after Stop, and before and after once merged. */
  pass: (pid: string, sid: string) => get<PassView>(`${scanPath(pid, sid)}/pass`),
  passRun: (pid: string, sid: string) => post<PassView>(`${scanPath(pid, sid)}/pass/run`),
  passCompare: (pid: string, sid: string, tolerance_mm?: number) =>
    post<PassCompare>(`${scanPath(pid, sid)}/pass/compare`, tolerance_mm === undefined ? {} : { tolerance_mm }),
  checkWhy: (pid: string, sid: string, tolerance_mm: number, version: number | null) =>
    post<CheckWhy>(`${scanPath(pid, sid)}/check/why`, version === null ? { tolerance_mm } : { tolerance_mm, version }),

  // ---------------------------------------------------------------- M4: align two scans and merge them
  /** Job (kind `align`, result `AlignResult`): the source scan aligned to the target scan, from their meshes.
   * Writes nothing; "not accepted" is an answer (the job ends `done`), not an error. 404 unknown project or
   * scan; 409 the same scan twice, a scan that is busy or has no mesh yet; 422 fewer than three pairs, or
   * pairs in one line or on one spot. */
  alignScans: (pid: string, body: AlignRequest) => post<Job>(`/api/projects/${enc(pid)}/align`, body),
  /** Job (kind `align_all`, result `AlignAllResult`, M4 second slice): 2 to 8 scans placed in the first one's
   * frame. Writes nothing; "not all placed" is an answer (the job ends `done`). 422 for fewer than two or
   * more than eight scans, or picked points that name a scan not in the list, are fewer than three pairs or
   * lie in one line; 409 for a scan listed twice, and as for two scans. */
  alignAllScans: (pid: string, body: AlignAllRequest) => post<Job>(`/api/projects/${enc(pid)}/align_all`, body),
  /** Job (kind `merge`, result `MergeResult`): the recordings fused again into a new scan of the project,
   * either two scans at the pose `T` (`target`, `source`, `T`) or several, each at its own `T` (`scans`).
   * Can be cancelled (nothing is added then). 409 also for a scan without a recording (a merged scan);
   * 422 for a `T` that is not a 4x4 rigid motion, and for both forms or neither. */
  mergeScans: (pid: string, body: MergeRequest) => post<Job>(`/api/projects/${enc(pid)}/merge`, body),

  /** Built-ins first. */
  recipes: () => get<Recipe[]>("/api/recipes"),
  createRecipe: (body: NewRecipeBody) => post<Recipe>("/api/recipes", body),
  /** User recipes only (409 for a built-in). */
  deleteRecipe: (id: string) => del(`/api/recipes/${enc(id)}`),

  // ---------------------------------------------------------------- P2: presets by object type
  /** Built-ins first (General, then "Thin sheet metal and small parts"), then the user's own. */
  presets: () => get<Preset[]>("/api/presets"),
  /** A user's preset; 422 for a value the app does not take, 409 for a built-in's name. */
  createPreset: (body: NewPresetBody) => post<Preset>("/api/presets", body),
  /** User presets only (409 for a built-in). */
  deletePreset: (id: string) => del(`/api/presets/${enc(id)}`),
  /** The scan's preset now (General, with a note, for a scan made before presets or whose preset is gone). */
  scanPreset: (pid: string, sid: string) => get<ScanPreset>(`${scanPath(pid, sid)}/preset`),
  /** Another preset and / or values changed by hand; the next mesh uses them (409 while the scan is busy). */
  setScanPreset: (pid: string, sid: string, body: ScanPresetBody) => put<ScanPreset>(`${scanPath(pid, sid)}/preset`, body),

  /** URL of a result file (`mesh.ply`, `mesh.stl`, `mesh.obj`, `laser_points.ply`, `report.json`). */
  fileUrl: (pid: string, sid: string, name: string) => `${scanPath(pid, sid)}/files/${enc(name)}`,

  /** Is a file there? (HEAD; mock mode answers it too). */
  async exists(url: string): Promise<boolean> {
    try {
      const res = await fetchImpl(url, { method: "HEAD" });
      return res.ok;
    } catch {
      return false;
    }
  },

  /** Download a file into memory, reporting progress when the size is known. */
  async fetchBinary(url: string, onProgress?: ProgressFn, signal?: AbortSignal): Promise<ArrayBuffer> {
    let res: Response;
    try {
      res = await fetchImpl(url, { signal });
    } catch (e) {
      if ((e as { name?: string }).name === "AbortError") throw e;
      throw new ApiError(0, "Can't reach the OpenHandScan engine", UNREACHABLE_HINT, url);
    }
    if (!res.ok) throw await toApiError(res, url);
    const total = Number(res.headers.get("content-length")) || null;
    if (!res.body || !onProgress) {
      const buf = await res.arrayBuffer();
      onProgress?.(buf.byteLength, buf.byteLength);
      return buf;
    }
    const reader = res.body.getReader();
    // With the size known, each chunk goes straight into one buffer of that size, so the file is in
    // memory once. `rest` takes what does not fit: every chunk when the size is unknown, and the
    // surplus when the header gave a smaller size than the body (a compressed transfer).
    let out = total ? new Uint8Array(total) : null;
    const rest: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (out && rest.length === 0 && loaded + value.byteLength <= out.byteLength) out.set(value, loaded);
      else rest.push(value);
      loaded += value.byteLength;
      onProgress(loaded, total);
    }
    if (out && rest.length === 0) return loaded === out.byteLength ? out.buffer : out.buffer.slice(0, loaded);
    let off = loaded;
    for (const c of rest) off -= c.byteLength;
    const head = out ? out.subarray(0, off) : null;
    out = new Uint8Array(loaded);
    if (head) out.set(head);
    for (const c of rest) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out.buffer;
  },

  async fetchJson<T = unknown>(url: string): Promise<T> {
    const r = await send<T>("GET", url);
    return r.data;
  },

  /** Raw access for downloads (mock mode builds a blob from it). */
  rawFetch: (url: string) => fetchImpl(url),
};

/** "the device is busy" → "The device is busy" (the engine writes its messages in lower case). */
export function sentence(s: string): string {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

/** Normalise anything thrown into an ApiError-like shape for toasts. */
export function describeError(err: unknown): { detail: string; hint: string | null } {
  const out = (detail: string, hint: string | null) => ({ detail: sentence(detail), hint: hint ? sentence(hint) : null });
  if (err instanceof ApiError) return out(err.detail, err.hint);
  if (err instanceof Error) return out(err.message, null);
  if (err && typeof err === "object" && typeof (err as { detail?: unknown }).detail === "string") {
    const h = (err as { hint?: unknown }).hint;
    return out((err as { detail: string }).detail, typeof h === "string" ? h : null);
  }
  return out(String(err), null);
}
