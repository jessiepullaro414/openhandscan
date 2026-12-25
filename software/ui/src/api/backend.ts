/**
 * Chooses the backend: the real ohs engine (same origin, `/api`), or the in-browser mock
 * (`?mock=1` in the URL or `VITE_MOCK=1` at build/dev time). The mock module is loaded
 * lazily, so it costs nothing when the real engine is used.
 */
import { setFetch } from "./http";
import { setSocketFactory } from "./socket";

function queryFlag(name: string): string | null {
  const search = new URLSearchParams(location.search);
  if (search.has(name)) return search.get(name);
  const q = location.hash.indexOf("?");
  if (q >= 0) {
    const hp = new URLSearchParams(location.hash.slice(q + 1));
    if (hp.has(name)) return hp.get(name);
  }
  return null;
}

function detectMock(): boolean {
  const flag = queryFlag("mock");
  if (flag !== null) return flag !== "0" && flag !== "false";
  return import.meta.env.VITE_MOCK === "1" || import.meta.env.VITE_MOCK === "true";
}

export const MOCK = detectMock();

/** `lasers`: the line lasers the demo starts with (`?lasers=4`: the 4-laser build; else the two standard ones).
 * `health`: the calibration's status the demo shows (`?health=check|recalibrate|cpu|old|failed`, mock/health.ts; else it follows the demo).
 * `computeOff`: the graphics card turned off (UX_PLAN R20): `?compute=settings` by the app's settings, `?compute=environment`
 * for this run from outside the app (else as `health`: `?health=cpu` is a computer without one). */
export type MockOptions = { empty: boolean; fast: boolean; drift: boolean; nopico: boolean; /** `?nolines=1`: the check measures no laser point (it ends "Cameras fine, lasers not checked") */ nolines?: boolean; lasers: 2 | 4; health: MockHealth; computeOff?: "settings" | "environment" | null; /** `?sweep=…`: how the record-and-move calibration goes (mock/sweep.ts) */ sweep?: MockSweepCase };
export type MockSweepCase = "good" | "laser" | "imu" | "short" | "safety" | "lost" | "notoff";
const SWEEP_CASES: MockSweepCase[] = ["good", "laser", "imu", "short", "safety", "lost", "notoff"];
export type MockHealth = "check" | "recalibrate" | "cpu" | "old" | "failed" | null;
const HEALTH_OPTIONS: MockHealth[] = ["check", "recalibrate", "cpu", "old", "failed"];

let ready: Promise<void> | null = null;

/** Install the mock transport when in mock mode. Call once before any API use. */
export function initBackend(): Promise<void> {
  if (ready) return ready;
  ready = (async () => {
    if (!MOCK) return;
    const { createMockBackend } = await import("./mock/server");
    const backend = createMockBackend({
      empty: queryFlag("empty") === "1",
      fast: queryFlag("fast") === "1",
      drift: queryFlag("drift") === "1",
      nopico: queryFlag("nopico") === "1",
      nolines: queryFlag("nolines") === "1",
      lasers: queryFlag("lasers") === "4" ? 4 : 2,
      sweep: SWEEP_CASES.find((c) => c === queryFlag("sweep")) ?? "good",
      health: HEALTH_OPTIONS.find((h) => h === queryFlag("health")) ?? null,
      computeOff: queryFlag("compute") === "settings" ? "settings" : queryFlag("compute") === "environment" ? "environment" : null,
    });
    setFetch(backend.fetch);
    setSocketFactory(backend.socket);
  })();
  return ready;
}

/** URL that opens the same page in demo (mock) mode. */
export function mockUrl(): string {
  const u = new URL(location.href);
  u.searchParams.set("mock", "1");
  return u.toString();
}
