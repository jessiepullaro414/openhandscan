/**
 * The record-and-move calibration's result, the pure part: which buttons there are and what they name, what "Save
 * anyway" warns of, and a row per part. The engine says what a Save writes (`saves`); nothing is worked out again here.
 *
 * Plain TypeScript (no React, no icons) so `npm test` can check it.
 */
import type { CalibGrade, CalibResult, CalibSession, SweepPart } from "../api/types";

const ORDER: SweepPart[] = ["cameras", "lasers", "imu"];
const NAME: Record<SweepPart, string> = { cameras: "cameras", lasers: "lasers", imu: "motion sensor" };
const TITLE: Record<SweepPart, string> = { cameras: "Cameras", lasers: "Lasers", imu: "Motion sensor" };
export const PART_WORD: Record<CalibGrade, string> = { excellent: "Excellent", good: "Good", usable: "Usable", poor: "Poor", failed: "Not worked out" };

const sorted = (parts: readonly SweepPart[]) => ORDER.filter((p) => parts.includes(p));
/** "the cameras, lasers and motion sensor". */
export function partList(parts: readonly SweepPart[]): string {
  const names = sorted(parts).map((p) => NAME[p]);
  return `the ${names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}` : names[0]}`;
}
const partsOf = (r: CalibResult): SweepPart[] => ORDER.filter((p) => r.parts?.[p]);

export type ResultButtons = {
  /** The plain Save's label, or null when nothing can be saved as it is. */
  save: string | null;
  /** "Save anyway" would write more than Save. */
  anyway: boolean;
  /** "Record again" is the thing to do. */
  recordFirst: boolean;
};

export function resultButtons(r: CalibResult): ResultButtons {
  const now = r.saves?.now ?? [];
  const more = (r.saves?.anyway ?? []).some((p) => !now.includes(p));
  // the engine's verdict says "Press Record again, it adds to what is there"
  const adds = !!r.next && !r.next.anew && !r.next.redo.length && !!r.missing?.length && r.missing[0].what !== "again";
  const all = partsOf(r).every((p) => now.includes(p));
  return { save: now.length ? (all ? "Save" : `Save ${partList(now)}`) : null, anyway: more, recordFirst: !now.length || adds };
}

/** The verdict card's grade: the engine's is that of the worst part, so a result of which something good can be saved is
 * shown as "usable", without the word: each row has its own. */
export function cardLook(r: CalibResult): { grade: CalibGrade; badge: boolean } {
  return r.ok !== true && r.saves?.now.length ? { grade: "usable", badge: false } : { grade: r.grade, badge: true };
}

const verb = (parts: readonly SweepPart[]) => (parts.length === 1 && parts[0] === "imu" ? "is" : "are");

/** What "Save anyway" does, for its question: what is written, how good it is, and which older part goes for it. */
export function saveAnywayText(r: CalibResult): string {
  const anyway = r.saves?.anyway ?? [];
  const out = [`It saves ${partList(anyway)}.`];
  const weak = (["usable", "poor"] as const).map((g) => ({ g, of: sorted(anyway).filter((p) => r.parts?.[p]?.grade === g) })).filter((w) => w.of.length);
  if (weak.length) {
    const said = weak.map((w) => `${partList(w.of)} ${verb(w.of)} only ${w.g}`).join(" and ");
    out.push(`${said.charAt(0).toUpperCase()}${said.slice(1)}, so scans may come out worse.`);
  }
  const gone = sorted(anyway).filter((p) => !(r.saves?.now ?? []).includes(p) && r.saves?.kept.includes(p));
  if (gone.length)
    out.push(`${verb(gone) === "is" ? "It takes" : "They take"} the place of your older calibration of ${partList(gone)}, which Save would keep.`);
  return out.join(" ");
}

export type PartRow = { part: SweepPart; name: string; grade: CalibGrade; word: string; ok: boolean; /** null: the word says it. */ text: string | null; worse: boolean };
/** A row per part, always in the same order. */
export function partRows(r: CalibResult): PartRow[] {
  return partsOf(r).map((part) => {
    const p = r.parts![part]!;
    const word = PART_WORD[p.grade];
    return { part, name: TITLE[part], grade: p.grade, word, ok: p.ok, text: p.text.replace(/\.$/, "") === word ? null : p.text, worse: !!r.worse?.includes(part) };
  });
}

/** The engine's sentences that the headline, the verdict and the rows have not said yet. */
export function spareText(r: CalibResult): { compared: string | null; missing: string[] } {
  const said = [r.verdict, ...Object.values(r.parts ?? {}).map((p) => p.text)].join(" ");
  return {
    compared: r.compared && !said.includes(r.compared) ? r.compared : null,
    missing: [...new Set((r.missing ?? []).map((m) => m.text))].filter((t) => !said.includes(t)),
  };
}

/** After Save. */
export const savedTitle = (parts: readonly SweepPart[] | undefined): string => (parts?.length ? `Saved: ${partList(parts)}` : "Saved");

/** Close asks first: the result there could still be saved. */
export function closeAsks(s: CalibSession | null | undefined): boolean {
  const r = s?.state === "result" ? s.result : null;
  return !!r && (r.can_save || !!r.saves?.now.length);
}
