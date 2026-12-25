/**
 * A saved calibration result's notes (`ResultView`, calwords Part D): since the camera step carries the lasers and the
 * motion sensor over to the new cameras (`ohs/server/calib_carry.py`), most of its notes are good news ("...was
 * carried over to the new camera calibration: it was worked out again..."). A note that needs nothing done is shown as
 * information, without a button; a note that asks for a step again ("Calibrate the lasers again (step 5)", "it may be
 * off by up to about 0.4°: calibrate the motion sensor again", "could not be carried over") keeps the warning and the
 * button to that step. Plain TypeScript, tested over every sentence the engine can make (`calibNotes.test.ts`).
 */
import type { SetupPage } from "./router";

export type NoteNeeds = { tone: "info" | "warn"; page: Extract<SetupPage, "lasers" | "imu"> | null };

/** The note asks for something to be done: a step again, or a part that could not be kept or calibrated. */
const ASKS = [/\b(calibrate|redo)\b[^.]*\bagain\b/i, /may be off/i, /could not be carried over/i, /still missing/i, /could not be calibrated/i, /\bnot calibrated\b/i, /\bis only (usable|poor)\b/i];

/** Whether a note needs something done, and which page its button opens (null: no button). */
export function noteNeeds(note: string): NoteNeeds {
  if (!ASKS.some((re) => re.test(note))) return { tone: "info", page: null };
  if (/\bis only (usable|poor)\b/i.test(note)) return { tone: "warn", page: null }; // record and move, saved anyway: known, nothing asked
  // the step the note asks for again, else the part it names (as before)
  const page = /calibrate the motion sensor again|\(step 6\)/i.test(note) && !/\(steps? 5\b/i.test(note)
    ? "imu"
    : /laser/i.test(note)
      ? "lasers"
      : /imu|motion sensor/i.test(note)
        ? "imu"
        : null;
  return { tone: "warn", page };
}
