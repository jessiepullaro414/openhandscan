/**
 * A saved result's notes (`npm test`, calwords Part D): since the camera step carries the lasers and the motion sensor
 * over (`ohs/server/calib_carry.py`), many of its notes are good news. A note that needs nothing done is shown as
 * information without a button; one that asks for a step again keeps the warning and its button. Every sentence
 * `calib_carry.words` can make is here, made by the engine itself (sample values; the times are local).
 */
import { noteNeeds } from "./calibNotes.ts";

let checks = 0;
function check(ok: boolean, what: string): void {
  checks++;
  if (!ok) throw new Error(`calibNotes.test: ${what}`);
}

// [the note, the page its button opens, or null: information]
const CARRY: [string, "lasers" | "imu" | null][] = [
  // none in settings
  ["The laser calibration could not be carried over: none of its lasers is in the laser settings now. Calibrate the lasers again (step 5).", "lasers"],
  // lasers resolved
  ["The laser calibration was carried over to the new camera calibration: it was worked out again from your laser views of 17 December, 15:15 and came out good (it was excellent).", null],
  // imu resolved
  ["The motion sensor calibration was carried over to the new camera calibration: it was worked out again from your motion sensor recording of 17 December, 15:15 and came out good.", null],
  // imu turned far
  ["The motion sensor calibration was carried over to the new camera calibration: no recording of that step could be used, so it was turned with the new camera calibration. The left camera's calibration changed too, so it may be off by up to about 0.1°: calibrate the motion sensor again when you can (step 6).", "imu"],
  // imu turned far poor
  ["The motion sensor calibration was carried over to the new camera calibration: worked out again from your motion sensor recording of 17 December, 15:15 it came out poor, so it was turned with the new camera calibration. The left camera's calibration changed too, so it may be off by up to about 0.1°: calibrate the motion sensor again when you can (step 6).", "imu"],
  // imu turned same
  ["The motion sensor calibration was carried over to the new camera calibration (from your motion sensor recording of 17 December, 15:15, good): it was turned with the new camera calibration, as the left camera is described as before.", null],
  // imu turned little
  ["The motion sensor calibration was carried over to the new camera calibration: it was turned with the new camera calibration, as the left camera's view moved by about 0.12 mm at 300 mm with the earlier carries.", null],
  // lasers moved same
  ["The laser calibration was carried over to the new camera calibration: no recording of that step could be used, so the laser lines were moved over with the change of the camera calibration; the left camera is described as before, so the laser points stay where they were.", null],
  // lasers moved
  ["The laser calibration was carried over to the new camera calibration: your laser views of 17 December, 15:15 could not be read again, so the laser lines were moved over with the change of the left camera's calibration, which shifts most laser points by up to 0.08 mm.", null],
  // lasers moved earlier
  ["The laser calibration was carried over to the new camera calibration: no recording of that step could be used, so the laser lines were moved over with the change of the left camera's calibration, which shifts most laser points by up to 0.08 mm (0.20 mm with the earlier carries).", null],
  // lasers unmeasured
  ["The laser calibration could not be carried over: no recording of that step could be used, and the left camera's calibration changed, while how far the points of the second vertical laser would move could not be worked out. Calibrate the lasers again (step 5).", "lasers"],
  // lasers too much
  ["The laser calibration could not be carried over: worked out again from your laser views of 17 December, 15:15 it came out poor, and the left camera's calibration changed too much (most laser points would shift by up to 0.50 mm). Calibrate the lasers again (step 5).", "lasers"],
  // lasers moved, left out
  ["The laser calibration was carried over to the new camera calibration: no recording of that step could be used, so the laser lines were moved over with the change of the left camera's calibration, which shifts most laser points by up to 0.08 mm. The second vertical and the second horizontal lasers are no longer in the laser settings, so their old calibration was not kept.", null],
  // lasers too much, left out
  ["The laser calibration could not be carried over: no recording of that step could be used, and the left camera's calibration changed too much (most laser points would shift by up to 0.50 mm). Calibrate the lasers again (step 5). The second vertical laser is no longer in the laser settings, so its old calibration was not kept.", "lasers"],
];
for (const [text, page] of CARRY) {
  const n = noteNeeds(text);
  check(n.tone === (page ? "warn" : "info"), `tone of: ${text}`);
  check(n.page === page, `button of: ${text} (${n.page})`);
}

// the other notes of a save (ohs/server/calibration.py), as before unless they need nothing done
const OTHER: [string, "lasers" | "imu" | null][] = [
  ["The previous calibration is kept as calibration.2026-12-17.json.", null],
  ["The new camera calibration replaces the old one, so the laser calibration and the motion sensor calibration were removed: calibrate them again (steps 5 and 6).", "lasers"],
  ["The new camera calibration replaces the old one, so the motion sensor calibration was removed: calibrate it again (steps 5 and 6).", "imu"],
  ["The vertical laser could not be calibrated from these views: its previous calibration was kept.", "lasers"],
  ["The second horizontal laser could not be calibrated from these views: it is still missing.", "lasers"],
  ["The second vertical laser is no longer in the laser settings, so its old calibration was removed.", null],
  // the demo's (api/mock/setup.ts)
  ["The laser calibration was carried over to the new camera calibration: the recording of that step is no longer kept, so the laser lines were moved over with the change of the left camera's calibration, which shifts the laser points by up to 0.02 mm at 300 mm.", null],
  ["The motion sensor calibration was carried over to the new camera calibration: it was turned with the new camera calibration, which is exact as long as the motion sensor has not moved on the scanner.", null],
];
// record and move (ohs/server/calib_sweep_result.py `_note`)
OTHER.push(
  ["The second vertical laser could not be calibrated from these recordings, so it is missing now.", "lasers"],
  ["The motion sensor is not calibrated yet.", "imu"],
  ["The lasers are not calibrated: the old calibration could not be carried over to the new cameras.", "lasers"],
  ["The new calibration of the lasers is poor, so the older one was kept.", null],
);
for (const text of ["The older calibration of the motion sensor was replaced by the new one, which is only usable.", "The new calibration of the cameras is only poor."]) {
  const n = noteNeeds(text);
  check(n.tone === "warn" && n.page === null, `saved below the bar: a warning, no button: ${text} (${n.tone}, ${n.page})`);
}
for (const [text, page] of OTHER) {
  const n = noteNeeds(text);
  check(n.tone === (page ? "warn" : "info") && n.page === page, `other note: ${text} (${n.tone}, ${n.page})`);
}
console.log(`calibNotes.test: ${checks} checks passed`);
