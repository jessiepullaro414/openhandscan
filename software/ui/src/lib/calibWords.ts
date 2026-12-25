/**
 * The calibration result's words that the UI and the demo share (UX_PLAN U10, U40, U41, U48).
 * A grade says how well the board was measured, never how accurate a scan will be (the roadmap's
 * rule): the verdict sentences below are what the server says too.
 *
 * Plain TypeScript (no React, no icons) so `npm test` can check it.
 */
import type { CalibAdviceAction, CalibGrade, CalibKind, CalibResult } from "../api/types";

export const CALIB_VERDICT = {
  /** Stereo, graded excellent. */
  stereoExcellent: "This calibration is as good as the board allows.",
  /** Stereo, graded good. */
  stereoGood: "Good: no step needs redoing.",
  /** Lasers, the two standard lines, graded good or better. */
  lasersGood: "Both laser lines are calibrated well.",
  /** Lasers, any other set. */
  lasersGoodAny: (n: number) => `All ${n} laser lines are calibrated well.`,
  /** IMU, graded usable or better. */
  imuGood: "The motion sensor keeps tracking steady on fast sweeps and plain surfaces.",
  /** The Process page's laser stage. */
  laserStage: "The lines are measured on their own, so they correct the surface.",
};

const GRADE_WORD: Record<CalibGrade, string> = {
  excellent: "Excellent",
  good: "Good",
  usable: "Usable",
  poor: "Poor",
  failed: "Not yet",
};

/** The calibration check's state, as the status says it everywhere else (U48). */
export const CHECK_STATE = { ok: "Calibration valid", drifted: "Drifted", lasersNotChecked: "Lasers not checked" };
/** The headline and the advice of a check whose cameras passed while no laser point was measured (the server's words). */
export const CHECK_HEADLINE_LASERS_NOT_CHECKED = "Cameras fine, lasers not checked";
export const CHECK_ADVICE_LASERS_NOT_CHECKED =
  "Turn the lasers on, hold the board so each laser line crosses the white margin around the pattern, and run the check again.";
/** The setup's check step when the last check could not look at the lasers (the server's words, `ohs/server/setup.py`). */
export const checkStepLasersNotChecked = (agoText: string): string =>
  `The cameras were fine at the last check (${agoText}), but the lasers were not checked: turn the lasers on, hold the board so each laser line crosses the white margin around the pattern, and run the check again`;
/** The button that runs the check again. */
export const CHECK_AGAIN_LABEL = "Run the check again";
/** The headline of a calibration check that did not pass (the server's words, `ohs/server/calib_results.py`). */
export const CHECK_HEADLINE_FAILED = "The calibration needs attention";

/**
 * The badge above a result's headline, or null when the headline already says it (U41:
 * "Excellent" over "Excellent stereo calibration" said it twice).
 */
export function resultBadge(grade: CalibGrade, kind: CalibResult["kind"], ok: boolean | null, headline: string): string | null {
  // a check's ok is true (passed), false (drifted) or null (the cameras passed, the lasers were not checked); a check
  // that passed as "usable" found a height mismatch Make mesh corrects (the server's `rows_mended_px`): its grade
  const word =
    kind === "check"
      ? ok === null
        ? CHECK_STATE.lasersNotChecked
        : ok
          ? grade === "usable"
            ? GRADE_WORD.usable
            : CHECK_STATE.ok
          : CHECK_STATE.drifted
      : GRADE_WORD[grade];
  return headline.trim().toLowerCase().includes(word.toLowerCase()) ? null : word;
}

/** What the empty advice list says, or null when the verdict already said it (U41). */
export function emptyAdviceText(kind: CalibKind, saved: boolean, verdict: string): string | null {
  if (kind === "check") return /nothing to do/i.test(verdict) ? null : "Nothing to do: scan away.";
  return saved ? "Nothing to improve." : "Nothing to improve. Save it.";
}

/**
 * The advice button on a check's result. The server's "add more views" (null-ok check: turn the lasers on and
 * check again) means running the check again, the one thing the page offers for a check; elsewhere it is unchanged.
 */
export function adviceButton(kind: CalibKind, action: CalibAdviceAction, sessionState: string | undefined): { action: CalibAdviceAction; label: string | null } {
  if (kind === "check" && action === "add_views" && sessionState === "result") return { action: "start_over", label: CHECK_AGAIN_LABEL };
  return { action, label: null };
}

/** What a check's ok says: passed, failed, or (null) the cameras passed and the lasers were not checked. */
export function checkOutcome(ok: boolean | null): "passed" | "failed" | "lasers_not_checked" {
  return ok === null ? "lasers_not_checked" : ok ? "passed" : "failed";
}
