/** The pages that get the camera's pictures (`npm test`): a page left out waits for its picture for ever. */
import { meshShown, previewsShown } from "./previewPages.ts";

let checks = 0;
function check(ok: boolean, what: string): void {
  checks++;
  if (!ok) throw new Error(`previewPages.test: ${what}`);
}
for (const h of ["#/scan", "#/scan?project=a", "#/setup/stereo", "#/setup/lasers", "#/setup/imu", "#/setup/check", "#/setup/focus", "#/setup/sweep", "#/setup/sweep/"]) check(previewsShown(h), `${h}: the pictures`);
for (const h of ["", "#/", "#/setup", "#/setup/print", "#/setup/sweeper", "#/device", "#/projects/a/scans/b"]) check(!previewsShown(h), `${h}: none`);
check(meshShown("#/scan") && !meshShown("#/setup/sweep"), "the live mesh: the Scan page only");
console.log(`previewPages.test: ${checks} checks passed`);
