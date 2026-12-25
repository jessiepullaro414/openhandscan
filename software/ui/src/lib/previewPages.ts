/**
 * The pages that show the camera's pictures: only while one of them is open does the engine stream previews
 * (`subscribe.preview`, api/live.ts). A page left out here waits for its picture for ever.
 */

/** The live mesh is for the Scan page only. */
export const meshShown = (hash: string): boolean => /^#\/scan(\?|$)/.test(hash);

/** The Scan page and the wizard's pages with a picture: the capture steps, Focus the lasers, record and move. */
export const previewsShown = (hash: string): boolean => meshShown(hash) || /^#\/setup\/(stereo|lasers|imu|check|focus|sweep)(\?|\/?$)/.test(hash);
