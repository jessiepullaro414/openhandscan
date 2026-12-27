"""A picture that cannot be read ends Make mesh with that error, never with a shorter scan and no word (2026-12-27).

The next frame is asked for while the one before it is tracked (``ProcessParams.depth_ahead``). An error met there was
dropped, and the ended reader then looked like the end of the scan: a mesh of the frames before it, no warning."""
from __future__ import annotations

import pytest

pytest.importorskip("open3d")

from ohs.app.process import ProcessParams, process_recording  # noqa: E402
from ohs.io.recording import RecordingReader  # noqa: E402
from recordings import scan_recording  # noqa: E402


@pytest.mark.parametrize("ahead", [False, True])
@pytest.mark.parametrize("missing", [1, 5, 9])  # the second frame, one in the middle, the last
def test_an_unreadable_picture_fails_the_pass_at_its_frame(tmp_path, ahead, missing):
    rec = scan_recording(tmp_path / "rec", n_frames=10, image_size=(640, 400), realistic=True, seed=4, depth_every=0)
    (rec / "frames" / RecordingReader(rec)._files[missing]).unlink()
    seen = []
    with pytest.raises(OSError):
        process_recording(rec, tmp_path / "out", params=ProcessParams(export=("ply",), depth_ahead=ahead),
                          progress=lambda k, n, res: seen.append(k))
    assert len(seen) == missing  # every frame before it was handled first
