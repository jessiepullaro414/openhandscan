"""X4r-11: "Refine with lasers" through the real server: the stage reads the laser points per frame, checks its
correction with the halves of the frames, and says what it held back in the words of
:func:`ohs.server.processing.refine_held_words`."""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("open3d")
requests = pytest.importorskip("requests")

from ohs.app.config import Config  # noqa: E402
from ohs.server.app import create_app  # noqa: E402
from ohs.server.processing import _read_stage_mesh, refine_held_words, refine_points  # noqa: E402
from ohs.server.testing import ServerThread  # noqa: E402
from ohs.track.fusion import LASER_LINES  # noqa: E402
from recordings import scan_recording  # noqa: E402
from test_server_process_studio import add_scan, base_url, get, post, run_job  # noqa: E402


@pytest.mark.slow
def test_refine_with_lasers_checks_by_halves_and_says_so(tmp_path):
    from ohs.mesh import anchor_to_points  # noqa: PLC0415

    rec = scan_recording(tmp_path / "rec", n_frames=24, fps=4.0, image_size=(640, 400), realistic=True, seed=4,
                         depth_every=0)  # 6 s: two blocks of time
    cfg = Config()
    cfg.process.laser_shape = False  # the first step alone; the second has test_mesh_laser_shape.py
    cfg.paths.calibration = str(tmp_path / "no-calibration.json")
    app = create_app(cfg, projects_dir=tmp_path / "projects", demo_dir=tmp_path / "demo", static_dir=tmp_path / "static",
                     data_dir=tmp_path / "data", config_path=tmp_path / "config.toml")
    with ServerThread(app) as srv:
        env = {"srv": srv, "url": srv.url, "root": tmp_path, "studio": app.state.studio, "rec": rec}
        pid, sid = add_scan(env, "Refine", rec)
        b = base_url(env, pid, sid)
        run_job(env, post(b + "/process/track", {"quality": "standard"}), "process_track")
        run_job(env, post(b + "/process/refine", {}), "process_refine")
        st = get(b + "/process").json()["stages"]["refine"]
    sd = tmp_path / "projects" / pid / "scans" / sid / "process"
    P, halves, why = refine_points(sd / "track")
    assert why == "" and halves is not None
    V, F, _, _ = _read_stage_mesh(sd / "track" / "mesh.ply", with_looks=True)
    V2, _, rep = anchor_to_points(V, F, P, halves=halves)
    whole, parts = refine_held_words(rep)
    if st["state"] == "done":
        assert (sd / "refine" / LASER_LINES).is_file()
        assert np.abs(_read_stage_mesh(sd / "refine" / "mesh.ply", with_looks=True)[0] - V2).max() < 1e-4
        assert json.loads((sd / "refine" / "report.json").read_text())["refine"]["held_back"] == rep["held_back"]
        assert st["summary"].endswith("".join("; " + p for p in parts))
        assert ("disagree" in st["summary"]) == bool(parts)  # a held-back clause exactly when the check held some back
    else:
        assert st["summary"] == (whole or st["summary"]) and st["state"] == "skipped"
    assert st["held_back_pct"] == round(100.0 * rep["held_back"]["share"], 1)
