"""Make mesh's passes hand the mesh model a folder for its waiting bricks (``ProcessParams.brick_dir``; ohs.track.
recon_tsdf, "Bricks on disk"): the projects folder, never the scan or its recording; a file a stopped process left there
is swept before a pass and at the app's start, never one of a running model; no file is left when the job ends."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("open3d")
requests = pytest.importorskip("requests")

from ohs.app.config import Config  # noqa: E402
from ohs.io.recording import RecordingReader  # noqa: E402
from ohs.server.app import create_app  # noqa: E402
from ohs.server.testing import ServerThread  # noqa: E402
from recordings import scan_recording  # noqa: E402

T = 30
PREFIX = ".mesh_bricks."


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("bricks")
    rec = scan_recording(root / "rec", n_frames=10, image_size=(640, 400), seed=3, depth_every=0)
    cfg = Config()
    cfg.paths.calibration = str(root / "no-calibration.json")
    app = create_app(cfg, projects_dir=root / "projects", demo_dir=root / "demo", static_dir=root / "static",
                     data_dir=root / "data", config_path=root / "config.toml")
    with ServerThread(app) as srv:
        st = app.state.studio
        pid = requests.post(srv.url + "/api/projects", json={"name": "Bricks"}, timeout=T).json()["id"]
        scan, rec_dir = st.projects.add_scan(pid, "Sphere", "markerless")
        shutil.copytree(rec, rec_dir)
        n = len(RecordingReader(rec_dir))
        st.projects.update_scan(pid, scan["id"], status="recorded", n_frames=n, duration_s=n / 30.0)
        yield {"url": srv.url, "studio": st, "pid": pid, "sid": scan["id"], "root": Path(st.projects.root),
               "rec_dir": Path(rec_dir)}


def _wait(env, jid, timeout=300.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        j = requests.get(f"{env['url']}/api/jobs/{jid}", timeout=T).json()
        if j["state"] not in ("queued", "running"):
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {jid} did not finish within {timeout:.0f} s")


def test_each_pass_hands_the_projects_folder_on_and_left_overs_are_swept(env, monkeypatch):
    import ohs.app.process as P

    seen: list = []
    real = P.process_recording

    def spy(rec, out, *a, params=None, **k):
        seen.append(getattr(params, "brick_dir", None))
        return real(rec, out, *a, params=params, **k)

    monkeypatch.setattr(P, "process_recording", spy)
    left = env["root"] / f"{PREFIX}999999.0.bin"  # of a process that ended (no such id runs on any system)
    left.write_bytes(b"x")
    url = f"{env['url']}/api/projects/{env['pid']}/scans/{env['sid']}/process"
    j = _wait(env, requests.post(url, json={"quality": "standard"}, timeout=T).json()["id"])
    assert j["state"] == "done", j
    assert seen and all(b == str(env["root"]) for b in seen), seen
    assert env["rec_dir"] not in [Path(b) for b in seen] and not any(Path(b).is_relative_to(env["rec_dir"]) for b in seen)
    assert not left.exists()
    assert list(env["root"].glob(PREFIX + "*")) == []


def test_the_apps_start_sweeps_left_over_brick_files(env):
    left = env["root"] / f"{PREFIX}999999.1.bin"
    left.write_bytes(b"x")
    env["studio"].processing.recover_remakes()
    assert not left.exists()
