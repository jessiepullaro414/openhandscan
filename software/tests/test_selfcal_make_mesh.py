"""A scan that mends its calibration (FEATURE_PLAN X4s) through Make mesh: the stored file stays, the pass that follows
the camera uses the mended calibration, and so does everything that works at its camera path afterwards."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("open3d")

from recordings import scan_recording  # noqa: E402
from test_calib_selfcal import PX, wrong  # noqa: E402

from ohs.app import process as process_mod  # noqa: E402
from ohs.app.config import Config  # noqa: E402
from ohs.app.pipeline import PipelineParams  # noqa: E402
from ohs.app.process import ProcessParams, process_recording  # noqa: E402
from ohs.calib import health, selfcal  # noqa: E402
from ohs.calib.selfcal import mended_words, scan_calibration  # noqa: E402
from ohs.io.recording import RecordingReader  # noqa: E402
from ohs.server import aligning  # noqa: E402
from ohs.server.processing import ProcessManager  # noqa: E402

PARAMS = ProcessParams(pipeline=PipelineParams(mode="markerless", scale=0.5), stop=6, self_calibrate=True)


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    """A recording whose stored calibration is wrong by 1.2 px of camera angle."""
    r = scan_recording(tmp_path_factory.mktemp("mend") / "rec", n_frames=24, fps=3.0, seed=3, lasers=4, depth_every=0)
    calib = RecordingReader(r).calibration()
    stored = replace(wrong(calib, turn=(0.6 * PX, -1.0 * PX, 0.0)), id="stored-one")
    stored.save(r / "calibration.json")
    return r


@pytest.fixture(scope="module")
def tracked(rec, tmp_path_factory):
    said = []
    out = tmp_path_factory.mktemp("mend-out") / "track"
    rep = process_recording(rec, out, params=PARAMS, prepare=lambda share, text: said.append((share, text)))
    return SimpleNamespace(out=out, rep=rep, said=said)


def test_the_tracked_pass_uses_and_reports_the_mended_calibration(rec, tracked):
    before = (rec / "calibration.json").read_bytes()
    rep = json.loads((tracked.out / "report.json").read_text(encoding="utf-8"))
    b = rep["self_calibration"]
    assert b["used"] is True and b["stored_id"] == "stored-one" and b["seconds"] >= 0
    assert b["line_error_px"]["after"] < 0.5 * b["line_error_px"]["before"]
    assert rep["calibration"] == "recording"  # the readings from the camera frames are offered by this
    assert rep["health"]["calibration"]["id"] == "stored-one"  # the health of the calibration Setup knows
    assert tracked.said and all(0 <= s <= 1 for s, _ in tracked.said)
    cal = scan_calibration(rep, rec)
    stored = RecordingReader(rec).calibration()
    assert cal.id == b["calibration"]["id"] != stored.id
    assert not np.allclose(cal.stereo.R2, stored.stereo.R2, atol=1e-5)
    assert (rec / "calibration.json").read_bytes() == before
    words = mended_words(rep)
    assert words.startswith("The calibration was corrected") and f"{b['line_error_px']['before']:.1f} pixels" in words


def test_the_stored_calibration_is_still_judged(rec, tracked, tmp_path):
    """A scan that corrects its calibration must not make the stored one look right in Setup."""
    plain = process_recording(rec, tmp_path / "plain", params=replace(PARAMS, self_calibrate=False))
    a, b = plain["health"]["row_error"], tracked.rep["health"]["row_error"]
    assert a["median_px"] > 0.3 and abs(a["median_px"] - b["median_px"]) < 0.02
    assert plain["health_status"]["state"] == tracked.rep["health_status"]["state"] == "recalibrate"
    assert health.lines_of_report(plain) and health.lines_of_report(tracked.rep) == []  # its lasers: not judged by it
    # calwords: the status says the stored calibration's mismatch was corrected for this scan; at 0.6 px or more it is
    # still Recalibration required (ohs.calib.health.MENDED_ROWS_PX)
    reason = tracked.rep["health_status"]["reason"]
    assert "Make mesh corrected the calibration for this scan from its own laser lines." in reason, reason
    assert reason.endswith("A mismatch this large is too much to leave to it."), reason
    assert "corrected" not in plain["health_status"]["reason"]
    item = health.scan_item(tracked.rep, when="2026-12-16T10:00:00+00:00", calibration="stored-one")
    assert item["health"]["calibration"]["id"] == "stored-one"
    several = [item] * health.SCANS_WINDOW
    assert health.status(scans=several, now="2026-12-16T11:00:00+00:00")["state"] == "recalibrate"


def test_the_wall_reading_keeps_depths_per_calibration(rec, tracked, monkeypatch):
    made = []
    monkeypatch.setattr("ohs.measure.frame_depth.FrameDepth", lambda r, c, d: made.append(c) or object())
    man, sp = SimpleNamespace(_frame_depth=None), SimpleNamespace(recording_dir=rec)
    stored, mended = RecordingReader(rec).calibration(), scan_calibration(tracked.rep, rec)
    for c in (stored, mended, mended, stored):
        ProcessManager._frames_provider(man, sp, {"calib": c, "depth_range": (100.0, 600.0)})
    assert made == [stored, mended, stored]


def test_the_report_page_says_it(tracked):
    from ohs.report.html import _calibration

    html = _calibration({"made_with": "scanner", "corrected": mended_words(tracked.rep) + "."})
    assert "Corrected by the scan" in html and "pixels off between the cameras" in html


def test_a_pass_at_given_poses_uses_the_same_calibration(rec, tracked, tmp_path, monkeypatch):
    seen = []
    real = process_mod.FramePipeline
    monkeypatch.setattr(process_mod, "FramePipeline", lambda c, p: seen.append(c) or real(c, p))
    monkeypatch.setattr(selfcal, "self_calibrate", lambda *a, **k: pytest.fail("worked out a second time"))
    block = tracked.rep["self_calibration"]
    poses = {i: np.eye(4) for i in range(3)}
    rep = process_recording(rec, tmp_path / "fuse", params=replace(PARAMS, self_calibration=block), poses=poses)
    assert seen[0].id == block["calibration"]["id"]
    assert rep["self_calibration"] == block
    rep = process_recording(rec, tmp_path / "plain", params=PARAMS, poses=poses)  # a track made without it
    assert seen[1].id == "stored-one" and "self_calibration" not in rep


def test_off_and_failing_leave_the_scan_as_it_was(rec, tmp_path, monkeypatch):
    few = replace(PARAMS, stop=2)
    rep = process_recording(rec, tmp_path / "off", params=replace(few, self_calibrate=False))
    assert "self_calibration" not in rep and mended_words(rep) is None

    def broken(*a, **k):
        raise RuntimeError("no such picture")

    monkeypatch.setattr(selfcal, "self_calibrate", broken)
    rep = process_recording(rec, tmp_path / "broken", params=few)
    assert rep["self_calibration"]["used"] is False and "no such picture" in rep["self_calibration"]["reason"]
    assert scan_calibration(rep, rec).id == "stored-one" and mended_words(rep) is None


def test_a_cancelled_job_comes_out_of_the_check(rec, tmp_path):
    class Stop(Exception):
        pass

    def prepare(share, text):
        raise Stop

    with pytest.raises(Stop):
        process_recording(rec, tmp_path / "cancel", params=PARAMS, prepare=prepare)
    assert not (tmp_path / "cancel" / "report.json").exists()


def test_each_fuse_asks_by_the_setting_and_preview_goes_without(rec, tracked, tmp_path, monkeypatch):
    """What each fuse of a Make mesh asks of the engine."""
    asked = []

    def engine(r, out, params=None, progress=None, poses=None, prepare=None):
        asked.append(params)
        raise RuntimeError("seen")

    monkeypatch.setattr(process_mod, "process_recording", engine)
    cfg = Config()
    assert cfg.process.self_calibrate is True  # on since Make mesh was better with it on the real scans
    man = SimpleNamespace(
        st=SimpleNamespace(cfg=cfg), _depth_caches={}, _tracked_report=ProcessManager._tracked_report,
        _scan_params=lambda sp: (rec, "markerless", 1280), _preset_acting=lambda sp: {},
        _stage_params=lambda mode, quality, voxel, width, thin_walls=None: ProcessParams(),
        sweep_brick_files=lambda: None)  # Make mesh clears left-over brick files first: nothing to clear here
    man.st.projects = SimpleNamespace(root=tmp_path)  # where the mesh model's bricks may wait on disk
    ctx = SimpleNamespace(job=SimpleNamespace(id="j"), check=lambda: None, cancelled=False,
                          set_frames=lambda f: None)
    sp = SimpleNamespace(dir=tmp_path / "process", result_dir=tmp_path / "result", recording_dir=rec, live=None)
    (sp.dir / "track").mkdir(parents=True)

    def fuse(quality, poses):
        with pytest.raises(RuntimeError, match="seen"):
            ProcessManager._fuse_into(man, ctx, sp, "fuse", lambda *a, **k: None, quality=quality, voxel_mm=None, poses=poses)
        return asked[-1]

    assert fuse("standard", None).self_calibrate is True and fuse("preview", None).self_calibrate is False
    cfg.process.self_calibrate = False
    assert fuse("standard", None).self_calibrate is False
    # the setting does not matter to the later passes: they follow the scan's own report
    assert fuse("standard", {0: np.eye(4)}).self_calibration is None
    shutil.copy2(tracked.out / "report.json", sp.dir / "track" / "report.json")
    block = tracked.rep["self_calibration"]
    assert fuse("standard", {0: np.eye(4)}).self_calibration["calibration"]["id"] == block["calibration"]["id"]
    assert ProcessManager._calibration_of(man, sp).id == block["calibration"]["id"]
    # its steps' files removed to free space: the result's report says the same
    sp.result_dir.mkdir()
    (sp.dir / "track" / "report.json").replace(sp.result_dir / "report.json")
    assert ProcessManager._calibration_of(man, sp).id == block["calibration"]["id"]
    # a merge and an alignment by tags take it from the result too
    it = {"id": "s", "mesh": sp.result_dir / "mesh.ply", "recording": rec}
    assert aligning._made_with(it).id == block["calibration"]["id"]
    (sp.result_dir / "report.json").unlink()
    assert aligning._made_with(it).id == "stored-one"


def test_the_stage_says_it(tracked):
    s = ProcessManager._track_summary(tracked.rep, "standard")
    assert s.startswith("Tracked ") and ". The calibration was corrected from the laser lines: " in s
