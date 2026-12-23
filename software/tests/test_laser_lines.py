"""X4r-11: the laser points per frame beside a stage's laser cloud (``laser_lines.npz``,
:func:`ohs.track.fusion.save_laser_lines`), and "Refine with lasers" checking its correction with them
(:func:`ohs.server.processing.refine_points`): halves by blocks of the laser frames' time, and the step as before when
the file is missing, damaged, another cloud's or without times."""
from __future__ import annotations

import numpy as np
import pytest

from ohs.mesh import time_halves
from ohs.server.processing import (REFINE_FEW_ALL, REFINE_HELD_ALL, REFINE_MIN_SHARE, refine_held_words,
                                   refine_points)
from ohs.track.export import save_points_ply
from ohs.track.fusion import LASER_LINES, LaserCloud, load_laser_lines, save_laser_lines


def _cloud(n_frames=6, per=300, seed=0, dt=1.0):
    """Frame i at i * dt seconds: with 1 s, frames 1-2 are one block of 3 s, 4-5 the next; 0 and 3 lie at a block
    boundary (in neither half)."""
    rng = np.random.default_rng(seed)
    c = LaserCloud()
    for i in range(n_frames):
        c.add_frame({"vertical": rng.normal(0, 5, (per, 3)) + [0, 0, 200],
                     "horizontal_2": rng.normal(0, 5, (per // 2, 3)) + [0, 0, 200]}, np.eye(4), t=100.0 + i * dt)
        if i == 2:  # a frame without points takes no number and no time
            c.add_frame({"vertical": np.full((5, 3), np.nan)}, np.eye(4), t=100.0 + i * dt + 0.5)
    return c


def _stage(tmp_path, cloud):
    save_points_ply(tmp_path / "laser_points.ply", cloud.points(0.2))
    save_laser_lines(tmp_path / LASER_LINES, cloud, tmp_path / "laser_points.ply")
    return tmp_path


def test_each_point_keeps_the_number_of_its_laser_frame_and_its_laser():
    c = _cloud()
    P, fr, la, names = c.lines()
    assert len(P) == len(c) and np.allclose(np.sort(P, axis=0), np.sort(c.raw_points(), axis=0))
    assert sorted(set(fr.tolist())) == list(range(6)) and c.n_frames == 6  # 0..5: the empty frame took none
    assert names == ["vertical", "horizontal_2"]
    assert all((la[fr == f] == 0).sum() == 300 and (la[fr == f] == 1).sum() == 150 for f in range(6))
    c.clear()
    assert len(c.lines()[0]) == 0


def test_the_file_reads_back_with_its_cloud(tmp_path):
    c = _cloud()
    d = _stage(tmp_path, c)
    got, why = load_laser_lines(d / LASER_LINES, d / "laser_points.ply")
    assert why == "" and got["names"] == ["vertical", "horizontal_2"]
    P, fr, la, _ = c.lines()
    assert np.array_equal(got["frame"], fr) and np.array_equal(got["laser"], la)
    assert np.abs(got["points"] - P).max() < 1e-4  # float32 on disk
    assert np.array_equal(got["frame_time"], 100.0 + np.arange(6.0)) and np.array_equal(got["frame_source"], np.zeros(6))
    with np.load(d / LASER_LINES) as z:
        assert z["points"].dtype == np.float32 and z["frame"].dtype == np.int32 and z["laser"].dtype == np.uint8


def test_each_frame_keeps_where_its_camera_was(tmp_path):
    """A pose per frame that gave points (one without any takes no number): the file holds the camera's centre in the
    world, and a file from before it reads as before."""
    c = LaserCloud()
    rng = np.random.default_rng(1)
    for i in range(4):
        T = np.eye(4)
        T[:3, 3] = [i, 2 * i, 300 + i]
        T[1, 1] = T[2, 2] = -1.0
        c.add_frame({"vertical": rng.normal(0, 5, (50, 3)) if i != 2 else np.zeros((0, 3))}, T, t=float(i))
    T[:3, 3] = 7.0
    c.add(rng.normal(0, 5, (50, 3)), T, "vertical", t=4.0)
    want = np.array([[0, 0, 300], [1, 2, 301], [3, 6, 303], [7, 7, 7]], np.float32)
    assert np.array_equal(c.frame_eyes(), want) and c.frame_eyes().dtype == np.float32
    d = _stage(tmp_path, c)
    got, why = load_laser_lines(d / LASER_LINES, d / "laser_points.ply")
    assert why == "" and np.array_equal(got["frame_eye"], want) and len(got["frame_time"]) == 4
    with np.load(d / LASER_LINES) as z:
        old = {k: z[k] for k in z.files}
    for change, ok in (({}, True), ({"frame_eye": want[:2]}, False), ({"frame_eye": want.astype(np.float64)}, False)):
        with open(d / LASER_LINES, "wb") as fh:
            np.savez(fh, **{k: v for k, v in old.items() if k != "frame_eye"}, **change)
        got, why = load_laser_lines(d / LASER_LINES, d / "laser_points.ply")
        assert (got is not None and got["frame_eye"] is None and why == "") if ok else (got is None and "camera" in why)
    c.clear()
    assert len(c.frame_eyes()) == 0


@pytest.mark.parametrize("damage", ["missing", "garbage", "other_cloud", "no_cloud", "truncated"])
def test_a_missing_damaged_or_foreign_file_gives_the_step_as_before(tmp_path, damage):
    d = _stage(tmp_path, _cloud())
    f = d / LASER_LINES
    if damage == "missing":
        f.unlink()
    elif damage == "garbage":
        f.write_bytes(b"not a file of laser lines")
    elif damage == "truncated":
        f.write_bytes(f.read_bytes()[: f.stat().st_size // 2])
    elif damage == "other_cloud":  # the cloud written again at other poses (e.g. Straighten), the lines not
        save_points_ply(d / "laser_points.ply", _cloud(seed=1).points(0.2))
    elif damage == "no_cloud":
        (d / "laser_points.ply").unlink()
    got, why = load_laser_lines(f, d / "laser_points.ply")
    assert got is None and why
    P, halves, why2 = refine_points(d)
    assert halves is None and why2 == why
    n = 0 if damage == "no_cloud" else len(_cloud(seed=1 if damage == "other_cloud" else 0).points(0.2))
    assert len(P) == n  # laser_points.ply, as before


def test_refine_takes_the_raw_points_and_halves_by_blocks_of_time(tmp_path):
    c = _cloud()
    P, halves, why = refine_points(_stage(tmp_path, c))
    _, fr, _, _ = c.lines()
    assert why == "" and len(P) == len(c)
    assert np.array_equal(halves, np.array([-1, 0, 0, -1, 1, 1], np.int8)[fr])  # neighbours share a half


def test_time_halves_are_blocks_with_a_gap_and_each_recording_has_its_own_clock():
    t = np.array([0.0, 0.4, 0.6, 2.4, 2.6, 3.4, 3.6, 6.6, np.nan, 50.0, 50.6, 53.6])
    src = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    assert time_halves(t, src).tolist() == [-1, -1, 0, 0, -1, -1, 1, 0, -1, -1, 1, 0]


def test_a_file_without_frame_times_gives_the_step_as_before(tmp_path):
    """Version 1 (before the times were kept): its halves would be guesses, so none."""
    d = _stage(tmp_path, _cloud())
    with np.load(d / LASER_LINES) as z:
        old = {k: z[k] for k in z.files if k not in ("frame_time", "frame_source")}
    old["version"] = np.int32(1)
    with open(d / LASER_LINES, "wb") as fh:
        np.savez(fh, **old)
    got, why = load_laser_lines(d / LASER_LINES, d / "laser_points.ply")
    assert why == "" and got["frame_time"] is None
    P, halves, why = refine_points(d)
    assert halves is None and "no frame times" in why and len(P) == len(_cloud().points(0.2))


@pytest.mark.slow
def test_make_mesh_writes_both_with_the_frames_own_times(tmp_path):
    """End to end, the file Make mesh writes: each laser frame keeps its recording time, and the halves are blocks of
    that time (a frame step of 2 from frame 1 makes every recording frame number odd: no matter)."""
    pytest.importorskip("open3d")
    from ohs.app.process import ProcessParams, process_recording  # noqa: PLC0415
    from recordings import scan_recording  # noqa: PLC0415

    from ohs.io.recording import RecordingReader  # noqa: PLC0415

    rec = scan_recording(tmp_path / "rec", n_frames=48, fps=8.0, image_size=(640, 400), realistic=True, seed=4,
                         depth_every=0)  # 6 s: two blocks of time, in steps small enough to track on both paths
    out = tmp_path / "out"
    rep = process_recording(rec, out, params=ProcessParams(frame_step=2, start=1, export=("ply",)))
    assert rep["frames"]["tracked_fraction"] > 0.9, rep["frames"]  # a lost frame gives no laser points
    assert (out / "laser_points.ply").is_file() and (out / LASER_LINES).is_file()
    assert rep["files"]["laser_lines"] == str(out / LASER_LINES)
    P, halves, why = refine_points(out)
    assert why == "" and halves is not None
    assert len(P) == sum(rep["lasers"]["n_points_raw"].values())
    got, _ = load_laser_lines(out / LASER_LINES, out / "laser_points.ply")
    rt = RecordingReader(rec).times()
    from ohs.server.processing import laser_frame_eyes  # noqa: PLC0415

    # the camera places are the trajectory's at the same times: what a file without them falls back to
    assert np.allclose(laser_frame_eyes(out, {**got, "frame_eye": None}), got["frame_eye"], atol=1e-3)
    assert np.isin(got["frame_time"], rt[1::2]).all() and np.all(np.diff(got["frame_time"]) > 0)  # its frames' times
    assert np.array_equal(halves, time_halves(got["frame_time"], got["frame_source"])[got["frame"]])
    assert (halves == 0).any() and (halves == 1).any()  # 6 s: two halves


def test_a_scan_of_one_moment_gives_the_step_as_before_and_says_why(tmp_path):
    """One laser frame: no second moment to check against, so the plain step, with a log reason."""
    c = _cloud(n_frames=1, per=2000)
    P, halves, why = refine_points(_stage(tmp_path, c))
    assert halves is None and "one half" in why and len(P) == len(c.points(0.2))


def test_the_points_keep_their_compact_types_in_memory(tmp_path):
    P, fr, la, _ = _cloud().lines()
    assert P.dtype == np.float32 and fr.dtype == np.int32 and la.dtype == np.uint8
    got, _ = load_laser_lines(_stage(tmp_path, _cloud()) / LASER_LINES, tmp_path / "laser_points.ply")
    assert got["points"].dtype == np.float32 and got["frame"].dtype == np.int32 and got["laser"].dtype == np.uint8


def test_lines_given_by_the_caller_and_a_mask_are_written_as_given(tmp_path):
    from ohs.app.process import _save_lines  # noqa: PLC0415

    c = _cloud()
    save_points_ply(tmp_path / "laser_points.ply", c.points(0.2))
    lines = c.lines()
    keep = np.arange(len(lines[0])) % 3 != 0
    files: dict = {}
    _save_lines(tmp_path, c, tmp_path / "laser_points.ply", files, keep=keep, lines=lines)
    got, why = load_laser_lines(tmp_path / LASER_LINES, tmp_path / "laser_points.ply")
    assert why == "" and np.array_equal(got["points"], lines[0][keep]) and np.array_equal(got["frame"], lines[1][keep])


def _rep(would, disagree, one_half):
    return {"held_back": {"share": disagree + one_half, "disagree": disagree, "one_half": one_half,
                          "would_share": would, "check": {}}}


def test_the_words_are_true_to_what_was_held_back():
    assert refine_held_words(_rep(REFINE_MIN_SHARE / 2, 0.9, 0.0)) == (None, [])  # the plain step would hardly move
    whole, parts = refine_held_words(_rep(0.3, 0.7, 0.05))
    assert whole == REFINE_HELD_ALL and len(parts) == 1 and "disagreed" in parts[0] and "70 %" in parts[0]
    whole, parts = refine_held_words(_rep(0.3, 0.02, 0.8))
    assert whole == REFINE_FEW_ALL and len(parts) == 1 and "too few laser lines" in parts[0]
    whole, parts = refine_held_words(_rep(0.3, 0.3, 0.5))
    assert whole == REFINE_FEW_ALL and len(parts) == 2
    assert refine_held_words({"used": 5}) == (None, [])  # a report from before the check
    nothing = {"held_back": {"share": 0.0, "disagree": 0.0, "one_half": 0.0, "would_share": 0.5, "checked": False}}
    assert refine_held_words(nothing) == (None, [])  # nothing could be checked: the step as before, no sentence


@pytest.mark.slow
def test_a_merge_writes_the_lines_once_read_and_they_belong_to_its_cloud(tmp_path, monkeypatch):
    from ohs.align.merge import ScanInput, merge_scans  # noqa: PLC0415
    from ohs.app.pipeline import PipelineParams  # noqa: PLC0415
    from ohs.app.process import ProcessParams  # noqa: PLC0415
    from ohs.io.recording import RecordingReader  # noqa: PLC0415
    from recordings import scan_recording  # noqa: PLC0415

    calls = []
    real = LaserCloud.lines
    monkeypatch.setattr(LaserCloud, "lines", lambda self: calls.append(real(self)) or calls[-1])
    recs = [scan_recording(tmp_path / f"r{k}", n_frames=2, image_size=(320, 200), realistic=False, seed=k, depth_every=0)
            for k in range(2)]
    rows = [[(int(i), 0.0, True, np.eye(4)) for i in RecordingReader(r).indices] for r in recs]
    out = tmp_path / "out"
    rep = merge_scans([ScanInput(recs[0], rows[0]), ScanInput(recs[1], rows[1])], out,
                      ProcessParams(pipeline=PipelineParams(), export=("ply",)))
    assert len(calls) == 1 and rep["files"]["laser_lines"] == str(out / LASER_LINES)
    got, _ = load_laser_lines(out / LASER_LINES, out / "laser_points.ply")
    assert set(got["frame_source"].tolist()) == {0, 1}  # each recording its own clock
    assert np.array_equal(got["points"], calls[0][0])
    _, halves, why = refine_points(out)
    assert halves is None and "one half" in why  # two scans of 2 frames: a moment each, nothing to check
