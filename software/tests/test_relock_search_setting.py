"""``[process] relock_search``: Make mesh's search after a long loss, off unless switched on (2026-12-22, round 4).

On the owner's scan 161108 the search found the right place, but the stretch it brought back sat 2.6 to 3.4 mm off
the surface before it as a rigid piece (the tracking model was already off where the loss began). Against sizes within
1 mm it is not switched on for everyone: the setting is wired as ``[process] self_calibrate`` is, from the config to
``ProcessParams.relock_search`` and on to the pipeline's ``relock_search``, for ``ohs process`` and for the app's Make
mesh (not for a Preview).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from ohs.app import cli
from ohs.app.config import _KEY_DOCS, Config, load_config
from ohs.sim.nominal import nominal_calibration
from test_app_cli import _process_stub, _tiny_recording
from test_app_live import make_stub_pipeline, stub_modules


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("OHS_CONFIG", str(tmp_path / "home" / "no-config.toml"))


def test_the_setting_is_off_by_default_and_read_from_the_config(tmp_path):
    assert Config().process.relock_search is False
    assert "process.relock_search" in _KEY_DOCS
    f = tmp_path / "on.toml"
    f.write_text("[process]\nrelock_search = true\n", encoding="utf-8")
    assert load_config(f).process.relock_search is True


def test_process_params_and_the_pipeline_are_off_unless_asked(tmp_path):
    """process_recording: off by default (no report keys), on with ProcessParams.relock_search."""
    pytest.importorskip("open3d")
    from ohs.app.process import ProcessParams, process_recording
    from recordings import scan_recording

    assert ProcessParams().relock_search is False
    rec = scan_recording(tmp_path / "rec", n_frames=4, image_size=(640, 400), realistic=True, seed=4, depth_every=0)
    off = process_recording(rec, tmp_path / "off", params=ProcessParams(export=("ply",)))
    assert "relock_search" not in off and "relock_search_every" not in off["params"]["pipeline"]
    on = process_recording(rec, tmp_path / "on", params=ProcessParams(export=("ply",), relock_search=True))
    assert "relock_search" in on and on["params"]["pipeline"]["relock_search_every"] > 0


def _stub_with_setting(calls: list):
    mod = _process_stub(calls)

    @dataclass
    class ProcessParams(mod.ProcessParams):
        sheet_check: bool = True
        relock_search: bool = False

    mod.ProcessParams = ProcessParams
    return mod


@pytest.mark.parametrize("on", [False, True])
def test_ohs_process_follows_the_setting(tmp_path, on):
    calls: list = []
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f"[process]\nrelock_search = {'true' if on else 'false'}\n", encoding="utf-8")
    rec = _tiny_recording(tmp_path / "rec", nominal_calibration((160, 100)), meta={"mode": "markerless"})
    with stub_modules(pipeline=make_stub_pipeline(), process=_stub_with_setting(calls)):
        assert cli.main(["process", str(rec), "--config", str(cfg)]) == 0
        assert cli.main(["process", str(rec), "--out", str(tmp_path / "o2")]) == 0  # no config file: the default
    assert calls[0]["params"].relock_search is on
    assert calls[1]["params"].relock_search is False


def test_the_apps_make_mesh_follows_the_setting_and_preview_goes_without(tmp_path, monkeypatch):
    """What the tracked pass of the app's Make mesh asks of the engine: off by default, on with the setting, never at
    Preview quality; the passes at given poses track nothing."""
    pytest.importorskip("fastapi")
    from ohs.app import process as process_mod
    from ohs.app.process import ProcessParams
    from ohs.server.processing import ProcessManager

    asked = []

    def engine(r, out, params=None, progress=None, poses=None, prepare=None):
        asked.append(params)
        raise RuntimeError("seen")

    monkeypatch.setattr(process_mod, "process_recording", engine)
    cfg = Config()
    rec = tmp_path / "rec"
    man = SimpleNamespace(
        st=SimpleNamespace(cfg=cfg), _depth_caches={}, _tracked_report=lambda sp: None,
        _scan_params=lambda sp: (rec, "markerless", 1280), _preset_acting=lambda sp: {},
        _stage_params=lambda mode, quality, voxel, width, thin_walls=None: ProcessParams(),
        sweep_brick_files=lambda: None)
    man.st.projects = SimpleNamespace(root=tmp_path)
    ctx = SimpleNamespace(job=SimpleNamespace(id="j"), check=lambda: None, cancelled=False, set_frames=lambda f: None)
    sp = SimpleNamespace(dir=tmp_path / "process", result_dir=tmp_path / "result", recording_dir=rec, live=None)
    (sp.dir / "track").mkdir(parents=True)

    def fuse(quality):
        with pytest.raises(RuntimeError, match="seen"):
            ProcessManager._fuse_into(man, ctx, sp, "fuse", lambda *a, **k: None, quality=quality, voxel_mm=None,
                                      poses=None)
        return asked[-1]

    assert fuse("standard").relock_search is False
    cfg.process.relock_search = True
    assert fuse("standard").relock_search is True
    assert fuse("preview").relock_search is False
