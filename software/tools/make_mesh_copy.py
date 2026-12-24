#!/usr/bin/env python
"""Make mesh on a copy of one scan, once with a ``[process]`` setting off and once with it on, to compare the two.

    python tools/make_mesh_copy.py PROJECT_DIR SCAN_ID WORK_DIR SETTING [off on]

A study tool, for example with ``straighten_lasers``. Only reads PROJECT_DIR: it copies the scan's recording (a few GB) to
WORK_DIR/projects, runs the app's own Make mesh there without a window, on a free local port, and copies each result to
WORK_DIR/off and WORK_DIR/on (``result/``, ``straighten.json``, ``state.json``). The other settings come from
``~/.ohs/config.toml``, which is only read. Do not run it while the app scans or makes a mesh on the same computer."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import requests

from ohs.app.config import load_config
from ohs.server.app import create_app
from ohs.server.testing import ServerThread

MAX_S = 3600.0


def main() -> int:
    if len(sys.argv) < 5:
        print(__doc__)
        return 2
    src, sid, work, setting = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]).resolve(), sys.argv[4]
    which = sys.argv[5:] or ["off", "on"]
    pid = src.name
    dst = work / "projects" / pid
    if not (dst / "project.json").is_file():
        project = json.loads((src / "project.json").read_text(encoding="utf-8"))
        project["scans"] = [s for s in project["scans"] if s["id"] == sid]
        shutil.copytree(src / "scans" / sid / "recording", dst / "scans" / sid / "recording", dirs_exist_ok=True)
        (dst / "project.json").write_text(json.dumps(project), encoding="utf-8")
    for name in ("data", "static"):
        (work / name).mkdir(parents=True, exist_ok=True)
    for name in which:
        cfg = load_config(Path("~/.ohs/config.toml").expanduser())
        if not isinstance(getattr(cfg.process, setting), bool):
            raise SystemExit(f"[process] {setting} is not an on/off setting")
        setattr(cfg.process, setting, name == "on")
        app = create_app(cfg, projects_dir=work / "projects", demo_dir=work / "demo", static_dir=work / "static",
                         data_dir=work / "data", config_path=work / "config.toml")
        t0 = time.time()
        with ServerThread(app) as srv:
            scan = f"{srv.url}/api/projects/{pid}/scans/{sid}/process"
            r = requests.post(scan, json={}, timeout=60)
            r.raise_for_status()
            job = r.json()
            while job["state"] in ("queued", "running"):
                if time.time() - t0 > MAX_S:
                    raise SystemExit(f"{name}: not done after {MAX_S:.0f} s")
                time.sleep(2.0)
                job = requests.get(f"{srv.url}/api/jobs/{job['id']}", timeout=60).json()
            print(f"{setting} {name}: {job['state']} {job.get('message')} {job.get('error') or ''} {time.time() - t0:.0f} s", flush=True)
            for stage, v in requests.get(scan, timeout=60).json()["stages"].items():
                if v.get("summary"):
                    print(f"   {stage} {v.get('state')}: {v['summary']}", flush=True)
        if job["state"] != "done":
            return 1
        out = work / name
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(dst / "scans" / sid / "result", out / "result")
        for f in ("straighten.json", "state.json"):
            if (dst / "scans" / sid / "process" / f).is_file():
                shutil.copyfile(dst / "scans" / sid / "process" / f, out / f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
