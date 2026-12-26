#!/usr/bin/env python
"""Where Make mesh spends its time and memory: a sampling profiler round the app's own Make mesh, on a copy of one scan.

    python tools/profile_make_mesh.py PROJECT_DIR SCAN_ID WORK_DIR [--set KEY=true|false ...] [--every-ms 10]
    python tools/profile_make_mesh.py --show WORK_DIR/profile.json

Only reads PROJECT_DIR: the scan's recording (a few GB) is copied to WORK_DIR/projects once. The settings come from
``~/.ohs/config.toml`` (only read); ``--set straighten_lasers=true`` changes one ``[process]`` switch for this run. Writes
WORK_DIR/profile.json and profile.txt. Do not run it while the app scans or makes a mesh on the same computer.

**How it measures.** A thread looks at every Python thread's call stack each ``--every-ms`` and adds the time since the last
look to every function on it, per stage. Beside it, Windows' own processor time of every thread (each quarter second) is
shared out over the looks in that quarter second. A function with much wall time and little processor time waits: for the
graphics card, the disk or another thread. Time inside a library (NumPy, OpenCV, the graphics card) counts for the line
that called it. Unlike cProfile it slows the run by little and sees all threads. Work in threads a library starts itself
(OpenCV, BLAS) and in child processes is only in the totals (``cores``), not in the functions.

Memory: the process's private memory and working set, and the graphics memory, per stage; and which function was running on
the job's thread while the memory grew."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from types import CodeType

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_peaks import Counters, process_memory  # noqa: E402

MAX_S = 7200.0
CPU_EVERY_S = 0.25
_ROOT = "ohs"
_STEP = "ProcessManager._do_"  # ohs/server/processing.py: _do_track, _do_straighten, ...
_WAITS = {"wait", "_wait_for_tstate_lock", "get", "select", "_select", "acquire", "join", "result", "sleep", "_worker",
          "accept", "poll", "_poll", "_run_once"}


def _times(handle: int, call: str) -> float | None:
    """Processor seconds (user and kernel) of a thread or process handle."""
    t = [ctypes.c_ulonglong() for _ in range(4)]
    if not getattr(ctypes.windll.kernel32, call)(ctypes.c_void_p(handle), *(ctypes.byref(x) for x in t)):
        return None
    return (t[2].value + t[3].value) / 1e7


class Profiler:
    """``with Profiler() as p: p.stage = "track"; ...``, then :meth:`result`."""

    def __init__(self, every_ms: float = 10.0) -> None:
        self.every = every_ms / 1000.0
        self.stage = ""
        self.funcs: dict = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])  # (stage, thread, function): wall/cpu, whole and own
        self.lines: dict = defaultdict(lambda: [0.0, 0.0])  # (stage, thread, innermost engine line): wall, cpu
        self.edges: dict = defaultdict(lambda: [0.0, 0.0])  # (stage, thread, path of engine functions): wall, cpu
        self.stages: dict = defaultdict(lambda: dict(wall=0.0, cpu=0.0, private=0, ws=0, gpu=0, ticks=0))
        self.grew: dict = defaultdict(float)
        self._names: dict[CodeType, str | None] = {}
        self._handles: dict[int, int | None] = {}
        self._cpu: dict[int, float] = {}
        self._top: tuple | None = None  # (stage, innermost engine function) on the job's thread, for the memory
        self._ready, self._stop = threading.Event(), threading.Event()
        self._threads = [threading.Thread(target=f, name="profiler", daemon=True) for f in (self._run, self._memory)]

    # ---------------------------------------------------------------- reading
    def _name(self, code: CodeType) -> str | None:
        """``folder/file.py:function`` for the engine's code, None for anything else."""
        if code not in self._names:
            p = Path(code.co_filename).parts
            i = -1 if "site-packages" in p else max((k for k, q in enumerate(p) if q == _ROOT), default=-1)
            self._names[code] = f"{'/'.join(p[i + 1:])}:{code.co_qualname}" if i >= 0 else None
        return self._names[code]

    def _thread_cpu(self, native: int) -> float | None:
        if sys.platform != "win32":
            return None
        if native not in self._handles:
            k = ctypes.windll.kernel32
            k.OpenThread.restype = ctypes.c_void_p
            self._handles[native] = k.OpenThread(0x0800, False, native)  # THREAD_QUERY_LIMITED_INFORMATION
        h = self._handles[native]
        return None if not h else _times(h, "GetThreadTimes")

    def _run(self) -> None:
        own = {t.ident for t in self._threads}
        held: list = []  # (wall, stage, thread name, ident, functions innermost first, line key)
        last = t_cpu = time.perf_counter()
        whole = self._whole_cpu()
        self._ready.set()
        stop = False
        while not stop:
            stop = self._stop.wait(self.every)
            now = time.perf_counter()
            dt, last = now - last, now
            looks, top = [], None
            alive = {t.ident: t for t in threading.enumerate()}
            for ident, frame in sys._current_frames().items():
                t = alive.get(ident)
                if ident in own or t is None:
                    continue
                path, line, leaf = [], None, frame.f_code.co_name
                f = frame
                while f is not None:
                    n = self._name(f.f_code)
                    if n is not None:
                        path.append(n)
                        if line is None:
                            line = f"{n}:{f.f_lineno}"
                    f = f.f_back
                if not path:
                    continue
                name = t.name.rstrip("0123456789").rstrip("-_ ") or "thread"
                looks.append((name, t.native_id, path, line, leaf in _WAITS))
                if any(q.startswith("server/processing.py") for q in path):
                    top = path
            found = next((q for q in reversed(top or []) if _STEP in q), None)  # Make mesh's own step functions
            stage = self.stage if found is None else found.split(_STEP, 1)[1].split(".")[0]
            held += [(dt, stage, *q) for q in looks]
            s = self.stages[stage]
            s["wall"] += dt
            s["ticks"] += 1
            self._top = (stage, top[0]) if top else None
            if stop or now - t_cpu >= CPU_EVERY_S:
                self._settle(held)
                held = []
                p = self._whole_cpu()
                s["cpu"] += p - whole
                whole, t_cpu = p, now

    @staticmethod
    def _whole_cpu() -> float:
        return (_times(-1, "GetProcessTimes") or 0.0) if sys.platform == "win32" else time.process_time()

    def _memory(self) -> None:
        """Private memory and working set each 0.1 s; the graphics memory, slow to read, each 2 s."""
        pid = os.getpid()
        counters, private, t_gpu = Counters(pid), None, 0.0
        while not self._stop.wait(0.1):
            m, top = process_memory(pid), self._top
            s = self.stages[top[0] if top else self.stage]
            if m is None:
                break
            s["private"], s["ws"] = max(s["private"], m["commit"]), max(s["ws"], m["ws"])
            if private is not None and top and m["commit"] > private:
                self.grew[top] += m["commit"] - private
            private = m["commit"]
            if time.perf_counter() - t_gpu > 2.0:
                g, t_gpu = counters.read(), time.perf_counter()
                s["gpu"] = max(s["gpu"], int((g.get("gpu_shared") or 0) + (g.get("gpu_dedicated") or 0)))
        counters.close()

    def _settle(self, held: list) -> None:
        """The processor time of the last quarter second, shared out over its looks."""
        wall: dict = defaultdict(float)
        for h in held:
            wall[h[3]] += h[0]
        share: dict = {}
        for native, w in wall.items():
            c = self._thread_cpu(native)
            before = self._cpu.get(native)
            if c is not None:
                self._cpu[native] = c
            share[native] = 0.0 if c is None or before is None else (c - before) / max(w, 1e-9)
        for dt, stage, name, native, path, line, waits in held:
            cpu = dt * share[native]
            if waits and cpu < 0.2 * dt and len(path) <= 2:
                continue  # an idle helper thread
            for q in set(path):
                f = self.funcs[(stage, name, q)]
                f[0] += dt
                f[1] += cpu
            f = self.funcs[(stage, name, path[0])]
            f[2] += dt
            f[3] += cpu
            for d, k in ((self.lines, line), (self.edges, " > ".join(reversed(path)))):
                v = d[(stage, name, k)]
                v[0] += dt
                v[1] += cpu

    # ---------------------------------------------------------------- using
    def __enter__(self) -> "Profiler":
        for t in self._threads:
            t.start()
        self._ready.wait(10)
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(10)

    def result(self) -> dict:
        def table(d: dict, least: float) -> list:
            return [[*k, *(round(x, 3) for x in v)] for k, v in sorted(d.items(), key=lambda q: -q[1][0]) if v[0] >= least]
        return dict(every_ms=self.every * 1000, stages={k: v for k, v in self.stages.items()}, functions=table(self.funcs, 0.1),
                    lines=table(self.lines, 0.1), paths=table(self.edges, 0.1),
                    grew=[[*k, int(v)] for k, v in sorted(self.grew.items(), key=lambda q: -q[1])[:60]])


# -------------------------------------------------------------------- the report

def tree(res: dict, stage: str, least: float = 0.015) -> list[str]:
    """The busiest thread's time in ``stage`` from the outermost engine function down, parts under ``least`` left out."""
    rows = [r for r in res["paths"] if r[0] == stage]
    sums: dict = defaultdict(float)
    for r in rows:
        sums[r[1]] += r[3]
    jobs = [t for t in sums if t == "ohs-job"] or sorted(sums, key=lambda t: -sums[t])[:1]
    if not jobs:
        return []
    whole, nodes = sums[jobs[0]], defaultdict(lambda: [0.0, 0.0, 0.0])
    for r in rows:
        if r[1] != jobs[0]:
            continue
        q = tuple(r[2].split(" > "))
        for k in range(1, len(q) + 1):
            nodes[q[:k]][0] += r[3]
            nodes[q[:k]][1] += r[4]
        nodes[q][2] += r[3]
    kids: dict = defaultdict(list)
    for k in nodes:
        kids[k[:-1]].append(k)
    out = [f"\n== {stage or '-'}: thread {jobs[0]} from the outside in, {whole:.0f} s", f"{'wall s':>8s} {'share':>6s} {'cpu s':>7s} {'own s':>7s}"]

    def walk(at: tuple, depth: int) -> None:
        for k in sorted(kids[at], key=lambda q: -nodes[q][0]):
            w, c, own = nodes[k]
            if w < least * whole:
                continue
            lone = own < 0.01 * whole and sum(nodes[q][0] >= least * whole for q in kids[k]) == 1
            if not lone:  # a function that only passes the work on is left out
                out.append(f"{w:8.1f} {100 * w / whole:5.1f}% {c:7.1f} {own:7.1f}  {'  ' * depth}{k[-1]}")
            walk(k, depth + (not lone))
    walk((), 0)
    return out


def text(res: dict, top: int = 25) -> str:
    out = []
    total = sum(s["wall"] for s in res["stages"].values())
    out.append(f"{total:.0f} s in all. cores: processor time against wall time, every thread of the process")
    out.append(f"{'stage':14s} {'wall s':>8s} {'share':>6s} {'cores':>6s} {'looks ms':>8s} {'private GB':>11s} {'working GB':>11s} {'graphics GB':>11s}")
    for k, s in res["stages"].items():
        w = max(s["wall"], 1e-9)
        out.append(f"{k or '-':14s} {s['wall']:8.1f} {100 * s['wall'] / max(total, 1e-9):5.1f}% {s['cpu'] / w:6.2f} {1000 * w / max(s['ticks'], 1):8.1f}"
                   f" {s['private'] / 2**30:11.2f} {s['ws'] / 2**30:11.2f} {s['gpu'] / 2**30:11.2f}")
    for stage, s in sorted(res["stages"].items(), key=lambda q: -q[1]["wall"]):
        if s["wall"] < 0.02 * total:
            continue
        out += tree(res, stage)
        out.append(f"\n== {stage or '-'} ({s['wall']:.0f} s): functions, with all they call | own: without the engine functions they call")
        out.append(f"{'wall s':>8s} {'cpu s':>8s} {'own wall':>9s} {'own cpu':>8s}  thread / function")
        for r in [r for r in res["functions"] if r[0] == stage][:top * 2]:
            out.append(f"{r[3]:8.1f} {r[4]:8.1f} {r[5]:9.1f} {r[6]:8.1f}  {r[1][:22]:22s} {r[2]}")
        out.append("   lines the time is spent on:")
        for r in [r for r in res["lines"] if r[0] == stage][:top]:
            out.append(f"{r[3]:8.1f} {r[4]:8.1f}  {r[1][:22]:22s} {r[2]}")
    out.append("\n== where the memory grew (private memory, summed over all rises, not a peak)")
    for r in res["grew"][:15]:
        out.append(f"{r[2] / 2**30:8.2f} GB  {r[0]:12s} {r[1]}")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", nargs="?", type=Path)
    ap.add_argument("scan", nargs="?")
    ap.add_argument("work", nargs="?", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=true|false")
    ap.add_argument("--every-ms", type=float, default=10.0)
    ap.add_argument("--show", type=Path)
    a = ap.parse_args()
    if a.show:
        print(text(json.loads(a.show.read_text(encoding="utf-8"))))
        return 0
    if not a.work:
        ap.error("PROJECT_DIR SCAN_ID WORK_DIR, or --show")
    import requests

    from ohs.app.config import load_config
    from ohs.server.app import create_app
    from ohs.server.testing import ServerThread
    src, sid, work = a.project, a.scan, a.work.resolve()
    pid = src.name
    dst = work / "projects" / pid
    if not (dst / "project.json").is_file():
        project = json.loads((src / "project.json").read_text(encoding="utf-8"))
        project["scans"] = [s for s in project["scans"] if s["id"] == sid]
        shutil.copytree(src / "scans" / sid / "recording", dst / "scans" / sid / "recording", dirs_exist_ok=True)
        (dst / "project.json").write_text(json.dumps(project), encoding="utf-8")
    for name in ("data", "static"):
        (work / name).mkdir(parents=True, exist_ok=True)
    cfg = load_config(Path("~/.ohs/config.toml").expanduser())
    for s in a.set:
        key, _, val = s.partition("=")
        if not isinstance(getattr(cfg.process, key, None), bool) or val not in ("true", "false"):
            raise SystemExit(f"--set {s}: not an on/off setting of [process]")
        setattr(cfg.process, key, val == "true")
    app = create_app(cfg, projects_dir=work / "projects", demo_dir=work / "demo", static_dir=work / "static",
                     data_dir=work / "data", config_path=work / "config.toml")
    t0 = time.time()
    prof = Profiler(a.every_ms)
    prof.stage = "other"
    with ServerThread(app) as srv, prof:
        url = f"{srv.url}/api/projects/{pid}/scans/{sid}/process"
        r = requests.post(url, json={}, timeout=60)
        r.raise_for_status()
        job = r.json()
        while job["state"] in ("queued", "running"):
            if time.time() - t0 > MAX_S:
                raise SystemExit(f"not done after {MAX_S:.0f} s")
            time.sleep(0.5)
            job = requests.get(f"{srv.url}/api/jobs/{job['id']}", timeout=60).json()
        stages = requests.get(url, timeout=60).json()["stages"]
    res = prof.result()
    res["job"] = {k: job.get(k) for k in ("state", "message", "error")}
    res["summaries"] = {k: [v.get("seconds"), v.get("summary")] for k, v in stages.items() if v.get("summary")}
    (work / "profile.json").write_text(json.dumps(res), encoding="utf-8")
    t = f"{sid}: {job['state']} in {time.time() - t0:.0f} s\n" + "".join(f"  {k}: {v[0]} s, {v[1]}\n" for k, v in res["summaries"].items()) + text(res)
    (work / "profile.txt").write_text(t, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(t, flush=True)
    return 0 if job["state"] == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
