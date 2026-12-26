"""tools/profile_make_mesh.py: the sampling profiler tells working from waiting, and names the engine's function."""
import importlib.util
import sys
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import profile_make_mesh as M  # noqa: E402

CODE = """import time
def spin(s):
    t = time.perf_counter()
    while time.perf_counter() - t < s:
        pass
def nap(s):
    time.sleep(s)
def both():
    spin(1.0)
    nap(1.0)
"""


@pytest.fixture(scope="module")
def found(tmp_path_factory):
    d = tmp_path_factory.mktemp("p") / "ohs"
    d.mkdir()
    (d / "made_up.py").write_text(CODE, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("made_up", d / "made_up.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with M.Profiler() as p:
        p.stage = "one"
        mod.both()
        p.stage = "two"
        mod.nap(0.5)
        time.sleep(0.05)
    return p.result()


def rows(res, stage):
    return {r[2]: r[3:] for r in res["functions"] if r[0] == stage and r[1] == "MainThread"}


def test_wall_time_goes_to_the_function_and_to_its_caller(found):
    one = rows(found, "one")
    assert one["made_up.py:both"][0] == pytest.approx(2.0, abs=0.4)
    assert one["made_up.py:spin"][0] == pytest.approx(1.0, abs=0.3)
    assert one["made_up.py:nap"][0] == pytest.approx(1.0, abs=0.3)
    assert one["made_up.py:both"][2] < 0.3  # nearly nothing of its own
    assert "made_up.py:spin" not in rows(found, "two") and rows(found, "two")["made_up.py:nap"][0] == pytest.approx(0.5, abs=0.2)


@pytest.mark.skipif(sys.platform != "win32", reason="a thread's processor time is read from Windows")
def test_waiting_is_told_from_working(found):
    one = rows(found, "one")
    assert one["made_up.py:spin"][1] > 2 * one["made_up.py:nap"][1]


def test_the_report_names_the_stage_and_the_function(found):
    t = M.text(found)
    assert "== one" in t and "made_up.py:spin" in t


def test_the_tree_goes_from_the_caller_to_the_called(found):
    t = [q for q in M.tree(found, "one") if "made_up.py" in q]
    at = [q.index("made_up.py") for q in t]
    assert "both" in t[0] and at[0] < at[1] == at[2]


def test_make_meshs_step_is_read_from_the_stack(tmp_path):
    d = tmp_path / "ohs" / "server"
    d.mkdir(parents=True)
    f = d / "processing.py"
    f.write_text("import time\nclass ProcessManager:\n    def _do_refine(self):\n        time.sleep(0.6)\n", encoding="utf-8")
    space: dict = {}
    exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), space)
    with M.Profiler() as p:
        p.stage = "other"
        space["ProcessManager"]()._do_refine()
    assert p.result()["stages"]["refine"]["wall"] == pytest.approx(0.6, abs=0.2)


def test_library_code_is_not_the_engines():
    p = M.Profiler()
    assert p._name(pytest.approx.__code__) is None
