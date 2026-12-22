import numpy as np
import pytest

from tools.laser_pass_check import compare, export_candidate, moved, read_trajectory


def test_export_requires_both_samples_and_never_overwrites(tmp_path):
    path = tmp_path / "candidate.csv"
    good = dict(common=2000, common_median_mm=[.8, .6], common_p90_mm=[2., 1.9],
                within_1mm=[1200, 1500], supported=[2300, 2300])
    old = np.eye(4)
    new = old.copy()
    new[0, 3] = 2.
    rows = [(1, 0., True, old), (2, 1., False, old)]
    export_candidate(path, rows, {1: new}, [good, dict(good, supported=[2300, 1800])])
    assert not path.exists()
    export_candidate(path, rows, {1: new}, [good, good])
    assert read_trajectory(path)[0][3][0, 3] == 2.
    assert not read_trajectory(path)[1][2]
    with pytest.raises(FileExistsError):
        export_candidate(path, rows, {1: old}, [good, good])


def test_interpolate_world_correction_between_tracked_frames():
    old = np.eye(4)
    old[0, 3] = 100
    new = old.copy()
    new[2, 3] = 4
    rows = [(5, 1., True, old), (7, 3., True, old)]
    points = np.array([[100., 0., 0.]] * 3)
    result = moved(points, np.arange(3), np.array([1., 2., 3.]), rows, {5: old, 7: new})
    np.testing.assert_allclose(result[:, 2], [0., 2., 4.])
    np.testing.assert_allclose(result[:, 0], 100.)


def test_pass_gap_and_disappearance():
    xy = np.indices((20, 20)).reshape(2, -1).T * .5
    plane = np.column_stack([xy, np.zeros(len(xy))])
    points = np.vstack([plane, plane])
    times = np.repeat([0., 60.], len(plane))
    offset = points.copy()
    offset[len(plane):, 2] += 1.7
    score = compare(points, offset, times)
    assert score["common_median_mm"] == [0., 1.7]
    assert score["within_1mm"][0] > 0 and score["within_1mm"][1] == 0
    offset[len(plane):, 2] += 10
    assert compare(points, offset, times)["status"] == "no common patches"
    assert compare(points, points, times / 2)["status"] == "no separated blocks"


def test_one_laser_line_does_not_define_a_plane():
    line = np.zeros((100, 3))
    line[:, 0] = np.arange(100) * .05
    points = np.vstack([line, line])
    assert compare(points, points, np.repeat([0., 60.], 100))["union"] == 0
