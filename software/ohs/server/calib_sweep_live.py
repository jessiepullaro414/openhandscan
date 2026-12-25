"""The "record and move" calibration while it records: what the pictures so far show, what is still missing, and the one
thing the person is asked to do (:mod:`ohs.server.calib_sweep_session` runs this beside the recording).

:class:`LiveSweep` counts with the engine's own rules (:mod:`ohs.app.calib_sweep`): the same looks refused, the same choice
of views, the same list of what is missing. It sees fewer pictures than the engine will, so what it calls enough is enough for
the engine too. Three threads call it: ``look`` (one picture), ``think`` (the list and the hint), ``work`` (the slow parts:
the lens refitted from the looks so far, and the laser lines on the white paper).

:func:`words` says any entry of the list as one sentence for a person holding the scanner, live and in the result.
"""
from __future__ import annotations

import collections
import logging
import threading
from collections import Counter
from dataclasses import replace
from typing import Any, Sequence

import numpy as np

from ohs.app import calib_flow as flow
from ohs.app import calib_sweep as S
from ohs.calib import laser_planes as lpn
from ohs.calib import stereo as stereo_mod
from ohs.calib.imu import MIN_EXCITATION, find_static_segment
from ohs.server import calib_guide as guide
from ohs.types import LaserPlane

__all__ = ["words", "hint_message", "Hints", "LiveSweep"]

log = logging.getLogger(__name__)

HOLD_S = 2.5  # a hint stays at least this long, unless it is done
STUCK_S = 20.0  # ... and at most this long while there is something else to ask for
RECENT_S = 2.0  # "too fast" and "not in the picture" are told from the looks of the last seconds
FIT_EVERY_S = 6.0  # the lens is refitted at most this often ...
FIT_VIEWS = 30  # ... from this many looks
FIT_FIRST = 14  # ... once there are this many (a picture each 0.2 s at least)
LENS_OFF = 0.12  # a refitted focal length this far from the nominal lens is not believed yet
STILL_S = 2.0
SILENT_S = 2.0  # no motion sensor reading for this long while recording: said
LASER_EVERY_S = 1.0  # the laser sheets are fitted at most this often
LASER_LOOSE_MM = 1.5  # only to tell which line is which laser's: the lens so far may be a little off
LASER_KEEP = 120  # lit pictures' lines kept
LASER_FIT = 40  # of them the sheets are fitted to, chosen as varied as the engine's
#: farther from the camera than this no laser of a hand-held scanner starts. While the scanner rests, all lines lie in one plane, the
#: board's (180 mm away and more), and a fit takes that for a sheet, perfectly (a simulated course: 37 deg off with 0.01 mm rms)
SHEET_MM = 150.0
#: one sheet for a direction: all its lines' points are asked for (points_by_laser), whosever they are
ANY_SHEET = LaserPlane("any", np.array([1.0, 0.0, 0.0]), 0.0)
LASER_SURE = 30  # pictures with a direction's lines: fewer tell its two lasers apart wrongly now and then (simulated: up to the 26th)
#: a laser's end counts here inside the Lasers step's bins (under 220 mm, from 380), four times: the engine picks its pictures by these
#: bins, and what lies between them and its limits (250 and 360) may not be among those it picks (a simulated session: it was not)
LASER_VIEWS = 4
WAITING = 4  # lit pictures waiting for the slow thread, per distance
TURN_S = 16.0  # of quick turning: the engine solves from 5 s, but judges by solves without a quarter of the time (12 s were too few once)
TURN_SPARE = 1.15  # and this much quicker about every axis than its limit
RANGE_MM = (180.0, 500.0)  # farther or nearer than this now: said first (the Cameras step's range)
FAST_LOSES = 0.2  # this share of the last looks smeared while the board is lost: said as "slower"

# --------------------------------------------------------------------------- the words
#: [camera] upside_down: the camera's left is the person's right
_TURNED = guide.TURNED
#: the printed face pointing this way in the picture: how the scanner is tilted then (the board lies on the table)
TILT_WORDS = {"left": "Tilt the scanner to the right, its right side down",
              "right": "Tilt the scanner to the left, its left side down",
              "up": "Tilt the scanner towards you, its near side down",
              "down": "Tilt the scanner away from you, its far side down"}
DISTANCE_WORDS = {"near": "Go closer: about 25 cm (10 in) from the board",
                  "middle": "Go to a middle distance: about 35 cm (14 in) from the board",
                  "far": "Go farther away: about 45 cm (18 in) from the board"}
LASER_DISTANCE = {"near": "Go closer, about 20 cm (8 in) from the board", "middle": "Go to about 30 cm (12 in) from the board",
                  "far": "Go farther away, about 42 cm (16 in) from the board"}
AXIS_WORDS = {"x": "towards you and away from you", "y": "to the left and to the right", "z": "like a steering wheel"}
ANEW_WORDS = "Then record a whole new one."
LASERS_ANEW_WORDS = "Then press Record again: only the lasers are recorded anew."
IMU_ANEW_WORDS = "Then press Record again: only the motion sensor is measured anew."
#: ``again``: the engine's reasons (the most telling first) -> what it means and what to do; an unknown one gets the last
AGAIN_WORDS = {
    "cameras": (
        (("swapped",), "The left and right cameras are swapped: cancel, turn on “Swap left and right” in Setup, Connect, then start "
                    "again."),
        (("moved_during",), "The pictures do not fit together: either the scanner's two cameras shifted while recording, or the "
                         "board is not flat. Check that the cameras sit tight and that the board lies flat. " + ANEW_WORDS),
        (("worse_than_in_use",), "This came out worse than the calibration in use. Check that the board lies flat, then record a "
                              "whole new one, or close this and keep the one in use."),
        (("length",), "The board measures the wrong size: check that it lies flat, and check its printed 100 mm bar (print check in "
                   "Setup). " + ANEW_WORDS),
        (("solve", "fit", "rows", "not_solved"), "The pictures do not agree with each other. Check that the board lies flat and that "
                                                 "both lenses are clean and tight. " + ANEW_WORDS)),
    "lasers": (
        (("cannot_measure",), "The light of the {laser} laser passes straight through a camera, so it cannot measure depth: cancel, "
                           "turn that laser in its holder, then calibrate again."),
        (("kept_out", "rms", "rms_vs_others", "rms_all", "inliers", "views_rejected", "views_disagree", "left_out"),
         "The {laser} laser line does not stay on one flat sheet. Check that this laser sits tight and that its line is thin. "
         + LASERS_ANEW_WORDS)),
    "imu": ((("not_solved", "solve", "kept_out"), "The motion sensor does not match the pictures. Check that it sits tight on the "
                                                  "scanner. " + IMU_ANEW_WORDS),),
}
#: the same part a second time in one session: no third recording is asked for, its own step in Setup is
TWICE_WORDS = {"cameras": "This is the second time: use the Cameras step in Setup instead.",
               "lasers": "This is the second time: use the Lasers step in Setup instead.",
               "imu": "This is the second time: use the Motion sensor (IMU) step in Setup instead."}
WORSE_TWICE_TEXT = "This came out worse than the calibration in use again. Close this and keep the one in use."
LIGHT_WORDS = {"dark": "Too dark: put more light on the board.",
               "bright": "Too bright: turn the light on the board down, or shade the board."}
#: the reasons that a new recording does not mend
NOT_ANEW = ("swapped", "cannot_measure")


def _place_words(where: Sequence[int], turned: bool) -> str:
    c, r = int(where[0]), int(where[1])
    if turned:
        c, r = 2 - c, 2 - r
    if (c, r) == (1, 1):
        return "Hold the scanner over the middle of the board"
    # the board is wanted at the picture's left: the scanner goes to the right; at its top (the far side): towards the person
    ways = [w for w in ({0: "to the right", 2: "to the left"}.get(c), {0: "towards you", 2: "away from you"}.get(r)) if w]
    return f"Move the scanner {' and '.join(ways)}, until the board is at {guide.REGION_NAMES[(c, r)]} of the picture"


def again_twice(entry: dict) -> str:
    """The words of an ``again`` of a part that said so before in this session: what is wrong, then :data:`TWICE_WORDS`."""
    text = words(entry)
    for anew in (ANEW_WORDS, LASERS_ANEW_WORDS, IMU_ANEW_WORDS):
        if text.endswith(anew):
            return text[:-len(anew)] + TWICE_WORDS[entry["part"]]
    return WORSE_TWICE_TEXT


def words(entry: dict, turned: bool = False) -> str:
    """One plain sentence (or two) for an entry of what is missing (:mod:`ohs.app.calib_sweep`, the list), for the person who
    holds the scanner over the board on the table. ``turned`` ([camera] upside_down): the camera's left is their right."""
    what, where, part = entry.get("what"), entry.get("where"), entry.get("part", "cameras")
    if what == "again":
        why = [str(w).split(": ")[-1] for w in entry.get("why") or []]
        text = next((t for known, t in AGAIN_WORDS[part] if set(known) & set(why)), AGAIN_WORDS[part][-1][1])
        return text.format(laser=guide.line_label(str(where)) if where else "one")
    if what == "slower":
        return "Slower: move the scanner about half as fast."
    if what == "board":
        return "Point the scanner at the board, so that the whole board is in both pictures."
    if what == "lighting":
        return LIGHT_WORDS[where]
    if what == "more":
        return "Keep moving slowly over the board."
    if what == "tilt":
        return f"{TILT_WORDS[_TURNED[where] if turned else where]}, by about 30°."
    if what == "distance":
        return f"{DISTANCE_WORDS[where]}."
    if what == "place":
        return f"{_place_words(where, turned)}."
    if what == "laser":
        line = f"the {guide.line_label(str(where))} laser line"
        if entry.get("distance") is None:
            return (f"Move slowly so that {line} crosses the white paper around the pattern. If that line is not there at all, "
                    "press Stop and check that the laser lights.")
        return f"{LASER_DISTANCE[entry['distance']]}, with {line} on the white paper around the pattern."
    if what == "sensor":
        return "The motion sensor sends nothing. Check the control board's USB cable, then record again."
    if what == "still":
        return "Hold the scanner quite still for 2 seconds: rest your elbows on the table."
    if what == "turning":
        axis = AXIS_WORDS.get(str(where)) if where else None
        way = f"most of all {axis}" if axis else "in all directions"
        return f"Now turn the scanner quicker, {way}, for a few seconds. Keep the board in the picture."
    raise ValueError(f"no words for what is missing: {entry}")


def key(entry: dict) -> tuple:
    """What makes two entries the same thing to ask for (the numbers do not)."""
    w = entry.get("where")
    return entry.get("part"), entry.get("what"), tuple(w) if isinstance(w, (list, tuple)) else w, entry.get("distance"), entry.get("picture")


def hint_message(entry: dict | None, turned: bool = False) -> dict | None:
    """The hint as the live message has it: its words, the entry's fields, and ``region`` (the part of ``picture``, fractions of the
    camera's own picture, where the board is wanted)."""
    if entry is None:
        return None
    region = None
    if entry["what"] == "place":
        c, r = entry["where"]
        region = [round(c / 3, 4), round(r / 3, 4), round((c + 1) / 3, 4), round((r + 1) / 3, 4)]
    return {"text": words(entry, turned), **{k: entry.get(k) for k in ("part", "what", "where", "distance", "picture", "have", "want")},
            "region": region}


class Hints:
    """One hint at a time from the changing list (``at``: seconds): it stays until it is done, at least :data:`HOLD_S` before
    something more urgent takes its place, and at most :data:`STUCK_S` while there is something else to ask for."""

    def __init__(self) -> None:
        self.entry: dict | None = None
        self._since = 0.0
        self._tired: dict[tuple, float] = {}  # asked for STUCK_S without success: when

    def update(self, missing: Sequence[dict], urgent: int, at: float) -> dict | None:
        """``urgent``: so many of the first entries are about what the person does wrong right now."""
        now = {key(m): m for m in reversed(missing)}
        cur = None if self.entry is None else key(self.entry)
        if cur in now:
            age = at - self._since
            self.entry = now[cur]
            first = [key(m) for m in missing[:urgent]]
            if age < HOLD_S or (cur in first and first.index(cur) == 0):
                return self.entry
            if not first and age < STUCK_S:
                return self.entry
            if not first:
                self._tired[cur] = at
        fresh = [m for i, m in enumerate(missing) if i < urgent or at - self._tired.get(key(m), -1e9) > 2 * STUCK_S]
        pick = next(iter(fresh or missing), None)
        if pick is None or key(pick) != cur:
            self._since = at
        self.entry = pick
        return pick


# --------------------------------------------------------------------------- the counting
class LiveSweep:
    """What one recording shows so far, on top of the ``prior`` ones already looked through (module docstring).

    ``parts``: of cameras, lasers, imu. ``asked``: what the last result said is missing: each is asked for until THIS recording
    alone shows it (the numbers of all together were not enough). ``redo``: parts (lasers, imu) recorded anew from nothing, whatever
    the prior ones hold. ``calib``: the calibration in use (its lens until the looks
    give one); ``solved``: the last result's calibration (record more), whose lens and laser sheets are then used."""

    def __init__(self, spec: Any, size: tuple[int, int], *, names: Sequence[str], paper: str, parts: Sequence[str],
                 prior: Sequence[S.SweepScan] = (), asked: Sequence[dict] = (), calib: Any = None, solved: Any = None,
                 imu_done: bool = False, redo: Sequence[str] = ()) -> None:
        self.spec, self.size, self.names, self.paper, self.parts = spec, (int(size[0]), int(size[1])), tuple(names), paper, tuple(parts)
        self.rec = len(prior)
        self.prior = [v for s in prior for v in s.good]
        self.asked = [dict(m) for m in asked if m["what"] not in ("again", "slower", "board", "sensor")]
        self.imu_done = bool(imu_done)
        self.views: list[S.SweepView] = []
        self._bare: list[str | None] = []  # why each view's corners alone cannot be used
        self._lock = threading.Lock()
        self._imu: list[tuple[np.ndarray, np.ndarray]] = []
        self._still: tuple[int, int] | None = None
        fits = lambda c: c is not None and tuple(int(x) for x in c.stereo.image_size) == self.size  # noqa: E731
        base = solved if fits(solved) else calib if fits(calib) else None
        self.lens = (S._nominal_K(self.size), None) if base is None else (np.asarray(base.stereo.K1), np.asarray(base.stereo.D1))
        self.lens_from = "nominal" if base is None else "file"
        self._lens_t, self._lens_n = -1e9, 0
        self._place([v for v in self.prior if v.distance_mm is None])  # the solve has placed them, with its own lens
        self.fit: dict | None = None  # the refit's report
        # the lasers: the cameras their lines are looked at with, the lines, the sheets
        self._calib = base
        judged = solved is not None and "lasers" not in redo
        self._solved_planes = dict(solved.lasers) if judged and base is not None and base is solved else {}
        self._planes = dict(self._solved_planes)
        self._obs: list = []
        self._seen: list[S.SweepView] = []  # the picture of each
        self._shows: dict[int, set[str]] = {}  # and the directions of the lines in it, by id
        self._waiting: dict[str, collections.deque] = {k: collections.deque(maxlen=WAITING) for k in S.DISTANCES}
        self._K: np.ndarray | None = None
        self._rect: Any = None
        self._t_lasers = -1e9
        self._new_obs = 0
        #: nothing solved yet, or recorded anew: the lasers are not judged, whatever the last result asked for
        self._judged_before = judged
        self.laser_missing = [m for m in self.asked if m["part"] == "lasers"] if judged else self._no_laser_yet()
        self.summary: dict = self._empty()

    def _empty(self) -> dict:
        cov = S.coverage([], self.size)
        return {"missing": [], "urgent": 0, "coverage": cov, "turning_s": 0.0, "turning_wanted": "imu" in self.parts and not self.imu_done,
                "too_fast": False, "good": 0}

    def _no_laser_yet(self) -> list[dict]:
        if "lasers" not in self.parts:
            return []
        return [{"part": "lasers", "what": "laser", "where": n, "distance": end} for end in ("near", "far") for n in self.names]

    # ------------------------------------------------------------------ one picture (the look thread)
    def look(self, frame: Any, light: str, d: Any, before: Any = None) -> S.SweepView:
        """Count one recorded picture; ``d``: the detector's answer on it (corners in both pictures). ``before``: the picture
        recorded just before it, for a slow PC: with fewer than four looks a second no two are close enough to tell the speed
        (and no laser would ever count), so this one's corners are found too, in its left picture."""
        ur, ir = (d.corners_r, d.ids_r) if d.ids_r is not None else (S._NO_UV, S._NO_IDS)
        v = S.SweepView(self.rec, len(self.views), int(frame.index), float(frame.t_host), light, d.corners_l, d.ids_l, ur, ir)
        bare = S._shows(v, self.spec)
        if bare is None:
            edges = [S.edge_width(im, uv) for im, uv in ((frame.left, v.ul), (frame.right, v.ur))]
            v.edge_px = max((e for e in edges if e is not None), default=None)
            self._place([v])
        v.refused = bare
        beside = None
        if before is not None and bare is None and not (self.views and v.t - self.views[-1].t <= S.STEADY_S):
            uv, ids = S.detect_charuco(before.left, self.spec)
            beside = S.SweepView(self.rec, -1, int(before.index), float(before.t_host), light, uv, ids, S._NO_UV, S._NO_IDS)
        with self._lock:
            a = self.views[-1] if self.views else None
            if a is not None:
                S.tell_speed(self.views[-2] if len(self.views) > 1 else None, a, v, self.size[0])
            S.tell_speed(a if beside is None else beside, v, None, self.size[0])
            self.views.append(v)
            self._bare.append(bare)
        if light != "none" and bare is None and v.slow and v.distance_mm is not None and self.laser_missing:
            end = self._end_of(v.distance_mm)
            if any(m["distance"] in (end, None) for m in self.laser_missing):
                self._waiting[end].append((frame, v))
        return v

    @staticmethod
    def _end_of(mm: float) -> str:
        return "near" if mm < S.LASER_DISTANCE_BINS[0] else "far" if mm >= S.LASER_DISTANCE_BINS[1] else "middle"

    def _place(self, views: Sequence[S.SweepView]) -> None:
        S.place_views(views, self.spec, *self.lens)

    def add_imu(self, samples: Sequence[Any]) -> None:
        if samples:
            a = np.array([float(s.t_host) for s in samples]), np.array([s.gyro for s in samples], np.float64).reshape(-1, 3)
            with self._lock:
                self._imu.append(a)

    # ------------------------------------------------------------------ the list (the think thread)
    def think(self, seconds: float, light: str | None = None) -> dict:
        """What is missing now, most important first (``missing``, the first ``urgent`` of them about right now), and the numbers
        behind it. ``seconds``: recorded so far. ``light``: ``"dark"`` / ``"bright"`` when that is why the board is not seen."""
        with self._lock:
            views, bare = list(self.views), list(self._bare)
        for v, why in zip(views, bare):
            v.refused = why
        S.refuse_blurred(views)
        good = [v for v in views if v.refused is None]
        recent = [v for v in views if views and v.t >= views[-1].t - RECENT_S]
        looks = Counter({"good": sum(v.refused is None for v in recent)})
        looks.update(v.refused for v in recent if v.refused is not None)
        cov, cameras = self._cameras(self.prior + good, None)
        lasers = list(self.laser_missing) if "lasers" in self.parts else []
        fresh = self._fresh(good, seconds) if self.asked else set()
        listed = {key(m) for m in cameras + lasers}
        cameras += [m for m in self.asked if m["part"] == "cameras" and key(m) in fresh and key(m) not in listed]
        imu, turning_s = self._turning(views)
        moving = cameras + lasers  # the turning comes last, and is quick
        now = self._wrong_now(recent, looks, bool(lasers), len(recent) >= 4) if moving else \
            [m for m in self._wrong_now(recent, looks, False, len(recent) >= 4) if m["what"] == "board"]
        if light is not None:
            now = [{"part": "cameras", "what": "lighting", "where": light} if m["what"] == "board" else m for m in now]
        if self._silent(views):
            now, imu = [{"part": "imu", "what": "sensor"}, *now], []
        self.summary = {"missing": now + [m for m in moving if key(m) not in {key(n) for n in now}] + imu, "urgent": len(now),
                        "coverage": cov, "turning_s": turning_s, "turning_wanted": self.summary["turning_wanted"],
                        "too_fast": any(m["what"] == "slower" for m in now), "good": len(good)}
        return self.summary

    def _silent(self, views: Sequence[S.SweepView]) -> bool:
        """No reading of the motion sensor, which is still wanted, for :data:`SILENT_S`."""
        if "imu" not in self.parts or not views or (self.imu_done and not any(m["part"] == "imu" for m in self.asked)):
            return False
        with self._lock:
            last = float(self._imu[-1][0][-1]) if self._imu else views[0].t
        return views[-1].t - last > SILENT_S

    def _cameras(self, good: Sequence[S.SweepView], looks: Counter | None) -> tuple[dict, list[dict]]:
        cov = S.coverage(S.choose_views(good, S.CHOSEN_VIEWS, self.size), self.size)
        return cov, S.missing_views(cov, looks)

    def _fresh(self, good: Sequence[S.SweepView], seconds: float) -> set[tuple]:
        """What this recording alone still lacks."""
        out = {key(m) for m in self._cameras(good, None)[1]}
        if seconds < 15.0:
            out.add(("cameras", "more", None, None, None))
        return out

    def _wrong_now(self, recent: Sequence[S.SweepView], looks: Counter, lasers: bool, enough: bool) -> list[dict]:
        """What the person does wrong right now, from the looks of the last seconds: the engine's rules for the board and the
        speed (:func:`ohs.app.calib_sweep._hindered`, ``_too_fast``), and a distance out of range."""
        if not enough:
            return []
        out = [{"part": "cameras", **m} for m in S._hindered(looks)]
        fast = (looks["too_fast"] + looks["blurred"]) / max(1, len(recent))
        if fast >= FAST_LOSES and out and out[0]["what"] == "board":  # who moves too fast loses the board: that is the cause
            out = [{"part": "cameras", "what": "slower", "have": round(fast, 2), "want": round(S.OFTEN, 2)}, *(m for m in out[:1])]
        if lasers and not any(m["what"] == "slower" for m in out):
            lit = [v for v in recent if v.light != "none" and v.refused in (None, "too_fast", "blurred")]
            fast = sum(v.slow is False for v in lit) / max(1, len(lit))
            if len(lit) >= 4 and fast > S.FAST_SHARE:
                out.append({"part": "lasers", "what": "slower", "have": round(fast, 2), "want": S.FAST_SHARE})
        d = [v.distance_mm for v in recent if v.distance_mm is not None]
        if d and not any(m["what"] == "board" for m in out):
            mm = float(np.median(d))
            if mm > RANGE_MM[1] or mm < RANGE_MM[0]:
                out.append({"part": "cameras", "what": "distance", "where": "near" if mm > RANGE_MM[1] else "middle"})
        return out

    def _turning(self, views: Sequence[S.SweepView]) -> tuple[list[dict], float]:
        """The quick turning so far with the board in the picture (seconds), counted as the engine counts it, and what of it is
        missing."""
        if "imu" not in self.parts:
            return [], 0.0
        with self._lock:
            chunks = list(self._imu)
        n = sum(len(t) for t, _ in chunks)
        seen = np.array([v.t for v in views if len(v.il) >= S.MIN_CORNERS])
        secs, weakest = 0.0, 0.0
        if n >= S.MIN_SAMPLES and len(seen):
            t, g = np.concatenate([c[0] for c in chunks]), np.concatenate([c[1] for c in chunks])
            order = np.argsort(t, kind="stable")
            t, g = t[order], g[order]
            if self._still is None:
                early = int(np.searchsorted(t, t[0] + 8.0))
                if early >= S.MIN_SAMPLES:
                    self._still = find_static_segment(t[:early], g[:early])
            at = np.arange(t[0] + S.IMU_EDGE_S, t[-1] - S.IMU_EDGE_S, 1.0 / S.LOOK_HZ)
            i = np.searchsorted(seen, at)
            gap = np.minimum(np.abs(seen[np.minimum(i, len(seen) - 1)] - at), np.abs(seen[np.maximum(i - 1, 0)] - at))
            at = at[gap <= 0.5 / S.LOOK_HZ + 0.1]
            on = S._turning(t, g, self._still, at) if len(at) else np.zeros(0, bool)
            secs = float(on.sum() / S.LOOK_HZ)
            if on.sum() > 2:
                w = g[np.clip(np.searchsorted(t, at[on]), 0, len(t) - 1)]
                w = w - (g[self._still[0]:self._still[1]].mean(axis=0) if self._still else np.median(g, axis=0))
                weakest = float(np.linalg.svd(w, compute_uv=False)[1] / np.sqrt(len(w)))
        if self.imu_done and not any(m["part"] == "imu" for m in self.asked):
            return [], secs
        if secs < TURN_S or weakest < TURN_SPARE * MIN_EXCITATION:
            return [{"part": "imu", "what": "turning", "where": None, "have": round(secs, 1), "want": TURN_S}], secs
        return [], secs

    # ------------------------------------------------------------------ the slow parts (the work thread)
    def work(self, now: float) -> bool:
        """One slow thing, if one is due: the lens refitted, or a lit picture's lines. ``now``: the newest picture's time. False:
        nothing to do."""
        with self._lock:
            good = self.prior + [v for v in self.views if v.refused is None]
        if now - self._lens_t >= FIT_EVERY_S and len(good) >= max(FIT_FIRST, int(1.25 * self._lens_n)):
            self._lens_t = now
            chosen = S.choose_views(good, FIT_VIEWS, self.size)
            if len(chosen) >= FIT_FIRST:
                self._refit(chosen, len(good))
                return True
        if "lasers" in self.parts and self._calib is not None and self.laser_missing:
            wanted = [m["distance"] for m in self.laser_missing]
            for end in sorted(self._waiting, key=lambda e: e not in wanted):
                if self._waiting[end]:
                    self._see_lines(*self._waiting[end].pop())
                    if now - self._t_lasers >= LASER_EVERY_S:
                        self._t_lasers = now
                        self._judge_lasers()
                    return True
            if self._new_obs and now - self._t_lasers >= LASER_EVERY_S:
                self._t_lasers = now
                self._judge_lasers()
                return True
        return False

    def _refit(self, chosen: Sequence[S.SweepView], n: int) -> None:
        import cv2

        try:
            stereo, rep = guide.fit_stereo_corners([(v.ul, v.il, v.ur, v.ir) for v in chosen], self.spec, self.size)
        except (ValueError, cv2.error) as e:
            log.info("sweep, live: the lens cannot be refitted yet: %s", e)
            return
        self._lens_n = n
        off = abs(stereo.K1[0, 0] / S._nominal_K(self.size)[0, 0] - 1.0)
        if rep["rms"] >= 2 * stereo_mod.GOOD_RMS_PX or (self.lens_from == "nominal" and off > LENS_OFF and rep["max_tilt_deg"] < stereo_mod.GOOD_TILT_DEG):
            log.info("sweep, live: the refitted lens is not used (%.2f px, focal length %.0f px)", rep["rms"], stereo.K1[0, 0])
            return
        self.lens, self.lens_from = (stereo.K1, stereo.D1), "looks"
        self.fit = {k: rep[k] for k in ("rms", "views_used", "max_tilt_deg", "fx_left", "baseline_mm")}
        with self._lock:
            views = self.prior + self.views
        self._place(views)
        if self._calib is None and rep["max_tilt_deg"] >= stereo_mod.GOOD_TILT_DEG and rep["rms"] < stereo_mod.GOOD_RMS_PX:
            from ohs.types import ScannerCalibration

            self._calib = ScannerCalibration(stereo=stereo, lasers={}, imu=None)

    def _see_lines(self, frame: Any, v: S.SweepView) -> None:
        if self._rect is None:
            from ohs.vision.rectify import Rectifier

            self._rect = Rectifier(self._calib.stereo, 1.0)
            self._K = self._rect.K
            lp = flow._default_laser_params(self._rect.image_size)
            self._lp = replace(lp, lines_per_family=max(lp.lines_per_family, flow.lines_per_family(self.names)))
        obs, _ = flow.observe_laser_frame(frame, self._rect, self.spec, self._lp, names=self.names, paper=self.paper)
        if obs is not None:
            self._obs.append(obs)
            self._seen.append(v)
            self._new_obs += 1
            if len(self._obs) > LASER_KEEP:  # the ends are what is asked for: the oldest middle one goes first
                ends = [self._end_of(o.distance_mm or 0.0) for o in self._obs]
                k = ends.index("middle") if "middle" in ends else 0
                self._shows.pop(id(self._obs[k]), None)
                del self._obs[k], self._seen[k]

    def _directions(self, obs: Any) -> set[str]:
        """The directions (``vertical``, ``horizontal``) of which a line crosses the white paper in this picture."""
        got = self._shows.get(id(obs))
        if got is None:
            got = self._shows[id(obs)] = {
                f for f in guide.families(self.names)
                if sum(len(P) for P in lpn.points_by_laser(obs, self._K, {f: ANY_SHEET}, "margin").values()) >= lpn.MIN_POINTS_PER_OBS}
        return got

    def _judge_lasers(self) -> None:
        """Which laser lacks which end, from the lines on the white paper so far.

        Which line is whose is told by the sheets fitted to all of them, anew each time: the first pictures may tell it wrongly, and
        a later fit may find one sheet of two again (then the last whole one stays). A laser without a sheet, or of a direction
        with several and too few pictures of them to be sure, is asked for as a whole (``distance`` None)."""
        self._new_obs = 0
        if not set(self.names) <= set(self._solved_planes):
            for fam, members in guide.families(self.names).items():
                # chosen among the pictures that show this direction's lines: the choice does not know which do, and may take
                # forty without them again and again (a simulated session ran to the 4 minutes so)
                of = {id(v): o for v, o in zip(self._seen, self._obs) if fam in self._directions(o)}
                varied = S.choose_views([v for v in self._seen if id(v) in of], LASER_FIT, self.size, bins=S.LASER_DISTANCE_BINS,
                                        flat_deg=S.LASER_FLAT_DEG)
                planes, _ = lpn.fit_laser_planes([of[id(v)] for v in varied], self._K, names=members, ransac_thresh_mm=LASER_LOOSE_MM,
                                                 region="margin") if varied else ({}, {})
                planes = {n: p for n, p in planes.items() if abs(float(p.d)) <= SHEET_MM}
                if set(members) <= set(planes):
                    self._planes.update({n: planes[n] for n in members if n not in self._solved_planes})
        known = {n: p for n, p in self._planes.items() if n in self.names}
        ends = {n: Counter() for n in self.names}
        for o in self._obs:
            for n, P in lpn.points_by_laser(o, self._K, known, "margin").items() if known else ():
                if len(P) >= lpn.MIN_POINTS_PER_OBS and o.distance_mm is not None:
                    ends[n][self._end_of(float(o.distance_mm))] += 1
        shown = {n: sum(fam in self._directions(o) for o in self._obs) for fam, members in guide.families(self.names).items()
                 for n in members if len(members) > 1}
        sure = {n for n in known if n in self._solved_planes or shown.get(n, LASER_SURE) >= LASER_SURE}
        # after a result only what it asked for; before one, both ends of every laser
        wanted = self.laser_missing if self._judged_before else (
            [m for m in self._no_laser_yet() if m["where"] in sure]
            + [{"part": "lasers", "what": "laser", "where": n, "distance": None} for n in self.names if n not in sure])
        for n in set(self.names) - sure:
            ends[n].clear()
        self.laser_missing = [m for m in wanted if not (ends[m["where"]] if m["distance"] is None else
                                                        ends[m["where"]][m["distance"]] >= LASER_VIEWS)]
