"""Squat rep counting and phase tracking, driven by a small kinematic pose generator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physiopal.exercises import build_exercise
from physiopal.exercises.squat import (
    MSG_DEEPER,
    MSG_FRAME,
    MSG_HEELS,
    MSG_KNEES,
    MSG_LEAN,
    MSG_TURN,
    Squat,
    SquatConfig,
)
from physiopal.pose import L
from tests.conftest import make_pose

# ---------------------------------------------------------------- generator
SHANK, THIGH, TORSO = 170.0, 190.0, 250.0
ANKLE = np.array([500.0, 900.0])


def squat_pose(knee_deg: float, trunk_deg: float = 10.0, t: int = 0, vis: float = 0.99,
               sides: tuple[str, ...] = ("LEFT", "RIGHT"), toe_dx: float = 110.0,
               heel_lift_deg: float = 0.0, feet: bool = True):
    """A side-on person facing image-right whose knee angle is exactly ``knee_deg``.

    Left and right limbs are drawn 40 px apart (like ``standing_pose``), so the shoulders
    are close together and the view reads as lateral.

    ``toe_dx``: toe distance in front of the ankle (small = knee ends up past the toes).
    ``heel_lift_deg``: raises the heel so the foot pitches up by this much. ``feet=False``
    leaves out heel and toe landmarks entirely.
    """
    lean = math.radians((170.0 - knee_deg) * 0.25)  # shins tilt forward as you go down
    knee = ANKLE + SHANK * np.array([math.sin(lean), -math.cos(lean)])
    u = (ANKLE - knee) / SHANK
    th = math.radians(knee_deg)

    def rot(phi):
        c, s = math.cos(phi), math.sin(phi)
        return np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c])

    hip = min((knee + THIGH * rot(th), knee + THIGH * rot(-th)), key=lambda p: p[0])
    tr = math.radians(trunk_deg)
    shoulder = hip + TORSO * np.array([math.sin(tr), -math.cos(tr)])

    toe = np.array([ANKLE[0] + toe_dx, 925.0])
    rise = (toe_dx + 30.0) * math.tan(math.radians(heel_lift_deg))
    heel = np.array([ANKLE[0] - 30.0, 925.0 - rise])
    body = [("SHOULDER", shoulder), ("HIP", hip), ("KNEE", knee), ("ANKLE", ANKLE)]
    if feet:
        body += [("HEEL", heel), ("FOOT_INDEX", toe)]

    pts = {}
    for side in sides:
        dx = -20.0 if side == "LEFT" else 20.0
        for name, p in body:
            pts[L[f"{side}_{name}"]] = (p[0] + dx, p[1])
    return make_pose(pts, visibility=vis, timestamp_ms=t)


def frames(keys, fps=30, **kw):
    """Poses along a piecewise-linear knee-angle profile [(seconds, degrees), ...].

    Any keyword value may be a function of time in seconds, e.g. ``trunk_deg=lambda s: ...``.
    """
    times, angles = zip(*keys, strict=True)
    for i in range(int(times[-1] * fps) + 1):
        ts = round(i * 1000 / fps)
        sec = ts / 1000
        args = {k: v(sec) if callable(v) else v for k, v in kw.items()}
        yield squat_pose(float(np.interp(sec, times, angles)), t=ts, **args)


def run(ex, poses):
    return [ex.update(p) for p in poses]


def states(results):
    out = []
    for r in results:
        if not out or out[-1] != r.state:
            out.append(r.state)
    return out


CLEAN = [(0, 170), (0.5, 170), (1.5, 85), (2.0, 85), (3.0, 170), (3.6, 170)]


# ---------------------------------------------------------------- generator sanity
def test_generator_hits_requested_knee_angle():
    from physiopal.exercises.squat_math import angle_deg

    for deg in (170, 130, 90):
        p = squat_pose(deg)
        got = angle_deg(p.px(L.LEFT_HIP), p.px(L.LEFT_KNEE), p.px(L.LEFT_ANKLE))
        assert got == pytest.approx(deg, abs=0.5)


# ---------------------------------------------------------------- counting
def test_registered_and_standing_pose_does_not_crash(standing):
    ex = build_exercise("squat")
    r = ex.update(standing)
    assert r.reps == 0 and r.state == "standing"


def test_clean_squat_counts_once():
    ex = Squat()
    results = run(ex, frames(CLEAN))
    assert results[-1].reps == 1
    assert max(r.reps for r in results) == 1  # counted exactly once, never twice


def test_two_reps():
    keys = CLEAN[:-1] + [(3.4, 170), (4.4, 85), (5.0, 85), (6.0, 170), (6.5, 170)]
    assert run(Squat(), frames(keys))[-1].reps == 2


def test_state_reflects_phase_order():
    seq = states(run(Squat(), frames(CLEAN)))
    assert seq == ["standing", "descending", "bottom", "ascending", "standing"]


def test_shallow_rep_not_counted_and_cue_shown():
    keys = [(0, 170), (0.5, 170), (1.5, 125), (2.5, 170), (3.0, 170)]
    ex = Squat()
    results = run(ex, frames(keys))
    assert results[-1].reps == 0
    assert any(MSG_DEEPER in r.feedback for r in results)
    assert ex.rep_log and not ex.rep_log[0].counted


def test_depth_cue_clears_after_a_good_rep():
    shallow = [(0, 170), (0.5, 170), (1.5, 125), (2.5, 170), (3.0, 170)]
    good = [(t + 3.0, a) for t, a in CLEAN[1:]]
    results = run(Squat(), frames(shallow + good))
    assert results[-1].reps == 1
    assert MSG_DEEPER not in results[-1].feedback


def test_wobble_at_top_is_ignored():
    keys = [(0, 165), (0.3, 157), (0.6, 173), (0.9, 157), (1.2, 173), (1.5, 165)]
    results = run(Squat(), frames(keys))
    assert results[-1].reps == 0
    assert set(states(results)) == {"standing"}


def test_too_fast_rep_not_counted():
    # real rep shape, but the min-duration rule is set above its length
    ex = Squat(SquatConfig(min_rep_ms=5000))
    assert run(ex, frames(CLEAN))[-1].reps == 0
    spike = [(0, 170), (0.5, 170), (0.65, 80), (0.8, 170), (1.3, 170)]
    assert run(Squat(), frames(spike))[-1].reps == 0


def test_frame_rate_independent():
    assert run(Squat(), frames(CLEAN, fps=15))[-1].reps == 1
    assert run(Squat(), frames(CLEAN, fps=30))[-1].reps == 1


# ---------------------------------------------------------------- gating
def test_low_visibility_frames_do_not_crash_or_count():
    ex = Squat()
    r = ex.update(make_pose({}))  # nothing visible
    assert r.reps == 0 and r.feedback
    results = run(ex, frames(CLEAN, vis=0.2))
    assert results[-1].reps == 0 and results[-1].state == "standing"


def test_visibility_loss_mid_rep_aborts_without_phantom_rep():
    ex = Squat()
    out = []
    for p in frames(CLEAN):
        lost = 1.0 <= p.timestamp_ms / 1000 <= 2.8  # lost for the whole bottom of the squat
        out.append(ex.update(squat_pose(90, t=p.timestamp_ms, vis=0.1) if lost else p))
    assert out[-1].reps == 0
    assert out[-1].state == "standing"


def test_no_person_gap_mid_rep_aborts():
    ex = Squat()
    last = None
    for p in frames(CLEAN):
        last = ex.update(None if 1.0 <= p.timestamp_ms / 1000 <= 2.8 else p)
    assert last.reps == 0 and last.state == "standing"


def test_face_on_view_gets_guidance_not_counts():
    pts = {
        L.LEFT_SHOULDER: (350, 300), L.RIGHT_SHOULDER: (650, 300),
        L.LEFT_HIP: (450, 550), L.RIGHT_HIP: (550, 550),
        L.LEFT_KNEE: (450, 720), L.RIGHT_KNEE: (550, 720),
        L.LEFT_ANKLE: (450, 890), L.RIGHT_ANKLE: (550, 890),
    }
    ex = Squat()
    for i in range(10):
        r = ex.update(make_pose(pts, timestamp_ms=i * 33))
    assert MSG_TURN in r.feedback and r.reps == 0


def test_works_with_only_one_side_visible():
    results = run(Squat(), frames(CLEAN, sides=("RIGHT",)))
    assert results[-1].reps == 1
    assert results[-1].debug["side"] == "RIGHT"


# ---------------------------------------------------------------- reset
def test_reset_clears_everything():
    ex = Squat()
    run(ex, frames(CLEAN[:3]))  # stop mid-rep
    assert ex.phase.value != "standing"
    run(ex, frames(CLEAN))
    ex.reset()
    fresh = Squat()
    assert (ex.reps, ex.phase, ex.rep_log, ex.side) == (fresh.reps, fresh.phase, [], None)
    assert ex._filters == {} and ex._last_ts is None and ex._min == fresh._min
    assert run(ex, frames(CLEAN))[-1].reps == 1  # timestamps restart at 0 and it still works


# ---------------------------------------------------------------- form feedback
def between(a, b, on, off):
    """Time-function: ``on`` while a <= seconds <= b, else ``off``."""
    return lambda s: on if a <= s <= b else off


def test_clean_squat_triggers_no_feedback():
    for r in run(Squat(), frames(CLEAN)):
        assert r.feedback == []


def test_forward_lean_message_appears_then_clears():
    results = run(Squat(), frames(CLEAN, trunk_deg=between(1.0, 2.2, 65, 10)))
    assert results[-1].reps == 1  # form faults never block the count
    assert MSG_LEAN not in results[10].feedback  # not before the lean starts (t~0.3 s)
    assert any(MSG_LEAN in r.feedback for r in results)
    assert MSG_LEAN not in results[-1].feedback  # cleared once upright again


def test_knees_past_toes_message_appears_then_clears():
    results = run(Squat(), frames(CLEAN, toe_dx=between(1.0, 2.2, 20, 110)))
    assert any(MSG_KNEES in r.feedback for r in results)
    assert MSG_KNEES not in results[-1].feedback


def test_heel_lift_message_appears_then_clears():
    results = run(Squat(), frames(CLEAN, heel_lift_deg=between(1.0, 2.4, 18, 0)))
    assert any(MSG_HEELS in r.feedback for r in results)
    assert MSG_HEELS not in results[-1].feedback


def test_correct_form_clears_message_mid_rep():
    # lean for 0.8 s at the bottom, then fixed while still squatting: message must drop
    keys = [(0, 170), (0.5, 170), (1.5, 85), (4.0, 85), (5.0, 170), (5.6, 170)]
    results = run(Squat(), frames(keys, trunk_deg=between(1.5, 2.3, 65, 10)))
    shown = [i for i, r in enumerate(results) if MSG_LEAN in r.feedback]
    assert shown
    cleared_at = results[shown[-1] + 1]
    assert cleared_at.state == "bottom" and MSG_LEAN not in cleared_at.feedback


def test_brief_glitch_does_not_flash_a_message():
    results = run(Squat(), frames(CLEAN, trunk_deg=between(1.5, 1.6, 80, 10)))  # ~3 frames
    assert all(MSG_LEAN not in r.feedback for r in results)


def test_form_checks_skipped_when_feet_or_shoulder_missing():
    results = run(Squat(), frames(CLEAN, feet=False, toe_dx=20))
    assert results[-1].reps == 1
    assert all(MSG_KNEES not in r.feedback and MSG_HEELS not in r.feedback for r in results)


def test_messages_follow_priority_order():
    results = run(
        Squat(),
        frames(CLEAN, trunk_deg=between(1.0, 2.4, 65, 10), heel_lift_deg=between(1.0, 2.4, 18, 0)),
    )
    both = [r.feedback for r in results if MSG_LEAN in r.feedback and MSG_HEELS in r.feedback]
    assert both and all(f.index(MSG_LEAN) < f.index(MSG_HEELS) for f in both)


def test_reset_clears_active_messages_and_foot_baseline():
    ex = Squat()
    run(ex, frames(CLEAN[:4], trunk_deg=65))
    assert ex._checks["lean"].active
    ex.reset()
    assert not any(d.active for d in ex._checks.values())
    assert ex._foot_base.value is None and ex._facing == 0


def test_no_feedback_when_standing_still_with_bad_posture():
    # nothing to judge until the person starts squatting
    results = run(Squat(), frames([(0, 170), (2, 170)], trunk_deg=70))
    assert all(r.feedback == [] for r in results)


def test_works_on_either_facing_direction():
    # mirror the whole scene left<->right: a left-facing person gets the same verdicts
    def mirrored(p):
        pts = {lm: (1000 - p.px(lm)[0], p.px(lm)[1]) for lm in L if p.visibility(lm) > 0}
        return make_pose(pts, timestamp_ms=p.timestamp_ms)

    poses = [mirrored(p) for p in frames(CLEAN, toe_dx=between(1.0, 2.2, 20, 110))]
    results = run(Squat(), poses)
    assert results[-1].reps == 1
    assert any(MSG_KNEES in r.feedback for r in results)


# ---------------------------------------------------------------- arming (found on a real clip)
def test_crouch_while_getting_into_position_is_not_a_rep():
    # first frames are already mid-crouch (person walking into frame), then they stand up
    results = run(Squat(), frames([(0, 80), (0.6, 170), (1.5, 170)]))
    assert results[-1].reps == 0 and results[-1].state == "standing"


def test_squat_right_after_appearing_is_skipped_but_later_reps_count():
    early = [(0, 170), (0.05, 170), (0.6, 85), (1.1, 85), (2.0, 170)]
    later = [(t + 2.0 + 0.5, a) for t, a in CLEAN[2:]]
    ex = Squat()
    results = run(ex, frames(early + [(2.5, 170)] + later))
    assert results[-1].reps == 1  # only the squat after settling is counted


def test_feet_cut_off_by_frame_edge_gets_guidance_not_counts():
    pts = {}
    for side in ("LEFT", "RIGHT"):
        pts[L[f"{side}_SHOULDER"]] = (500, 300)
        pts[L[f"{side}_HIP"]] = (500, 550)
        pts[L[f"{side}_KNEE"]] = (500, 770)
        pts[L[f"{side}_ANKLE"]] = (500, 999)  # at the very bottom edge
    r = Squat().update(make_pose(pts))
    assert r.feedback == [MSG_FRAME] and r.reps == 0
