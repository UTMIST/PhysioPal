"""Unit tests for the squat's pure maths and timestamp-driven filters."""

import math

import numpy as np
import pytest

from physiopal.exercises.squat_filters import Debounce, TimeEMA
from physiopal.exercises.squat_math import (
    angle_deg,
    foot_pitch_deg,
    knee_advance,
    trunk_lean_deg,
    view_ratio,
)


def test_angle_right_angle_and_straight():
    assert angle_deg((0, 1), (0, 0), (1, 0)) == pytest.approx(90)
    assert angle_deg((0, -1), (0, 0), (0, 1)) == pytest.approx(180)


def test_angle_clips_rounding_and_handles_zero_length():
    assert angle_deg((1, 1), (0, 0), (2, 2)) == pytest.approx(0, abs=1e-3)  # no NaN from acos
    assert math.isnan(angle_deg((0, 0), (0, 0), (1, 1)))


def test_trunk_lean():
    hip = np.array([500.0, 500.0])
    assert trunk_lean_deg(hip, (500, 300)) == pytest.approx(0)  # shoulder straight above
    assert trunk_lean_deg(hip, (700, 300)) == pytest.approx(45)  # leaning to image-right
    assert trunk_lean_deg(hip, (300, 300)) == pytest.approx(45)  # sign-free
    assert trunk_lean_deg(hip, (700, 500)) == pytest.approx(90)


def test_view_ratio_matches_standing_pose_geometry():
    # standing_pose: shoulders at x=460/540, y=300; hips y=550 -> 80 / 250
    assert view_ratio((460, 300), (540, 300), (500, 550)) == pytest.approx(0.32)
    assert view_ratio((300, 300), (700, 300), (500, 550)) > 0.6


def test_knee_advance_sign_follows_facing():
    knee, toe, ankle = (600, 700), (580, 890), (500, 890)
    assert knee_advance(knee, toe, ankle, +1) > 0  # facing right, knee past the toe
    assert knee_advance(knee, toe, ankle, -1) < 0  # facing left: same points, knee behind
    assert knee_advance((560, 700), toe, ankle, +1) < 0


def test_foot_pitch_grows_when_heel_rises():
    flat = foot_pitch_deg((500, 890), (600, 890))
    raised = foot_pitch_deg((500, 860), (600, 890))
    assert flat == pytest.approx(0)
    assert raised > 10


def test_ema_converges_and_is_framerate_independent():
    def run(dt):
        f = TimeEMA(tau_ms=70)
        f.update([0.0, 0.0], 0)
        out = None
        for t in range(dt, 301, dt):
            out = f.update([100.0, 0.0], t)
        return out[0]

    assert 0 < run(33) < 100
    assert run(33) == pytest.approx(run(10), abs=3)  # same elapsed time -> similar result
    assert run(30) > 95  # ~4 tau later it has nearly caught up


def test_ema_reseeds_after_gap_and_ignores_stale_timestamps():
    f = TimeEMA(tau_ms=70, max_gap_ms=1000)
    f.update([0.0, 0.0], 0)
    assert f.update([50.0, 50.0], 5000) == pytest.approx([50, 50])  # jumped, not blended
    before = f.update([60.0, 60.0], 5033).copy()
    assert f.update([999.0, 999.0], 5033) == pytest.approx(before)  # duplicate ts ignored


def test_ema_reset():
    f = TimeEMA()
    f.update([1.0, 1.0], 0)
    f.reset()
    assert f.update([9.0, 9.0], 10) == pytest.approx([9, 9])


def test_debounce_needs_sustained_condition_to_raise_and_clear():
    d = Debounce(on_ms=250, off_ms=400)
    assert not d.update(True, 0)
    assert not d.update(True, 200)
    assert d.update(True, 250)  # raised
    assert d.update(False, 300)  # still on during off delay
    assert d.update(False, 600)
    assert not d.update(False, 700)  # cleared after 400 ms


def test_debounce_ignores_flicker_and_resets():
    d = Debounce(on_ms=250, off_ms=400)
    for t in range(0, 1000, 50):  # alternating true/false never lasts 250 ms
        assert not d.update(t % 100 == 0, t)
    d.update(True, 1000)
    d.update(True, 1300)
    assert d.active
    d.reset()
    assert not d.active
