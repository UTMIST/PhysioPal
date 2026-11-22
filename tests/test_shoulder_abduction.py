"""Synthetic pixel-space movements, timed like real Pose input."""

from math import cos, radians, sin

import pytest

from physiopal.exercises.shoulder_abduction import ShoulderAbduction
from physiopal.pose import L
from tests.conftest import make_pose


def arm_points(left=0, right=0, *, left_elbow=180, right_elbow=180):
    points = {L.LEFT_EAR: (400, 200), L.RIGHT_EAR: (600, 200)}
    for angle, bend, direction, shoulder, elbow, wrist, hip in (
        (left, left_elbow, -1, L.LEFT_SHOULDER, L.LEFT_ELBOW, L.LEFT_WRIST, L.LEFT_HIP),
        (right, right_elbow, 1, L.RIGHT_SHOULDER, L.RIGHT_ELBOW, L.RIGHT_WRIST, L.RIGHT_HIP),
    ):
        x, y = 500 + direction * 100, 300
        dx, dy = direction * 120 * sin(radians(angle)), 120 * cos(radians(angle))
        forearm = radians(angle + 180 - bend)
        points[shoulder] = (x, y)
        points[hip] = (x, 550)
        points[elbow] = (x + dx, y + dy)
        points[wrist] = (x + dx + direction * 100 * sin(forearm),
                         y + dy + 100 * cos(forearm))
    return points


def movement(exercise, angles, *, start_ms=0, interval_ms=250):
    results = []
    for i, (left, right) in enumerate(angles):
        pose = make_pose(arm_points(left, right), timestamp_ms=start_ms + i * interval_ms)
        results.append(exercise.update(pose))
    return results


FULL_REP = [0, 45, 90, 90, 60, 0, 0]


@pytest.mark.parametrize("side", ["left", "right"])
def test_full_raise_and_lower_counts_once(side):
    exercise = ShoulderAbduction()
    angles = [(a, 0) if side == "left" else (0, a) for a in FULL_REP]
    results = movement(exercise, angles)
    assert [r.state for r in results] == [
        "DOWN", "RAISING", "TOP", "TOP", "LOWERING", "DOWN", "DOWN"
    ]
    assert [r.reps for r in results] == [0, 0, 0, 0, 0, 1, 1]


def test_partial_raise_is_not_a_rep():
    results = movement(ShoulderAbduction(), [(a, 0) for a in [0, 50, 50, 0, 0]])
    assert results[-1].state == "DOWN"
    assert all(r.reps == 0 for r in results)


def test_both_arms_count_as_one_rep():
    exercise = ShoulderAbduction()
    results = movement(exercise, [(a, a) for a in FULL_REP])
    assert results[-1].reps == 1


@pytest.mark.parametrize("bilateral", [False, True])
def test_rapid_repeated_cycles_are_not_suppressed(bilateral):
    exercise = ShoulderAbduction()
    angles = [(a, a if bilateral else 0) for a in FULL_REP * 2]
    assert movement(exercise, angles, interval_ms=100)[-1].reps == 2


def test_top_hysteresis_does_not_count_until_return_to_down():
    results = movement(ShoulderAbduction(), [(a, 0) for a in [0, 45, 90, 90, 75, 75]])
    assert results[-1].state == "TOP"
    assert all(result.reps == 0 for result in results)


def test_ema_depends_on_elapsed_time_instead_of_sample_count():
    sparse, dense = ShoulderAbduction(), ShoulderAbduction()
    for exercise in [sparse, dense]:
        exercise.update(make_pose(arm_points(), timestamp_ms=0))
    sparse_result = sparse.update(make_pose(arm_points(90), timestamp_ms=100))
    for timestamp in range(20, 101, 20):
        dense_result = dense.update(make_pose(arm_points(90), timestamp_ms=timestamp))
    assert dense_result.debug["left_ema_deg"] == pytest.approx(sparse_result.debug["left_ema_deg"])
    assert dense_result.state == sparse_result.state == "RAISING"


@pytest.mark.parametrize("delay_ms, expected", [(750, 1), (1000, 1), (1250, 2)])
def test_staggered_arm_completions_use_timestamp_window(delay_ms, expected):
    exercise = ShoulderAbduction()
    movement(exercise, [(0, 0), (45, 45), (90, 90), (90, 90), (60, 90)])
    first = exercise.update(make_pose(arm_points(0, 60), timestamp_ms=1250))
    assert first.reps == 1
    last = exercise.update(make_pose(arm_points(), timestamp_ms=1250 + delay_ms))
    assert last.reps == expected


def test_low_visibility_and_no_person_freeze_mid_rep():
    exercise = ShoulderAbduction()
    movement(exercise, [(a, 0) for a in [0, 45, 90, 90]])
    for timestamp in [1000, 1250]:
        result = exercise.update(make_pose(arm_points(), visibility=0.1, timestamp_ms=timestamp))
        assert result.reps == 0
        assert result.state == "TOP"
        assert not result.debug
    assert exercise.update(None).state == "TOP"
    result = movement(exercise, [(60, 0), (0, 0)], start_ms=1500)[-1]
    assert result.reps == 1
    assert exercise.update(None).reps == 1


def test_one_occluded_arm_does_not_block_the_visible_arm():
    exercise = ShoulderAbduction()
    for i, angle in enumerate(FULL_REP):
        points = arm_points(right=angle)
        del points[L.LEFT_ELBOW]
        result = exercise.update(make_pose(points, timestamp_ms=i * 250))
    assert result.reps == 1
    assert "left_elevation_deg" not in result.debug


def test_empty_pose_and_degenerate_arm_freeze_without_reps():
    exercise = ShoulderAbduction()
    movement(exercise, [(a, 0) for a in [0, 45, 90, 90]])
    assert exercise.update(make_pose({}, timestamp_ms=1000)).state == "TOP"
    points = arm_points()
    points[L.LEFT_ELBOW] = points[L.LEFT_SHOULDER]
    result = exercise.update(make_pose(points, timestamp_ms=1250))
    assert result.state == "TOP"
    assert result.reps == 0
    assert "left_elevation_deg" not in result.debug


def test_reset_clears_count_states_smoothing_and_pair_timer():
    exercise = ShoulderAbduction()
    assert movement(exercise, [(a, 0) for a in FULL_REP])[-1].reps == 1
    exercise.reset()
    result = exercise.update(make_pose(arm_points(), timestamp_ms=1600))
    assert result.reps == 0
    assert result.state == "DOWN"
    assert result.debug["left_ema_deg"] == 0
    # The other arm's next rep ends inside the previous session's pairing
    # window: a stale timer would incorrectly suppress it.
    result = movement(exercise, [(0, a) for a in FULL_REP], start_ms=1650, interval_ms=100)[-1]
    assert result.reps == 1
