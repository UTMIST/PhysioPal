"""Synthetic pixel-space movements, timed like real Pose input."""

from dataclasses import replace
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


def rotate_points(points, degrees):
    c, s = cos(radians(degrees)), sin(radians(degrees))
    return {lm: (500 + c * (x - 500) - s * (y - 550),
                 550 + s * (x - 500) + c * (y - 550))
            for lm, (x, y) in points.items()}


@pytest.mark.parametrize("side", ["left", "right"])
def test_bent_elbow_feedback_clears_when_straightened(side):
    exercise = ShoulderAbduction()
    movement(exercise, [(a, a) for a in [0, 45, 90, 90]])
    points = arm_points(90, 90, **{f"{side}_elbow": 120})
    result = exercise.update(make_pose(points, timestamp_ms=1000))
    assert result.state == "TOP"
    assert result.feedback == ["Keep your elbow straight"]
    assert result.debug[f"{side}_elbow_deg"] == pytest.approx(120)
    corrected = exercise.update(make_pose(arm_points(90, 90), timestamp_ms=1033))
    assert "Keep your elbow straight" not in corrected.feedback


def test_two_bent_elbows_produce_one_cue_and_no_cue_when_down():
    exercise = ShoulderAbduction()
    bent = arm_points(90, 90, left_elbow=120, right_elbow=120)
    assert exercise.update(make_pose(bent)).feedback == ["Keep your elbow straight"]
    down = arm_points(left_elbow=120, right_elbow=120)
    assert "Keep your elbow straight" not in exercise.update(
        make_pose(down, timestamp_ms=33)
    ).feedback


def test_head_tilt_feedback_clears_and_is_relative_to_shoulders():
    exercise = ShoulderAbduction()
    points = arm_points(90)
    points[L.RIGHT_EAR] = (600, 260)
    result = exercise.update(make_pose(points))
    assert "Keep your head level" in result.feedback
    assert result.debug["head_tilt_deg"] > 12
    # Rotating the whole body leaves ear and shoulder lines parallel.
    corrected = rotate_points(arm_points(90), 15)
    result = exercise.update(make_pose(corrected, timestamp_ms=33))
    assert "Keep your head level" not in result.feedback
    assert result.debug["left_elevation_deg"] == pytest.approx(90)


def test_shrug_uses_down_baseline_and_clears_when_relaxed():
    exercise = ShoulderAbduction()
    exercise.update(make_pose(arm_points()))
    shrugged = arm_points(90, 90)
    for lm in [L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_ELBOW, L.RIGHT_ELBOW,
               L.LEFT_WRIST, L.RIGHT_WRIST]:
        x, y = shrugged[lm]
        shrugged[lm] = (x, y - 30)
    result = exercise.update(make_pose(shrugged, timestamp_ms=250))
    assert result.feedback == ["Relax your shoulders, don't shrug"]
    corrected = exercise.update(make_pose(arm_points(90, 90), timestamp_ms=283))
    assert "Relax your shoulders, don't shrug" not in corrected.feedback


def test_shrug_ratio_is_invariant_to_camera_scale():
    exercise = ShoulderAbduction()
    exercise.update(make_pose(arm_points()))
    points = {lm: (x * 0.7, y * 0.7) for lm, (x, y) in arm_points(90, 90).items()}
    result = exercise.update(make_pose(points, timestamp_ms=250))
    assert "Relax your shoulders, don't shrug" not in result.feedback


def test_reset_discards_shrug_baseline_and_requires_down_calibration():
    exercise = ShoulderAbduction()
    exercise.update(make_pose(arm_points()))
    exercise.reset()
    raised = exercise.update(make_pose(arm_points(90), timestamp_ms=250))
    assert "left_shrug_baseline" not in raised.debug
    # A new person/camera position has a larger resting ear-to-shoulder gap.
    down = arm_points()
    down[L.LEFT_EAR], down[L.RIGHT_EAR] = (400, 100), (600, 100)
    exercise.update(make_pose(down, timestamp_ms=500))
    points = arm_points(90, 90)
    points[L.LEFT_EAR], points[L.RIGHT_EAR] = down[L.LEFT_EAR], down[L.RIGHT_EAR]
    for lm in [L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_ELBOW, L.RIGHT_ELBOW,
               L.LEFT_WRIST, L.RIGHT_WRIST]:
        x, y = points[lm]
        points[lm] = (x, y - 60)
    result = exercise.update(make_pose(points, timestamp_ms=750))
    assert "Relax your shoulders, don't shrug" in result.feedback


def test_excessive_elevation_feedback_clears_before_ema_catches_up():
    exercise = ShoulderAbduction()
    exercise.update(make_pose(arm_points(140)))
    result = exercise.update(make_pose(arm_points(140), timestamp_ms=250))
    assert "Stop at shoulder height" in result.feedback
    corrected = exercise.update(make_pose(arm_points(90), timestamp_ms=283))
    assert corrected.debug["left_ema_deg"] > 120
    assert "Stop at shoulder height" not in corrected.feedback


def test_trunk_lean_feedback_clears_and_does_not_change_elevation():
    exercise = ShoulderAbduction()
    points = rotate_points(arm_points(90), 20)
    result = exercise.update(make_pose(points))
    assert "Keep your body upright" in result.feedback
    assert result.debug["trunk_lean_deg"] == pytest.approx(20)
    assert result.debug["left_elevation_deg"] == pytest.approx(90)
    corrected = exercise.update(make_pose(arm_points(90), timestamp_ms=33))
    assert "Keep your body upright" not in corrected.feedback
    down = exercise.update(make_pose(rotate_points(arm_points(), 20), timestamp_ms=66))
    assert "Keep your body upright" not in down.feedback


def test_unequal_heights_only_checked_when_both_arms_raised():
    exercise = ShoulderAbduction()
    result = exercise.update(make_pose(arm_points(90, 60)))
    assert "Raise both arms evenly" in result.feedback
    assert result.debug["arm_difference_deg"] == pytest.approx(30)
    corrected = exercise.update(make_pose(arm_points(90, 90), timestamp_ms=33))
    assert "Raise both arms evenly" not in corrected.feedback
    single = exercise.update(make_pose(arm_points(90), timestamp_ms=66))
    assert "Raise both arms evenly" not in single.feedback


@pytest.mark.parametrize("missing", [L.LEFT_WRIST, L.LEFT_EAR, L.LEFT_HIP])
def test_missing_form_landmarks_do_not_emit_stale_feedback(missing):
    exercise = ShoulderAbduction()
    points = arm_points(140, left_elbow=120)
    points[L.RIGHT_EAR] = (600, 260)
    exercise.update(make_pose(points))
    del points[missing]
    result = exercise.update(make_pose(points, timestamp_ms=33))
    if missing in (L.LEFT_WRIST, L.LEFT_HIP):
        assert "Keep your elbow straight" not in result.feedback
    if missing == L.LEFT_EAR:
        assert "Keep your head level" not in result.feedback
    if missing == L.LEFT_HIP:
        assert "Stop at shoulder height" not in result.feedback


def test_non_square_frame_uses_pixels_for_elevation_and_elbow_angles():
    pose = make_pose(arm_points(60, left_elbow=120))
    wide_pose = replace(pose, width=1600, height=900, landmarks=tuple(
        replace(lm, x=lm.x * 1000 / 1600, y=lm.y * 1000 / 900) for lm in pose.landmarks
    ))
    result = ShoulderAbduction().update(wide_pose)
    assert result.debug["left_elevation_deg"] == pytest.approx(60)
    assert result.debug["left_elbow_deg"] == pytest.approx(120)
