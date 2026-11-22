"""Torso-relative shoulder abduction, independently tracked for each real arm."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np

from ..pose import L, Pose
from .base import Exercise, ExerciseResult
from .registry import register

DOWN_ANGLE_DEG = 30.0
TOP_ANGLE_DEG = 80.0
LOWERING_ANGLE_DEG = 70.0
EMA_TIME_CONSTANT_MS = 100.0
PAIRED_REP_WINDOW_MS = 1000
VISIBILITY_THRESHOLD = 0.5
MIN_VECTOR_LENGTH_PX = 1e-6
MIN_STRAIGHT_ELBOW_DEG = 160.0
MAX_HEAD_TILT_DEG = 12.0
MAX_SHRUG_DISTANCE_DROP = 0.20
MAX_ELEVATION_DEG = 120.0
MAX_TRUNK_LEAN_DEG = 10.0
MAX_ARM_DIFFERENCE_DEG = 15.0

# Person's real left/right, independent of the mirrored webcam overlay.
ARM_LANDMARKS = {
    "left": (L.LEFT_SHOULDER, L.LEFT_ELBOW, L.LEFT_HIP, L.LEFT_WRIST, L.LEFT_EAR),
    "right": (L.RIGHT_SHOULDER, L.RIGHT_ELBOW, L.RIGHT_HIP, L.RIGHT_WRIST, L.RIGHT_EAR),
}
PHASE_PRIORITY = {"DOWN": 0, "RAISING": 1, "LOWERING": 2, "TOP": 3}


def _angle(a: np.ndarray, b: np.ndarray) -> float | None:
    """Unsigned pixel-vector angle; coincident/nonfinite points are not evidence."""
    a_length, b_length = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if (not np.isfinite(a_length) or not np.isfinite(b_length)
            or min(a_length, b_length) <= MIN_VECTOR_LENGTH_PX):
        return None
    cosine = float(np.dot(a / a_length, b / b_length))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


@dataclass
class _Arm:
    state: str = "DOWN"
    ema: float | None = None
    timestamp_ms: int | None = None

    def advance(self, elevation: float, timestamp_ms: int) -> bool:
        if self.ema is None:
            self.ema = elevation
        else:
            elapsed = max(0, timestamp_ms - self.timestamp_ms)
            alpha = 1.0 - exp(-elapsed / EMA_TIME_CONSTANT_MS)
            self.ema += alpha * (elevation - self.ema)
        self.timestamp_ms = timestamp_ms

        if self.state == "DOWN" and self.ema > DOWN_ANGLE_DEG:
            self.state = "RAISING"
        elif self.state == "RAISING":
            if self.ema > TOP_ANGLE_DEG:
                self.state = "TOP"
            elif self.ema < DOWN_ANGLE_DEG:
                self.state = "DOWN"
        elif self.state == "TOP" and self.ema < LOWERING_ANGLE_DEG:
            self.state = "LOWERING"
        elif self.state == "LOWERING" and self.ema < DOWN_ANGLE_DEG:
            self.state = "DOWN"
            return True
        return False


@register
class ShoulderAbduction(Exercise):
    name = "shoulder_abduction"
    display_name = "Shoulder Abduction"

    def reset(self) -> None:
        self.reps = 0
        self._arms = {side: _Arm() for side in ARM_LANDMARKS}
        self._last_rep_ms: int | None = None
        self._paired_sides: set[str] = set()
        self._shrug_baseline: dict[str, float] | None = None

    def _state(self) -> str:
        return max((arm.state for arm in self._arms.values()), key=PHASE_PRIORITY.get)

    def _complete_rep(self, side: str, timestamp_ms: int) -> None:
        # Only the other arm can join a counted rep. Fast repeats of the same
        # arm still count, and a suppressed partner never extends the window.
        if (self._last_rep_ms is not None and side not in self._paired_sides
                and 0 <= timestamp_ms - self._last_rep_ms <= PAIRED_REP_WINDOW_MS):
            self._paired_sides.add(side)
            return
        self.reps += 1
        self._last_rep_ms = timestamp_ms
        self._paired_sides = {side}

    def update(self, pose: Pose | None) -> ExerciseResult:
        if pose is None:
            return ExerciseResult(
                reps=self.reps, state=self._state(), feedback=["No person detected"]
            )
        return self.step(pose)

    def step(self, pose: Pose) -> ExerciseResult:
        debug = {}
        elevations = {}
        for side, (shoulder, elbow, hip, _wrist, _ear) in ARM_LANDMARKS.items():
            if not pose.visible([shoulder, elbow, hip], threshold=VISIBILITY_THRESHOLD):
                continue
            # Supplement of (hip -> shoulder, shoulder -> elbow): down = 0,
            # shoulder height = 90. Equivalent to using shoulder -> hip.
            elevation = _angle(pose.px(hip) - pose.px(shoulder),
                               pose.px(elbow) - pose.px(shoulder))
            if elevation is None:
                continue
            elevations[side] = elevation
            arm = self._arms[side]
            if arm.advance(elevation, pose.timestamp_ms):
                self._complete_rep(side, pose.timestamp_ms)
            debug[f"{side}_elevation_deg"] = elevation
            debug[f"{side}_ema_deg"] = arm.ema
        feedback = self._form_feedback(pose, elevations, debug)
        return ExerciseResult(
            reps=self.reps, state=self._state(), feedback=feedback, debug=debug
        )

    def _shrug_ratios(self, pose: Pose) -> dict[str, float]:
        if not pose.visible([L.LEFT_SHOULDER, L.RIGHT_SHOULDER],
                            threshold=VISIBILITY_THRESHOLD):
            return {}
        width = float(np.linalg.norm(pose.px(L.LEFT_SHOULDER) - pose.px(L.RIGHT_SHOULDER)))
        if not np.isfinite(width) or width <= MIN_VECTOR_LENGTH_PX:
            return {}
        ratios = {}
        for side, (shoulder, _elbow, _hip, _wrist, ear) in ARM_LANDMARKS.items():
            if pose.visible([ear], threshold=VISIBILITY_THRESHOLD):
                distance = float(np.linalg.norm(pose.px(shoulder) - pose.px(ear)))
                if np.isfinite(distance):
                    ratios[side] = distance / width
        return ratios

    def _form_feedback(self, pose: Pose, elevations: dict[str, float],
                       debug: dict[str, float | None]) -> list[str]:
        # Rebuild cues using this frame's raw geometry, never latched phase or
        # smoothed angles: correcting form must clear the corresponding cue.
        feedback = []
        raised = {side for side, angle in elevations.items() if angle > DOWN_ANGLE_DEG}
        for side in elevations:
            shoulder, elbow, _hip, wrist, _ear = ARM_LANDMARKS[side]
            if pose.visible([wrist], threshold=VISIBILITY_THRESHOLD):
                elbow_angle = _angle(pose.px(shoulder) - pose.px(elbow),
                                     pose.px(wrist) - pose.px(elbow))
                if elbow_angle is not None:
                    debug[f"{side}_elbow_deg"] = elbow_angle
                    if side in raised and elbow_angle < MIN_STRAIGHT_ELBOW_DEG:
                        feedback.append("Keep your elbow straight")

        if pose.visible([L.LEFT_EAR, L.RIGHT_EAR, L.LEFT_SHOULDER, L.RIGHT_SHOULDER],
                        threshold=VISIBILITY_THRESHOLD):
            tilt = _angle(pose.px(L.RIGHT_EAR) - pose.px(L.LEFT_EAR),
                          pose.px(L.RIGHT_SHOULDER) - pose.px(L.LEFT_SHOULDER))
            if tilt is not None:
                tilt = min(tilt, 180.0 - tilt)  # compare lines, not their direction
                debug["head_tilt_deg"] = tilt
                if tilt > MAX_HEAD_TILT_DEG:
                    feedback.append("Keep your head level")

        ratios = self._shrug_ratios(pose)
        if (self._shrug_baseline is None and len(elevations) == len(self._arms)
                and len(ratios) == len(self._arms)
                and all(self._arms[side].state == "DOWN" and angle < DOWN_ANGLE_DEG
                        for side, angle in elevations.items())
                and all(ratio > 0 for ratio in ratios.values())):
            self._shrug_baseline = ratios.copy()
        for side, ratio in ratios.items():
            debug[f"{side}_ear_ratio"] = ratio
            if self._shrug_baseline is not None:
                baseline = self._shrug_baseline[side]
                debug[f"{side}_shrug_baseline"] = baseline
                if side in raised and ratio < baseline * (1.0 - MAX_SHRUG_DISTANCE_DROP):
                    feedback.append("Relax your shoulders, don't shrug")

        if any(angle > MAX_ELEVATION_DEG for angle in elevations.values()):
            feedback.append("Stop at shoulder height")

        if pose.visible([L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP, L.RIGHT_HIP],
                        threshold=VISIBILITY_THRESHOLD):
            shoulder_midpoint = (pose.px(L.LEFT_SHOULDER) + pose.px(L.RIGHT_SHOULDER)) / 2
            hip_midpoint = (pose.px(L.LEFT_HIP) + pose.px(L.RIGHT_HIP)) / 2
            lean = _angle(shoulder_midpoint - hip_midpoint, np.array([0.0, -1.0]))
            if lean is not None:
                debug["trunk_lean_deg"] = lean
                if raised and lean > MAX_TRUNK_LEAN_DEG:
                    feedback.append("Keep your body upright")

        if len(raised) == len(self._arms):
            difference = abs(elevations["left"] - elevations["right"])
            debug["arm_difference_deg"] = difference
            if difference > MAX_ARM_DIFFERENCE_DEG:
                feedback.append("Raise both arms evenly")
        return list(dict.fromkeys(feedback))
