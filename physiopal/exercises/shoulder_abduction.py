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
        for side, (shoulder, elbow, hip, _wrist, _ear) in ARM_LANDMARKS.items():
            if not pose.visible([shoulder, elbow, hip], threshold=VISIBILITY_THRESHOLD):
                continue
            # Supplement of (hip -> shoulder, shoulder -> elbow): down = 0,
            # shoulder height = 90. Equivalent to using shoulder -> hip.
            elevation = _angle(pose.px(hip) - pose.px(shoulder),
                               pose.px(elbow) - pose.px(shoulder))
            if elevation is None:
                continue
            arm = self._arms[side]
            if arm.advance(elevation, pose.timestamp_ms):
                self._complete_rep(side, pose.timestamp_ms)
            debug[f"{side}_elevation_deg"] = elevation
            debug[f"{side}_ema_deg"] = arm.ema
        return ExerciseResult(reps=self.reps, state=self._state(), debug=debug)
