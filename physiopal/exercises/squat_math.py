"""Pure geometry for the squat. No state, no Pose dependency: every input is a 2D point
in pixels (``pose.px(...)``), where image y points DOWN."""

from __future__ import annotations

import math

import numpy as np

UP = np.array([0.0, -1.0])  # "up" in image coordinates


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at ``b`` between rays b->a and b->c, in degrees (0..180).

    Returns NaN if a ray has zero length (coincident points), so callers can gate on it.
    """
    u = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return math.nan
    cos = float(np.dot(u, v) / (nu * nv))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def trunk_lean_deg(hip: np.ndarray, shoulder: np.ndarray) -> float:
    """Angle of the hip->shoulder line from straight up, in degrees (0 = upright)."""
    v = np.asarray(shoulder, dtype=float) - np.asarray(hip, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-9:
        return math.nan
    cos = float(np.dot(v, UP) / n)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def view_ratio(left_shoulder: np.ndarray, right_shoulder: np.ndarray, mid_hip: np.ndarray) -> float:
    """Shoulder width / torso length. ~0.3 side-on, ~0.6+ face-on. NaN if torso has no length."""
    ls = np.asarray(left_shoulder, dtype=float)
    rs = np.asarray(right_shoulder, dtype=float)
    torso = np.linalg.norm((ls + rs) / 2.0 - np.asarray(mid_hip, dtype=float))
    if torso < 1e-9:
        return math.nan
    return float(abs(ls[0] - rs[0]) / torso)


def knee_advance(knee: np.ndarray, toe: np.ndarray, ankle: np.ndarray, facing: int) -> float:
    """How far the knee is ahead of the toe, in shank lengths (>0 = past the toes).

    ``facing`` is +1 if the person faces image-right, -1 if image-left.
    """
    shank = np.linalg.norm(np.asarray(knee, dtype=float) - np.asarray(ankle, dtype=float))
    if shank < 1e-9:
        return math.nan
    return float(facing * (knee[0] - toe[0]) / shank)


def foot_pitch_deg(heel: np.ndarray, toe: np.ndarray) -> float:
    """Pitch of the heel->toe line; grows when the heel rises (toe lower in image than heel)."""
    dx = abs(float(toe[0] - heel[0]))
    dy = float(toe[1] - heel[1])  # y down: heel raised => toe.y - heel.y larger
    return math.degrees(math.atan2(dy, max(dx, 1e-9)))
