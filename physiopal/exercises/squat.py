"""Squat. Owner: Kahn Shah

Designed for a LATERAL (side-on) camera view: the person stands sideways to the webcam,
whole body in frame. The knee angle (hip-knee-ankle, from ``pose.px()``) drives a small
phase machine; a rep is counted when the person returns to standing after reaching depth.

Face-on views are detected (shoulder width vs torso length) and answered with guidance,
not counted: a 2D knee angle is foreshortened from the front.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from ..pose import L, Pose
from .base import Exercise, ExerciseResult
from .registry import register
from .squat_filters import Debounce, TimeEMA
from .squat_math import angle_deg, foot_pitch_deg, knee_advance, trunk_lean_deg, view_ratio


@dataclass(frozen=True)
class SquatConfig:
    """Every tunable number in one place. Angles in degrees, times in ms."""

    vis: float = 0.5  # min landmark visibility to trust a point
    tau_ms: float = 70.0  # landmark smoothing time constant
    top: float = 155.0  # knee angle at/above which the person is standing again
    leave: float = 145.0  # dropping below this starts a descent (gap to ``top`` = hysteresis)
    depth: float = 100.0  # knee angle at/below which the squat is deep enough to count
    delta: float = 8.0  # move this far against the running extreme to call it a reversal
    min_rep_ms: int = 600  # faster than this is noise, not a rep
    dropout_ms: int = 1000  # a longer gap in good frames aborts the rep in progress
    lateral_max_ratio: float = 0.45  # shoulder-width/torso-length at or below = side-on
    side_switch_margin: float = 0.15  # visibility lead needed to change the tracked side
    msg_hold_ms: int = 2500  # how long the "squat deeper" cue stays up
    arm_ms: int = 300  # must stand steadily in view this long before a rep can start
    # form checks (lateral view). Starting values: tune on recorded clips.
    trunk_max: float = 50.0  # trunk lean from vertical above this = "chest up"
    knee_adv_max: float = 0.10  # knee ahead of the toe, in shank lengths
    heel_lift_max: float = 10.0  # foot pitch above its standing baseline, degrees
    check_on_ms: int = 250  # a fault must persist this long before a message appears
    heel_on_ms: int = 400  # heel landmarks are noisier, so wait longer
    check_off_ms: int = 400  # a message clears after the fault has been gone this long


class Phase(StrEnum):
    STANDING = "standing"
    DESCENDING = "descending"
    BOTTOM = "bottom"
    ASCENDING = "ascending"


@dataclass
class RepStats:
    """One finished attempt (counted or rejected), kept for debugging and tuning."""

    min_knee: float
    duration_ms: int
    counted: bool


# shoulder, hip, knee, ankle for each side of the body
SIDES: dict[str, tuple[L, L, L, L]] = {
    "LEFT": (L.LEFT_SHOULDER, L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE),
    "RIGHT": (L.RIGHT_SHOULDER, L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE),
}

FEET: dict[str, tuple[L, L]] = {  # heel, toe
    "LEFT": (L.LEFT_HEEL, L.LEFT_FOOT_INDEX),
    "RIGHT": (L.RIGHT_HEEL, L.RIGHT_FOOT_INDEX),
}

MSG_NOT_VISIBLE = "Move so your whole side is in view"
MSG_TURN = "Turn sideways to the camera"
MSG_FRAME = "Step back so your feet are in frame"
MSG_DEEPER = "Squat deeper"
MSG_LEAN = "Chest up"
MSG_KNEES = "Sit hips back"
MSG_HEELS = "Keep heels down"
# form checks in priority order (the overlay only shows the first three messages)
CHECKS = (("lean", MSG_LEAN), ("knees", MSG_KNEES), ("heels", MSG_HEELS))


@register
class Squat(Exercise):
    name = "squat"
    display_name = "Squat"

    def __init__(self, config: SquatConfig | None = None) -> None:
        self.cfg = config or SquatConfig()
        super().__init__()  # calls reset()

    def reset(self) -> None:
        """Clear every piece of state (reps, phase, smoothing buffers, latched messages)."""
        self.reps = 0
        self.phase = Phase.STANDING
        self.rep_log: list[RepStats] = []
        self.side: str | None = None
        self._filters: dict[L, TimeEMA] = {}
        self._view_filter = TimeEMA(self.cfg.tau_ms * 3, self.cfg.dropout_ms)
        self._last_ts: int | None = None  # time of the last frame we fully processed
        self._rep_start = 0
        self._min = math.inf  # lowest knee angle this rep
        self._ext = math.inf  # running extreme used to detect reversals
        self._depth_msg_until = -1
        self._armed = False  # True once standing steadily in view; a rep can only start armed
        self._stand_since: int | None = None
        c = self.cfg
        self._checks = {
            "lean": Debounce(c.check_on_ms, c.check_off_ms),
            "knees": Debounce(c.check_on_ms, c.check_off_ms),
            "heels": Debounce(c.heel_on_ms, c.check_off_ms),
        }
        self._facing = 0  # +1 faces image-right, -1 image-left, 0 unknown (latched while standing)
        self._foot_base = TimeEMA(500.0, c.dropout_ms)  # standing foot pitch (heel-lift baseline)

    # ------------------------------------------------------------------ per frame
    def step(self, pose: Pose) -> ExerciseResult:
        cfg = self.cfg
        t = pose.timestamp_ms

        # Long gap since the last good frame: whatever rep was in progress is unreliable.
        if self._last_ts is not None and t - self._last_ts > cfg.dropout_ms:
            self._abort_rep()

        self._select_side(pose)
        shoulder, hip, knee, ankle = SIDES[self.side]
        if not pose.visible((hip, knee, ankle), cfg.vis):
            return self._lost(t, MSG_NOT_VISIBLE)
        if not self._in_frame(pose, (hip, knee, ankle)):
            return self._lost(t, MSG_FRAME)
        if not self._is_side_on(pose, t):
            return self._lost(t, MSG_TURN)

        pts = {lm: self._smooth(pose, lm, t) for lm in (hip, knee, ankle)}
        theta = angle_deg(pts[hip], pts[knee], pts[ankle])
        if math.isnan(theta):
            return self._lost(t, MSG_NOT_VISIBLE)

        self._advance_phase(theta, t)
        feats = self._form_features(pose, t, shoulder, pts[hip], pts[knee], pts[ankle])
        self._run_checks(feats, t)
        self._last_ts = t
        return self._result(t, knee=theta, feats=feats)

    # ------------------------------------------------------------------ gating
    def _select_side(self, pose: Pose) -> None:
        """Track the better-seen side. Only switch while standing, and only on a clear lead."""
        score = {
            s: sum(pose.visibility(lm) for lm in lms) / len(lms) for s, lms in SIDES.items()
        }
        best = max(score, key=score.get)
        if self.side is None:
            self.side = best
        elif (
            best != self.side
            and self.phase is Phase.STANDING
            and score[best] - score[self.side] >= self.cfg.side_switch_margin
        ):
            self.side = best
            self._filters.clear()  # smoothing history belongs to the old leg
            self._facing = 0
            self._foot_base.reset()

    def _in_frame(self, pose: Pose, lms) -> bool:
        """Points must be inside the image and really present (not guessed off-screen)."""
        return all(
            0.0 <= pose[lm].x <= 1.0 and 0.0 <= pose[lm].y <= 0.99
            and pose[lm].presence >= self.cfg.vis
            for lm in lms
        )

    def _lost(self, t: int, message: str) -> ExerciseResult:
        """Tracking isn't trustworthy: show guidance and require re-arming before a new rep."""
        self._armed = False
        self._stand_since = None
        return self._result(t, guidance=message)

    def _is_side_on(self, pose: Pose, t: int) -> bool:
        """False when the person faces the camera. If we can't tell, assume side-on."""
        needed = (L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP, L.RIGHT_HIP)
        if not pose.visible(needed, self.cfg.vis):
            return True
        mid_hip = (pose.px(L.LEFT_HIP) + pose.px(L.RIGHT_HIP)) / 2
        r = view_ratio(pose.px(L.LEFT_SHOULDER), pose.px(L.RIGHT_SHOULDER), mid_hip)
        if math.isnan(r):
            return True
        return float(self._view_filter.update([r], t)[0]) <= self.cfg.lateral_max_ratio

    def _smooth(self, pose: Pose, lm: L, t: int):
        f = self._filters.get(lm)
        if f is None:
            f = self._filters[lm] = TimeEMA(self.cfg.tau_ms, self.cfg.dropout_ms)
        return f.update(pose.px(lm), t)

    # ------------------------------------------------------------------ phase machine
    def _abort_rep(self) -> None:
        self.phase = Phase.STANDING
        self._min = self._ext = math.inf
        self._armed = False
        self._stand_since = None
        for deb in self._checks.values():
            deb.reset()

    def _advance_phase(self, theta: float, t: int) -> None:
        cfg = self.cfg
        if self.phase is Phase.STANDING:
            if not self._armed:
                # e.g. just walked into frame or tracking came back mid-movement: wait until
                # the person has been standing upright for a moment before judging any rep
                if theta < cfg.leave:  # still squatted / crouched
                    self._stand_since = None
                elif self._stand_since is None:
                    self._stand_since = t
                elif t - self._stand_since >= cfg.arm_ms:
                    self._armed = True
                return
            if theta < cfg.leave:  # between leave and top: wobble zone, ignored
                self.phase = Phase.DESCENDING
                self._rep_start = t
                self._min = self._ext = theta
            return

        self._min = min(self._min, theta)
        if theta >= cfg.top:
            self._finish_rep(t)
        elif self.phase is Phase.DESCENDING:
            self._ext = min(self._ext, theta)
            if theta <= cfg.depth:
                self.phase = Phase.BOTTOM
            elif theta - self._ext >= cfg.delta:  # turned around before reaching depth
                self.phase, self._ext = Phase.ASCENDING, theta
        elif self.phase is Phase.BOTTOM:
            self._ext = min(self._ext, theta)
            if theta - self._ext >= cfg.delta:
                self.phase, self._ext = Phase.ASCENDING, theta
        elif self.phase is Phase.ASCENDING:
            self._ext = max(self._ext, theta)
            if self._ext - theta >= cfg.delta:  # dropped back down: same rep continues
                self.phase, self._ext = Phase.DESCENDING, theta

    def _finish_rep(self, t: int) -> None:
        cfg = self.cfg
        duration = t - self._rep_start
        deep = self._min <= cfg.depth
        counted = deep and duration >= cfg.min_rep_ms
        if counted:
            self.reps += 1
            self._depth_msg_until = -1
        elif not deep:
            self._depth_msg_until = t + cfg.msg_hold_ms
        self.rep_log.append(RepStats(self._min, duration, counted))
        self.phase = Phase.STANDING
        self._min = self._ext = math.inf

    # ------------------------------------------------------------------ form checks
    def _form_features(self, pose: Pose, t: int, shoulder: L, hip, knee, ankle) -> dict:
        """Optional measurements; a key is absent when its landmarks aren't trustworthy."""
        cfg = self.cfg
        feats: dict[str, float] = {}
        if pose.visible((shoulder,), cfg.vis):
            feats["trunk"] = trunk_lean_deg(hip, self._smooth(pose, shoulder, t))

        heel_lm, toe_lm = FEET[self.side]
        if pose.visible((heel_lm, toe_lm), cfg.vis):
            heel, toe = self._smooth(pose, heel_lm, t), self._smooth(pose, toe_lm, t)
            pitch = foot_pitch_deg(heel, toe)
            if self.phase is Phase.STANDING:
                if abs(toe[0] - heel[0]) > 5:  # latch which way the person faces
                    self._facing = 1 if toe[0] > heel[0] else -1
                self._foot_base.update([pitch], t)
            elif self._foot_base.value is not None:
                feats["heel_lift"] = pitch - float(self._foot_base.value[0])
            if self._facing:
                feats["knee_adv"] = knee_advance(knee, toe, ankle, self._facing)
        return feats

    def _run_checks(self, feats: dict, t: int) -> None:
        """Faults -> debounced on/off flags. Only judged mid-rep; clears once standing."""
        cfg = self.cfg
        faults = {
            "lean": (feats.get("trunk"), cfg.trunk_max),
            "knees": (feats.get("knee_adv"), cfg.knee_adv_max),
            "heels": (feats.get("heel_lift"), cfg.heel_lift_max),
        }
        for key, (value, limit) in faults.items():
            if self.phase is Phase.STANDING:
                self._checks[key].update(False, t)
            elif value is not None and not math.isnan(value):
                self._checks[key].update(value > limit, t)
            # else: can't measure right now, so hold the current message state

    # ------------------------------------------------------------------ output
    def _result(self, t: int, knee: float | None = None, guidance: str | None = None,
                feats: dict | None = None):
        feedback = [guidance] if guidance else []
        if not guidance:
            feedback += [msg for key, msg in CHECKS if self._checks[key].active]
            if t < self._depth_msg_until:
                feedback.append(MSG_DEEPER)
        debug: dict = {"side": self.side or "-"}
        if knee is not None:
            debug["knee"] = knee
        for key, value in (feats or {}).items():
            debug[key] = value
        if self.phase is not Phase.STANDING:
            debug["min_knee"] = self._min
        return ExerciseResult(
            reps=self.reps, state=self.phase.value, feedback=feedback, debug=debug
        )
