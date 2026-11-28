"""Small stateful helpers for the squat, all driven by explicit timestamps (ms)
so behaviour doesn't depend on the frame rate."""

from __future__ import annotations

import math

import numpy as np


class TimeEMA:
    """Exponential smoothing whose weight depends on elapsed time, not frame count.

    alpha = 1 - exp(-dt / tau). A gap longer than ``max_gap_ms`` (or a non-increasing
    timestamp) re-seeds the filter with the raw value instead of blending across it.
    """

    def __init__(self, tau_ms: float = 70.0, max_gap_ms: float = 1000.0) -> None:
        self.tau_ms = tau_ms
        self.max_gap_ms = max_gap_ms
        self.reset()

    def reset(self) -> None:
        self._value: np.ndarray | None = None
        self._t: int | None = None

    @property
    def value(self) -> np.ndarray | None:
        """Current estimate, or None before the first update."""
        return self._value

    def update(self, value, t_ms: int) -> np.ndarray:
        x = np.asarray(value, dtype=float)
        if self._value is None or self._t is None:
            self._value = x.copy()
        else:
            dt = t_ms - self._t
            if dt <= 0:
                return self._value  # duplicate / out-of-order frame: keep the estimate
            if dt > self.max_gap_ms:
                self._value = x.copy()
            else:
                alpha = 1.0 - math.exp(-dt / self.tau_ms)
                self._value = self._value + alpha * (x - self._value)
        self._t = t_ms
        return self._value


class Debounce:
    """Turns a flickery per-frame condition into a stable on/off signal.

    Turns on after the condition has been true for ``on_ms`` continuously, and off
    after it has been false for ``off_ms`` continuously.
    """

    def __init__(self, on_ms: int = 250, off_ms: int = 400) -> None:
        self.on_ms = on_ms
        self.off_ms = off_ms
        self.reset()

    def reset(self) -> None:
        self.active = False
        self._since: int | None = None  # when the current run of the opposite state began

    def update(self, condition: bool, t_ms: int) -> bool:
        if condition == self.active:
            self._since = None  # no pending change
            return self.active
        if self._since is None:
            self._since = t_ms
        wait = self.on_ms if condition else self.off_ms
        if t_ms - self._since >= wait:
            self.active = condition
            self._since = None
        return self.active
