"""One Euro filter for landmark smoothing.

Raw pose landmarks jitter frame-to-frame even when the subject is
perfectly still, because the model's confidence in the exact sub-pixel
joint location varies slightly each frame. That jitter is small in pixel
terms but reads as visible tremor once bones and labels are drawn on top,
and it makes leader lines and label boxes swim. The One Euro filter
(Casiez, Roussel, Vogel 2012) fixes this without the lag a fixed-cutoff
low-pass filter would add: it adapts its cutoff frequency to the signal's
speed, so it filters hard when nearly still and barely at all during fast
motion. Reference: https://cristal.univ-lille.fr/~casiez/1euro/

This module smooths independently per scalar channel (each of x, y, z for
each landmark gets its own filter instance), since landmarks move somewhat
independently of one another.
"""
from __future__ import annotations

import math


def _smoothing_factor(t_e: float, cutoff: float) -> float:
    r = 2 * math.pi * cutoff * t_e
    return r / (r + 1)


def _exponential_smoothing(a: float, x: float, x_prev: float) -> float:
    return a * x + (1 - a) * x_prev


class OneEuroFilter:
    """Filters a single scalar time series.

    Parameters:
        min_cutoff: Baseline cutoff frequency (Hz). Lower = more smoothing
            of slow movement, but more lag when motion starts.
        beta: Speed coefficient. Higher = cutoff increases faster with
            speed, so fast movement is smoothed less (less lag) at the
            cost of more jitter during fast motion.
        d_cutoff: Cutoff frequency for the derivative estimate itself.
            1.0 Hz is the value used in the reference implementation and
            rarely needs tuning.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.3, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def filter(self, x: float, t: float) -> float:
        """Filter one new sample. `t` is a monotonically increasing time in
        seconds (or any consistent unit -- only differences matter)."""
        if self._t_prev is None:
            self._x_prev = x
            self._t_prev = t
            return x

        t_e = t - self._t_prev
        if t_e <= 0:
            # Duplicate or out-of-order timestamp; return the last output
            # rather than dividing by zero or letting time run backwards.
            return self._x_prev

        a_d = _smoothing_factor(t_e, self.d_cutoff)
        dx = (x - self._x_prev) / t_e
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(t_e, cutoff)
        x_hat = _exponential_smoothing(a, x, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat

    def reset(self) -> None:
        """Clear filter state, e.g. when a subject leaves and re-enters frame
        so the new appearance isn't smoothed toward the old position."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class LandmarkSmoother:
    """Applies an independent OneEuroFilter to the x, y, z of each of the
    33 pose landmarks."""

    def __init__(
        self,
        num_landmarks: int = 33,
        min_cutoff: float = 1.0,
        beta: float = 0.3,
        d_cutoff: float = 1.0,
    ) -> None:
        self._filters = [
            {
                axis: OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
                for axis in ("x", "y", "z")
            }
            for _ in range(num_landmarks)
        ]

    def smooth(self, landmarks, timestamp_s: float) -> list[tuple[float, float, float]]:
        """landmarks: sequence of objects/tuples with .x, .y, .z (or [x,y,z]).
        Returns a list of (x, y, z) smoothed tuples, same length and order."""
        out = []
        for i, lm in enumerate(landmarks):
            x, y, z = lm.x, lm.y, lm.z
            filters = self._filters[i]
            sx = filters["x"].filter(x, timestamp_s)
            sy = filters["y"].filter(y, timestamp_s)
            sz = filters["z"].filter(z, timestamp_s)
            out.append((sx, sy, sz))
        return out

    def reset(self) -> None:
        for filters in self._filters:
            for f in filters.values():
                f.reset()
