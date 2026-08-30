"""Unit tests for the One Euro filter (design doc section 11/milestone 3)."""
from __future__ import annotations

import random
import statistics

from core.smoothing import OneEuroFilter


def test_reduces_jitter_on_a_held_still_noisy_signal():
    rng = random.Random(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.3)
    true_val = 0.5
    t = 0.0
    raw, smoothed = [], []
    for _ in range(60):
        t += 1 / 30
        noisy = true_val + rng.uniform(-0.01, 0.01)
        raw.append(noisy)
        smoothed.append(f.filter(noisy, t))

    # Compare after the first 20 samples so the filter has settled.
    assert statistics.pstdev(smoothed[20:]) < statistics.pstdev(raw[20:])


def test_tracks_a_step_change_within_one_second():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.3)
    t = 0.0
    for _ in range(30):
        t += 1 / 30
        f.filter(0.0, t)
    out = 0.0
    for _ in range(30):
        t += 1 / 30
        out = f.filter(1.0, t)
    assert out > 0.9


def test_first_sample_passes_through_unchanged():
    f = OneEuroFilter()
    assert f.filter(0.42, 0.0) == 0.42


def test_reset_clears_state_so_next_sample_passes_through():
    f = OneEuroFilter()
    f.filter(0.0, 0.0)
    f.filter(0.1, 1 / 30)
    f.reset()
    assert f.filter(0.9, 100.0) == 0.9
