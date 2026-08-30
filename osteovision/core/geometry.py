"""Pure 2D vector and curve math shared by skeleton construction.

These functions have no knowledge of screen size or landmark semantics --
callers pass in whatever coordinate space they're working in (normalized
[0, 1] landmark space or pixel space) and get the same space back. Used by
core.skeleton for direct bones (milestone 4) and by the constructed-group
builders for ribs, vertebrae, pelvis, and skull (milestone 5).
"""
from __future__ import annotations

import math

Point = tuple[float, float]


def midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def distance(a: Point, b: Point) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def lerp(a: Point, b: Point, t: float) -> Point:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def direction(a: Point, b: Point) -> Point:
    """Unit vector from a to b. Returns (0, 0) for coincident points so
    callers don't have to special-case a division by zero."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return (0.0, 0.0)
    return (dx / length, dy / length)


def perpendicular(unit_vec: Point) -> Point:
    """90-degree counterclockwise rotation of a unit vector."""
    dx, dy = unit_vec
    return (-dy, dx)


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def offset_perpendicular(p: Point, along_unit: Point, amount: float) -> Point:
    """Point p shifted by `amount` along the perpendicular of `along_unit`.
    Used to place paired bones (radius/ulna, tibia/fibula, rib pairs) either
    side of a central axis."""
    perp = perpendicular(along_unit)
    return (p[0] + perp[0] * amount, p[1] + perp[1] * amount)


def angle_of(vec: Point) -> float:
    """Angle of a vector in radians, standard atan2 convention."""
    return math.atan2(vec[1], vec[0])


def rotate_point(p: Point, center: Point, angle_rad: float) -> Point:
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    dx, dy = p[0] - center[0], p[1] - center[1]
    return (
        center[0] + dx * cos_a - dy * sin_a,
        center[1] + dx * sin_a + dy * cos_a,
    )


def quadratic_bezier(p0: Point, p1: Point, p2: Point, t: float) -> Point:
    mt = 1 - t
    x = mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0]
    y = mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]
    return (x, y)


def sample_quadratic_bezier(p0: Point, p1: Point, p2: Point, n: int = 16) -> list[Point]:
    return [quadratic_bezier(p0, p1, p2, i / (n - 1)) for i in range(n)]


def cubic_bezier(p0: Point, p1: Point, p2: Point, p3: Point, t: float) -> Point:
    mt = 1 - t
    x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
    y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
    return (x, y)


def sample_cubic_bezier(p0: Point, p1: Point, p2: Point, p3: Point, n: int = 16) -> list[Point]:
    return [cubic_bezier(p0, p1, p2, p3, i / (n - 1)) for i in range(n)]
