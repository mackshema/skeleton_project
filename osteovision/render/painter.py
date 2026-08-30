"""Cairo-based bone rendering.

OpenCV's line/circle primitives are aliased and read as diagrams, not
anatomy -- ribs and the cranium in particular need smooth curves to look
like bone rather than a wireframe. Bones are drawn on a Cairo ARGB32
surface sized to the video frame, then composited onto the OpenCV/NumPy
frame by the caller (render.xray or ui.window).
"""
from __future__ import annotations

import math

import cairo
import numpy as np

from core.occlusion import sort_by_depth
from core.skeleton import Bone
from render import theme
from render.labels import PlacedLabel, draw_labels


def _cumulative_lengths(points: list[tuple[float, float]]) -> list[float]:
    lengths = [0.0]
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        lengths.append(lengths[-1] + math.hypot(dx, dy))
    return lengths


def _thickness_at(t: float, base: float) -> float:
    """Bones are wider at the epiphyses (ends) and narrower along the
    diaphysis (shaft) -- a uniform-width strut reads as a stick, not a
    bone (design doc milestone 4 success criterion)."""
    bulge = (abs(t - 0.5) * 2) ** 2  # 1.0 at the ends, 0.0 at the midpoint
    return base * (0.65 + 0.55 * bulge)


def _offset_polyline(
    points: list[tuple[float, float]], base_thickness: float
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    cumulative = _cumulative_lengths(points)
    total_length = cumulative[-1] or 1e-6
    n = len(points)
    left, right = [], []

    for i, p in enumerate(points):
        t = cumulative[i] / total_length
        half = _thickness_at(t, base_thickness) / 2

        if i == 0:
            dx, dy = points[1][0] - p[0], points[1][1] - p[1]
        elif i == n - 1:
            dx, dy = p[0] - points[i - 1][0], p[1] - points[i - 1][1]
        else:
            dx, dy = points[i + 1][0] - points[i - 1][0], points[i + 1][1] - points[i - 1][1]

        seg_len = math.hypot(dx, dy)
        perp = (-dy / seg_len, dx / seg_len) if seg_len > 1e-9 else (0.0, 1.0)

        left.append((p[0] + perp[0] * half, p[1] + perp[1] * half))
        right.append((p[0] - perp[0] * half, p[1] - perp[1] * half))

    return left, right


def _fill_and_outline(ctx: cairo.Context, color: tuple[float, float, float], alpha: float, outline_width: float) -> None:
    """Fills the current path with `color`, then strokes a dark outline
    around it. The outline is what keeps a bone legible against a
    similarly light background (pale skin, a white shirt) where flat fill
    colour alone would blend in -- the same reason anatomical plates use
    ink linework around a flat fill rather than shading alone."""
    dim_ratio = alpha / theme.BONE_ALPHA if theme.BONE_ALPHA else 1.0
    ctx.set_source_rgba(*color, alpha)
    ctx.fill_preserve()
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_width(outline_width)
    ctx.set_source_rgba(*theme.BONE_OUTLINE_COLOR, theme.BONE_OUTLINE_ALPHA * dim_ratio)
    ctx.stroke()


def _ellipse_points(cx: float, cy: float, rx: float, ry: float, rotation: float, n: int = 32) -> list[tuple[float, float]]:
    cos_r, sin_r = math.cos(rotation), math.sin(rotation)
    points = []
    for i in range(n):
        t = 2 * math.pi * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        points.append((cx + x * cos_r - y * sin_r, cy + x * sin_r + y * cos_r))
    return points


def _draw_shaft_or_curve(ctx: cairo.Context, bone: Bone, alpha: float) -> None:
    points = bone.points
    if len(points) < 2:
        return

    color = theme.bone_color(bone.group)
    left, right = _offset_polyline(points, bone.thickness)
    outline_width = theme.outline_width(bone.thickness)

    ctx.save()
    ctx.move_to(*left[0])
    for p in left[1:]:
        ctx.line_to(*p)
    for p in reversed(right):
        ctx.line_to(*p)
    ctx.close_path()
    _fill_and_outline(ctx, color, alpha, outline_width)

    # Rounded end caps so joints read as articulating heads (epiphyses)
    # rather than the shaft simply stopping mid-air.
    end_radius = bone.thickness * 0.42
    for end in (points[0], points[-1]):
        ctx.new_path()
        ctx.arc(end[0], end[1], end_radius, 0, 2 * math.pi)
        _fill_and_outline(ctx, color, alpha, outline_width)
    ctx.restore()


def _draw_ellipse(ctx: cairo.Context, bone: Bone, alpha: float) -> None:
    color = theme.bone_color(bone.group)
    cx, cy = bone.points[0]
    rx = bone.extra.get("rx", 10.0)
    ry = bone.extra.get("ry", 10.0)
    rotation = bone.extra.get("rotation", 0.0)
    outline_width = theme.outline_width(rx + ry)

    # Sampled as an explicit polygon rather than a scaled circle: a
    # non-uniform ctx.scale() would otherwise distort the stroke width
    # unevenly around the ellipse.
    points = _ellipse_points(cx, cy, rx, ry, rotation)

    ctx.save()
    ctx.move_to(*points[0])
    for p in points[1:]:
        ctx.line_to(*p)
    ctx.close_path()
    _fill_and_outline(ctx, color, alpha, outline_width)
    ctx.restore()


def _draw_block(ctx: cairo.Context, bone: Bone, alpha: float) -> None:
    color = theme.bone_color(bone.group)
    center = bone.points[0]
    width = bone.extra.get("width", 10.0)
    height = bone.extra.get("height", 6.0)
    rotation = bone.extra.get("rotation", 0.0)
    outline_width = theme.outline_width(min(width, height))

    ctx.save()
    ctx.translate(*center)
    ctx.rotate(rotation)
    ctx.rectangle(-width / 2, -height / 2, width, height)
    _fill_and_outline(ctx, color, alpha, outline_width)
    ctx.restore()


def _draw_polygon(ctx: cairo.Context, bone: Bone, alpha: float) -> None:
    points = bone.points
    if len(points) < 3:
        return
    color = theme.bone_color(bone.group)
    span = max(
        max(p[0] for p in points) - min(p[0] for p in points),
        max(p[1] for p in points) - min(p[1] for p in points),
    )
    outline_width = theme.outline_width(span)

    ctx.save()
    ctx.move_to(*points[0])
    for p in points[1:]:
        ctx.line_to(*p)
    ctx.close_path()
    _fill_and_outline(ctx, color, alpha, outline_width)
    ctx.restore()


_DRAW_BY_KIND = {
    "shaft": _draw_shaft_or_curve,
    "curve": _draw_shaft_or_curve,
    "ellipse": _draw_ellipse,
    "block": _draw_block,
    "polygon": _draw_polygon,
}


def draw_bone(ctx: cairo.Context, bone: Bone, alpha: float = theme.BONE_ALPHA) -> None:
    draw_fn = _DRAW_BY_KIND.get(bone.kind)
    if draw_fn is None:
        return
    draw_fn(ctx, bone, alpha * bone.opacity_multiplier)


class BoneLayer:
    """A Cairo surface sized to the video frame, redrawn each frame from
    the current bone list and returned as a BGRA numpy array ready for
    alpha compositing onto the OpenCV frame."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)

    def render(self, bones: list[Bone], labels: list[PlacedLabel] | None = None) -> np.ndarray:
        ctx = cairo.Context(self._surface)
        ctx.set_operator(cairo.OPERATOR_CLEAR)
        ctx.paint()
        ctx.set_operator(cairo.OPERATOR_OVER)

        for bone in sort_by_depth(bones):
            if not bone.visible:
                continue
            draw_bone(ctx, bone)

        if labels:
            draw_labels(ctx, labels)

        return self._surface_to_bgra()

    def _surface_to_bgra(self) -> np.ndarray:
        self._surface.flush()
        buf = self._surface.get_data()
        stride = self._surface.get_stride()
        arr = np.ndarray(shape=(self.height, stride // 4, 4), dtype=np.uint8, buffer=buf)
        return arr[:, : self.width, :].copy()


def composite_bgra_over_bgr(frame_bgr: np.ndarray, layer_bgra: np.ndarray) -> None:
    """Alpha-composites a premultiplied-alpha Cairo BGRA layer onto an
    OpenCV BGR frame in place.

    Only the bounding box of non-transparent pixels is blended: bones
    typically cover a fraction of a 720p frame, and full-frame float32
    blending was measured to cost ~45ms/frame (well over the whole 25 FPS
    budget) almost entirely on background pixels that don't change.
    """
    alpha_channel = layer_bgra[:, :, 3]
    rows = np.any(alpha_channel, axis=1)
    if not rows.any():
        return
    cols = np.any(alpha_channel, axis=0)
    y0, y1 = np.argmax(rows), len(rows) - np.argmax(rows[::-1])
    x0, x1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])

    dst = frame_bgr[y0:y1, x0:x1]
    src = layer_bgra[y0:y1, x0:x1]

    alpha = src[:, :, 3:4].astype(np.float32)
    alpha *= 1.0 / 255.0
    out = dst.astype(np.float32)
    out *= 1.0 - alpha
    out += src[:, :, :3]  # already premultiplied by Cairo
    np.clip(out, 0, 255, out=out)
    dst[:] = out.astype(np.uint8)
