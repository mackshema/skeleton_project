"""Label selection, placement, and rendering (design doc section 7).

Turns the bone overlay into a readable anatomy diagram: picks a bounded
set of visible bones to label, places each label in the nearest free side
margin with a leader line back to the bone, resolves vertical collisions
greedily within each margin, and holds each label's box position for a
minimum duration so it doesn't swim every frame as the subject moves.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import cairo

from core.paths import resource_path
from core.skeleton import Bone
from render import theme

BONES_JSON_PATH = resource_path("data", "bones.json")

MAX_LABELS = 12
MIN_BONE_AREA_PX = 250.0  # ignore slivers too small to usefully label
STICKY_DURATION_S = 1.5
LABEL_BOX_WIDTH = 190
LABEL_ROW_HEIGHT = 40
MARGIN_PADDING = 16

# core.skeleton.Bone.id values are per-instance (e.g. "humerus_l",
# "cervical_C3", "rib_7_l"); bones.json is keyed by anatomical family. These
# prefixes are checked before the generic "_l"/"_r" suffix strip because
# some ids (ribs, vertebrae, carpal/tarsal clusters) embed the side or an
# index in the middle of the id rather than at the end.
_PREFIX_FAMILIES = (
    ("cervical_", "cervical_vertebra"),
    ("thoracic_", "thoracic_vertebra"),
    ("lumbar_", "lumbar_vertebra"),
    ("rib_", "rib"),
    ("metacarpal_", "metacarpal"),
    ("metatarsal", "metatarsal"),
    ("calcaneus", "calcaneus"),
    ("carpal_", "carpal"),
    ("tarsal_", "tarsal"),
    ("patella", "patella"),
)


def bone_family_key(bone_id: str) -> str:
    for prefix, key in _PREFIX_FAMILIES:
        if bone_id.startswith(prefix):
            return key
    for suffix in ("_l", "_r"):
        if bone_id.endswith(suffix):
            return bone_id[: -len(suffix)]
    return bone_id


class BoneCatalog:
    def __init__(self, path=BONES_JSON_PATH) -> None:
        with open(path, "r", encoding="utf-8") as f:
            self._data: dict = json.load(f)

    def lookup(self, bone_id: str) -> dict | None:
        return self._data.get(bone_family_key(bone_id))


def _bone_center(bone: Bone) -> tuple[float, float]:
    xs = [p[0] for p in bone.points]
    ys = [p[1] for p in bone.points]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _bone_span(bone: Bone) -> float:
    xs = [p[0] for p in bone.points]
    ys = [p[1] for p in bone.points]
    return max(max(xs) - min(xs), max(ys) - min(ys), 1.0)


def _polygon_area(points: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def bone_screen_area(bone: Bone) -> float:
    if bone.kind in ("shaft", "curve"):
        return _bone_span(bone) * max(bone.thickness, 1.0)
    if bone.kind == "ellipse":
        return math.pi * bone.extra.get("rx", 1.0) * bone.extra.get("ry", 1.0)
    if bone.kind == "block":
        return bone.extra.get("width", 1.0) * bone.extra.get("height", 1.0)
    if bone.kind == "polygon" and len(bone.points) >= 3:
        return _polygon_area(bone.points)
    return 0.0


@dataclass
class PlacedLabel:
    bone_id: str
    english: str
    latin: str
    anchor: tuple[float, float]  # point on the bone the leader line starts from
    box_pos: tuple[float, float]  # top-left of the label box
    side: str  # "left" | "right"
    last_update: float  # monotonic time this box position was (re)chosen


class Labeller:
    def __init__(self, catalog: BoneCatalog | None = None) -> None:
        self._catalog = catalog or BoneCatalog()
        self._active: dict[str, PlacedLabel] = {}

    def update(
        self,
        bones: list[Bone],
        frame_width: int,
        frame_height: int,
        focus_group: str | None = None,
        now: float | None = None,
    ) -> list[PlacedLabel]:
        now = time.monotonic() if now is None else now
        visible_by_id = {b.id: b for b in bones if b.visible}

        selected_ids = self._select(bones, frame_width, focus_group)

        # Drop labels for bones no longer selected.
        for bone_id in list(self._active):
            if bone_id not in selected_ids:
                del self._active[bone_id]

        # Leader-line anchors track the bone every frame regardless of
        # stickiness -- only the label *box* position is held stable.
        for bone_id, placed in self._active.items():
            placed.anchor = _bone_center(visible_by_id[bone_id])

        needs_layout = []
        for bone_id in selected_ids:
            existing = self._active.get(bone_id)
            if existing is None:
                info = self._catalog.lookup(bone_id)
                if info is None:
                    continue
                bone = visible_by_id[bone_id]
                self._active[bone_id] = PlacedLabel(
                    bone_id=bone_id,
                    english=info["english"],
                    latin=info["latin"],
                    anchor=_bone_center(bone),
                    box_pos=(0.0, 0.0),
                    side="left",
                    last_update=now,
                )
                needs_layout.append(bone_id)
            elif now - existing.last_update >= STICKY_DURATION_S:
                needs_layout.append(bone_id)

        if needs_layout:
            self._layout(needs_layout, frame_width, frame_height, now)

        return [self._active[bid] for bid in selected_ids if bid in self._active]

    def _select(self, bones: list[Bone], frame_width: int, focus_group: str | None) -> list[str]:
        frame_centre_x = frame_width / 2

        def priority(bone: Bone) -> float:
            score = bone_screen_area(bone)
            cx, _ = _bone_center(bone)
            score -= abs(cx - frame_centre_x) * 2  # nearer the centre ranks higher
            if bone.id in self._active:
                score += 500  # inertia: prefer keeping an already-labeled bone selected
            return score

        candidates = [
            b for b in bones
            if b.visible and self._catalog.lookup(b.id) is not None and bone_screen_area(b) >= MIN_BONE_AREA_PX
        ]

        if focus_group is not None:
            # Region-focus mode (design doc section 8, view mode 2): every
            # bone in the focused region gets labelled, not just the
            # highest-priority MAX_LABELS across the whole skeleton.
            candidates = [b for b in candidates if b.group == focus_group]
            candidates.sort(key=priority, reverse=True)
            return [b.id for b in candidates]

        candidates.sort(key=priority, reverse=True)
        return [b.id for b in candidates[:MAX_LABELS]]

    def _layout(self, bone_ids: list[str], frame_width: int, frame_height: int, now: float) -> None:
        left_slots: list[PlacedLabel] = [
            p for bid, p in self._active.items() if p.side == "left" and bid not in bone_ids
        ]
        right_slots: list[PlacedLabel] = [
            p for bid, p in self._active.items() if p.side == "right" and bid not in bone_ids
        ]

        to_place = sorted((self._active[bid] for bid in bone_ids), key=lambda p: p.anchor[1])
        for placed in to_place:
            side = "left" if placed.anchor[0] < frame_width / 2 else "right"
            slots = left_slots if side == "left" else right_slots
            y = self._resolve_vertical_collision(slots, placed.anchor[1], frame_height)
            x = MARGIN_PADDING if side == "left" else frame_width - MARGIN_PADDING - LABEL_BOX_WIDTH

            placed.side = side
            placed.box_pos = (x, y)
            placed.last_update = now
            slots.append(placed)

    @staticmethod
    def _resolve_vertical_collision(existing: list[PlacedLabel], preferred_y: float, frame_height: int) -> float:
        y = max(MARGIN_PADDING, min(preferred_y - LABEL_ROW_HEIGHT / 2, frame_height - LABEL_ROW_HEIGHT - MARGIN_PADDING))
        for other in sorted(existing, key=lambda p: p.box_pos[1]):
            oy = other.box_pos[1]
            if abs(oy - y) < LABEL_ROW_HEIGHT:
                y = oy + LABEL_ROW_HEIGHT
        return min(y, frame_height - LABEL_ROW_HEIGHT - MARGIN_PADDING)


def draw_labels(ctx: cairo.Context, labels: list[PlacedLabel]) -> None:
    for label in labels:
        _draw_leader_line(ctx, label)
        _draw_label_box(ctx, label)


def _draw_leader_line(ctx: cairo.Context, label: PlacedLabel) -> None:
    box_edge_x = label.box_pos[0] + LABEL_BOX_WIDTH if label.side == "left" else label.box_pos[0]
    box_edge_y = label.box_pos[1] + LABEL_ROW_HEIGHT / 2

    ctx.save()
    ctx.set_source_rgba(*theme.LEADER_LINE_COLOR, 0.7)
    ctx.set_line_width(1.4)
    ctx.move_to(*label.anchor)
    ctx.line_to(box_edge_x, box_edge_y)
    ctx.stroke()
    ctx.arc(label.anchor[0], label.anchor[1], 2.5, 0, 2 * math.pi)
    ctx.fill()
    ctx.restore()


def _rounded_rect_path(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def _draw_label_box(ctx: cairo.Context, label: PlacedLabel) -> None:
    x, y = label.box_pos
    ctx.save()
    _rounded_rect_path(ctx, x, y, LABEL_BOX_WIDTH, LABEL_ROW_HEIGHT, 5.0)
    ctx.set_source_rgba(*theme.LABEL_BOX_COLOR, theme.LABEL_BOX_ALPHA)
    ctx.fill_preserve()
    ctx.set_line_width(1.1)
    ctx.set_source_rgba(*theme.LABEL_BOX_BORDER_COLOR, theme.LABEL_BOX_BORDER_ALPHA)
    ctx.stroke()

    ctx.select_font_face(theme.LABEL_FONT_FAMILY, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(theme.LABEL_FONT_SIZE_PX)
    ctx.set_source_rgba(*theme.LABEL_TEXT_COLOR, 1.0)
    ctx.move_to(x + 8, y + 17)
    ctx.show_text(label.english)

    ctx.select_font_face(theme.LABEL_FONT_FAMILY, cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(theme.LABEL_LATIN_FONT_SIZE_PX)
    ctx.set_source_rgba(*theme.LABEL_LATIN_COLOR, 1.0)
    ctx.move_to(x + 8, y + 32)
    ctx.show_text(label.latin)
    ctx.restore()
