"""Landmark -> bone primitive construction (design doc section 5).

Takes the 33 smoothed pose landmarks (plus raw landmarks for visibility)
and produces a flat list of Bone primitives with 2D pixel-space geometry,
ready for depth sorting (core.occlusion) and rendering (render.painter).

Bone thickness is expressed relative to torso_width (the shoulder-to-
shoulder distance in pixels) rather than as fixed pixel counts, so the
overlay stays anatomically proportioned as the subject moves closer to or
further from the camera (design doc sections 4 and 12).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from core import geometry as geo
from core.pose import (
    ANKLE_L,
    ANKLE_R,
    EAR_L,
    EAR_R,
    ELBOW_L,
    ELBOW_R,
    FOOT_INDEX_L,
    FOOT_INDEX_R,
    HEEL_L,
    HEEL_R,
    HIP_L,
    HIP_R,
    INDEX_L,
    INDEX_R,
    KNEE_L,
    KNEE_R,
    MOUTH_L,
    MOUTH_R,
    PINKY_L,
    PINKY_R,
    SHOULDER_L,
    SHOULDER_R,
    THUMB_L,
    THUMB_R,
    WRIST_L,
    WRIST_R,
)

# Below this visibility, a landmark is not trusted enough to anchor a bone
# (design doc section 6, rule 1). Bones needing an invisible anchor are
# omitted rather than drawn from a guessed position.
VISIBILITY_THRESHOLD = 0.5


@dataclass
class Joint:
    x: float
    y: float
    z: float
    visibility: float

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class Bone:
    id: str
    english: str
    group: str
    side: str | None  # "L", "R", or None for midline/bilateral structures
    kind: str  # "shaft" | "curve" | "ellipse" | "polygon" | "block"
    points: list[tuple[float, float]]
    thickness: float
    depth: float  # mean anchor z, for depth sorting (core.occlusion)
    visible: bool = True
    # kind-specific extra parameters, e.g. {"rx":, "ry":, "rotation":} for
    # ellipse/block, or nothing for shaft/curve/polygon which use `points`.
    extra: dict = field(default_factory=dict)
    # Rendering-only dimming multiplier (design doc section 8, region
    # focus mode): 1.0 = full opacity, lower values fade non-focused bones.
    opacity_multiplier: float = 1.0


class SkeletonBuilder:
    def __init__(self, frame_width: int, frame_height: int) -> None:
        self._w = frame_width
        self._h = frame_height

    def build(self, raw_landmarks, smoothed_xyz) -> list[Bone]:
        joints = self._make_joints(raw_landmarks, smoothed_xyz)
        torso_width = max(geo.distance(joints[SHOULDER_L].xy, joints[SHOULDER_R].xy), 1e-6)

        bones: list[Bone] = []
        bones.extend(self._direct_bones(joints, torso_width))
        bones.extend(self._constructed_bones(joints, torso_width))
        return bones

    def _make_joints(self, raw_landmarks, smoothed_xyz) -> list[Joint]:
        joints = []
        for i, (sx, sy, sz) in enumerate(smoothed_xyz):
            vis = raw_landmarks[i].visibility
            joints.append(Joint(sx * self._w, sy * self._h, sz, vis))
        return joints

    def _visible(self, joints: list[Joint], *indices: int) -> bool:
        return all(joints[i].visibility >= VISIBILITY_THRESHOLD for i in indices)

    # -- direct (endpoint-to-endpoint) bones ---------------------------

    def _direct_bones(self, joints: list[Joint], torso_width: float) -> list[Bone]:
        bones: list[Bone] = []
        pelvis_centre = geo.midpoint(joints[HIP_L].xy, joints[HIP_R].xy)
        sternum_top = geo.midpoint(joints[SHOULDER_L].xy, joints[SHOULDER_R].xy)

        for side, shoulder, elbow, wrist, thumb, index, pinky, hip, knee, ankle, other_ankle, heel, foot_index in (
            ("L", SHOULDER_L, ELBOW_L, WRIST_L, THUMB_L, INDEX_L, PINKY_L, HIP_L, KNEE_L, ANKLE_L, ANKLE_R, HEEL_L, FOOT_INDEX_L),
            ("R", SHOULDER_R, ELBOW_R, WRIST_R, THUMB_R, INDEX_R, PINKY_R, HIP_R, KNEE_R, ANKLE_R, ANKLE_L, HEEL_R, FOOT_INDEX_R),
        ):
            bones.append(self._humerus(joints, side, shoulder, elbow, torso_width))
            bones.extend(self._radius_ulna(joints, side, elbow, wrist, thumb, torso_width))
            bones.append(self._clavicle(joints, side, sternum_top, shoulder, torso_width))
            bones.extend(self._metacarpals(joints, side, wrist, thumb, index, pinky, torso_width))
            bones.append(self._femur(joints, side, hip, pelvis_centre, knee, torso_width))
            bones.extend(self._tibia_fibula(joints, side, knee, ankle, other_ankle, torso_width))
            bones.append(self._patella(joints, side, knee, ankle, torso_width))
            bones.append(self._metatarsals(joints, side, heel, foot_index, torso_width))
            bones.append(self._calcaneus(joints, side, ankle, heel, foot_index, torso_width))

        return [b for b in bones if b is not None]

    def _humerus(self, joints, side, shoulder_idx, elbow_idx, torso_width) -> Bone | None:
        if not self._visible(joints, shoulder_idx, elbow_idx):
            return None
        j_shoulder, j_elbow = joints[shoulder_idx], joints[elbow_idx]
        return Bone(
            id=f"humerus_{side.lower()}",
            english="Humerus",
            group="Upper limb",
            side=side,
            kind="shaft",
            points=[j_shoulder.xy, j_elbow.xy],
            thickness=torso_width * 0.15,
            depth=(j_shoulder.z + j_elbow.z) / 2,
        )

    def _radius_ulna(self, joints, side, elbow_idx, wrist_idx, thumb_idx, torso_width) -> list[Bone]:
        if not self._visible(joints, elbow_idx, wrist_idx):
            return []
        j_elbow, j_wrist = joints[elbow_idx], joints[wrist_idx]
        forearm_length = geo.distance(j_elbow.xy, j_wrist.xy)
        along = geo.direction(j_elbow.xy, j_wrist.xy)

        # Decide which side is the thumb (radius) using the thumb landmark,
        # rather than assuming a fixed screen-space side, so the mapping
        # stays correct as the arm rotates and the subject faces any way.
        if self._visible(joints, thumb_idx):
            thumb_vec = (joints[thumb_idx].x - j_elbow.x, joints[thumb_idx].y - j_elbow.y)
            side_sign = 1.0 if geo.dot(geo.perpendicular(along), thumb_vec) >= 0 else -1.0
        else:
            side_sign = 1.0 if side == "L" else -1.0

        offset_amount = forearm_length * 0.06
        depth = (j_elbow.z + j_wrist.z) / 2

        radius_start = geo.offset_perpendicular(j_elbow.xy, along, offset_amount * side_sign)
        radius_end = geo.offset_perpendicular(j_wrist.xy, along, offset_amount * side_sign)
        radius = Bone(
            id=f"radius_{side.lower()}",
            english="Radius",
            group="Upper limb",
            side=side,
            kind="shaft",
            points=[radius_start, radius_end],
            thickness=torso_width * 0.07,
            depth=depth,
        )

        ulna_start = geo.offset_perpendicular(j_elbow.xy, along, -offset_amount * side_sign)
        ulna_end = geo.offset_perpendicular(j_wrist.xy, along, -offset_amount * side_sign)
        ulna = Bone(
            id=f"ulna_{side.lower()}",
            english="Ulna",
            group="Upper limb",
            side=side,
            kind="shaft",
            points=[ulna_start, ulna_end],
            thickness=torso_width * 0.05,
            depth=depth,
        )
        return [radius, ulna]

    def _clavicle(self, joints, side, sternum_top, shoulder_idx, torso_width) -> Bone | None:
        if not self._visible(joints, shoulder_idx):
            return None
        j_shoulder = joints[shoulder_idx]
        along = geo.direction(sternum_top, j_shoulder.xy)
        length = geo.distance(sternum_top, j_shoulder.xy)
        bow = length * 0.18

        # A gentle S-curve, not a straight strut: the two control points
        # are offset to opposite sides of the sternum-shoulder axis.
        ctrl1 = geo.offset_perpendicular(geo.lerp(sternum_top, j_shoulder.xy, 0.33), along, bow)
        ctrl2 = geo.offset_perpendicular(geo.lerp(sternum_top, j_shoulder.xy, 0.66), along, -bow)
        curve_points = geo.sample_cubic_bezier(sternum_top, ctrl1, ctrl2, j_shoulder.xy, n=12)

        return Bone(
            id=f"clavicle_{side.lower()}",
            english="Clavicle",
            group="Upper limb",
            side=side,
            kind="curve",
            points=curve_points,
            thickness=torso_width * 0.06,
            depth=j_shoulder.z,
        )

    def _femur(self, joints, side, hip_idx, pelvis_centre, knee_idx, torso_width) -> Bone | None:
        if not self._visible(joints, hip_idx, knee_idx):
            return None
        j_hip, j_knee = joints[hip_idx], joints[knee_idx]
        # The femoral neck angles in toward the pelvis before the shaft
        # runs down to the knee -- a straight hip-to-knee line reads as a
        # stick, not a bone.
        neck_point = geo.lerp(j_hip.xy, pelvis_centre, 0.28)
        return Bone(
            id=f"femur_{side.lower()}",
            english="Femur",
            group="Lower limb",
            side=side,
            kind="shaft",
            points=[neck_point, j_hip.xy, j_knee.xy],
            thickness=torso_width * 0.19,
            depth=(j_hip.z + j_knee.z) / 2,
        )

    def _tibia_fibula(self, joints, side, knee_idx, ankle_idx, other_ankle_idx, torso_width) -> list[Bone]:
        if not self._visible(joints, knee_idx, ankle_idx):
            return []
        j_knee, j_ankle = joints[knee_idx], joints[ankle_idx]
        shank_length = geo.distance(j_knee.xy, j_ankle.xy)
        along = geo.direction(j_knee.xy, j_ankle.xy)
        depth = (j_knee.z + j_ankle.z) / 2

        # Medial = toward the midline (toward the other ankle); tibia is
        # medial and thick, fibula is lateral and thin.
        if self._visible(joints, other_ankle_idx):
            medial_vec = (joints[other_ankle_idx].x - j_ankle.x, joints[other_ankle_idx].y - j_ankle.y)
            medial_sign = 1.0 if geo.dot(geo.perpendicular(along), medial_vec) >= 0 else -1.0
        else:
            medial_sign = 1.0 if side == "L" else -1.0

        offset_amount = shank_length * 0.075

        tibia_start = geo.offset_perpendicular(j_knee.xy, along, offset_amount * medial_sign)
        tibia_end = geo.offset_perpendicular(j_ankle.xy, along, offset_amount * medial_sign)
        tibia = Bone(
            id=f"tibia_{side.lower()}",
            english="Tibia",
            group="Lower limb",
            side=side,
            kind="shaft",
            points=[tibia_start, tibia_end],
            thickness=torso_width * 0.10,
            depth=depth,
        )

        fibula_start = geo.offset_perpendicular(j_knee.xy, along, -offset_amount * medial_sign)
        fibula_end = geo.offset_perpendicular(j_ankle.xy, along, -offset_amount * medial_sign)
        fibula = Bone(
            id=f"fibula_{side.lower()}",
            english="Fibula",
            group="Lower limb",
            side=side,
            kind="shaft",
            points=[fibula_start, fibula_end],
            thickness=torso_width * 0.045,
            depth=depth,
        )
        return [tibia, fibula]

    def _patella(self, joints, side, knee_idx, ankle_idx, torso_width) -> Bone | None:
        if not self._visible(joints, knee_idx, ankle_idx):
            return None
        j_knee, j_ankle = joints[knee_idx], joints[ankle_idx]
        along = geo.direction(j_knee.xy, j_ankle.xy)
        size = torso_width * 0.07
        center = (j_knee.x + along[0] * size, j_knee.y + along[1] * size)
        return Bone(
            id=f"patella_{side.lower()}",
            english="Patella",
            group="Lower limb",
            side=side,
            kind="ellipse",
            points=[center],
            thickness=0.0,
            depth=j_knee.z - 0.06,  # sits in front of the knee joint
            extra={"rx": size * 0.55, "ry": size * 0.7, "rotation": geo.angle_of(along)},
        )

    def _metacarpals(self, joints, side, wrist_idx, thumb_idx, index_idx, pinky_idx, torso_width) -> list[Bone]:
        # MediaPipe Pose only tracks thumb/index/pinky tips (no middle/ring
        # fingers), so the metacarpal "fan" is approximated with these 3
        # rays rather than the anatomical 5.
        if not self._visible(joints, wrist_idx):
            return []
        bones = []
        j_wrist = joints[wrist_idx]
        for name, target_idx in (("thumb", thumb_idx), ("index", index_idx), ("pinky", pinky_idx)):
            if not self._visible(joints, target_idx):
                continue
            j_target = joints[target_idx]
            bones.append(Bone(
                id=f"metacarpal_{name}_{side.lower()}",
                english="Metacarpal",
                group="Upper limb",
                side=side,
                kind="shaft",
                points=[j_wrist.xy, j_target.xy],
                thickness=torso_width * 0.022,
                depth=(j_wrist.z + j_target.z) / 2,
            ))
        return bones

    def _metatarsals(self, joints, side, heel_idx, foot_index_idx, torso_width) -> Bone | None:
        # Only heel and toe-tip landmarks exist, so the metatarsal fan is
        # approximated as a single shaft rather than 5 individual rays.
        if not self._visible(joints, heel_idx, foot_index_idx):
            return None
        j_heel, j_foot = joints[heel_idx], joints[foot_index_idx]
        return Bone(
            id=f"metatarsal_{side.lower()}",
            english="Metatarsals",
            group="Lower limb",
            side=side,
            kind="shaft",
            points=[j_heel.xy, j_foot.xy],
            thickness=torso_width * 0.05,
            depth=(j_heel.z + j_foot.z) / 2,
        )

    def _calcaneus(self, joints, side, ankle_idx, heel_idx, foot_index_idx, torso_width) -> Bone | None:
        if not self._visible(joints, ankle_idx, heel_idx):
            return None
        j_ankle, j_heel = joints[ankle_idx], joints[heel_idx]
        if self._visible(joints, foot_index_idx):
            forward = geo.direction(j_heel.xy, joints[foot_index_idx].xy)
        else:
            forward = geo.direction(j_ankle.xy, j_heel.xy)
        size = torso_width * 0.06
        wedge = [
            j_ankle.xy,
            (j_heel.x - forward[0] * size * 0.3, j_heel.y - forward[1] * size * 0.3),
            (j_heel.x + forward[0] * size * 0.2, j_heel.y + forward[1] * size * 0.2),
        ]
        return Bone(
            id=f"calcaneus_{side.lower()}",
            english="Calcaneus",
            group="Lower limb",
            side=side,
            kind="polygon",
            points=wedge,
            thickness=0.0,
            depth=j_heel.z,
        )

    # -- constructed (procedural) bone groups ---------------------------

    def _constructed_bones(self, joints: list[Joint], torso_width: float) -> list[Bone]:
        bones: list[Bone] = []

        sternum_top = geo.midpoint(joints[SHOULDER_L].xy, joints[SHOULDER_R].xy)
        pelvis_centre = geo.midpoint(joints[HIP_L].xy, joints[HIP_R].xy)
        torso_height = max(geo.distance(sternum_top, pelvis_centre), 1e-6)
        # Direction from pelvis toward sternum -- "up" the trunk, robust to
        # camera tilt since it's derived from the subject's own landmarks.
        spine_up = geo.direction(pelvis_centre, sternum_top)
        mean_torso_depth = (joints[SHOULDER_L].z + joints[SHOULDER_R].z + joints[HIP_L].z + joints[HIP_R].z) / 4

        cranium_bone, skull_centre = self._cranium(joints)
        if cranium_bone is not None:
            bones.append(cranium_bone)
        mandible_bone = self._mandible(joints, skull_centre)
        if mandible_bone is not None:
            bones.append(mandible_bone)

        thoracic_centers, vertebra_bones = self._vertebrae(
            joints, torso_width, sternum_top, pelvis_centre, skull_centre, mean_torso_depth
        )
        bones.extend(vertebra_bones)

        if self._visible(joints, SHOULDER_L, SHOULDER_R, HIP_L, HIP_R):
            sternum_bone, sternum_bottom = self._sternum(
                sternum_top, spine_up, torso_width, torso_height, mean_torso_depth
            )
            bones.append(sternum_bone)
            bones.extend(
                self._ribs(joints, thoracic_centers, sternum_top, sternum_bottom, torso_width, mean_torso_depth)
            )
            pelvis_bone = self._pelvis(joints, pelvis_centre, spine_up, torso_width)
            if pelvis_bone is not None:
                bones.append(pelvis_bone)
            bones.extend(self._scapulae(joints, torso_width))

        bones.extend(self._hand_foot_clusters(joints, torso_width))

        return [b for b in bones if b is not None]

    def _cranium(self, joints: list[Joint]) -> tuple[Bone | None, tuple[float, float] | None]:
        if not self._visible(joints, EAR_L, EAR_R):
            return None, None
        ear_l, ear_r = joints[EAR_L], joints[EAR_R]
        ear_mid = geo.midpoint(ear_l.xy, ear_r.xy)
        ear_distance = max(geo.distance(ear_l.xy, ear_r.xy), 1e-6)

        if self._visible(joints, MOUTH_L, MOUTH_R):
            mouth_mid = geo.midpoint(joints[MOUTH_L].xy, joints[MOUTH_R].xy)
            up_dir = geo.direction(mouth_mid, ear_mid)
        else:
            up_dir = (0.0, -1.0)

        skull_centre = (
            ear_mid[0] + up_dir[0] * 0.35 * ear_distance,
            ear_mid[1] + up_dir[1] * 0.35 * ear_distance,
        )
        rotation = geo.angle_of(geo.direction(ear_l.xy, ear_r.xy))

        bone = Bone(
            id="cranium",
            english="Cranium",
            group="Skull",
            side=None,
            kind="ellipse",
            points=[skull_centre],
            thickness=0.0,
            depth=(ear_l.z + ear_r.z) / 2 - 0.1,
            extra={"rx": ear_distance * 0.8, "ry": ear_distance * 1.0, "rotation": rotation},
        )
        return bone, skull_centre

    def _mandible(self, joints: list[Joint], skull_centre: tuple[float, float] | None) -> Bone | None:
        if skull_centre is None or not self._visible(joints, MOUTH_L, MOUTH_R):
            return None
        mouth_l, mouth_r = joints[MOUTH_L], joints[MOUTH_R]
        mouth_mid = geo.midpoint(mouth_l.xy, mouth_r.xy)
        mouth_width = max(geo.distance(mouth_l.xy, mouth_r.xy), 1e-6)
        down_dir = geo.direction(skull_centre, mouth_mid)  # away from the skull centre, i.e. toward the jaw
        jaw_point = (
            mouth_mid[0] + down_dir[0] * mouth_width * 1.4,
            mouth_mid[1] + down_dir[1] * mouth_width * 1.4,
        )
        curve_points = geo.sample_quadratic_bezier(mouth_l.xy, jaw_point, mouth_r.xy, n=12)
        return Bone(
            id="mandible",
            english="Mandible",
            group="Skull",
            side=None,
            kind="curve",
            points=curve_points,
            thickness=mouth_width * 0.35,
            depth=(mouth_l.z + mouth_r.z) / 2,
        )

    def _vertebrae(
        self, joints, torso_width, sternum_top, pelvis_centre, skull_centre, depth
    ) -> tuple[list[tuple[float, float]], list[Bone]]:
        if not self._visible(joints, HIP_L, HIP_R, SHOULDER_L, SHOULDER_R):
            return [], []

        spine_60 = geo.lerp(sternum_top, pelvis_centre, 0.6)
        bones: list[Bone] = []

        if skull_centre is not None:
            bones.extend(self._vertebra_stack("cervical", "C", 7, skull_centre, sternum_top, torso_width * 0.10, depth))
        thoracic_bones = self._vertebra_stack("thoracic", "T", 12, sternum_top, spine_60, torso_width * 0.14, depth)
        bones.extend(thoracic_bones)
        bones.extend(self._vertebra_stack("lumbar", "L", 5, spine_60, pelvis_centre, torso_width * 0.18, depth))

        thoracic_centers = [b.points[0] for b in thoracic_bones]
        return thoracic_centers, bones

    def _vertebra_stack(self, id_prefix, label_prefix, count, start, end, block_width, depth) -> list[Bone]:
        along = geo.direction(start, end)
        rotation = geo.angle_of(geo.perpendicular(along))
        block_height = max(geo.distance(start, end) / count * 0.7, 1.0)
        bones = []
        for i in range(count):
            t = (i + 0.5) / count
            center = geo.lerp(start, end, t)
            bones.append(Bone(
                id=f"{id_prefix}_{label_prefix}{i + 1}",
                english=f"Vertebra {label_prefix}{i + 1}",
                group="Spine",
                side=None,
                kind="block",
                points=[center],
                thickness=0.0,
                depth=depth + 0.08,  # spine sits behind the ribcage/sternum
                extra={"width": block_width, "height": block_height, "rotation": rotation},
            ))
        return bones

    def _sternum(self, sternum_top, spine_up, torso_width, torso_height, depth) -> tuple[Bone, tuple[float, float]]:
        length = torso_height * 0.45
        down = (-spine_up[0], -spine_up[1])
        sternum_bottom = (sternum_top[0] + down[0] * length, sternum_top[1] + down[1] * length)
        perp = geo.perpendicular(spine_up)

        top_width = torso_width * 0.20
        mid_width = torso_width * 0.14
        mid_point = geo.lerp(sternum_top, sternum_bottom, 0.55)

        polygon = [
            (sternum_top[0] + perp[0] * top_width / 2, sternum_top[1] + perp[1] * top_width / 2),
            (mid_point[0] + perp[0] * mid_width / 2, mid_point[1] + perp[1] * mid_width / 2),
            sternum_bottom,
            (mid_point[0] - perp[0] * mid_width / 2, mid_point[1] - perp[1] * mid_width / 2),
            (sternum_top[0] - perp[0] * top_width / 2, sternum_top[1] - perp[1] * top_width / 2),
        ]
        bone = Bone(
            id="sternum",
            english="Sternum",
            group="Thorax",
            side=None,
            kind="polygon",
            points=polygon,
            thickness=0.0,
            depth=depth - 0.1,  # sternum sits in front of the ribcage
        )
        return bone, sternum_bottom

    def _ribs(self, joints, thoracic_centers, sternum_top, sternum_bottom, torso_width, depth) -> list[Bone]:
        if not thoracic_centers or not self._visible(joints, HIP_L, HIP_R):
            return []
        bones = []
        centre = geo.midpoint(joints[HIP_L].xy, joints[HIP_R].xy)
        side_dir = {
            "L": geo.direction(centre, joints[HIP_L].xy),
            "R": geo.direction(centre, joints[HIP_R].xy),
        }

        num_ribs = len(thoracic_centers)  # one pair per thoracic vertebra (T1-T12)
        for i, vertebra_center in enumerate(thoracic_centers):
            t = i / (num_ribs - 1)
            # Ribs bow widest around the mid-chest and narrow toward the
            # top and bottom of the ribcage, matching real thoracic shape.
            bow = torso_width * (0.30 + 0.22 * math.sin(math.pi * t))
            is_floating = i >= 10  # ribs 11-12: terminate short, don't join the sternum

            for side in ("L", "R"):
                start = (
                    vertebra_center[0] + side_dir[side][0] * torso_width * 0.08,
                    vertebra_center[1] + side_dir[side][1] * torso_width * 0.08,
                )
                if is_floating:
                    end = (
                        vertebra_center[0] + side_dir[side][0] * torso_width * 0.42,
                        vertebra_center[1] + side_dir[side][1] * torso_width * 0.42 + torso_width * 0.05,
                    )
                else:
                    attach_t = min((i / 9) * 0.85 + 0.05, 0.95)
                    end = geo.lerp(sternum_top, sternum_bottom, attach_t)
                control = (
                    (start[0] + end[0]) / 2 + side_dir[side][0] * bow,
                    (start[1] + end[1]) / 2 + side_dir[side][1] * bow * 0.3,
                )
                curve_points = geo.sample_quadratic_bezier(start, control, end, n=10)
                bones.append(Bone(
                    id=f"rib_{i + 1}_{side.lower()}",
                    english=f"Rib {i + 1}" + (" (floating)" if is_floating else ""),
                    group="Thorax",
                    side=side,
                    kind="curve",
                    points=curve_points,
                    thickness=torso_width * 0.035,
                    depth=depth + (0.03 if side == "L" else -0.03),
                ))
        return bones

    def _pelvis(self, joints, pelvis_centre, spine_up, torso_width) -> Bone | None:
        if not self._visible(joints, HIP_L, HIP_R):
            return None
        hip_l, hip_r = joints[HIP_L].xy, joints[HIP_R].xy
        lateral_l = geo.direction(pelvis_centre, hip_l)
        lateral_r = geo.direction(pelvis_centre, hip_r)
        wing_height = torso_width * 0.30
        wing_flare = torso_width * 0.16
        pubic_drop = torso_width * 0.14
        down = (-spine_up[0], -spine_up[1])

        top_l = (
            hip_l[0] + spine_up[0] * wing_height + lateral_l[0] * wing_flare,
            hip_l[1] + spine_up[1] * wing_height + lateral_l[1] * wing_flare,
        )
        top_r = (
            hip_r[0] + spine_up[0] * wing_height + lateral_r[0] * wing_flare,
            hip_r[1] + spine_up[1] * wing_height + lateral_r[1] * wing_flare,
        )
        pubic_point = (pelvis_centre[0] + down[0] * pubic_drop, pelvis_centre[1] + down[1] * pubic_drop)

        return Bone(
            id="pelvis",
            english="Pelvis",
            group="Pelvis",
            side=None,
            kind="polygon",
            points=[top_l, hip_l, pubic_point, hip_r, top_r],
            thickness=0.0,
            depth=(joints[HIP_L].z + joints[HIP_R].z) / 2,
        )

    def _scapulae(self, joints, torso_width) -> list[Bone]:
        bones = []
        for side, shoulder_idx, hip_idx, other_shoulder_idx in (
            ("L", SHOULDER_L, HIP_L, SHOULDER_R),
            ("R", SHOULDER_R, HIP_R, SHOULDER_L),
        ):
            if not self._visible(joints, shoulder_idx, hip_idx, other_shoulder_idx):
                continue
            shoulder = joints[shoulder_idx].xy
            down = geo.direction(shoulder, joints[hip_idx].xy)
            inward = geo.direction(shoulder, joints[other_shoulder_idx].xy)

            size = torso_width * 0.24
            apex = (shoulder[0] + down[0] * size, shoulder[1] + down[1] * size)
            base_a = (shoulder[0] + inward[0] * size * 0.5, shoulder[1] + inward[1] * size * 0.5)
            base_b = (base_a[0] + down[0] * size * 0.6, base_a[1] + down[1] * size * 0.6)

            bones.append(Bone(
                id=f"scapula_{side.lower()}",
                english="Scapula",
                group="Upper limb",
                side=side,
                kind="polygon",
                points=[shoulder, base_b, apex, base_a],
                thickness=0.0,
                depth=joints[shoulder_idx].z + 0.08,  # sits slightly behind the humerus/clavicle
            ))
        return bones

    def _hand_foot_clusters(self, joints, torso_width) -> list[Bone]:
        """Small clustered ovals standing in for the carpal/tarsal bones
        (design doc section 5) -- not individually landmark-anchored, just
        placed around the wrist/ankle point."""
        bones = []
        radius = torso_width * 0.045
        cluster_specs = (
            ("carpal_l", WRIST_L, "Carpals", "Upper limb", "L"),
            ("carpal_r", WRIST_R, "Carpals", "Upper limb", "R"),
            ("tarsal_l", ANKLE_L, "Tarsals", "Lower limb", "L"),
            ("tarsal_r", ANKLE_R, "Tarsals", "Lower limb", "R"),
        )
        for name, idx, english, group, side in cluster_specs:
            if not self._visible(joints, idx):
                continue
            center = joints[idx].xy
            for j, (dx, dy) in enumerate(((-0.6, -0.4), (0.7, -0.3), (0.0, 0.7))):
                bones.append(Bone(
                    id=f"{name}_{j}",
                    english=english,
                    group=group,
                    side=side,
                    kind="ellipse",
                    points=[(center[0] + dx * radius * 1.3, center[1] + dy * radius * 1.3)],
                    thickness=0.0,
                    depth=joints[idx].z,
                    extra={"rx": radius, "ry": radius * 0.85, "rotation": 0.0},
                ))
        return bones
