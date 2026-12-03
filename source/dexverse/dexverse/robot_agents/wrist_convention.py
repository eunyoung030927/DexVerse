# Copyright (c) 2025-2026, The DexVerse Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common wrist convention of the floating hands, v1 ("as if every hand were on the same robot arm").

The simulator is NOT changed: every hand keeps its released virtual wrist joints, so recorded demonstrations replay
exactly as before. The convention is applied to what is RECORDED and to what a policy outputs:

* Wrist frame W: origin = the hand's arm mounting face (manufacturer hand-side face, arm-specific adapters excluded);
  x = fingertip direction, z = palm-facing direction, y = z x x. Identical for left and right hands (not mirrored),
  matching DexJoCo-X, where all hands hang off one arm attachment site with fingertips +x and the palm side +z.
* Wrist value (state and action) = pose of W in the world (environment) frame, relative to the home pose:
  position ``p_W - WRIST_HOME_POS`` along world x, y, z and rotation ``WRIST_HOME_ROT^-1 * R_W`` (rotation vector or
  6D). 0 = W at WRIST_HOME_POS with fingers along world +x and the palm facing world -z, for every hand and task.
* Data recording (dexverse.data_collection.lerobot_spool) writes ``action.wrist_v1`` / ``observation.state.wrist_v1``
  (+ ``_rot6d``) from the hand's own joint values; evaluation (dexverse.data_collection.ee_action_decoder) turns a
  policy's wrist_v1 output back into that hand's joint targets. Both use the table below, so the hand-specific
  geometry (joint order, axes, base pose, distance from the old pivot to the mounting face) never reaches a policy.

The table gives W on each hand: the mounting point and W's axes in the hand root-link frame, and the root link's
pose in ``last_body`` (child body of the hand's last virtual rotation joint; its origin is the point the released
rotation joints turn about). Checked in the simulator by ``scripts/env_tools/check_wrist_convention.py``.

Covered: the six right single hands (2026-12-02), the left single hands and both hands of the bimanual robots
(2026-12-03; no left single LEAP exists). A robot without an entry gets no wrist_v1 columns.

This module is pure Python (no Isaac / numpy imports) so it loads anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Quat = tuple[float, float, float, float]  # (w, x, y, z)
Vec3 = tuple[float, float, float]

WRIST_HOME_POS: Vec3 = (-0.25, 0.0, 0.8)
"""World (environment-frame) position of W for the wrist value 0."""

WRIST_HOME_ROT: Quat = (0.0, 1.0, 0.0, 0.0)
"""World orientation of W for the wrist value 0: Rx(pi), i.e. fingers +x, palm facing -z (palm down)."""


# W orientation in the hand root-link frame (columns of the rotation = W's x, y, z in root coordinates), snapped
# to the nearest axis-aligned rotation of the measured open-hand frame (x = root -> mean non-thumb fingertip, palm
# side = where the fingertips move at mid-range joints; dexverse_xlvla.hands._measure_canonical_frame, URDF zero
# pose). Residual angle between the measured and the snapped frame, 2026-12-02: shadow 0.0 deg, allegro 0.0,
# inspire 1.3, leap 2.3, sharpa 2.0, wuji 5.3 (wuji's open fingers lean 5 deg off its palm-link z axis).
_FINGERS_X_PALM_MINUS_Z: Quat = (0.0, 1.0, 0.0, 0.0)  # diag(1, -1, -1): fingertips +x, palm -z of the root
_FINGERS_Z_PALM_X: Quat = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))  # x_W = +z, y_W = -y, z_W = +x of the root


@dataclass(frozen=True)
class HandWrist:
    """Where W sits on one hand (all poses in metres, quaternions (w, x, y, z))."""

    root_link: str
    """Hand root link of ``mount_point`` (frame of cross_dex ``mount_flange.json``)."""
    mount_point: Vec3
    """Arm mounting face in the root-link frame (copied from cross_dex ``ours/wrist_pairs/mount_flange.json``)."""
    root_to_wrist_rot: Quat
    """W orientation in the root-link frame."""
    last_body: str
    """Child body of the hand's last virtual rotation joint; its origin is the pivot of the released rotation joints."""
    last_body_to_root: tuple[Vec3, Quat]
    """Pose of ``root_link`` in ``last_body`` (fixed joints of the released USD, read with pxr 2026-12-02)."""
    root_link_is_body: bool = True
    """False when ``root_link`` names no body of the USD (LEAP: URDF base_link; the USD ``base_link`` is the
    floating base), so the root link is reached from ``last_body`` instead."""


_I: Quat = (1.0, 0.0, 0.0, 0.0)
_O: Vec3 = (0.0, 0.0, 0.0)

# robot_type -> entry
HAND_WRISTS: dict[str, HandWrist] = {
    "floating_shadow_right": HandWrist(
        # forearm origin = UR flange (sr_interface srhand_ur.urdf.xacro); DexVerse drops the forearm and WRJ1/2
        root_link="z_rotation_link",
        mount_point=(-0.24701, 0.0, 0.01),
        root_to_wrist_rot=_FINGERS_X_PALM_MINUS_Z,
        last_body="z_rotation_link",
        last_body_to_root=(_O, _I),
    ),
    "floating_allegro_right": HandWrist(
        # allegro_hand_ros_v4 palm_link_z 0.095 / dex-urdf wrist link
        root_link="base_link",
        mount_point=(0.0, 0.0, -0.095),
        root_to_wrist_rot=_FINGERS_Z_PALM_X,
        last_body="z_rotation_joint_link",
        last_body_to_root=((0.095, 0.0, 0.0), (0.7071055, 0.0, 0.7071081, 0.0)),  # fixed joint base_to_hand
    ),
    "floating_inspire_right": HandWrist(
        # dex-urdf rm75_inspire: arm last link frame = base (URDF "base" = USD hand_root)
        root_link="hand_root",
        mount_point=(0.0, 0.0, 0.0),
        root_to_wrist_rot=_FINGERS_Z_PALM_X,
        last_body="z_rotation_joint_link",
        last_body_to_root=(_O, (0.707109, 0.0, 0.70710456, 0.0)),  # fixed joint base_to_hand
    ),
    "floating_leap_right": HandWrist(
        # dex-urdf leap_hand base link (virtual; no official arm mount transform). Root = URDF base_link
        # (leap_hand_right_fixed.urdf), which has no USD body: palm_wrist = base_link * Ry(-1.5714)
        root_link="base_link",
        mount_point=(0.00199, 0.002, 0.01),
        root_to_wrist_rot=_FINGERS_X_PALM_MINUS_Z,
        last_body="palm_wrist",
        last_body_to_root=(_O, (0.7068933, 0.0, 0.7073202, 0.0)),  # inverse of the released z_rotation_joint localRot0
        root_link_is_body=False,
    ),
    "floating_sharpa_right": HandWrist(
        # right_sharpa_wave_with_flange.urdf: flange -> wrist 0.5 mm -> right_hand_C_MC 29 mm
        root_link="right_hand_C_MC",
        mount_point=(0.0, 0.0, -0.0295),
        root_to_wrist_rot=_FINGERS_Z_PALM_X,
        last_body="right_hand_C_MC",
        last_body_to_root=(_O, _I),
    ),
    "floating_wuji_right": HandWrist(
        # wuji-description right_palm_link mesh bottom (no mount link in the official URDF; adapters excluded)
        root_link="right_palm_link",
        mount_point=(0.0, 0.0, -0.009),
        root_to_wrist_rot=_FINGERS_Z_PALM_X,
        last_body="right_palm_link",
        last_body_to_root=(_O, _I),
    ),
    # --- left single hands and bimanual robots (2026-12-03) -----------------------------------------------------
    # Derived from the right single hands above, in the simulator at the all-zero joint configuration:
    # * right hand of a bimanual robot: same links as the single right hand (body origins match to 0.000 mm), so
    #   W is the single right hand's W expressed in the palm body;
    # * left hands: the palm-frame mirror image of the right hand's W origin, with x = fingertips, z = palm side and
    #   y = z x x (the convention is NOT mirrored, so y points to the opposite anatomical side than on a right hand).
    #   Mirror found by matching the body origins of the two hands: Shadow x -> -x (0.000 mm), Sharpa y -> -y
    #   (0.001 mm), Wuji y -> -y (0.3 mm), Inspire z -> -z (2.7 mm; mount at the palm-frame origin either way),
    #   Allegro y -> -y (the mount is on the mirror plane), LEAP y -> -y plus a shift fitted on the palm attachment
    #   points (thumb base and the three finger pip bodies, 0.4 mm): the LEAP left palm part has its own frame.
    # ``root_link`` is the palm body here and ``last_body_to_root`` its pose in ``last_body`` (measured).
    # Keys: ``<robot_type>`` for a single hand, ``<robot_type>:<side>`` for each hand of a bimanual robot.
    "floating_shadow_left": HandWrist(
        root_link="palm",
        mount_point=(0.0, 0.01, -0.24701),
        root_to_wrist_rot=(0.5, 0.5, -0.5, 0.5),
        last_body="z_rotation_link",
        last_body_to_root=((0.0, 0.0, 0.0), (0.5000031, 0.5, 0.4999969, 0.5)),
    ),
    "floating_shadow_bimanual:right": HandWrist(
        root_link="rh_palm",
        mount_point=(0.0, 0.01, -0.24701),
        root_to_wrist_rot=(0.5, 0.5, -0.5, 0.5),
        last_body="rh_z_rotation_link",
        last_body_to_root=((0.0, 0.0, 0.0), (0.5000031, 0.5, 0.4999969, 0.5)),
    ),
    "floating_shadow_bimanual:left": HandWrist(
        root_link="lh_palm",
        mount_point=(0.0, 0.01, -0.24701),
        root_to_wrist_rot=(0.5, 0.5, -0.5, 0.5),
        last_body="lh_z_rotation_link",
        last_body_to_root=((0.0, 0.0, 0.0), (0.5000031, 0.5, 0.4999969, 0.5)),
    ),
    "floating_allegro_left": HandWrist(
        root_link="palm",
        mount_point=(0.0, 0.0, -0.03),
        root_to_wrist_rot=(0.0, 0.7071068, 0.0, 0.7071068),
        last_body="z_rotation_joint_link",
        last_body_to_root=((0.03, 0.0, 0.0), (0.7071055, 0.0, 0.7071081, 0.0)),
    ),
    "floating_allegro_bimanual:right": HandWrist(
        root_link="right_palm",
        mount_point=(0.0, 0.0, -0.03),
        root_to_wrist_rot=(0.0, 0.7071068, 0.0, 0.7071068),
        last_body="right_wrist_rot_z_link",
        last_body_to_root=((0.03, 0.0, 0.0), (0.7071055, 0.0, 0.7071081, 0.0)),
    ),
    "floating_allegro_bimanual:left": HandWrist(
        root_link="left_palm",
        mount_point=(0.0, 0.0, -0.03),
        root_to_wrist_rot=(0.0, 0.7071068, 0.0, 0.7071068),
        last_body="left_wrist_rot_z_link",
        last_body_to_root=((0.03, 0.0, 0.0), (0.7071055, 0.0, 0.7071081, 0.0)),
    ),
    "floating_inspire_left": HandWrist(
        root_link="hand_base_link",
        mount_point=(0.0, 0.0, 0.0),
        root_to_wrist_rot=(0.5, 0.5, -0.5, -0.5),
        last_body="z_rotation_joint_link",
        last_body_to_root=((0.0, 0.0, 0.0), (0.5000016, 0.5000003, -0.4999984, 0.4999997)),
    ),
    "floating_inspire_bimanual:right": HandWrist(
        root_link="right_hand_base_link",
        mount_point=(0.0, 0.0, 0.0),
        root_to_wrist_rot=(0.5, 0.5, -0.5, -0.5),
        last_body="right_wrist_rot_z_link",
        last_body_to_root=((0.0, 0.0, 0.0), (0.5, 0.5000018, -0.4999969, 0.5000012)),
    ),
    "floating_inspire_bimanual:left": HandWrist(
        root_link="left_hand_base_link",
        mount_point=(0.0, 0.0, 0.0),
        root_to_wrist_rot=(0.5, 0.5, -0.5, -0.5),
        last_body="left_wrist_rot_z_link",
        last_body_to_root=((0.0, 0.0, 0.0), (0.5000016, 0.5000003, -0.4999984, 0.4999997)),
    ),
    "floating_leap_bimanual:right": HandWrist(
        root_link="right_palm_lower",
        mount_point=(-0.098, -0.038, 0.0),
        root_to_wrist_rot=(0.0, 1.0, 0.0, 0.0),
        last_body="right_base",
        last_body_to_root=((0.0, 0.038, 0.098), (0.707109, 0.0, -0.7071046, 0.0)),
    ),
    "floating_leap_bimanual:left": HandWrist(
        root_link="left_palm_lower_left",
        mount_point=(-0.17346, -0.05357, 0.0265),
        root_to_wrist_rot=(0.0, 1.0, 0.0, 0.0),
        last_body="left_base",
        last_body_to_root=((0.015, 0.055, 0.17), (0.707109, 0.0, -0.7071046, 0.0)),
    ),
    "floating_sharpa_left": HandWrist(
        root_link="left_hand_C_MC",
        mount_point=(0.0, 0.0, -0.0295),
        root_to_wrist_rot=(0.0, 0.7071068, 0.0, 0.7071068),
        last_body="left_hand_C_MC",
        last_body_to_root=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ),
    "floating_sharpa_bimanual:right": HandWrist(
        root_link="right_hand_C_MC",
        mount_point=(0.0, 0.0, -0.0295),
        root_to_wrist_rot=(0.0, 0.7071068, 0.0, 0.7071068),
        last_body="right_hand_C_MC",
        last_body_to_root=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ),
    "floating_sharpa_bimanual:left": HandWrist(
        root_link="left_hand_C_MC",
        mount_point=(0.0, 0.0, -0.0295),
        root_to_wrist_rot=(0.0, 0.7071068, 0.0, 0.7071068),
        last_body="left_hand_C_MC",
        last_body_to_root=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ),
    "floating_wuji_left": HandWrist(
        root_link="left_palm_link",
        mount_point=(0.0, 0.0, -0.00899),
        root_to_wrist_rot=(0.0, 0.7071068, 0.0, 0.7071068),
        last_body="left_palm_link",
        last_body_to_root=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ),
    "floating_wuji_bimanual:right": HandWrist(
        root_link="right_palm_link",
        mount_point=(0.0, 0.0, -0.009),
        root_to_wrist_rot=(0.0, 0.7071068, 0.0, 0.7071068),
        last_body="right_palm_link",
        last_body_to_root=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ),
    "floating_wuji_bimanual:left": HandWrist(
        root_link="left_palm_link",
        mount_point=(0.0, 0.0, -0.00899),
        root_to_wrist_rot=(0.0, 0.7071068, 0.0, 0.7071068),
        last_body="left_palm_link",
        last_body_to_root=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ),
}


def hand_wrist(robot_type: str | None, side: str, n_hands: int = 1) -> HandWrist | None:
    """Table entry of one hand of a robot: ``<robot_type>`` for a single-hand robot, ``<robot_type>:<side>`` for a
    hand of a bimanual one. None when the robot / hand has no entry."""
    if robot_type is None:
        return None
    return HAND_WRISTS.get(robot_type if n_hands == 1 else f"{robot_type}:{side}")


# --- quaternion helpers (w, x, y, z) ---------------------------------------------------------------------------


def quat_normalize(q: Quat) -> Quat:
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)  # type: ignore[return-value]


def quat_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_conj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def quat_apply(q: Quat, v: Vec3) -> Vec3:
    p = quat_mul(quat_mul(q, (0.0, *v)), quat_conj(q))
    return (p[1], p[2], p[3])


def pose_mul(a: tuple[Vec3, Quat], b: tuple[Vec3, Quat]) -> tuple[Vec3, Quat]:
    pa, qa = a
    pb, qb = b
    r = quat_apply(qa, pb)
    return (pa[0] + r[0], pa[1] + r[1], pa[2] + r[2]), quat_normalize(quat_mul(qa, qb))


def root_to_wrist(hand: HandWrist) -> tuple[Vec3, Quat]:
    """Pose of W in the hand root-link frame."""
    return hand.mount_point, quat_normalize(hand.root_to_wrist_rot)


def last_body_to_wrist(hand: HandWrist) -> tuple[Vec3, Quat]:
    """Pose of W in ``last_body`` (the child body of the hand's last virtual rotation joint)."""
    p, q = hand.last_body_to_root
    return pose_mul((p, quat_normalize(q)), root_to_wrist(hand))
