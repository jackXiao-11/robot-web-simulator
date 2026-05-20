"""Virtual PyBullet camera capture and Base64 encoding."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

try:
    import pybullet as p
except ImportError:
    p = None

from backend.config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FOV,
    CAMERA_NEAR,
    CAMERA_FAR,
    JPEG_QUALITY,
)
from backend.utils.image_utils import (
    encode_depth_to_base64,
    encode_rgb_to_base64,
    normalize_depth_to_grayscale,
    reshape_buffer,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------
def _rpy_to_rotation_matrix(
    roll: float, pitch: float, yaw: float
) -> List[List[float]]:
    """Convert RPY (radians) to a 3×3 rotation matrix (Rz*yaw * Ry*pitch * Rx*roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ]


def _mat_vec_mul(R: List[List[float]], v: List[float]) -> List[float]:
    """Multiply 3×3 rotation matrix by 3-D vector."""
    return [
        R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
        R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
        R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    ]


def _render_image(width, height, view_matrix, projection_matrix):
    """Call PyBullet's getCameraImage twice (warm-up + real) and return raw buffers."""
    _ = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )
    (_, _, rgb_buffer, depth_buffer, _) = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )
    return rgb_buffer, depth_buffer


def _process_rgb(rgb_buffer, width, height, quality):
    """Reshape RGB buffer and encode to Base64 data-URI."""
    rgb_rows = reshape_buffer(rgb_buffer, width, height, channels=4)
    rgb_pixels = [
        [(r, g, b) for (r, g, b, _) in row] for row in rgb_rows  # type: ignore[misc]
    ]
    return encode_rgb_to_base64(rgb_pixels, format="JPEG", quality=quality), rgb_pixels


def _process_depth(depth_buffer, width, height):
    """Reshape depth buffer and encode to Base64 data-URI."""
    depth_rows = reshape_buffer(depth_buffer, width, height, channels=1)
    depth_gray = normalize_depth_to_grayscale(depth_rows)  # type: ignore[arg-type]
    return encode_depth_to_base64(depth_gray), depth_gray


# ---------------------------------------------------------------------------
#  JET pseudo-colour
# ---------------------------------------------------------------------------
def _apply_jet_colormap(
    gray_rows: list[list[int]],
) -> list[list[tuple[int, int, int]]]:
    """Convert 8‑bit grayscale rows to RGB rows using the MATLAB JET colormap.

    Parameters
    ----------
    gray_rows : list[list[int]]
        Pixel values in [0, 255].

    Returns
    -------
    list[list[tuple[int, int, int]]]
        RGB pixel rows ready for PNG encoding.
    """
    rgb_rows: list[list[tuple[int, int, int]]] = []
    for row in gray_rows:
        rgb_row: list[tuple[int, int, int]] = []
        for v in row:
            t = max(0.0, min(1.0, v / 255.0))

            # Red channel
            if t < 0.375:
                r = 0.0
            elif t < 0.625:
                r = (t - 0.375) / 0.25
            elif t < 0.875:
                r = 1.0
            else:
                r = 1.0 - (t - 0.875) / 0.125

            # Green channel
            if t < 0.125:
                g = 0.0
            elif t < 0.375:
                g = (t - 0.125) / 0.25
            elif t < 0.625:
                g = 1.0
            elif t < 0.875:
                g = 1.0 - (t - 0.625) / 0.25
            else:
                g = 0.0

            # Blue channel
            if t < 0.125:
                b = 0.5 + t / 0.125 * 0.5
            elif t < 0.375:
                b = 1.0
            elif t < 0.625:
                b = 1.0 - (t - 0.375) / 0.25
            else:
                b = 0.0

            rgb_row.append((
                int(max(0, min(255, round(r * 255)))),
                int(max(0, min(255, round(g * 255)))),
                int(max(0, min(255, round(b * 255)))),
            ))
        rgb_rows.append(rgb_row)
    return rgb_rows


# ---------------------------------------------------------------------------
#  Data class
# ---------------------------------------------------------------------------
@dataclass
class CameraCapture:
    """Holds the raw and encoded output of one camera snapshot."""

    rgb_base64: str = ""
    depth_base64: str = ""
    width: int = CAMERA_WIDTH
    height: int = CAMERA_HEIGHT
    # raw data (optional, for debugging)
    rgb_pixels: Optional[List[List[Tuple[int, int, int]]]] = field(default=None, repr=False)
    depth_pixels: Optional[List[List[int]]] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
#  Legacy: external camera looking at a target point
# ---------------------------------------------------------------------------
def capture_camera_frame(
    target_position: Tuple[float, float, float],
    *,
    distance: float = 1.20,
    yaw: float = 45.0,
    pitch: float = -25.0,
    width: int = CAMERA_WIDTH,
    height: int = CAMERA_HEIGHT,
    fov: float = CAMERA_FOV,
    near_val: float = CAMERA_NEAR,
    far_val: float = CAMERA_FAR,
) -> CameraCapture:
    """Render RGB + depth from a virtual camera looking at *target_position*.

    Parameters
    ----------
    target_position : tuple
        World coords (x, y, z) the camera looks at.
    distance, yaw, pitch : float
        Spherical coords relative to target.
    width, height : int
        Image resolution.
    fov, near_val, far_val : float
        Projection parameters.

    Returns
    -------
    CameraCapture
        Contains Base64-encoded RGB and depth data-URIs.
    """
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=target_position,
        distance=distance,
        yaw=yaw,
        pitch=pitch,
        roll=0.0,
        upAxisIndex=2,
    )
    projection_matrix = p.computeProjectionMatrixFOV(
        fov=fov,
        aspect=float(width) / float(height),
        nearVal=near_val,
        farVal=far_val,
    )

    rgb_buffer, depth_buffer = _render_image(width, height, view_matrix, projection_matrix)
    rgb_b64, rgb_pixels = _process_rgb(rgb_buffer, width, height, JPEG_QUALITY)
    depth_b64, depth_gray = _process_depth(depth_buffer, width, height)

    return CameraCapture(
        rgb_base64=rgb_b64,
        depth_base64=depth_b64,
        width=width,
        height=height,
        rgb_pixels=rgb_pixels,
        depth_pixels=depth_gray,
    )


# ---------------------------------------------------------------------------
#  End-effector perspective camera (mounted on gripper, looking forward)
# ---------------------------------------------------------------------------
def get_end_effector_image(
    ee_position: List[float],
    ee_rpy: List[float],
    width: int = 320,
    height: int = 240,
) -> CameraCapture:
    """Render camera image from the end-effector's point of view.

    Uses the provided end-effector position and RPY orientation to build a
    view matrix looking along the EE's local +X axis, then renders RGB
    (JPEG) and depth (JET pseudo-colour PNG) images via PyBullet.

    Parameters
    ----------
    ee_position : list[float]
        World position [x, y, z] of the end-effector.
    ee_rpy : list[float]
        Orientation [roll, pitch, yaw] in radians.
    width, height : int
        Output image resolution.  Defaults to 320×240.

    Returns
    -------
    CameraCapture
        Contains Base64-encoded RGB (JPEG) and depth (PNG, JET) data-URIs.
    """
    # ── 1. Unpack pose ─────────────────────────────────────────────
    pos = [float(ee_position[0]), float(ee_position[1]), float(ee_position[2])]
    roll, pitch, yaw = float(ee_rpy[0]), float(ee_rpy[1]), float(ee_rpy[2])

    logger.debug(
        "get_end_effector_image: pos=(%.4f, %.4f, %.4f), rpy=(%.4f, %.4f, %.4f)",
        pos[0], pos[1], pos[2], roll, pitch, yaw,
    )

    # ── 2. Build view matrix (look along EE local +X) ─────────────
    R = _rpy_to_rotation_matrix(roll, pitch, yaw)

    forward = [R[0][0], R[1][0], R[2][0]]  # local X in world
    up = [R[0][1], R[1][1], R[2][1]]       # local Y = up

    target = [
        pos[0] + forward[0],
        pos[1] + forward[1],
        pos[2] + forward[2],
    ]

    view_matrix = p.computeViewMatrix(
        cameraEyePosition=pos,
        cameraTargetPosition=target,
        cameraUpVector=up,
    )
    projection_matrix = p.computeProjectionMatrixFOV(
        fov=CAMERA_FOV,
        aspect=float(width) / float(height),
        nearVal=CAMERA_NEAR,
        farVal=CAMERA_FAR,
    )

    # ── 3. Render ─────────────────────────────────────────────────
    rgb_buffer, depth_buffer = _render_image(width, height, view_matrix, projection_matrix)

    # ── 4. RGB → JPEG base64 ──────────────────────────────────────
    rgb_b64, rgb_pixels = _process_rgb(rgb_buffer, width, height, JPEG_QUALITY)

    # ── 5. Depth → normalise → JET colormap → PNG base64 ──────────
    depth_rows = reshape_buffer(depth_buffer, width, height, channels=1)
    depth_gray = normalize_depth_to_grayscale(depth_rows)  # type: ignore[arg-type]
    depth_jet = _apply_jet_colormap(depth_gray)
    depth_b64 = encode_rgb_to_base64(depth_jet, format="PNG")

    return CameraCapture(
        rgb_base64=rgb_b64,
        depth_base64=depth_b64,
        width=width,
        height=height,
        rgb_pixels=rgb_pixels,
        depth_pixels=depth_gray,
    )