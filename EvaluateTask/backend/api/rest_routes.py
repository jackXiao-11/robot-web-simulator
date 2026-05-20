"""REST API endpoints for robot arm status, joint control, and camera."""

from __future__ import annotations

import logging
import math
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

try:
    import pybullet as p
except ImportError:
    p = None

from backend.camera.camera_stream import get_end_effector_image
from backend.control.robot_controller import RobotController

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


# ---------------------------------------------------------------------------
#  Pydantic request models
# ---------------------------------------------------------------------------
class JointControlRequest(BaseModel):
    """Body for POST /api/joint_control."""

    joint_angles: List[float] = Field(
        ..., description="Target joint angles in radians, one per controllable joint"
    )


class TaskControlRequest(BaseModel):
    """Body for POST /api/task_control."""

    position: List[float] = Field(
        ..., min_length=3, max_length=3,
        description="Target end-effector position [x, y, z] in metres"
    )
    orientation: List[float] = Field(
        ..., min_length=3, max_length=3,
        description="Target end-effector orientation [roll, pitch, yaw] in radians"
    )


# ---------------------------------------------------------------------------
#  Helper – grab controller from app state
# ---------------------------------------------------------------------------
def _get_controller(request: Request) -> RobotController:
    controller = request.app.state.controller
    if controller is None:
        raise HTTPException(status_code=503, detail="Simulation not ready")
    return controller


# ---------------------------------------------------------------------------
#  0. POST /api/init  — reset robot to zero position
# ---------------------------------------------------------------------------
@router.post("/init")
async def post_init(request: Request):
    """Reset all joints to 0 rad and reset the step counter.

    Returns the commanded positions so the frontend can refresh sliders.
    """
    controller = _get_controller(request)
    sim_state = request.app.state.sim_state

    n = len(controller.controllable_joints)
    zeros = [0.0] * n

    try:
        controller.set_joint_angles(zeros)
    except Exception as exc:
        logger.exception("reset_to_rest failed")
        raise HTTPException(status_code=500, detail=str(exc))

    if sim_state is not None:
        with sim_state.lock:
            sim_state.step_count = 0

    return {
        "status": "success",
        "message": "Simulation reset – all joints set to 0 rad",
        "positions": zeros,
    }


# ---------------------------------------------------------------------------
#  1. GET /api/status
# ---------------------------------------------------------------------------
@router.get("/status")
async def get_status(request: Request):
    """Return simulation running status and number of controllable joints."""
    controller = _get_controller(request)
    sim_state = request.app.state.sim_state

    return {
        "simulation_running": sim_state.running if sim_state else False,
        "num_joints": len(controller.controllable_joints),
        "step_count": sim_state.step_count if sim_state else 0,
    }


# ---------------------------------------------------------------------------
#  2. GET /api/joints
# ---------------------------------------------------------------------------
@router.get("/joints")
async def get_joints(request: Request):
    """Return joint metadata: name, limits, and mid-range rest angle."""
    controller = _get_controller(request)

    joints = []
    for info in controller.joint_info:
        lower = float(info["lower"])
        upper = float(info["upper"])
        joints.append(
            {
                "index": int(info["index"]),
                "name": str(info["name"]),
                "type": str(info["type"]),
                "lower_limit": lower,
                "upper_limit": upper,
                "rest_angle": (lower + upper) * 0.5,
            }
        )
    return {"joints": joints}


# ---------------------------------------------------------------------------
#  3. GET /api/joint_states
# ---------------------------------------------------------------------------
@router.get("/joint_states")
async def get_joint_states(request: Request):
    """Return current joint angles and velocities.

    Angles in **radians**, velocities in rad/s.
    """
    controller = _get_controller(request)
    states = controller.get_joint_states()
    return {
        "positions": states["positions"],
        "velocities": states["velocities"],
    }


# ---------------------------------------------------------------------------
#  4. POST /api/joint_control
# ---------------------------------------------------------------------------
@router.post("/joint_control")
async def post_joint_control(request: Request, payload: JointControlRequest):
    """Move robot to target joint angles (position control).

    **Body**::

        {"joint_angles": [0.1, -0.5, …]}   // radians

    All target angles are clipped to joint limits before command.
    """
    controller = _get_controller(request)

    n = len(controller.controllable_joints)
    joint_angles = payload.joint_angles

    logger.info(
        "POST /api/joint_control: %d angles received (expected %d): %s",
        len(joint_angles), n,
        [f"{v:.4f}" for v in joint_angles[:6]],
    )

    if len(joint_angles) != n:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {n} joint angles, got {len(joint_angles)}",
        )

    try:
        controller.set_joint_angles([float(v) for v in joint_angles])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("set_joint_angles failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return {"status": "ok"}


# ---------------------------------------------------------------------------
#  5. POST /api/task_control
# ---------------------------------------------------------------------------
@router.post("/task_control")
async def post_task_control(request: Request):
    """Move end-effector to a target pose via inverse kinematics.

    **Body**::

        {
            "position": [x, y, z],               // metres
            "orientation": [roll, pitch, yaw]    // radians (RPY)
        }
    """
    controller = _get_controller(request)

    # --- Parse request body manually with logging ------------------------
    try:
        raw_body = await request.body()
    except Exception as body_exc:
        logger.error("Failed to read request body: %s", body_exc)
        raise HTTPException(status_code=400, detail="Could not read request body")

    raw_text = raw_body.decode("utf-8", errors="replace")
    logger.info("POST /api/task_control: raw body (%d bytes): %s",
                len(raw_body), raw_text[:500])

    # Parse JSON
    try:
        payload = await request.json()
    except Exception as json_exc:
        logger.error("JSON parse failed for body: %s", raw_text[:500])
        raise HTTPException(
            status_code=400,
            detail=f"Invalid JSON: {json_exc}",
        )

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400,
            detail=f"Expected JSON object, got {type(payload).__name__}",
        )

    # --- Validate fields ------------------------------------------------
    position = payload.get("position")
    orientation = payload.get("orientation")

    errors: List[str] = []
    if position is None:
        errors.append("Missing 'position' field")
    if orientation is None:
        errors.append("Missing 'orientation' field")

    if errors:
        raise HTTPException(status_code=400, detail="; ".join(errors))

    if not isinstance(position, list) or len(position) != 3:
        raise HTTPException(
            status_code=400,
            detail=f"'position' must be [x, y, z], got {type(position).__name__} "
                   f"of length {len(position) if isinstance(position, (list, tuple)) else '?'}",
        )
    if not isinstance(orientation, list) or len(orientation) != 3:
        raise HTTPException(
            status_code=400,
            detail=f"'orientation' must be [roll, pitch, yaw], got "
                   f"{type(orientation).__name__} of length "
                   f"{len(orientation) if isinstance(orientation, (list, tuple)) else '?'}",
        )

    try:
        pos = [float(v) for v in position]
        rpy = [float(v) for v in orientation]
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Non-numeric value in position/orientation: {exc}",
        )

    logger.info(
        "IK request: pos=(%.4f, %.4f, %.4f), rpy=(%.4f, %.4f, %.4f) rad "
        "→ (%.1f°, %.1f°, %.1f°)",
        pos[0], pos[1], pos[2],
        rpy[0], rpy[1], rpy[2],
        *(math.degrees(a) for a in rpy),
    )

    # --- Call IK solver ------------------------------------------------
    try:
        ok = controller.move_to_pose(
            target_position=pos,
            target_orientation=rpy,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("move_to_pose raised unexpected exception")
        raise HTTPException(
            status_code=500,
            detail=f"IK solver internal error: {exc}",
        )

    if not ok:
        logger.warning(
            "IK solver failed — pos=(%.4f,%.4f,%.4f) rpy=(%.4f,%.4f,%.4f)",
            *pos, *rpy,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "IK solver failed to converge. "
                "The target pose may be out of the robot's reachable workspace. "
                f"Requested: pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}), "
                f"rpy=({rpy[0]:.3f}, {rpy[1]:.3f}, {rpy[2]:.3f}) rad"
            ),
        )

    logger.info("IK succeeded for target pos=(%.4f, %.4f, %.4f)", *pos)
    return {"status": "success", "message": "IK succeeded"}


# ---------------------------------------------------------------------------
#  6. GET /api/end_effector_pose
# ---------------------------------------------------------------------------
@router.get("/end_effector_pose")
async def get_end_effector_pose(request: Request):
    """Return current end-effector position (metres) and orientation (radians, RPY)."""
    controller = _get_controller(request)

    try:
        position, rpy = controller.get_end_effector_pose()
    except Exception as exc:
        logger.exception("get_end_effector_pose failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "position": position,
        "orientation": rpy,
    }


# ---------------------------------------------------------------------------
#  7. GET /api/camera
# ---------------------------------------------------------------------------
@router.get("/camera")
async def get_camera(request: Request):
    """Return one EE-perspective camera image (RGB + depth) as Base64 data-URIs.

    **Response**::

        {
            "rgb": "data:image/jpeg;base64,…",
            "depth": "data:image/png;base64,…"
        }

    If no cached image is available (simulation just started), a fresh image
    is rendered on-demand.
    """
    controller = _get_controller(request)
    sim_state = request.app.state.sim_state

    # Prefer cached image from the sim loop (fast), fall back to on-demand render
    capture = None
    if sim_state is not None:
        with sim_state.lock:
            capture = sim_state.camera

    if capture is None or not capture.rgb_base64:
        # Render fresh on-demand
        try:
            position, rpy = controller.get_end_effector_pose()
            capture = get_end_effector_image(
                ee_position=position,
                ee_rpy=rpy,
                width=320,
                height=240,
            )
        except Exception as exc:
            logger.exception("on-demand camera render failed")
            raise HTTPException(status_code=500, detail=str(exc))

    return {
        "rgb": capture.rgb_base64,
        "depth": capture.depth_base64,
    }