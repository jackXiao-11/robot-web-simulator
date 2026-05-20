"""Background simulation step-loop with camera capture and state broadcast.

Runs in a daemon thread and publishes data via :class:`SimulationState`.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

try:
    import pybullet as p
except ImportError:
    p = None

from backend.camera.camera_stream import CameraCapture, get_end_effector_image
from backend.config import (
    SIM_STEPS_PER_CAPTURE,
    SIM_STEPS_PER_STATE_BROADCAST,
    SIM_TIME_STEP,
    WS_IMAGE_FPS,
    WS_STATE_FPS,
)
from backend.control.robot_controller import RobotController

logger = logging.getLogger(__name__)

# type alias for the callback signature
StateCallback = Callable[[Dict[str, Any]], None]
ImageCallback = Callable[[CameraCapture], None]


@dataclass
class SimulationState:
    """Thread-safe container for the latest simulation snapshot."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    step_count: int = 0
    running: bool = False

    # latest robot state
    joint_positions: List[float] = field(default_factory=list)
    joint_velocities: List[float] = field(default_factory=list)
    ee_position: List[float] = field(default_factory=list)
    ee_rpy: List[float] = field(default_factory=list)

    # latest camera
    camera: Optional[CameraCapture] = None

    # callbacks
    on_state: Optional[StateCallback] = None
    on_image: Optional[ImageCallback] = None


def run_simulation_loop(
    controller: RobotController,
    state: SimulationState,
    *,
    time_step: float = SIM_TIME_STEP,
    steps_per_capture: int = SIM_STEPS_PER_CAPTURE,
    steps_per_broadcast: int = SIM_STEPS_PER_STATE_BROADCAST,
    image_interval: float = 1.0 / WS_IMAGE_FPS,
    state_interval: float = 1.0 / WS_STATE_FPS,
) -> None:
    """Main background loop: step simulation, capture camera, broadcast state.

    This function does not return until :attr:`SimulationState.running` is
    set to ``False``.  It is intended to run in a daemon thread.
    """
    logger.info("Simulation loop started")
    state.running = True

    last_image_time = 0.0
    last_state_time = 0.0
    loop_start = time.monotonic()

    # ------------------------------------------------------------------
    # Guard: if pybullet is not available (p is None), stop the loop
    # gracefully so that the server can still serve REST endpoints.
    # ------------------------------------------------------------------
    if p is None:
        logger.warning("pybullet is not installed – simulation loop will idle")
        state.running = False
        return

    while state.running:
        t0 = time.monotonic()

        p.stepSimulation()

        with state.lock:
            state.step_count += 1
            step = state.step_count

        # ---- collision-proximity warnings (every 30 steps) -----------
        if step % 30 == 0:
            _warn_near_collisions(controller, step)

        now = time.monotonic()
        elapsed = now - loop_start

        # ---- EE camera capture (every ~10 steps, ~6 Hz at 60 Hz step rate) ----
        if step % steps_per_capture == 0 and (now - last_image_time) >= image_interval:
            try:
                ee_pos, ee_rpy = controller.get_end_effector_pose()

                with state.lock:
                    state.ee_position = ee_pos
                    state.ee_rpy = ee_rpy

                capture = get_end_effector_image(
                    ee_position=ee_pos,
                    ee_rpy=ee_rpy,
                    width=320,
                    height=240,
                )
                with state.lock:
                    state.camera = capture

                if state.on_image is not None:
                    state.on_image(capture)
                last_image_time = now
            except Exception:
                logger.exception("EE camera capture failed")

        # ---- state broadcast ----
        if step % steps_per_broadcast == 0 and (now - last_state_time) >= state_interval:
            try:
                joint_states = controller.get_joint_states()
                ee_pos, ee_rpy = controller.get_end_effector_pose()

                with state.lock:
                    state.joint_positions = joint_states["positions"]  # type: ignore[assignment]
                    state.joint_velocities = joint_states["velocities"]  # type: ignore[assignment]
                    state.ee_position = ee_pos
                    state.ee_rpy = ee_rpy

                msg = {
                    "step": step,
                    "joint_positions": joint_states["positions"],
                    "joint_velocities": joint_states["velocities"],
                    "ee_position": ee_pos,
                    "ee_rpy": ee_rpy,
                    "elapsed": elapsed,
                }

                if state.on_state is not None:
                    state.on_state(msg)
                last_state_time = now
            except Exception:
                logger.exception("State broadcast failed")

        # ---- sleep to maintain target step rate ----
        dt = time.monotonic() - t0
        sleep_time = time_step - dt
        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            logger.warning("Simulation step took %.4f s (target %.4f s)", dt, time_step)

    logger.info("Simulation loop stopped (step_count=%d)", state.step_count)


def _warn_near_collisions(controller: RobotController, step_count: int) -> None:
    """Log a warning when two non-adjacent links approach within 1.5 cm.

    This is a *diagnostic* helper – it does **not** modify joint
    commands.  If warnings appear persistently, the soft limits in
    :class:`RobotController` may need further tightening.

    Parameters
    ----------
    controller : RobotController
        The active controller (must provide a ``robot_id`` attribute).
    step_count : int
        Current simulation step number (for logging).
    """
    SAFETY_THRESHOLD_M = 0.015  # metres

    robot_id = getattr(controller, "robot_id", None)
    if robot_id is None:
        return

    try:
        import pybullet as _pb
    except ImportError:
        return

    num_joints = _pb.getNumJoints(robot_id)
    # Build parent↔child adjacency set (link indices)
    adjacent: set = set()
    # base link (-1) ↔ first link (0) is always adjacent
    adjacent.add((-1, 0))
    adjacent.add((0, -1))
    for j in range(num_joints):
        info = _pb.getJointInfo(robot_id, j)
        parent = int(info[16])
        child = j
        if parent >= 0:
            adjacent.add((parent, child))
            adjacent.add((child, parent))

    all_links = [-1] + list(range(num_joints))
    n_links = len(all_links)

    warned_links: set = set()
    for i in range(n_links):
        for j in range(i + 1, n_links):
            li = all_links[i]
            lj = all_links[j]
            if (li, lj) in adjacent:
                continue

            closest = _pb.getClosestPoints(
                robot_id, robot_id,
                distance=SAFETY_THRESHOLD_M,
                linkIndexA=li,
                linkIndexB=lj,
            )
            if closest:
                dist = float(closest[0][8])
                logger.warning(
                    "Step %d: self-collision proximity! link %d ↔ link %d, "
                    "distance=%.4f m (threshold %.4f m). "
                    "Consider tightening soft limits.",
                    step_count, li, lj, dist, SAFETY_THRESHOLD_M,
                )
                warned_links.add((min(li, lj), max(li, lj)))

    if not warned_links:
        logger.debug(
            "Step %d: all non-adjacent link pairs > %.0f mm apart",
            step_count, SAFETY_THRESHOLD_M * 1000,
        )
