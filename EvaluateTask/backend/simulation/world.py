"""PyBullet world setup – connection, configuration, and robot loading."""

from __future__ import annotations

import logging
from pathlib import Path

try:
    import pybullet as p
    import pybullet_data
except ImportError as exc:
    raise SystemExit(
        "pybullet is required. Install it with: pip install pybullet"
    ) from exc

from backend.config import SIM_GRAVITY, SIM_TIME_STEP

logger = logging.getLogger(__name__)


def connect_pybullet(mode: str = "direct") -> int:
    """Connect to PyBullet and return the client id.

    Parameters
    ----------
    mode : str
        ``"gui"`` or ``"direct"``.

    Returns
    -------
    int
        PyBullet client id (>= 0).
    """
    if mode == "gui":
        client_id = p.connect(p.GUI)
    else:
        client_id = p.connect(p.DIRECT)

    if client_id < 0:
        raise RuntimeError(f"Failed to connect to PyBullet in {mode} mode")
    logger.info("PyBullet connected in %s mode (client_id=%d)", mode.upper(), client_id)
    return client_id


def configure_world() -> None:
    """Set gravity, time-step, load the ground plane, and configure a debug camera."""
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(*SIM_GRAVITY)
    p.setTimeStep(SIM_TIME_STEP)
    p.setRealTimeSimulation(0)

    p.loadURDF("plane.urdf")
    logger.info("World configured: gravity=%s, time_step=%.6f", SIM_GRAVITY, SIM_TIME_STEP)


def load_robot(urdf_path: Path, base_position: tuple[float, float, float] = (0.0, 0.0, 0.05)) -> int:
    """Load the robot URDF into the simulation.

    Parameters
    ----------
    urdf_path : Path
        Resolved path to the URDF file.
    base_position : tuple
        (x, y, z) world position for the robot base.

    Returns
    -------
    int
        PyBullet body unique id of the loaded robot.
    """
    robot_id = p.loadURDF(
        str(urdf_path),
        basePosition=list(base_position),
        useFixedBase=True,
        flags=p.URDF_USE_INERTIA_FROM_FILE | p.URDF_USE_SELF_COLLISION,
    )
    logger.info(
        "Robot loaded: body_id=%d, joint_count=%d, base_position=%s",
        robot_id,
        p.getNumJoints(robot_id),
        base_position,
    )

    # Disable self-collision between adjacent (parent-child) link pairs.
    # Collisions between *non*-adjacent links remain active so that the
    # physics engine can catch, e.g. forearm-upper-arm or arm-body contact.
    _disable_adjacent_self_collisions(robot_id)

    return robot_id


def _disable_adjacent_self_collisions(robot_id: int) -> None:
    """Disable self-collision between each parent and its immediate child link.

    Without this step, the ``URDF_USE_SELF_COLLISION`` flag would also
    activate collision checking for neighbouring links (which are often
    in permanent contact), causing unwanted constraint forces.
    """
    num_joints = p.getNumJoints(robot_id)
    disabled_count = 0

    # 1) base link (-1) ↔ first child link (joint 0) — always adjacent.
    #    Without this the URDF_USE_SELF_COLLISION flag reports a negative
    #    distance between these two links at any non-zero shoulder angle.
    p.setCollisionFilterPair(robot_id, robot_id, -1, 0, enableCollision=0)
    disabled_count += 1
    logger.debug("Self-collision: disabled base (-1) ↔ link 0 pair")

    for joint_idx in range(num_joints):
        info = p.getJointInfo(robot_id, joint_idx)
        parent_idx = int(info[16])  # parent link index in URDF tree
        child_idx = joint_idx      # child is the link *after* this joint
        if parent_idx >= 0:
            p.setCollisionFilterPair(
                robot_id, robot_id, parent_idx, child_idx, enableCollision=0,
            )
            disabled_count += 1

    if disabled_count:
        logger.info(
            "Self-collision: disabled %d parent-child pairs (robot_id=%d)",
            disabled_count, robot_id,
        )
    else:
        logger.warning(
            "Self-collision: no parent-child pairs disabled (robot_id=%d) "
            "– check URDF link hierarchy",
            robot_id,
        )
