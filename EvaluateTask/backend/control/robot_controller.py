"""RobotController: joint-space and task-space control for a PyBullet robot.

Provides:
- set_joint_angles()      – joint-space position control with limit checking
- get_joint_states()      – read current joint positions / velocities
- move_to_pose()          – task-space control via PyBullet built-in IK
- get_end_effector_pose() – return end-effector XYZ + RPY
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

try:
    import pybullet as p
except ImportError as exc:
    raise SystemExit(
        "pybullet is required. Install it with: pip install pybullet"
    ) from exc

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
JointInfoDict = Dict[str, Union[float, int, str]]
JointLimits = Dict[int, Tuple[float, float]]  # joint_index -> (lower, upper)
JointState = Dict[str, Union[float, List[float]]]


class RobotController:
    """High-level controller for a PyBullet robot body.

    Parameters
    ----------
    robot_id : int
        PyBullet body unique id returned by ``p.loadURDF()``.
    joint_info_list : list[dict]
        Output of ``collect_joint_info()`` from the kickstart script –
        one dict per joint with keys *index*, *name*, *type*, *lower*,
        *upper*, *max_force*, *max_velocity*.
    end_effector_link_index : int, optional
        PyBullet link index treated as the end-effector.
        Defaults to the last link (``p.getNumJoints(robot_id) - 1``).
    default_force : float
        Default motor force used when a joint has ``max_force == 0``.
    """

    # ------------------------------------------------------------------
    def __init__(
        self,
        robot_id: int,
        joint_info_list: List[JointInfoDict],
        end_effector_link_index: Optional[int] = None,
        default_force: float = 50.0,
        zero_offsets: Optional[Sequence[float]] = None,
    ) -> None:
        self._robot_id = robot_id
        self._joint_info = joint_info_list
        self._default_force = default_force

        # --- build joint limit lookup ---------------------------------
        self._limits: JointLimits = {}
        self._controllable_indices: List[int] = []
        self._joint_name_map: Dict[str, int] = {}

        for joint in self._joint_info:
            idx = int(joint["index"])
            jtype = str(joint["type"])
            lower = float(joint["lower"])
            upper = float(joint["upper"])

            self._joint_name_map[str(joint["name"])] = idx

            if jtype in {"revolute", "prismatic"}:
                self._controllable_indices.append(idx)
                # Use URDF limits when they are finite and ordered
                if math.isfinite(lower) and math.isfinite(upper) and lower < upper:
                    self._limits[idx] = (lower, upper)
                else:
                    # No meaningful limits in URDF – use a wide default
                    self._limits[idx] = (-math.pi, math.pi)

        # --- soft (stricter) limits to prevent self-collision ---------
        # Joint_Elbow: forearm must not fold backward into upper arm.
        elbow_idx = self._joint_name_map.get("Joint_Elbow", None)
        if elbow_idx is not None and elbow_idx in self._limits:
            urdf_lower, urdf_upper = self._limits[elbow_idx]
            soft_lower = max(urdf_lower, -2.2)  # -2.2 rad ≈ -126°; URDF lower is -2.617
            if soft_lower > urdf_lower:
                self._limits[elbow_idx] = (soft_lower, urdf_upper)
                logger.info(
                    "Joint_Elbow (idx=%d) soft-limit applied: "
                    "URDF lower %.4f → soft lower %.4f rad to prevent "
                    "forearm/upper-arm self-collision",
                    elbow_idx, urdf_lower, soft_lower,
                )

        # Joint_Shoulder_Inner: base yaw – tighten from [-2.897, 2.897]
        # to [-2.5, 2.5] to prevent base link ↔ Link_Base penetration.
        shoulder_inner_idx = self._joint_name_map.get("Joint_Shoulder_Inner", None)
        if shoulder_inner_idx is not None and shoulder_inner_idx in self._limits:
            urdf_lower, urdf_upper = self._limits[shoulder_inner_idx]
            soft_lower = max(urdf_lower, -2.5)
            soft_upper = min(urdf_upper, 2.5)
            if soft_lower > urdf_lower or soft_upper < urdf_upper:
                self._limits[shoulder_inner_idx] = (soft_lower, soft_upper)
                logger.info(
                    "Joint_Shoulder_Inner (idx=%d) soft-limit applied: "
                    "URDF [%.4f, %.4f] → soft [%.4f, %.4f] rad to prevent "
                    "base-link self-collision",
                    shoulder_inner_idx,
                    urdf_lower, urdf_upper, soft_lower, soft_upper,
                )

        # Joint_Shoulder_Outer: upper arm lift – tighten from
        # [-0.314, 3.141] to [-0.2, 2.9] to prevent upper-arm/body
        # and upper-arm/forearm penetration.
        shoulder_outer_idx = self._joint_name_map.get("Joint_Shoulder_Outer", None)
        if shoulder_outer_idx is not None and shoulder_outer_idx in self._limits:
            urdf_lower, urdf_upper = self._limits[shoulder_outer_idx]
            soft_lower = max(urdf_lower, -0.2)
            soft_upper = min(urdf_upper, 2.9)
            if soft_lower > urdf_lower or soft_upper < urdf_upper:
                self._limits[shoulder_outer_idx] = (soft_lower, soft_upper)
                logger.info(
                    "Joint_Shoulder_Outer (idx=%d) soft-limit applied: "
                    "URDF [%.4f, %.4f] → soft [%.4f, %.4f] rad to prevent "
                    "upper-arm/body self-collision",
                    shoulder_outer_idx,
                    urdf_lower, urdf_upper, soft_lower, soft_upper,
                )

        # --- sign-inversion set: joints whose displayed angle should  --
        # --- be flipped relative to the physical motor so that         --
        # --- "positive" means a naturally intuitive direction.         --
        self._sign_invert_set: set = set()
        if elbow_idx is not None and elbow_idx in self._controllable_indices:
            self._sign_invert_set.add(elbow_idx)
            logger.info(
                "Elbow joint (Joint_Elbow, idx=%d) tagged for sign inversion", elbow_idx
            )

        # --- zero offsets per controllable joint ----------------------
        n_ctrl = len(self._controllable_indices)
        self._zero_offsets: Dict[int, float] = {}
        if zero_offsets is not None:
            for i, idx in enumerate(self._controllable_indices):
                if i < len(zero_offsets):
                    self._zero_offsets[idx] = float(zero_offsets[i])
        # Pad remaining with 0.0
        for idx in self._controllable_indices:
            if idx not in self._zero_offsets:
                self._zero_offsets[idx] = 0.0

        # --- flat lower / upper limit lists for IK (matching controllable order) -
        self._lower_limits: List[float] = []
        self._upper_limits: List[float] = []
        for idx in self._controllable_indices:
            lo, hi = self._limits.get(idx, (-math.pi, math.pi))
            self._lower_limits.append(lo)
            self._upper_limits.append(hi)

        # --- end-effector link ----------------------------------------
        num_joints = p.getNumJoints(self._robot_id)
        if end_effector_link_index is None:
            end_effector_link_index = num_joints - 1
        if end_effector_link_index < 0 or end_effector_link_index >= num_joints:
            raise ValueError(
                f"end_effector_link_index {end_effector_link_index} out of "
                f"range [0, {num_joints - 1}]"
            )
        self._ee_link_idx = end_effector_link_index

        logger.info(
            "RobotController ready: robot_id=%d, controllable_joints=%d, "
            "ee_link=%d (%s), zero_offsets=%s",
            self._robot_id,
            len(self._controllable_indices),
            self._ee_link_idx,
            self.get_link_name(self._ee_link_idx),
            {idx: f"{v:.3f} rad" for idx, v in self._zero_offsets.items()},
        )

    # ------------------------------------------------------------------
    #  Properties / introspection
    # ------------------------------------------------------------------
    @property
    def robot_id(self) -> int:
        """Return the PyBullet body unique id."""
        return self._robot_id

    @property
    def joint_info(self) -> List[JointInfoDict]:
        """Return the joint metadata list (read-only copy)."""
        return list(self._joint_info)

    @property
    def controllable_joints(self) -> List[int]:
        """Return sorted list of controllable joint indices."""
        return list(self._controllable_indices)

    @property
    def joint_limits(self) -> JointLimits:
        """Return a copy of the ``{joint_index: (lower, upper)}`` mapping."""
        return dict(self._limits)

    @property
    def end_effector_link_index(self) -> int:
        """PyBullet link index of the end-effector."""
        return self._ee_link_idx

    # ------------------------------------------------------------------
    def get_link_name(self, link_index: int) -> str:
        """Return the link name for *link_index* (base = -1)."""
        if link_index == -1:
            return p.getBodyInfo(self._robot_id)[0].decode("utf-8")
        info = p.getJointInfo(self._robot_id, link_index)
        return info[12].decode("utf-8")

    # ------------------------------------------------------------------
    #  Joint-space control
    # ------------------------------------------------------------------
    def set_joint_angles(
        self,
        targets: Union[Dict[int, float], Sequence[float]],
        *,
        force: Optional[float] = 500.0,
        velocity: float = 0.0,
        position_gain: Optional[float] = None,
        velocity_gain: Optional[float] = None,
        skip_offsets: bool = False,
    ) -> Dict[int, float]:
        """Command one or more joints to a target position (position control).

        Parameters
        ----------
        targets : dict or sequence
            - ``{joint_index: target_radians}`` – controls specified joints.
            - ``[rad0, rad1, …]`` – controls all controllable joints in
              index order.  The sequence length must match
              ``len(self.controllable_joints)``.
        force : float, optional
            Motor force.  Defaults to 500.0 (high enough to overcome gravity).
        velocity : float
            Target velocity (default 0 for position control).
        position_gain, velocity_gain : float, optional
            Optional PD gains forwarded to PyBullet.
        skip_offsets : bool
            If True, do NOT apply zero offsets (e.g. when called from IK,
            which already provides absolute joint angles).

        Returns
        -------
        dict
            ``{joint_index: commanded_target}`` – the values actually sent
            after limit clamping.

        Raises
        ------
        ValueError
            If a joint index is not controllable or the sequence length
            is wrong.
        """
        # ---- normalise input format ---------------------------------
        if isinstance(targets, dict):
            cmd_map = {int(k): float(v) for k, v in targets.items()}
        else:
            seq = list(targets)
            if len(seq) != len(self._controllable_indices):
                raise ValueError(
                    f"Expected {len(self._controllable_indices)} target values "
                    f"(one per controllable joint), got {len(seq)}"
                )
            cmd_map = dict(zip(self._controllable_indices, seq))

        logger.info(
            "set_joint_angles: controllable_indices=%s, targets=%s, skip_offsets=%s",
            self._controllable_indices,
            {idx: f"{v:.4f} rad ({math.degrees(v):.1f}°)" for idx, v in cmd_map.items()},
            skip_offsets,
        )

        # ---- validate, apply zero offset (when enabled) & clamp ----
        applied: Dict[int, float] = {}
        for idx, raw_angle in cmd_map.items():
            if idx not in self._controllable_indices:
                raise ValueError(
                    f"Joint {idx} is not controllable "
                    f"(controllable: {self._controllable_indices})"
                )

            # ---- sign inversion for frontend-display joints -----------
            if idx in self._sign_invert_set:
                raw_angle = -raw_angle  # frontend "+" → physics "-"

            # Add zero offset only for slider-driven control.
            # IK already provides absolute angles → skip.
            offset = self._zero_offsets.get(idx, 0.0)
            if skip_offsets or offset == 0.0:
                offset_angle = raw_angle
            else:
                offset_angle = raw_angle + offset

            lower, upper = self._limits.get(idx, (-math.pi, math.pi))
            clamped = max(lower, min(upper, offset_angle))
            if not math.isclose(offset_angle, clamped, rel_tol=1e-9):
                logger.warning(
                    "Joint %d: input=%.4f %s → %.4f clamped to "
                    "[%.4f, %.4f] → %.4f",
                    idx,
                    raw_angle,
                    ("" if (skip_offsets or offset == 0.0)
                     else f"+ offset={offset:.4f}"),
                    offset_angle, lower, upper, clamped,
                )

            motor_force = float(force if force is not None else self._default_force)

            logger.info(
                "set_joint_angles: jointIdx=%d, input=%.4f rad (%.1f°)"
                "%s → actual=%.4f rad (%.1f°), "
                "lower=%.4f, upper=%.4f, force=%.1f",
                idx,
                raw_angle, math.degrees(raw_angle),
                ("" if (skip_offsets or offset == 0.0)
                 else f" + offset={offset:.4f} rad ({math.degrees(offset):.1f}°)"),
                clamped, math.degrees(clamped),
                lower, upper, motor_force,
            )

            p.setJointMotorControl2(
                bodyIndex=self._robot_id,
                jointIndex=idx,
                controlMode=p.POSITION_CONTROL,
                targetPosition=clamped,
                targetVelocity=velocity,
                force=motor_force,
                positionGain=position_gain if position_gain is not None else 0.1,
                velocityGain=velocity_gain if velocity_gain is not None else 1.0,
            )
            applied[idx] = clamped

        return applied

    # ------------------------------------------------------------------
    def get_joint_states(self) -> JointState:
        """Return current joint positions and velocities.

        Returns
        -------
        dict
            ``{"positions": [rad, …], "velocities": [rad/s, …]}``
            in controllable-joint order.
        """
        positions: List[float] = []
        velocities: List[float] = []
        for idx in self._controllable_indices:
            state = p.getJointState(self._robot_id, idx)
            pos = float(state[0])
            vel = float(state[1])
            # sign inversion for display: physics "-" → frontend "+"
            if idx in self._sign_invert_set:
                pos = -pos
                vel = -vel
            positions.append(pos)
            velocities.append(vel)
        return {"positions": positions, "velocities": velocities}

    # ------------------------------------------------------------------
    #  Task-space control (IK)
    # ------------------------------------------------------------------
    def move_to_pose(
        self,
        target_position: Sequence[float],
        target_orientation: Optional[Sequence[float]] = None,
    ) -> bool:
        """Move end-effector to a target pose via inverse kinematics.

        Parameters
        ----------
        target_position : [x, y, z] in metres.
        target_orientation : [roll, pitch, yaw] in **radians**, or None.
            If None or not provided, defaults to vertically-downward pose
            ``[0, π/2, 0]`` (Roll=0, Pitch=90°, Yaw=0).
        """
        # ---- 1. 默认姿态：垂直向下 (Roll=0, Pitch=90°, Yaw=0) ----
        if target_orientation is None or len(target_orientation) < 3:
            target_orientation = [0.0, math.pi / 2, 0.0]

        rpy_rad = [float(target_orientation[0]),
                   float(target_orientation[1]),
                   float(target_orientation[2])]
        quat = p.getQuaternionFromEuler(rpy_rad)

        # ---- 2. 类型安全检查：robot_id --------------------------
        if not isinstance(self._robot_id, int):
            logger.warning(
                "robot_id is %s=%s, converting to int",
                type(self._robot_id).__name__, self._robot_id,
            )
            self._robot_id = int(self._robot_id)

        # ---- 3. 类型安全检查：controllable_indices ---------------
        if isinstance(self._controllable_indices, list) and len(self._controllable_indices) > 0:
            if isinstance(self._controllable_indices[0], list):
                self._controllable_indices = self._controllable_indices[0]
            self._controllable_indices = [int(i) for i in self._controllable_indices]
        else:
            logger.warning(
                "controllable_indices is %s=%s",
                type(self._controllable_indices).__name__,
                self._controllable_indices,
            )

        # ---- 4. 记录求解前关节角度 -------------------------------
        try:
            current_before = self.get_joint_states()["positions"]
            logger.info(
                "IK start: target_pos=(%.4f, %.4f, %.4f), "
                "target_rpy=(%.4f, %.4f, %.4f) rad → (%.1f°, %.1f°, %.1f°), "
                "joints_before=%s",
                target_position[0], target_position[1], target_position[2],
                rpy_rad[0], rpy_rad[1], rpy_rad[2],
                math.degrees(rpy_rad[0]), math.degrees(rpy_rad[1]), math.degrees(rpy_rad[2]),
                [f"{j:.4f} rad ({math.degrees(j):.1f}°)" for j in current_before],
            )
        except Exception:
            logger.info(
                "IK start: target_pos=(%.4f, %.4f, %.4f), "
                "target_rpy=(%.4f, %.4f, %.4f) rad",
                target_position[0], target_position[1], target_position[2],
                rpy_rad[0], rpy_rad[1], rpy_rad[2],
            )

        # ---- 5. 调用 IK 求解器（纯位置参数） ---------------------
        try:
            joint_angles = p.calculateInverseKinematics(
                self._robot_id,
                self._ee_link_idx,
                target_position,
                quat,
                self._lower_limits,
                self._upper_limits,
            )
        except Exception as e:
            logger.error("IK solver raised exception: %s", e)
            return False

        # ---- 6. 检查结果 ---------------------------------------
        if joint_angles is None or len(joint_angles) == 0:
            logger.warning("IK returned empty result")
            return False

        # ---- 7. 记录求解后关节角度 -------------------------------
        logger.info(
            "IK solved: joints_after=%s",
            [f"{j:.4f} rad ({math.degrees(j):.1f}°)" for j in joint_angles],
        )

        # ---- 8. 应用解 -----------------------------------------
        self.set_joint_angles(
            joint_angles,
            skip_offsets=True,  # IK 输出的是绝对角度
        )
        return True

    # ------------------------------------------------------------------
    def _get_joint_limits(self, joint_idx: int):
        """Return (lower, upper) limits for a single joint index."""
        limits = self._limits.get(joint_idx)
        if limits is not None:
            return float(limits[0]), float(limits[1])
        try:
            info = p.getJointInfo(self._robot_id, joint_idx)
            lo = float(info[8])
            hi = float(info[9])
            if (not math.isfinite(lo) or not math.isfinite(hi)
                    or abs(hi - lo) < 1e-9):
                lo, hi = 0.0, 0.0
            return lo, hi
        except Exception:
            return 0.0, 0.0

    # ------------------------------------------------------------------
    def _get_joint_state(self, joint_idx: int):
        """Return (position, velocity) for a single joint index."""
        try:
            state = p.getJointState(self._robot_id, joint_idx)
            return float(state[0]), float(state[1])
        except Exception:
            return 0.0, 0.0

    # ------------------------------------------------------------------
    #  End-effector pose
    # ------------------------------------------------------------------
    def get_end_effector_pose(
        self, raw_quaternion: bool = False
    ) -> Union[
        Tuple[List[float], List[float]],
        Tuple[List[float], List[float], List[float]],
    ]:
        """Return the current end-effector pose.

        Parameters
        ----------
        raw_quaternion : bool
            If ``True`` return the quaternion [x,y,z,w] directly.
            Otherwise return Euler RPY angles (radians).

        Returns
        -------
        tuple
            ``(position [x,y,z], orientation)`` where *orientation* is
            either ``[roll, pitch, yaw]`` or ``[qx, qy, qz, qw]``.
        """
        state = p.getLinkState(self._robot_id, self._ee_link_idx)
        pos = list(state[0])
        orn_quat = list(state[1])  # [x, y, z, w]

        logger.debug(
            "get_end_effector_pose: pos=(%.6f, %.6f, %.6f), "
            "quat=[%.6f, %.6f, %.6f, %.6f]",
            pos[0], pos[1], pos[2],
            orn_quat[0], orn_quat[1], orn_quat[2], orn_quat[3],
        )

        if raw_quaternion:
            return pos, orn_quat

        rpy = p.getEulerFromQuaternion(orn_quat)
        logger.debug(
            "get_end_effector_pose: rpy=(%.4f, %.4f, %.4f) rad  "
            "= (%.1f°, %.1f°, %.1f°)",
            rpy[0], rpy[1], rpy[2],
            math.degrees(rpy[0]), math.degrees(rpy[1]), math.degrees(rpy[2]),
        )
        return pos, list(rpy)

    # ------------------------------------------------------------------
    #  Convenience: reset to home / rest pose
    # ------------------------------------------------------------------
    def reset_to_rest(self, rest_poses: Optional[Sequence[float]] = None) -> List[float]:
        """Move all controllable joints to their mid-range (or custom rest).

        Parameters
        ----------
        rest_poses : sequence, optional
            Joint angles (radians) in controllable-joint order.

        Returns
        -------
        list[float]
            The target angles sent.
        """
        if rest_poses is None:
            rest_poses = [
                (self._limits.get(idx, (-math.pi, math.pi))[0]
                 + self._limits.get(idx, (-math.pi, math.pi))[1]) * 0.5
                for idx in self._controllable_indices
            ]
        jangles = list(rest_poses)
        self.set_joint_angles(jangles)
        return jangles

    # ------------------------------------------------------------------
    #  Forward kinematics (via PyBullet)
    # ------------------------------------------------------------------
    def forward_kinematics(
        self, joint_angles: Optional[Sequence[float]] = None
    ) -> Tuple[List[float], List[float]]:
        """Compute end-effector pose for given joint angles (FK).

        Parameters
        ----------
        joint_angles : sequence, optional
            Joint angles in controllable-joint order.
            If ``None``, reads current joint states.

        Returns
        -------
        tuple
            ``(position [x,y,z], rpy [roll, pitch, yaw])``.
        """
        if joint_angles is not None:
            saved = self.get_joint_states()
            self.set_joint_angles(joint_angles)
            p.stepSimulation()

        pos, rpy = self.get_end_effector_pose()

        if joint_angles is not None:
            self.set_joint_angles(saved["positions"])
            p.stepSimulation()

        return pos, rpy