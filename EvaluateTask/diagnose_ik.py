"""Independent IK diagnostic script for robot_v0_1.urdf.

Run from the project root:
    python diagnose_ik.py

All output goes to stdout — copy the entire console output and send it back.
"""

from __future__ import annotations

import math
import sys
from typing import List, Tuple

try:
    import pybullet as p
except ImportError:
    print("ERROR: pybullet not installed. Run: pip install pybullet")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Configuration — adjust these if needed
# ---------------------------------------------------------------------------
URDF_PATH = "autolife_desktop/urdfs/robot_v0_1.urdf"
SIM_STEPS_WARMUP = 100        # simulation steps to let the robot settle
SIM_STEPS_AFTER_IK = 240      # steps after applying IK before reading FK
IK_MAX_ITER = 1000
IK_RESIDUAL = 1e-3
MOTOR_FORCE = 500.0
TARGET_DELTA_X = 0.01         # move only 1cm along X

# ---------------------------------------------------------------------------
# Helper: print a separator line
# ---------------------------------------------------------------------------
SEP = "=" * 72


def main() -> None:
    # ── Connect / load URDF ──────────────────────────────────────────────
    print(SEP)
    print("1.  Connecting to PyBullet (DIRECT mode) …")
    client_id = p.connect(p.DIRECT)
    if client_id < 0:
        print("ERROR: p.connect returned", client_id)
        sys.exit(1)

    p.setGravity(0, 0, -9.81)

    flags = p.URDF_USE_SELF_COLLISION | p.URDF_USE_INERTIA_FROM_FILE
    print(f"    Loading URDF: {URDF_PATH}")
    try:
        robot_id = p.loadURDF(
            URDF_PATH,
            basePosition=[0, 0, 0],
            baseOrientation=[0, 0, 0, 1],
            useFixedBase=True,
            flags=flags,
        )
    except Exception as exc:
        print(f"ERROR loading URDF: {exc}")
        sys.exit(1)
    print(f"    robot_id = {robot_id}")

    # ── Inspect joints ───────────────────────────────────────────────────
    num_joints = p.getNumJoints(robot_id)
    print(f"    Total joints (from URDF): {num_joints}")

    controllable: List[int] = []
    joint_names: dict = {}
    joint_lower: dict = {}
    joint_upper: dict = {}
    ee_link_idx: int = num_joints - 1  # default: last joint

    for j in range(num_joints):
        info = p.getJointInfo(robot_id, j)
        idx = int(info[0])
        name = info[1].decode("utf-8") if isinstance(info[1], bytes) else str(info[1])
        jtype = int(info[2])
        lo = float(info[8])
        hi = float(info[9])

        joint_names[idx] = name

        # PyBullet joint types: 0=REVOLUTE, 1=PRISMATIC
        if jtype in (0, 1):
            controllable.append(idx)
            joint_lower[idx] = lo
            joint_upper[idx] = hi

        # Look for end-effector by name
        name_lower = name.lower()
        if "end_effector" in name_lower or "ee_" in name_lower or "gripper" in name_lower:
            ee_link_idx = idx

        print(
            f"    Joint {idx:2d}  name={name:<28s}  "
            f"type={jtype}  limits=[{lo:.4f}, {hi:.4f}]"
        )

    if not controllable:
        print("ERROR: No revolute or prismatic joints found!")
        sys.exit(1)

    print(f"\n    Controllable joint indices ({len(controllable)}): {controllable}")
    print(f"    End-effector link index: {ee_link_idx} ({joint_names.get(ee_link_idx, '?')})")

    # ── Warm-up simulation ───────────────────────────────────────────────
    print(SEP)
    print(f"2.  Stepping simulation {SIM_STEPS_WARMUP} times to stabilise …")
    for i in range(SIM_STEPS_WARMUP):
        p.stepSimulation()
    print("    Done.")

    # ── Read current pose ────────────────────────────────────────────────
    state = p.getLinkState(robot_id, ee_link_idx)
    current_pos = list(state[0])       # [x, y, z]
    current_quat = list(state[1])      # [x, y, z, w]

    print(SEP)
    print("3.  Current end-effector pose")
    print(f"    Position:  ({current_pos[0]:.6f}, {current_pos[1]:.6f}, {current_pos[2]:.6f})")
    print(f"    Quaternion: [{current_quat[0]:.6f}, {current_quat[1]:.6f}, "
          f"{current_quat[2]:.6f}, {current_quat[3]:.6f}]")

    # ── Read current joint angles ────────────────────────────────────────
    current_joints: List[float] = []
    print("\n    Current joint angles (controllable):")
    for idx in controllable:
        js = p.getJointState(robot_id, idx)
        pos = float(js[0])
        current_joints.append(pos)
        print(
            f"      Joint {idx:2d} ({joint_names[idx]:20s}): "
            f"{pos: 9.4f} rad  ({math.degrees(pos): 8.2f}°)  "
            f"limits [{joint_lower[idx]:.4f}, {joint_upper[idx]:.4f}]"
        )

    # ── Build target pose ────────────────────────────────────────────────
    target_pos = [
        current_pos[0] + TARGET_DELTA_X,
        current_pos[1],
        current_pos[2],
    ]
    target_orn = current_quat  # keep same orientation

    distance = math.sqrt(
        (target_pos[0] - current_pos[0]) ** 2
        + (target_pos[1] - current_pos[1]) ** 2
        + (target_pos[2] - current_pos[2]) ** 2
    )

    print(SEP)
    print("4.  Target pose")
    print(f"    Position:  ({target_pos[0]:.6f}, {target_pos[1]:.6f}, {target_pos[2]:.6f})")
    print(f"    Quaternion: [{target_orn[0]:.6f}, {target_orn[1]:.6f}, "
          f"{target_orn[2]:.6f}, {target_orn[3]:.6f}]")
    print(f"    Distance from current: {distance:.6f} m")

    # ── Build IK parameters ──────────────────────────────────────────────
    lower_limits = [joint_lower[idx] for idx in controllable]
    upper_limits = [joint_upper[idx] for idx in controllable]
    joint_ranges = [joint_upper[idx] - joint_lower[idx] for idx in controllable]
    rest_poses = list(current_joints)

    print(SEP)
    print("5.  IK parameters")
    print(f"    num joints:           {len(controllable)}")
    print(f"    lowerLimits:          {[f'{v:.4f}' for v in lower_limits]}")
    print(f"    upperLimits:          {[f'{v:.4f}' for v in upper_limits]}")
    print(f"    jointRanges:          {[f'{v:.4f}' for v in joint_ranges]}")
    print(f"    restPoses (seed):     {[f'{v:.4f}' for v in rest_poses]}")
    print(f"    maxNumIterations:     {IK_MAX_ITER}")
    print(f"    residualThreshold:    {IK_RESIDUAL}")
    print(f"    solver:               IK_DLS")
    print(f"    jointPositions:       {[f'{v:.4f}' for v in current_joints]}")

    # ── Call IK ──────────────────────────────────────────────────────────
    print(SEP)
    print("6.  Calling p.calculateInverseKinematics …")

    ik_result = None
    try:
        ik_result = p.calculateInverseKinematics(
            bodyIndex=robot_id,
            endEffectorLinkIndex=ee_link_idx,
            targetPosition=target_pos,
            targetOrientation=target_orn,
            lowerLimits=lower_limits,
            upperLimits=upper_limits,
            jointRanges=joint_ranges,
            restPoses=rest_poses,
            jointPositions=current_joints,
            maxNumIterations=IK_MAX_ITER,
            residualThreshold=IK_RESIDUAL,
            solver=p.IK_DLS,
        )
    except Exception as exc:
        print(f"    EXCEPTION in IK call: {exc}")
        import traceback
        traceback.print_exc()

    # ── Evaluate IK result ───────────────────────────────────────────────
    print(SEP)
    print("7.  IK result")

    if ik_result is None:
        print("    IK returned None  ⛔ FAILURE")
        print(SEP)
        p.disconnect()
        return

    if len(ik_result) == 0:
        print("    IK returned empty list []  ⛔ FAILURE")
        print(SEP)
        p.disconnect()
        return

    print(f"    Returned {len(ik_result)} joint angles:")
    for i, val in enumerate(ik_result):
        deg = math.degrees(val)
        if i < len(controllable):
            label = f"Joint {controllable[i]} ({joint_names[controllable[i]]})"
        else:
            label = f"index {i}"
        print(f"      {label:35s}: {val: 9.4f} rad  ({deg: 8.2f}°)")

    # Only keep controllable joints
    n_ctrl = len(controllable)
    if len(ik_result) >= n_ctrl:
        ik_joints = [float(ik_result[i]) for i in range(n_ctrl)]
    else:
        print(f"    ⛔ IK returned {len(ik_result)} angles but we have {n_ctrl} controllable joints")
        print(SEP)
        p.disconnect()
        return

    # ── Apply IK solution ───────────────────────────────────────────────
    print(SEP)
    print("8.  Applying IK solution (setJointMotorControl2, force=500) …")

    for i, idx in enumerate(controllable):
        p.setJointMotorControl2(
            bodyIndex=robot_id,
            jointIndex=idx,
            controlMode=p.POSITION_CONTROL,
            targetPosition=ik_joints[i],
            targetVelocity=0.0,
            force=MOTOR_FORCE,
            positionGain=0.1,
            velocityGain=1.0,
        )

    # Step simulation
    print(f"    Stepping {SIM_STEPS_AFTER_IK} times …")
    for i in range(SIM_STEPS_AFTER_IK):
        p.stepSimulation()

    # ── Read final pose ──────────────────────────────────────────────────
    final_state = p.getLinkState(robot_id, ee_link_idx)
    final_pos = list(final_state[0])
    final_quat = list(final_state[1])

    pos_error = math.sqrt(
        (final_pos[0] - target_pos[0]) ** 2
        + (final_pos[1] - target_pos[1]) ** 2
        + (final_pos[2] - target_pos[2]) ** 2
    )

    # Also read final joint angles
    print(SEP)
    print("9.  Final state after IK")
    print(f"    Target position:       ({target_pos[0]:.6f}, {target_pos[1]:.6f}, {target_pos[2]:.6f})")
    print(f"    Achieved position:     ({final_pos[0]:.6f}, {final_pos[1]:.6f}, {final_pos[2]:.6f})")
    print(f"    Position error:         {pos_error:.6f} m")

    print(f"    Achieved quaternion:   [{final_quat[0]:.6f}, {final_quat[1]:.6f}, "
          f"{final_quat[2]:.6f}, {final_quat[3]:.6f}]")

    # Quaternion dot product for orientation error
    q_dot = abs(
        final_quat[0] * target_orn[0]
        + final_quat[1] * target_orn[1]
        + final_quat[2] * target_orn[2]
        + final_quat[3] * target_orn[3]
    )
    q_dot = min(1.0, q_dot)
    orn_error_rad = 2.0 * math.acos(q_dot)

    print(f"    Orientation error:     {orn_error_rad:.6f} rad  ({math.degrees(orn_error_rad):.4f}°)")
    print(f"    (Small values = good; < 0.01 rad means orientation is preserved)")

    print("\n    Final joint angles:")
    for i, idx in enumerate(controllable):
        js = p.getJointState(robot_id, idx)
        final_angle = float(js[0])
        delta = final_angle - current_joints[i]
        print(
            f"      Joint {idx:2d} ({joint_names[idx]:20s}): "
            f"{final_angle: 9.4f} rad  (Δ={delta:+.4f} rad)"
        )

    # ── Summary ──────────────────────────────────────────────────────────
    print(SEP)
    print("10. SUMMARY")
    print(f"    IK returned angles:     {'YES' if ik_result is not None else 'NO (None)'}")
    print(f"    Position error:          {pos_error:.6f} m")
    print(f"    Orientation error:       {orn_error_rad:.6f} rad")
    if pos_error < 0.001 and orn_error_rad < 0.01:
        print("    ✓ IK solved correctly!")
    elif pos_error < 0.005:
        print("    ~ IK converged with acceptable error")
    else:
        print("    ⚠ IK error is large — may indicate a problem")
    print(SEP)

    p.disconnect()


if __name__ == "__main__":
    main()