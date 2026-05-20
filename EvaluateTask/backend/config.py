"""Central configuration for the robot simulation Web server."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
#  Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent  # EvaluateTask/
DEFAULT_URDF = ROOT_DIR / "autolife_desktop" / "urdfs" / "robot_v0_1.urdf"
FRONTEND_DIR = ROOT_DIR / "frontend"

# ---------------------------------------------------------------------------
#  PyBullet simulation
# ---------------------------------------------------------------------------
SIM_TIME_STEP: float = 1.0 / 60.0        # seconds per simulation step (60 Hz)
SIM_STEPS_PER_CAPTURE: int = 10           # capture camera every N steps (~6 Hz @ 60 Hz)
SIM_STEPS_PER_STATE_BROADCAST: int = 8    # push state to WebSocket every N steps
SIM_GRAVITY: tuple[float, float, float] = (0.0, 0.0, -9.81)
SIM_MODE: str = "direct"                  # always DIRECT for headless server
ROBOT_BASE_POSITION: tuple[float, float, float] = (0.0, 0.0, 0.05)
ROBOT_USE_FIXED_BASE: bool = True

# ---------------------------------------------------------------------------
#  Camera
# ---------------------------------------------------------------------------
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
CAMERA_FOV: float = 60.0                  # degrees
CAMERA_NEAR: float = 0.02                 # metres
CAMERA_FAR: float = 4.0                   # metres
CAMERA_DISTANCE: float = 1.20             # distance from target point
CAMERA_YAW: float = 45.0                  # degrees
CAMERA_PITCH: float = -25.0               # degrees
CAMERA_TARGET_Z_OFFSET: float = 0.30      # offset above EE for camera target

# ---------------------------------------------------------------------------
#  WebSocket
# ---------------------------------------------------------------------------
WS_IMAGE_FPS: int = 10                    # max image push rate (frames/sec)
WS_STATE_FPS: int = 10                    # max state push rate
JPEG_QUALITY: int = 80                    # 1–100

# ---------------------------------------------------------------------------
#  Joint zero offsets (radians)
# ---------------------------------------------------------------------------
# When the frontend slider is at 0°, the actual joint angle sent to PyBullet
# is the offset value.  This allows a preset "home" pose that looks pleasant
# while still letting the slider range go positive/negative around it.
# Order must match controllable joint indices.
JOINT_ZERO_OFFSETS: list[float] = [
    0.0,      # base rotation
    -0.6,     # shoulder (slight forward lean)
    1.2,      # elbow (bent outward)
    -0.6,     # wrist 1
    0.0,      # wrist 2
    0.0,      # wrist 3 / gripper
]

# ---------------------------------------------------------------------------
#  Server
# ---------------------------------------------------------------------------
HOST: str = "0.0.0.0"
PORT: int = 8000
