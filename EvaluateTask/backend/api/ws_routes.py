"""WebSocket endpoints for real-time streaming of robot state and camera images.

Also handles incoming control messages on the state WebSocket:
  - { type: 'joint_control', angles: [rad, …] }
  - { type: 'task_control', position: [x,y,z], orientation: [r,p,y] }
"""

from __future__ import annotations

import json
import logging
import math

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.camera.camera_stream import CameraCapture
from backend.simulation.simulation_loop import SimulationState

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
#  WebSocket for robot joint / EE state (JSON) + incoming control commands
# ---------------------------------------------------------------------------
@router.websocket("/ws/state")
async def websocket_state(websocket: WebSocket) -> None:
    """Push robot joint positions, velocities, and end-effector pose in JSON.

    Also accepts incoming control messages (see module docstring).

    Messages sent to frontend::

        {
          "step": 240,
          "joint_positions": [0.0, ...],
          "joint_velocities": [0.0, ...],
          "ee_position": [x, y, z],
          "ee_rpy": [roll, pitch, yaw],
          "elapsed": 1.0
        }
    """
    await websocket.accept()
    logger.info("WebSocket /ws/state connected")

    import asyncio

    sim_state: SimulationState = websocket.app.state.sim_state  # type: ignore[attr-defined]
    ctrl = websocket.app.state.controller  # type: ignore[attr-defined]

    queue: asyncio.Queue = asyncio.Queue(maxsize=256)

    def _on_state(msg: dict) -> None:
        try:
            queue.put_nowait(msg)
        except asyncio.QueueFull:
            logger.warning("State queue full, dropping message")

    # Wrap the original callback so we don't lose it
    original_on_state = sim_state.on_state

    def combined_on_state(msg: dict) -> None:
        if original_on_state is not None:
            original_on_state(msg)
        _on_state(msg)

    sim_state.on_state = combined_on_state  # type: ignore[assignment]

    # ------------------------------------------------------------------
    #  Background task: read incoming control messages from the frontend
    # ------------------------------------------------------------------
    async def receive_control():
        try:
            async for raw in websocket.iter_text():
                try:
                    data = json.loads(raw)
                    msg_type = data.get("type", "")

                    if msg_type == "joint_control":
                        angles = data.get("angles", [])
                        if angles and isinstance(angles, list):
                            angles_float = [float(a) for a in angles]
                            logger.info(
                                "WS joint_control received: raw_angles=%s (rad), degrees=%s",
                                [f"{a:.4f}" for a in angles_float],
                                [f"{math.degrees(a):.1f}°" for a in angles_float],
                            )
                            result = ctrl.set_joint_angles(angles_float)
                            logger.info(
                                "WS joint_control applied: %s",
                                {idx: f"{v:.4f} rad" for idx, v in result.items()},
                            )
                        else:
                            logger.warning(
                                "WS joint_control: missing or invalid 'angles' field: %s",
                                data,
                            )

                    elif msg_type == "task_control":
                        pos = data.get("position", [])
                        rpy = data.get("orientation", [])
                        if pos and len(pos) >= 3:
                            if rpy and len(rpy) >= 3:
                                orn = [float(rpy[0]), float(rpy[1]), float(rpy[2])]
                            else:
                                orn = None
                            logger.info(
                                "WS task_control: pos=%s rpy=%s",
                                [f"{v:.3f}" for v in pos],
                                (
                                    [f"{math.degrees(v):.1f}°" for v in rpy]
                                    if rpy
                                    else "default (down)"
                                ),
                            )
                            ctrl.move_to_pose(
                                target_position=[float(pos[0]), float(pos[1]), float(pos[2])],
                                target_orientation=orn,
                            )
                    else:
                        logger.debug("Unknown WS message type: %s", msg_type)

                except json.JSONDecodeError:
                    logger.warning("WS received invalid JSON: %s", raw[:100])
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("WS receive error")

    receive_task = asyncio.create_task(receive_control())

    try:
        while True:
            msg = await queue.get()
            try:
                await websocket.send_json(msg)
            except Exception:
                break
    except WebSocketDisconnect:
        logger.info("WebSocket /ws/state disconnected")
    finally:
        receive_task.cancel()
        try:
            await receive_task
        except asyncio.CancelledError:
            pass
        # Restore original callback (best-effort)
        try:
            sim_state.on_state = original_on_state  # type: ignore[assignment]
        except Exception:
            pass


# ---------------------------------------------------------------------------
#  WebSocket for camera images (Base64 data-URIs)
# ---------------------------------------------------------------------------
@router.websocket("/ws/image")
async def websocket_image(websocket: WebSocket) -> None:
    """Push RGB + depth camera frames as Base64 data-URIs.

    Messages::

        {
          "rgb": "data:image/jpeg;base64,...",
          "depth": "data:image/png;base64,..."
        }
    """
    await websocket.accept()
    logger.info("WebSocket /ws/image connected")

    sim_state: SimulationState = websocket.app.state.sim_state  # type: ignore[attr-defined]

    import asyncio

    queue: asyncio.Queue = asyncio.Queue(maxsize=32)

    def _on_image(capture: CameraCapture) -> None:
        try:
            queue.put_nowait(
                {"type": "image", "rgb": capture.rgb_base64, "depth": capture.depth_base64}
            )
        except asyncio.QueueFull:
            logger.warning("Image queue full, dropping frame")

    original_on_image = sim_state.on_image

    def combined_on_image(capture: CameraCapture) -> None:
        if original_on_image is not None:
            original_on_image(capture)
        _on_image(capture)

    sim_state.on_image = combined_on_image  # type: ignore[assignment]

    try:
        while True:
            msg = await queue.get()
            try:
                await websocket.send_json(msg)
            except Exception:
                break
    except WebSocketDisconnect:
        logger.info("WebSocket /ws/image disconnected")
    finally:
        try:
            sim_state.on_image = original_on_image  # type: ignore[assignment]
        except Exception:
            pass