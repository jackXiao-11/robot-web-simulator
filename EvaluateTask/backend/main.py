"""FastAPI entry point – start PyBullet, load robot, serve Web APIs."""

from __future__ import annotations

import logging
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.rest_routes import router as rest_router
from backend.api.ws_routes import router as ws_router
from backend.config import (
    DEFAULT_URDF,
    FRONTEND_DIR,
    HOST,
    JOINT_ZERO_OFFSETS,
    PORT,
    ROBOT_BASE_POSITION,
    SIM_MODE,
)
from backend.control.robot_controller import RobotController
from backend.simulation.simulation_loop import SimulationState, run_simulation_loop
from backend.simulation.world import configure_world, connect_pybullet, load_robot
from backend.utils.urdf_utils import collect_joint_info, validate_urdf_assets

# ---------------------------------------------------------------------------
#  Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
#  Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start PyBullet + background loop on startup, tear down on shutdown."""
    logger.info("=== Robot Simulation Server Starting ===")

    # --- URDF validation ---
    urdf_path = DEFAULT_URDF.resolve()
    logger.info("Validating URDF: %s", urdf_path)
    validate_urdf_assets(urdf_path)

    # --- PyBullet ---
    connect_pybullet(mode=SIM_MODE)
    configure_world()

    # --- Load robot ---
    robot_id = load_robot(urdf_path, base_position=ROBOT_BASE_POSITION)
    joint_info = collect_joint_info(robot_id)
    controller = RobotController(
        robot_id=robot_id,
        joint_info_list=joint_info,
        zero_offsets=JOINT_ZERO_OFFSETS,
    )

    # --- Home pose ---
    controller.reset_to_rest()

    # --- Background simulation loop ---
    sim_state = SimulationState()
    loop_thread = threading.Thread(
        target=run_simulation_loop,
        args=(controller, sim_state),
        daemon=True,
        name="sim-loop",
    )
    loop_thread.start()

    # --- Attach to app state ---
    app.state.controller = controller
    app.state.sim_state = sim_state
    # (The WebSocket routes will set sim_state.on_state / on_image callbacks)

    logger.info("Server ready – listening on %s:%d", HOST, PORT)

    yield  # app is running

    # --- Shutdown ---
    logger.info("Shutting down simulation…")
    sim_state.running = False
    loop_thread.join(timeout=2.0)
    try:
        import pybullet as p

        p.disconnect()
    except Exception:
        logger.debug("pybullet disconnect skipped (may not be installed)")
    logger.info("Server stopped")


# ---------------------------------------------------------------------------
#  App factory
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Robot Arm Simulation Server",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS – allow any origin during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# REST API
app.include_router(rest_router)

# WebSocket
app.include_router(ws_router)

# Serve frontend static files (fallback)
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


# ---------------------------------------------------------------------------
#  CLI entry
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )