"""URDF validation and joint info collection – extracted from kickstart_pybullet.py."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Union

try:
    import pybullet as p
except ImportError:
    p = None  # allow import for type-checking only

# ---------------------------------------------------------------------------
#  Joint type name lookup
# ---------------------------------------------------------------------------
if p is not None:
    JOINT_TYPE_NAMES: Dict[int, str] = {
        p.JOINT_REVOLUTE: "revolute",
        p.JOINT_PRISMATIC: "prismatic",
        p.JOINT_SPHERICAL: "spherical",
        p.JOINT_PLANAR: "planar",
        p.JOINT_FIXED: "fixed",
        p.JOINT_POINT2POINT: "point2point",
        p.JOINT_GEAR: "gear",
    }
else:
    JOINT_TYPE_NAMES = {}


# ---------------------------------------------------------------------------
#  URDF asset validation
# ---------------------------------------------------------------------------
def validate_urdf_assets(urdf_path: Path) -> List[Path]:
    """Parse a URDF XML file and verify all referenced mesh assets exist.

    Parameters
    ----------
    urdf_path : Path
        Absolute or relative path to the URDF file.

    Returns
    -------
    list[Path]
        Resolved paths of all referenced mesh files.

    Raises
    ------
    FileNotFoundError
        If the URDF itself or any referenced mesh is missing.
    RuntimeError
        If the XML is malformed or the root tag is not ``<robot>``.
    """
    urdf_path = urdf_path.resolve()
    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    try:
        root = ET.parse(urdf_path).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"URDF XML parse failed: {exc}") from exc

    if root.tag != "robot":
        raise RuntimeError(f"Unexpected URDF root tag: {root.tag}")

    mesh_paths: List[Path] = []
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("filename")
        if not filename:
            continue
        mesh_path = (urdf_path.parent / filename).resolve()
        mesh_paths.append(mesh_path)

    missing_meshes = [path for path in mesh_paths if not path.exists()]
    if missing_meshes:
        missing_preview = "\n".join(f"  - {path}" for path in missing_meshes[:10])
        raise FileNotFoundError(
            "Missing mesh assets referenced by the URDF:\n" + missing_preview
        )

    return mesh_paths


# ---------------------------------------------------------------------------
#  Joint info collection
# ---------------------------------------------------------------------------
def collect_joint_info(
    robot_id: int,
) -> List[Dict[str, Union[float, int, str]]]:
    """Collect metadata for every joint on the robot.

    Parameters
    ----------
    robot_id : int
        PyBullet body unique id.

    Returns
    -------
    list[dict]
        Each dict contains: ``index``, ``name``, ``type``, ``link_name``,
        ``lower``, ``upper``, ``max_force``, ``max_velocity``.
    """
    joint_info_list: List[Dict[str, Union[float, int, str]]] = []
    joint_count = p.getNumJoints(robot_id)
    for joint_index in range(joint_count):
        joint_info = p.getJointInfo(robot_id, joint_index)
        joint_info_list.append(
            {
                "index": joint_index,
                "name": joint_info[1].decode("utf-8"),
                "type": JOINT_TYPE_NAMES.get(joint_info[2], str(joint_info[2])),
                "link_name": joint_info[12].decode("utf-8"),
                "lower": float(joint_info[8]),
                "upper": float(joint_info[9]),
                "max_force": float(joint_info[10]),
                "max_velocity": float(joint_info[11]),
            }
        )
    return joint_info_list