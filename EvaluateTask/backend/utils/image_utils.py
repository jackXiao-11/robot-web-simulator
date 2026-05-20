"""Image buffer reshaping and encoding utilities extracted from kickstart_pybullet.py."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import List, Tuple

try:
    from PIL import Image
except ImportError:
    Image = None


# ---------------------------------------------------------------------------
#  Buffer helpers
# ---------------------------------------------------------------------------
def iter_scalar_values(buffer: object):
    """Yield every scalar from a nested buffer structure."""
    if hasattr(buffer, "flat"):
        for value in buffer.flat:
            yield float(value)
        return

    for value in buffer:
        if isinstance(value, (list, tuple)):
            for nested_value in value:
                yield float(nested_value)
            continue
        yield float(value)


def reshape_buffer(
    buffer: object, width: int, height: int, channels: int = 1
) -> list:
    """Reshape a flat or nested PyBullet camera buffer into a 2-D list.

    Returns
    -------
    list[list[float]]          if channels == 1
    list[list[tuple[int,…]]]   if channels > 1
    """
    flat_values = list(iter_scalar_values(buffer))
    expected_size = width * height * channels
    if len(flat_values) != expected_size:
        raise RuntimeError(
            f"Unexpected camera buffer size: expected {expected_size}, "
            f"got {len(flat_values)}"
        )

    if channels == 1:
        return [
            flat_values[row_index * width : (row_index + 1) * width]
            for row_index in range(height)
        ]

    rows = []
    for row_index in range(height):
        row = []
        row_offset = row_index * width * channels
        for col_index in range(width):
            pixel_offset = row_offset + col_index * channels
            row.append(
                tuple(
                    int(flat_values[pixel_offset + channel_index])
                    for channel_index in range(channels)
                )
            )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
#  Depth normalisation
# ---------------------------------------------------------------------------
def normalize_depth_to_grayscale(depth_rows: list[list[float]]) -> list[list[int]]:
    """Convert depth values (metres) to 8-bit grayscale pixels [0-255]."""
    finite_depths = [depth for row in depth_rows for depth in row if math.isfinite(depth)]
    if not finite_depths:
        return [[0 for _ in row] for row in depth_rows]

    min_depth = min(finite_depths)
    max_depth = max(finite_depths)
    if math.isclose(min_depth, max_depth):
        return [[255 for _ in row] for row in depth_rows]

    grayscale_rows: list[list[int]] = []
    for row in depth_rows:
        grayscale_row = []
        for depth in row:
            if not math.isfinite(depth):
                grayscale_row.append(0)
                continue
            normalized = (depth - min_depth) / (max_depth - min_depth)
            grayscale_row.append(int(round((1.0 - normalized) * 255.0)))
        grayscale_rows.append(grayscale_row)
    return grayscale_rows


# ---------------------------------------------------------------------------
#  Disk I/O (PNG / PPM / PGM)
# ---------------------------------------------------------------------------
def _save_ppm_image(
    rgb_pixels: list[list[tuple[int, int, int]]], output_path: Path
) -> None:
    height = len(rgb_pixels)
    width = len(rgb_pixels[0]) if height else 0
    with output_path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"P3\n{width} {height}\n255\n")
        for row in rgb_pixels:
            pixel_values = []
            for red, green, blue in row:
                pixel_values.append(f"{red} {green} {blue}")
            handle.write(" ".join(pixel_values))
            handle.write("\n")


def _save_pgm_image(gray_pixels: list[list[int]], output_path: Path) -> None:
    height = len(gray_pixels)
    width = len(gray_pixels[0]) if height else 0
    with output_path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"P2\n{width} {height}\n255\n")
        for row in gray_pixels:
            handle.write(" ".join(str(value) for value in row))
            handle.write("\n")


def write_rgb_image(
    rgb_pixels: list[list[tuple[int, int, int]]], output_path: Path
) -> Path:
    """Save RGB pixel rows to disk (PNG if Pillow is available, else PPM)."""
    if Image is not None:
        image = Image.new("RGB", (len(rgb_pixels[0]), len(rgb_pixels)))
        image.putdata([pixel for row in rgb_pixels for pixel in row])
        png_path = output_path.with_suffix(".png")
        image.save(png_path)
        return png_path

    ppm_path = output_path.with_suffix(".ppm")
    _save_ppm_image(rgb_pixels, ppm_path)
    return ppm_path


def write_depth_image(
    gray_pixels: list[list[int]], output_path: Path
) -> Path:
    """Save depth grayscale rows to disk (PNG if Pillow is available, else PGM)."""
    if Image is not None:
        image = Image.new("L", (len(gray_pixels[0]), len(gray_pixels)))
        image.putdata([value for row in gray_pixels for value in row])
        png_path = output_path.with_suffix(".png")
        image.save(png_path)
        return png_path

    pgm_path = output_path.with_suffix(".pgm")
    _save_pgm_image(gray_pixels, pgm_path)
    return pgm_path


# ---------------------------------------------------------------------------
#  Base64 encoding (in-memory, for WebSocket streaming)
# ---------------------------------------------------------------------------
def encode_rgb_to_base64(
    rgb_pixels: list[list[tuple[int, int, int]]],
    format: str = "JPEG",
    quality: int = 80,
) -> str:
    """Encode RGB pixel rows to a Base64 data-URI string.

    Parameters
    ----------
    rgb_pixels
        Pixel data as returned by ``reshape_buffer(..., channels=4)``
        with alpha stripped.
    format : str
        PIL format name (``"JPEG"``, ``"PNG"``, etc.).
    quality : int
        JPEG quality (1–100).  Ignored for PNG.

    Returns
    -------
    str
        ``"data:image/jpeg;base64,…"``
    """
    if Image is None:
        raise RuntimeError("Pillow is required for Base64 image encoding")

    width = len(rgb_pixels[0]) if rgb_pixels else 0
    height = len(rgb_pixels)

    image = Image.new("RGB", (width, height))
    image.putdata([pixel for row in rgb_pixels for pixel in row])

    import io

    buffer = io.BytesIO()
    image.save(buffer, format=format, quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    mime = "image/jpeg" if format.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{encoded}"


def encode_depth_to_base64(
    gray_pixels: list[list[int]],
) -> str:
    """Encode depth grayscale pixel rows to a Base64 PNG data-URI."""
    if Image is None:
        raise RuntimeError("Pillow is required for Base64 image encoding")

    width = len(gray_pixels[0]) if gray_pixels else 0
    height = len(gray_pixels)

    image = Image.new("L", (width, height))
    image.putdata([value for row in gray_pixels for value in row])

    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    return f"data:image/png;base64,{encoded}"