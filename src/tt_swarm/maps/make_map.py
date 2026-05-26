#!/usr/bin/env python3
"""Generate three_tb3_blocks.pgm + .yaml from the world's block geometry.

Re-run after editing worlds/three_tb3_blocks.world to keep the offline map in
sync. PGM is P5 binary; pixel values follow Nav2 convention with negate=0:
0 = occupied, 254 = free, 205 = unknown.
"""

import math
import os
import struct
from dataclasses import dataclass


@dataclass
class Block:
    cx: float
    cy: float
    sx: float
    sy: float
    yaw: float = 0.0


# Mirrors worlds/three_tb3_blocks.world. Update both when geometry changes.
BLOCKS = [
    Block(cx=1.9, cy=0.0, sx=0.45, sy=0.9),
    Block(cx=3.2, cy=1.15, sx=0.6, sy=0.6),
    Block(cx=3.2, cy=-1.15, sx=0.6, sy=0.6),
    Block(cx=0.6, cy=2.2, sx=0.5, sy=1.0, yaw=0.6),
]

RESOLUTION = 0.05  # m / pixel
EXTENT = 10.0  # half-width in meters; map covers [-EXTENT, +EXTENT] in x and y
ORIGIN_X = -EXTENT
ORIGIN_Y = -EXTENT

FREE = 254
OCCUPIED = 0


def world_to_pixel(x: float, y: float, width: int, height: int):
    # PGM rows go top-to-bottom; world y is bottom-to-top.
    i = int((x - ORIGIN_X) / RESOLUTION)
    j = height - 1 - int((y - ORIGIN_Y) / RESOLUTION)
    return i, j


def point_in_block(x: float, y: float, block: Block) -> bool:
    dx = x - block.cx
    dy = y - block.cy
    c, s = math.cos(-block.yaw), math.sin(-block.yaw)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return abs(lx) <= block.sx / 2.0 and abs(ly) <= block.sy / 2.0


def main() -> None:
    width = int(2 * EXTENT / RESOLUTION)
    height = int(2 * EXTENT / RESOLUTION)
    grid = bytearray([FREE]) * (width * height)

    for block in BLOCKS:
        # Iterate over pixels within the AABB of the rotated block plus margin.
        half_diag = 0.5 * math.hypot(block.sx, block.sy)
        x_min, x_max = block.cx - half_diag, block.cx + half_diag
        y_min, y_max = block.cy - half_diag, block.cy + half_diag
        i_min, j_max = world_to_pixel(x_min, y_min, width, height)
        i_max, j_min = world_to_pixel(x_max, y_max, width, height)
        i_min, i_max = max(0, i_min), min(width - 1, i_max)
        j_min, j_max = max(0, j_min), min(height - 1, j_max)
        for j in range(j_min, j_max + 1):
            wy = ORIGIN_Y + (height - 1 - j) * RESOLUTION + RESOLUTION / 2.0
            for i in range(i_min, i_max + 1):
                wx = ORIGIN_X + i * RESOLUTION + RESOLUTION / 2.0
                if point_in_block(wx, wy, block):
                    grid[j * width + i] = OCCUPIED

    here = os.path.dirname(os.path.abspath(__file__))
    pgm_path = os.path.join(here, "three_tb3_blocks.pgm")
    with open(pgm_path, "wb") as fh:
        fh.write(b"P5\n")
        fh.write(f"{width} {height}\n".encode())
        fh.write(b"255\n")
        fh.write(bytes(grid))

    yaml_path = os.path.join(here, "three_tb3_blocks.yaml")
    with open(yaml_path, "w") as fh:
        fh.write(
            "image: three_tb3_blocks.pgm\n"
            f"resolution: {RESOLUTION}\n"
            f"origin: [{ORIGIN_X}, {ORIGIN_Y}, 0.0]\n"
            "negate: 0\n"
            "occupied_thresh: 0.65\n"
            "free_thresh: 0.25\n"
            "mode: trinary\n"
        )

    print(f"wrote {pgm_path} ({width}x{height})")
    print(f"wrote {yaml_path}")


if __name__ == "__main__":
    main()
