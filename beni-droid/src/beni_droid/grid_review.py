"""Read-only review of timestamped planar grid observations in a single metric frame.

Give each recording its own instance. No pose corrections, motor commands or free-space
inference. Occupied cells are soft depth evidence in a private LocalObstacleMemory.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from beni_droid.local_planner import LocalObstacleMemory

Cell = tuple[int, int]
Pose = tuple[float, float, float]


def near_cells(pose: Pose, cells: list[Cell]) -> frozenset[Cell]:
    """5 cm cell indices, using cell centres and the simultaneous sensor pose."""
    if len(cells) > 4096:
        raise ValueError("oversize grid observation")
    if any(type(v) is not int or abs(v) > 200000 for pair in cells for v in pair):
        raise ValueError("invalid cell")
    return frozenset((i, j) for i, j in cells if math.hypot(i + 0.5 - 20 * pose[0], j + 0.5 - 20 * pose[1]) <= 20)


def support(a: frozenset[Cell], b: frozenset[Cell]) -> float:
    if not a:
        return 0.0
    return sum(any((i + dx, j + dy) in b for dx in (-1, 0, 1) for dy in (-1, 0, 1)) for i, j in a) / len(a)


@dataclass(frozen=True)
class Anchor:
    pose: Pose
    time: float
    path: float
    yaw: float
    edge: frozenset[Cell]


class GridReview:
    """Streaming diagnostics. A geometric revisit is separate from a perimeter circuit."""

    def __init__(self) -> None:
        self.segment = 0
        self._reset()

    def _reset(self) -> None:
        self.memory = LocalObstacleMemory(cell_size_m=0.05, max_cells=1600)
        self.history: deque[Anchor] = deque(maxlen=256)
        self.views: dict[Cell, int] = {}
        self.last: Anchor | None = None
        self.frame: str | None = None
        self.segment += 1

    def add(self, frame: str, t: float, pose: Pose, hits: list[Cell], edges: list[Cell]) -> dict[str, int | float | bool]:
        """t is monotonic seconds, pose is x/y in metres and CCW yaw in radians."""
        if not frame or len(pose) != 3 or not all(math.isfinite(v) for v in (*pose, t)):
            raise ValueError("frame, pose or timestamp")
        occupied = near_cells(pose, hits)
        edge = near_cells(pose, edges)
        previous = self.last
        if previous and frame == self.frame and t <= previous.time:
            raise ValueError("duplicate or reversed timestamp")
        if previous and (frame != self.frame or t - previous.time > 3.5 or math.dist(previous.pose[:2], pose[:2]) > 0.2 + 2.5 * (t - previous.time)):
            self._reset()
            previous = None
        self.frame = frame
        path = yaw = 0.0
        if previous:
            path = previous.path + math.dist(previous.pose[:2], pose[:2])
            yaw = previous.yaw + math.remainder(pose[2] - previous.pose[2], math.tau)
        current = Anchor(tuple(pose), t, path, yaw, edge)
        for i, j in sorted(occupied):
            # Offset by half a cell before rounding in LocalObstacleMemory.
            self.memory.stamp_world_point(i * 0.05, j * 0.05, source="depth", now=t)
            if len(self.views) < 12000 or (i, j) in self.views:
                bearing = math.atan2(pose[1] - (j + 0.5) * 0.05, pose[0] - (i + 0.5) * 0.05)
                bit = 1 << (round(bearing * 8 / math.tau) % 8)
                self.views[i, j] = self.views.get((i, j), 0) | bit
        self.memory.prune(t)
        points, _ = self.memory.active_points(t)
        best = 0.0
        circuit = False
        if len(edge) >= 18:
            for a in self.history:
                if len(a.edge) < 18 or path - a.path < 3 or math.dist(a.pose[:2], pose[:2]) >= 0.19:
                    continue
                turn = yaw - a.yaw
                if abs(math.remainder(turn, math.tau)) >= 0.18:
                    continue
                if not any(b.time > a.time and math.dist(a.pose[:2], b.pose[:2]) > 1 for b in self.history):
                    continue
                overlap = min(support(a.edge, edge), support(edge, a.edge))
                best = max(best, overlap)
                if overlap >= 0.75 and abs(abs(turn) - math.tau) < 0.35:
                    circuit = True
        self.history.append(current)
        self.last = current
        return dict(
            segment=self.segment,
            path_m=round(path, 3),
            active=len(points),
            seen=len(self.views),
            multiview=sum(v.bit_count() >= 2 for v in self.views.values()),
            overlap=round(best, 4),
            revisit=best >= 0.75,
            circuit=circuit,
        )
