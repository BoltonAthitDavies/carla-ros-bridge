"""
Hybrid A* path planner for car-like vehicles.

State space : (x, y, theta) — continuous position, discretised for duplicate detection
Motion model: bicycle model  (Ackermann steering)
Heuristic   : Euclidean distance to goal (admissible)
Road constraint: optional RoadNetwork loaded from OpenDRIVE .xodr
"""

import math
import heapq
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Car configuration — defaults match carla_control_physics.py constants
# ---------------------------------------------------------------------------

@dataclass
class CarConfig:
    # From carla_control_physics.get_vehicle_max_steering_angle  (default 70 deg)
    max_steer: float = math.radians(70.0)
    # Tesla Model 3 wheelbase [m]
    wheelbase: float = 2.875
    # Arc-length of each expansion step [m]
    step_size: float = 1.5
    # Number of discrete steering actions (must be odd for symmetry)
    n_steer: int = 5

    @property
    def min_radius(self) -> float:
        """Minimum turning radius [m]."""
        return self.wheelbase / math.tan(self.max_steer)


# ---------------------------------------------------------------------------
# Road network — built from OpenDRIVE .xodr for on-road constraint
# ---------------------------------------------------------------------------

def _xodr_sample_line(x, y, hdg, length, step):
    steps = max(2, int(length / step))
    return [(x + length * i / steps * math.cos(hdg),
             y + length * i / steps * math.sin(hdg))
            for i in range(steps + 1)]


def _xodr_sample_arc(x, y, hdg, length, curvature, step):
    R = 1.0 / curvature
    cx = x - R * math.sin(hdg)
    cy = y + R * math.cos(hdg)
    steps = max(2, int(length / step))
    pts = []
    for i in range(steps + 1):
        theta = length * i / steps * curvature
        cur_hdg = hdg + theta
        pts.append((cx + R * math.sin(cur_hdg),
                    cy - R * math.cos(cur_hdg)))
    return pts


class RoadNetwork:
    """
    Spatial grid of road centreline waypoints parsed from an OpenDRIVE .xodr.
    is_on_road(x, y) returns True when the point is within road_half_width
    metres of any centreline sample — O(1) average lookup.
    """

    _CELL = 5.0   # spatial grid cell size [m]

    def __init__(self, xodr_path: str,
                 road_half_width: float = 6.0,
                 sample_step: float = 1.0):
        self.half_w  = road_half_width
        self._grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        self._load(xodr_path, sample_step)

    def _add(self, x: float, y: float) -> None:
        key = (int(math.floor(x / self._CELL)),
               int(math.floor(y / self._CELL)))
        if key not in self._grid:
            self._grid[key] = []
        self._grid[key].append((x, y))

    def _load(self, xodr_path: str, sample_step: float) -> None:
        tree = ET.parse(xodr_path)
        root = tree.getroot()
        n_wp = 0
        for road in root.findall("road"):
            plan_view = road.find("planView")
            if plan_view is None:
                continue
            all_pts: List[Tuple[float, float]] = []
            for geom in plan_view.findall("geometry"):
                x      = float(geom.attrib["x"])
                y      = float(geom.attrib["y"])
                hdg    = float(geom.attrib["hdg"])
                length = float(geom.attrib["length"])
                arc    = geom.find("arc")
                if arc is not None:
                    curv = float(arc.attrib["curvature"])
                    pts = (_xodr_sample_arc(x, y, hdg, length, curv, sample_step)
                           if curv != 0.0
                           else _xodr_sample_line(x, y, hdg, length, sample_step))
                elif geom.find("line") is not None:
                    pts = _xodr_sample_line(x, y, hdg, length, sample_step)
                else:
                    continue
                if all_pts:
                    pts = pts[1:]
                all_pts.extend(pts)
            for px, py in all_pts:
                self._add(px, py)
                n_wp += 1
        print(f"[RoadNetwork] loaded {n_wp} waypoints from {xodr_path}")

    def is_on_road(self, x: float, y: float) -> bool:
        ci = int(math.floor(x / self._CELL))
        cj = int(math.floor(y / self._CELL))
        hw2 = self.half_w ** 2
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for wx, wy in self._grid.get((ci + di, cj + dj), ()):
                    if (x - wx) ** 2 + (y - wy) ** 2 <= hw2:
                        return True
        return False


# ---------------------------------------------------------------------------
# Grid discretisation helpers
# ---------------------------------------------------------------------------

THETA_BINS = 72  # 360 / 72 = 5 deg per bin


def _grid_key(x: float, y: float, theta: float, xy_res: float) -> Tuple[int, int, int]:
    xi = int(math.floor(x / xy_res))
    yi = int(math.floor(y / xy_res))
    ti = int((theta % (2 * math.pi)) / (2 * math.pi) * THETA_BINS) % THETA_BINS
    return xi, yi, ti


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class Node:
    __slots__ = ("x", "y", "theta", "g", "f", "parent")

    def __init__(self, x, y, theta, g, h, parent=None):
        self.x = x
        self.y = y
        self.theta = theta
        self.g = g
        self.f = g + h
        self.parent = parent

    def __lt__(self, other):
        return self.f < other.f


# ---------------------------------------------------------------------------
# Motion model  (bicycle / Ackermann)
# ---------------------------------------------------------------------------

def _step(x: float, y: float, theta: float,
          steer: float, step: float, wheelbase: float) -> Tuple[float, float, float]:
    """Advance the car by `step` metres with steering angle `steer`."""
    new_x = x + step * math.cos(theta)
    new_y = y + step * math.sin(theta)
    new_theta = theta + (step / wheelbase) * math.tan(steer)
    new_theta = (new_theta + math.pi) % (2 * math.pi) - math.pi
    return new_x, new_y, new_theta


# ---------------------------------------------------------------------------
# Heuristic
# ---------------------------------------------------------------------------

def _heuristic(x: float, y: float, gx: float, gy: float) -> float:
    return math.hypot(gx - x, gy - y)


# ---------------------------------------------------------------------------
# Main planner
# ---------------------------------------------------------------------------

def plan(
    start_x: float, start_y: float, start_theta: float,
    goal_x: float,  goal_y: float,
    car: CarConfig,
    xy_res: float = 1.0,
    bounds: Optional[Tuple[float, float, float, float]] = None,
    goal_xy_tol: float = 2.0,
    max_iter: int = 100_000,
    road_network: Optional[RoadNetwork] = None,
) -> List[Tuple[float, float, float]]:
    """
    Run Hybrid A* and return a list of (x, y, theta) waypoints.
    Returns an empty list if no path is found.

    Parameters
    ----------
    bounds       : (xmin, xmax, ymin, ymax) in world coordinates, or None.
    goal_xy_tol  : accept node as goal when within this distance [m].
    road_network : if provided, expansions that leave the road are rejected.
    """

    steer_angles = [
        car.max_steer * (2.0 * i / (car.n_steer - 1) - 1.0)
        for i in range(car.n_steer)
    ]

    start_h = _heuristic(start_x, start_y, goal_x, goal_y)
    start_node = Node(start_x, start_y, start_theta, g=0.0, h=start_h)

    open_heap: List[Node] = [start_node]
    visited: Dict[Tuple[int, int, int], float] = {}

    goal_node: Optional[Node] = None

    for _ in range(max_iter):
        if not open_heap:
            break

        current = heapq.heappop(open_heap)

        if _heuristic(current.x, current.y, goal_x, goal_y) <= goal_xy_tol:
            goal_node = current
            break

        gkey = _grid_key(current.x, current.y, current.theta, xy_res)
        if gkey in visited and visited[gkey] <= current.g:
            continue
        visited[gkey] = current.g

        for steer in steer_angles:
            nx, ny, nth = _step(
                current.x, current.y, current.theta,
                steer, car.step_size, car.wheelbase)

            # Bounds check
            if bounds is not None:
                xmin, xmax, ymin, ymax = bounds
                if not (xmin <= nx <= xmax and ymin <= ny <= ymax):
                    continue

            # Road constraint — reject off-road expansions
            if road_network is not None and not road_network.is_on_road(nx, ny):
                continue

            ng = current.g + car.step_size
            nh = _heuristic(nx, ny, goal_x, goal_y)

            child_key = _grid_key(nx, ny, nth, xy_res)
            if child_key in visited and visited[child_key] <= ng:
                continue

            heapq.heappush(open_heap, Node(nx, ny, nth, ng, nh, parent=current))

    if goal_node is None:
        return []

    path: List[Tuple[float, float, float]] = []
    node: Optional[Node] = goal_node
    while node is not None:
        path.append((node.x, node.y, node.theta))
        node = node.parent
    path.reverse()

    return path
