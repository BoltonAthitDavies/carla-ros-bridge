#!/usr/bin/env python3

import math
import threading
import xml.etree.ElementTree as ET

import pygame
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as NavPath
from geometry_msgs.msg import PointStamped

XODR_PATH         = "/home/fibo3/carla-ros-bridge/map/Town10HD.xodr"
TOPIC             = "/carla/ego_vehicle/odometry"
VINS_TOPIC        = "/vins_estimator/odometry"
LOOP_PATH_TOPIC   = "/pose_graph/pose_graph_path"
CHECKPOINTS_TOPIC = "/checkpoints"
GLOBALPATH_TOPIC  = "/globalpath"
WINDOW_SIZE       = 900
WORLD_RANGE       = 450  # metres: covers -450 to +450

CHECKPOINT_RADIUS_PX = int(4.0 * WINDOW_SIZE / (2 * WORLD_RANGE))
SAMPLE_STEP = 1.0


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def world_to_screen(x, y):
    """CARLA odometry: positive Y goes south → flip for display."""
    sx = int((x + WORLD_RANGE) / (2 * WORLD_RANGE) * WINDOW_SIZE)
    sy = int((-y + WORLD_RANGE) / (2 * WORLD_RANGE) * WINDOW_SIZE)
    return sx, sy


def map_to_screen(x, y):
    """OpenDRIVE coords: positive Y goes north."""
    sx = int((x + WORLD_RANGE) / (2 * WORLD_RANGE) * WINDOW_SIZE)
    sy = int((-y + WORLD_RANGE) / (2 * WORLD_RANGE) * WINDOW_SIZE)
    return sx, sy


# ---------------------------------------------------------------------------
# Geometry sampling
# ---------------------------------------------------------------------------

def sample_line_hdg(x, y, hdg, length, s_offset=0.0):
    steps = max(2, int(length / SAMPLE_STEP))
    return [
        (x + (length * i / steps) * math.cos(hdg),
         y + (length * i / steps) * math.sin(hdg),
         hdg,
         s_offset + length * i / steps)
        for i in range(steps + 1)
    ]


def sample_arc_hdg(x, y, hdg, length, curvature, s_offset=0.0):
    R = 1.0 / curvature
    cx = x - R * math.sin(hdg)
    cy = y + R * math.cos(hdg)
    steps = max(2, int(length / SAMPLE_STEP))
    points = []
    for i in range(steps + 1):
        s = length * i / steps
        theta = s * curvature
        cur_hdg = hdg + theta
        px = cx + R * math.sin(cur_hdg)
        py = cy - R * math.cos(cur_hdg)
        points.append((px, py, cur_hdg, s_offset + s))
    return points


# ---------------------------------------------------------------------------
# Lane width parsing
# ---------------------------------------------------------------------------

DRIVING_TYPES = {"driving", "onRamp", "offRamp", "connectingRamp", "entry", "exit"}


def parse_lane_sections(road_elem):
    sections = []
    lanes_elem = road_elem.find("lanes")
    if lanes_elem is None:
        return [{"s": 0.0, "left_drive": 4.0, "right_drive": 4.0,
                 "left_total": 4.0, "right_total": 4.0}]

    for sec in lanes_elem.findall("laneSection"):
        s = float(sec.attrib["s"])
        ld = rd = lt = rt = 0.0

        left_elem = sec.find("left")
        if left_elem:
            for lane in left_elem.findall("lane"):
                w_elem = lane.find("width")
                w = float(w_elem.attrib["a"]) if w_elem is not None else 0.0
                lt += w
                if lane.attrib.get("type") in DRIVING_TYPES:
                    ld += w

        right_elem = sec.find("right")
        if right_elem:
            for lane in right_elem.findall("lane"):
                w_elem = lane.find("width")
                w = float(w_elem.attrib["a"]) if w_elem is not None else 0.0
                rt += w
                if lane.attrib.get("type") in DRIVING_TYPES:
                    rd += w

        sections.append({"s": s, "left_drive": ld, "right_drive": rd,
                         "left_total": lt, "right_total": rt})

    sections.sort(key=lambda x: x["s"])
    return sections if sections else [{"s": 0.0, "left_drive": 4.0, "right_drive": 4.0,
                                       "left_total": 4.0, "right_total": 4.0}]


def get_widths_at_s(sections, s, key_left, key_right):
    active = sections[0]
    for sec in sections:
        if sec["s"] <= s:
            active = sec
    return active[key_left], active[key_right]


# ---------------------------------------------------------------------------
# Road polygon builder
# ---------------------------------------------------------------------------

def load_road_polygons(xodr_path):
    tree = ET.parse(xodr_path)
    root = tree.getroot()
    road_polys = []
    drive_polys = []

    for road in root.findall("road"):
        plan_view = road.find("planView")
        if plan_view is None:
            continue

        sections = parse_lane_sections(road)
        all_pts = []

        for geom in plan_view.findall("geometry"):
            x      = float(geom.attrib["x"])
            y      = float(geom.attrib["y"])
            hdg    = float(geom.attrib["hdg"])
            length = float(geom.attrib["length"])
            s_off  = float(geom.attrib["s"])

            arc_elem  = geom.find("arc")
            line_elem = geom.find("line")

            if line_elem is not None:
                pts = sample_line_hdg(x, y, hdg, length, s_off)
            elif arc_elem is not None:
                curvature = float(arc_elem.attrib["curvature"])
                pts = (sample_arc_hdg(x, y, hdg, length, curvature, s_off)
                       if curvature != 0.0
                       else sample_line_hdg(x, y, hdg, length, s_off))
            else:
                continue

            if all_pts:
                pts = pts[1:]
            all_pts.extend(pts)

        if len(all_pts) < 2:
            continue

        left_bnd_total, right_bnd_total = [], []
        left_bnd_drive, right_bnd_drive = [], []

        for x, y, hdg, s in all_pts:
            lw_t, rw_t = get_widths_at_s(sections, s, "left_total", "right_total")
            lw_d, rw_d = get_widths_at_s(sections, s, "left_drive", "right_drive")
            sn, cs = math.sin(hdg), math.cos(hdg)
            left_bnd_total.append((x - lw_t * sn, y + lw_t * cs))
            right_bnd_total.append((x + rw_t * sn, y - rw_t * cs))
            left_bnd_drive.append((x - lw_d * sn, y + lw_d * cs))
            right_bnd_drive.append((x + rw_d * sn, y - rw_d * cs))

        road_polys.append(left_bnd_total + list(reversed(right_bnd_total)))
        if any(lw_d > 0 or rw_d > 0
               for _, _, _, s in all_pts
               for lw_d, rw_d in [get_widths_at_s(sections, s, "left_drive", "right_drive")]):
            drive_polys.append(left_bnd_drive + list(reversed(right_bnd_drive)))

    print(f"Loaded {len(road_polys)} road polygons")
    return road_polys, drive_polys


# ---------------------------------------------------------------------------
# Road topology
# ---------------------------------------------------------------------------

ARROW_INTERVAL = 20
ARROW_LEN      = 6


def load_road_topology(xodr_path):
    tree = ET.parse(xodr_path)
    root = tree.getroot()
    road_data = {}

    for road in root.findall("road"):
        road_id   = road.attrib.get("id")
        plan_view = road.find("planView")
        if plan_view is None:
            continue

        all_pts = []
        for geom in plan_view.findall("geometry"):
            x      = float(geom.attrib["x"])
            y      = float(geom.attrib["y"])
            hdg    = float(geom.attrib["hdg"])
            length = float(geom.attrib["length"])
            s_off  = float(geom.attrib["s"])

            arc_elem  = geom.find("arc")
            line_elem = geom.find("line")

            if arc_elem is not None:
                curvature = float(arc_elem.attrib["curvature"])
                pts = (sample_arc_hdg(x, y, hdg, length, curvature, s_off)
                       if curvature != 0.0
                       else sample_line_hdg(x, y, hdg, length, s_off))
            elif line_elem is not None:
                pts = sample_line_hdg(x, y, hdg, length, s_off)
            else:
                continue

            if all_pts:
                pts = pts[1:]
            all_pts.extend(pts)

        if len(all_pts) < 2:
            continue

        centerline = [(px, py) for px, py, _, _ in all_pts]
        road_data[road_id] = {"start": centerline[0], "end": centerline[-1],
                              "centerline": centerline}

    centerlines  = [d["centerline"] for d in road_data.values()]
    junction_pts = []
    for junction in root.findall("junction"):
        xs, ys = [], []
        for conn in junction.findall("connection"):
            rid = conn.attrib.get("connectingRoad")
            if rid in road_data:
                px, py = road_data[rid]["start"]
                xs.append(px); ys.append(py)
        if xs:
            junction_pts.append((sum(xs) / len(xs), sum(ys) / len(ys)))

    print(f"Topology: {len(centerlines)} centerlines, {len(junction_pts)} junctions")
    return centerlines, junction_pts


# ---------------------------------------------------------------------------
# Live ROS node
# ---------------------------------------------------------------------------

def _quat_to_yaw(q):
    """Extract yaw (rotation around Z) from a geometry_msgs quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _apply_spawn(spawn_x, spawn_y, spawn_yaw, xv, yv):
    """Rotate VINS position by spawn yaw then translate to world frame."""
    cos_y, sin_y = math.cos(spawn_yaw), math.sin(spawn_yaw)
    wx = spawn_x + cos_y * xv - sin_y * yv
    wy = spawn_y + sin_y * xv + cos_y * yv
    return wx, wy


class VehicleTracker(Node):
    def __init__(self):
        super().__init__('realtime_visualizer')
        self.lock        = threading.Lock()
        self.trail       = []       # CARLA ground truth [(x, y), ...]
        self.vins_trail  = []       # VINS in world frame [(x, y), ...]
        self.loop_trail  = []       # loop-corrected pose graph [(x, y), ...]
        self.checkpoints = []
        self.globalpath  = []
        self._spawn      = None     # (x, y, yaw) set on first CARLA odom

        self.create_subscription(Odometry,     TOPIC,             self._odom_cb,        10)
        self.create_subscription(Odometry,     VINS_TOPIC,        self._vins_cb,        10)
        self.create_subscription(NavPath,      LOOP_PATH_TOPIC,   self._loop_path_cb,   10)
        self.create_subscription(PointStamped, CHECKPOINTS_TOPIC, self._checkpoint_cb,  10)
        self.create_subscription(NavPath,      GLOBALPATH_TOPIC,  self._globalpath_cb,  10)

    def _odom_cb(self, msg):
        pt = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        with self.lock:
            if self._spawn is None:
                yaw = _quat_to_yaw(msg.pose.pose.orientation)
                self._spawn = (pt[0], pt[1], yaw)
            self.trail.append(pt)

    def _vins_cb(self, msg):
        with self.lock:
            if self._spawn is None:
                return  # wait until CARLA spawn is known
            sx, sy, syaw = self._spawn
            xv = msg.pose.pose.position.x
            yv = msg.pose.pose.position.y
            self.vins_trail.append(_apply_spawn(sx, sy, syaw, xv, yv))

    def _loop_path_cb(self, msg):
        # pose_graph_path republishes the full corrected history on every loop closure
        with self.lock:
            if self._spawn is None:
                return
            sx, sy, syaw = self._spawn
            self.loop_trail = [
                _apply_spawn(sx, sy, syaw, p.pose.position.x, p.pose.position.y)
                for p in msg.poses
            ]

    def _checkpoint_cb(self, msg):
        pt = (msg.point.x, msg.point.y)
        with self.lock:
            if not self.checkpoints or self.checkpoints[-1] != pt:
                self.checkpoints.append(pt)

    def _globalpath_cb(self, msg):
        path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        with self.lock:
            self.globalpath = path

    def snapshot(self):
        with self.lock:
            return (list(self.trail), list(self.vins_trail), list(self.loop_trail),
                    list(self.checkpoints), list(self.globalpath),
                    self._spawn)


# ---------------------------------------------------------------------------
# Map surface (static, rendered once)
# ---------------------------------------------------------------------------

def _draw_arrow(surface, color, sx, sy, hdg):
    ex = sx + int(ARROW_LEN * math.cos(hdg))
    ey = sy - int(ARROW_LEN * math.sin(hdg))
    pygame.draw.line(surface, color, (sx, sy), (ex, ey), 1)
    for sign in (+1, -1):
        ax = ex - int(ARROW_LEN * 0.5 * math.cos(hdg + sign * 2.4))
        ay = ey + int(ARROW_LEN * 0.5 * math.sin(hdg + sign * 2.4))
        pygame.draw.line(surface, color, (ex, ey), (ax, ay), 1)


def build_map_surface(road_polys, drive_polys, centerlines, junction_pts):
    surf = pygame.Surface((WINDOW_SIZE, WINDOW_SIZE))
    surf.fill((30, 30, 30))

    for i in range(0, WINDOW_SIZE + 1, WINDOW_SIZE // 9):
        pygame.draw.line(surf, (50, 50, 50), (i, 0), (i, WINDOW_SIZE))
        pygame.draw.line(surf, (50, 50, 50), (0, i), (WINDOW_SIZE, i))

    origin = map_to_screen(0, 0)
    pygame.draw.line(surf, (70, 70, 70), (origin[0], 0), (origin[0], WINDOW_SIZE))
    pygame.draw.line(surf, (70, 70, 70), (0, origin[1]), (WINDOW_SIZE, origin[1]))

    for poly in road_polys:
        pts = [map_to_screen(x, y) for x, y in poly]
        if len(pts) >= 3:
            pygame.draw.polygon(surf, (80, 80, 80), pts)

    for poly in drive_polys:
        pts = [map_to_screen(x, y) for x, y in poly]
        if len(pts) >= 3:
            pygame.draw.polygon(surf, (110, 110, 110), pts)

    for cl in centerlines:
        if len(cl) < 2:
            continue
        spts = [map_to_screen(x, y) for x, y in cl]
        pygame.draw.lines(surf, (180, 160, 0), False, spts, 1)
        for i in range(0, len(spts) - 1, ARROW_INTERVAL):
            sx, sy = spts[i]
            nx, ny = spts[min(i + 1, len(spts) - 1)]
            hdg = math.atan2(-(ny - sy), nx - sx)
            _draw_arrow(surf, (220, 120, 0), sx, sy, hdg)

    for jx, jy in junction_pts:
        sx, sy = map_to_screen(jx, jy)
        pygame.draw.circle(surf, (0, 220, 220), (sx, sy), 5, 2)

    pygame.draw.circle(surf, (0, 255, 0), origin, 5)
    return surf


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rclpy.init()
    tracker = VehicleTracker()

    ros_thread = threading.Thread(target=rclpy.spin, args=(tracker,), daemon=True)
    ros_thread.start()

    print("Loading map...")
    road_polys, drive_polys = load_road_polygons(XODR_PATH)
    centerlines, junction_pts = load_road_topology(XODR_PATH)

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("CARLA Realtime Visualizer")
    font  = pygame.font.SysFont("monospace", 14)
    clock = pygame.time.Clock()

    print("Building map surface...")
    map_surface = build_map_surface(road_polys, drive_polys, centerlines, junction_pts)
    print("Ready — waiting for odometry on", TOPIC)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    with tracker.lock:
                        tracker.trail.clear()
                        tracker.vins_trail.clear()
                        tracker.loop_trail.clear()

        trail, vins_trail, loop_trail, checkpoints, globalpath, spawn = tracker.snapshot()

        screen.blit(map_surface, (0, 0))

        # Global path
        if len(globalpath) > 1:
            gpts = [world_to_screen(x, -y) for x, y in globalpath]
            pygame.draw.lines(screen, (220, 50, 50), False, gpts, 2)

        # Checkpoints
        for cx, cy in checkpoints:
            sc = world_to_screen(cx, -cy)
            pygame.draw.circle(screen, (160, 0, 200), sc, 5)
            pygame.draw.circle(screen, (160, 0, 200), sc, CHECKPOINT_RADIUS_PX, 1)

        # CARLA ground-truth trail (green)
        if len(trail) > 1:
            screen_pts = [world_to_screen(x, y) for x, y in trail]
            pygame.draw.lines(screen, (0, 200, 0), False, screen_pts, 2)

        # VINS estimated trail transformed to world frame (cyan)
        if len(vins_trail) > 1:
            vpts = [world_to_screen(x, y) for x, y in vins_trail]
            pygame.draw.lines(screen, (0, 220, 220), False, vpts, 2)

        # Loop-corrected pose graph path (orange) — full history replaced on each closure
        if len(loop_trail) > 1:
            lpts = [world_to_screen(x, y) for x, y in loop_trail]
            pygame.draw.lines(screen, (255, 160, 0), False, lpts, 2)

        # Current CARLA position (red dot)
        if trail:
            cx, cy = trail[-1]
            sx, sy = world_to_screen(cx, cy)
            pygame.draw.circle(screen, (255, 80, 80), (sx, sy), 6)
            pygame.draw.circle(screen, (255, 255, 255), (sx, sy), 6, 1)
            label = font.render(f"GT  x:{cx:.1f}  y:{cy:.1f}", True, (0, 230, 0))
            screen.blit(label, (sx + 10, sy - 8))

        # Current VINS position (cyan dot)
        if vins_trail:
            vx, vy = vins_trail[-1]
            vsx, vsy = world_to_screen(vx, vy)
            pygame.draw.circle(screen, (0, 220, 220), (vsx, vsy), 6)
            pygame.draw.circle(screen, (255, 255, 255), (vsx, vsy), 6, 1)
            label = font.render(f"VINS x:{vx:.1f}  y:{vy:.1f}", True, (0, 220, 220))
            screen.blit(label, (vsx + 10, vsy + 6))

        # Spawn marker (yellow cross)
        if spawn:
            ssx, ssy = world_to_screen(spawn[0], spawn[1])
            pygame.draw.line(screen, (255, 220, 0), (ssx - 8, ssy), (ssx + 8, ssy), 2)
            pygame.draw.line(screen, (255, 220, 0), (ssx, ssy - 8), (ssx, ssy + 8), 2)

        if not trail:
            status = "waiting for CARLA odometry..."
        elif not vins_trail:
            status = f"GT:{len(trail)}pts  waiting for VINS...  R:clear  ESC:quit"
        else:
            dx = trail[-1][0] - vins_trail[-1][0]
            dy = trail[-1][1] - vins_trail[-1][1]
            err = math.hypot(dx, dy)
            status = (f"GT:{len(trail)}  VINS:{len(vins_trail)}  "
                      f"err:{err:.2f}m   R:clear  ESC:quit")
        screen.blit(font.render(status, True, (150, 150, 150)), (10, 10))

        # Legend
        pygame.draw.line(screen, (0, 200, 0),   (10, WINDOW_SIZE - 45), (30, WINDOW_SIZE - 45), 2)
        screen.blit(font.render("CARLA GT", True, (0, 200, 0)),   (35, WINDOW_SIZE - 53))
        pygame.draw.line(screen, (0, 220, 220),  (10, WINDOW_SIZE - 30), (30, WINDOW_SIZE - 30), 2)
        screen.blit(font.render("VINS raw", True, (0, 220, 220)), (35, WINDOW_SIZE - 38))
        pygame.draw.line(screen, (255, 160, 0),  (10, WINDOW_SIZE - 15), (30, WINDOW_SIZE - 15), 2)
        screen.blit(font.render("VINS loop-corrected", True, (255, 160, 0)), (35, WINDOW_SIZE - 23))

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()
    tracker.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
