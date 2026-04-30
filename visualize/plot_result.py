#!/usr/bin/env python3

import math
import xml.etree.ElementTree as ET

import pygame
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as NavPath
from geometry_msgs.msg import PointStamped

BAG_PATH = "/home/fibo3/carla-ros-bridge/rosbag2_2026_04_29-00_10_30"
# XODR_PATH = "/home/fibo3/carla-ros-bridge/map/OpenDriveMap.xodr"
XODR_PATH = "/home/fibo3/carla-ros-bridge/map/Town10HD.xodr"
TOPIC             = "/carla/ego_vehicle/odometry"
CHECKPOINTS_TOPIC = "/checkpoints"
GLOBALPATH_TOPIC  = "/globalpath"
WINDOW_SIZE = 900
WORLD_RANGE = 450  # -450 to 450

# Must match DRLConfig.checkpoint_radius (metres → pixels at 1 px/m scale)
CHECKPOINT_RADIUS_PX = int(4.0 * WINDOW_SIZE / (2 * WORLD_RANGE))

SAMPLE_STEP = 1.0  # meters between road sample points


def world_to_screen(x, y):
    """For odometry (CARLA coords): positive Y goes down."""
    sx = int((x + WORLD_RANGE) / (2 * WORLD_RANGE) * WINDOW_SIZE)
    sy = int((-y + WORLD_RANGE) / (2 * WORLD_RANGE) * WINDOW_SIZE)
    return sx, sy


def map_to_screen(x, y):
    """For road map (OpenDRIVE coords): positive Y goes up."""
    sx = int((x + WORLD_RANGE) / (2 * WORLD_RANGE) * WINDOW_SIZE)
    sy = int((-y + WORLD_RANGE) / (2 * WORLD_RANGE) * WINDOW_SIZE)
    return sx, sy


# ---------------------------------------------------------------------------
# Geometry sampling — returns list of (x, y, hdg) in OpenDRIVE coords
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
    """Sample circular arc. Positive curvature = left turn."""
    R = 1.0 / curvature          # signed radius
    cx = x - R * math.sin(hdg)  # arc center
    cy = y + R * math.cos(hdg)
    steps = max(2, int(length / SAMPLE_STEP))
    points = []
    for i in range(steps + 1):
        s = length * i / steps
        theta = s * curvature    # signed angle swept
        cur_hdg = hdg + theta
        px = cx + R * math.sin(cur_hdg)
        py = cy - R * math.cos(cur_hdg)
        points.append((px, py, cur_hdg, s_offset + s))
    return points


# ---------------------------------------------------------------------------
# Lane width parsing
# ---------------------------------------------------------------------------

DRIVING_TYPES = {"driving", "onRamp", "offRamp", "connectingRamp", "entry", "exit"}
SIDEWALK_TYPES = {"sidewalk", "biking", "parking"}


def parse_lane_sections(road_elem):
    """
    Returns list of dicts sorted by s:
      { 's': float, 'left_drive': float, 'right_drive': float,
                    'left_total': float, 'right_total': float }
    """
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
    """Return (left_w, right_w) for the laneSection active at arc length s."""
    active = sections[0]
    for sec in sections:
        if sec["s"] <= s:
            active = sec
    return active[key_left], active[key_right]


# ---------------------------------------------------------------------------
# Road polygon builder
# ---------------------------------------------------------------------------

def build_polygon(pts_hdg, left_w, right_w):
    """
    pts_hdg : list of (x, y, hdg, s) in OpenDRIVE coords
    Returns a polygon in OpenDRIVE coords (list of (x,y)).
    """
    left_bnd = []
    right_bnd = []
    for x, y, hdg, _ in pts_hdg:
        # left normal: (-sin(hdg), cos(hdg))
        left_bnd.append((x - left_w * math.sin(hdg),
                         y + left_w * math.cos(hdg)))
        # right normal: (sin(hdg), -cos(hdg))
        right_bnd.append((x + right_w * math.sin(hdg),
                          y - right_w * math.cos(hdg)))
    return left_bnd + list(reversed(right_bnd))


def load_road_polygons(xodr_path):
    """
    Returns two lists of polygons in OpenDRIVE coords:
      road_polys  — full road surface (all lanes)
      drive_polys — driving lanes only
    """
    tree = ET.parse(xodr_path)
    root = tree.getroot()

    road_polys = []
    drive_polys = []

    for road in root.findall("road"):
        plan_view = road.find("planView")
        if plan_view is None:
            continue

        sections = parse_lane_sections(road)

        # Collect all sample points across all geometries
        all_pts = []
        for geom in plan_view.findall("geometry"):
            x = float(geom.attrib["x"])
            y = float(geom.attrib["y"])
            hdg = float(geom.attrib["hdg"])
            length = float(geom.attrib["length"])
            s_off = float(geom.attrib["s"])

            line_elem = geom.find("line")
            arc_elem = geom.find("arc")

            if line_elem is not None:
                pts = sample_line_hdg(x, y, hdg, length, s_off)
            elif arc_elem is not None:
                curvature = float(arc_elem.attrib["curvature"])
                if curvature == 0.0:
                    pts = sample_line_hdg(x, y, hdg, length, s_off)
                else:
                    pts = sample_arc_hdg(x, y, hdg, length, curvature, s_off)
            else:
                continue

            # Drop duplicate start point (except first geometry)
            if all_pts:
                pts = pts[1:]
            all_pts.extend(pts)

        if len(all_pts) < 2:
            continue

        # Build per-point widths from lane sections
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
# Road topology — centerlines, junctions, direction arrows
# ---------------------------------------------------------------------------

def load_road_topology(xodr_path):
    """
    Returns:
      centerlines : list of [(x,y),...] — reference line of each road
      junction_pts: list of (x,y)       — center of each junction region
    """
    tree = ET.parse(xodr_path)
    root = tree.getroot()

    # road_id -> {'start':(x,y), 'end':(x,y), 'centerline':[(x,y),...]}
    road_data = {}

    for road in root.findall("road"):
        road_id = road.attrib.get("id")
        plan_view = road.find("planView")
        if plan_view is None:
            continue

        all_pts = []
        for geom in plan_view.findall("geometry"):
            x   = float(geom.attrib["x"])
            y   = float(geom.attrib["y"])
            hdg = float(geom.attrib["hdg"])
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
        road_data[road_id] = {
            "start": centerline[0],
            "end":   centerline[-1],
            "centerline": centerline,
        }

    centerlines = [d["centerline"] for d in road_data.values()]

    # Junction centres — average of all connecting-road start points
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
# Odometry loader
# ---------------------------------------------------------------------------

def load_all_from_bag(bag_path):
    """Single-pass bag reader — returns trail, checkpoints, and globalpath."""
    reader = SequentialReader()
    storage_options = StorageOptions(uri=bag_path, storage_id="sqlite3")
    converter_options = ConverterOptions(
        input_serialization_format="cdr", output_serialization_format="cdr")
    reader.open(storage_options, converter_options)

    trail       = []
    checkpoints = []
    globalpath  = []

    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == TOPIC:
            msg = deserialize_message(data, Odometry)
            trail.append((msg.pose.pose.position.x, msg.pose.pose.position.y))
        elif topic == CHECKPOINTS_TOPIC:
            msg = deserialize_message(data, PointStamped)
            pt = (msg.point.x, msg.point.y)
            # Deduplicate: only append when the target checkpoint changes
            if not checkpoints or checkpoints[-1] != pt:
                checkpoints.append(pt)
        elif topic == GLOBALPATH_TOPIC:
            msg = deserialize_message(data, NavPath)
            globalpath  = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]

    print(f"Loaded {len(trail)} odom points, "
          f"{len(globalpath)} globalpath points, "
          f"{len(checkpoints)} checkpoints")
    return trail, checkpoints, globalpath


# ---------------------------------------------------------------------------
# Map rendering
# ---------------------------------------------------------------------------

ARROW_INTERVAL = 20   # draw a direction arrow every N centerline points
ARROW_LEN      = 6    # arrow arm length in pixels


def _draw_arrow(surface, color, sx, sy, hdg):
    """Draw a small direction arrow at screen position (sx,sy) with heading hdg."""
    ex = sx + int(ARROW_LEN * math.cos(hdg))
    ey = sy - int(ARROW_LEN * math.sin(hdg))
    pygame.draw.line(surface, color, (sx, sy), (ex, ey), 1)
    for sign in (+1, -1):
        ax = ex - int(ARROW_LEN * 0.5 * math.cos(hdg + sign * 2.4))
        ay = ey + int(ARROW_LEN * 0.5 * math.sin(hdg + sign * 2.4))
        pygame.draw.line(surface, color, (ex, ey), (ax, ay), 1)


def draw_map(surface, road_polys, drive_polys, centerlines=None, junction_pts=None,
             globalpath=None, checkpoints=None):
    surface.fill((30, 30, 30))

    # Grid
    for i in range(0, WINDOW_SIZE + 1, WINDOW_SIZE // 9):
        pygame.draw.line(surface, (50, 50, 50), (i, 0), (i, WINDOW_SIZE))
        pygame.draw.line(surface, (50, 50, 50), (0, i), (WINDOW_SIZE, i))

    # Axes
    origin = map_to_screen(0, 0)
    pygame.draw.line(surface, (70, 70, 70), (origin[0], 0), (origin[0], WINDOW_SIZE))
    pygame.draw.line(surface, (70, 70, 70), (0, origin[1]), (WINDOW_SIZE, origin[1]))

    # Road surface (sidewalks + shoulders + driving)
    for poly in road_polys:
        screen_pts = [map_to_screen(x, y) for x, y in poly]
        if len(screen_pts) >= 3:
            pygame.draw.polygon(surface, (80, 80, 80), screen_pts)

    # Driving lanes on top
    for poly in drive_polys:
        screen_pts = [map_to_screen(x, y) for x, y in poly]
        if len(screen_pts) >= 3:
            pygame.draw.polygon(surface, (110, 110, 110), screen_pts)

    # --- Topology ---

    # Centerlines (yellow) + direction arrows (orange)
    if centerlines:
        for cl in centerlines:
            if len(cl) < 2:
                continue
            spts = [map_to_screen(x, y) for x, y in cl]
            pygame.draw.lines(surface, (180, 160, 0), False, spts, 1)
            # Direction arrows every ARROW_INTERVAL points
            for i in range(0, len(spts) - 1, ARROW_INTERVAL):
                sx, sy = spts[i]
                nx, ny = spts[min(i + 1, len(spts) - 1)]
                hdg = math.atan2(-(ny - sy), nx - sx)
                _draw_arrow(surface, (220, 120, 0), sx, sy, hdg)

    # Junction markers (cyan circles)
    if junction_pts:
        for jx, jy in junction_pts:
            sx, sy = map_to_screen(jx, jy)
            pygame.draw.circle(surface, (0, 220, 220), (sx, sy), 5, 2)

    # Global path (red line)
    # Negate Y: CARLA Python API uses Y=South (UE4), display uses Y=North (ROS/OpenDRIVE)
    if globalpath and len(globalpath) > 1:
        gpts = [world_to_screen(x, -y) for x, y in globalpath]
        pygame.draw.lines(surface, (220, 50, 50), False, gpts, 2)

    # Checkpoints (purple dots + collection-radius outline)
    if checkpoints:
        for cx, cy in checkpoints:
            sc = world_to_screen(cx, -cy)
            pygame.draw.circle(surface, (160, 0, 200), sc, 5)
            pygame.draw.circle(surface, (160, 0, 200), sc, CHECKPOINT_RADIUS_PX, 1)

    # Origin dot
    pygame.draw.circle(surface, (0, 255, 0), origin, 5)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    road_polys, drive_polys = load_road_polygons(XODR_PATH)
    centerlines, junction_pts = load_road_topology(XODR_PATH)
    trail, checkpoints, globalpath = load_all_from_bag(BAG_PATH)
    if not trail:
        print(f"No odometry data found on topic {TOPIC}")
        return

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("Odometry 2D Plot")
    font = pygame.font.SysFont("monospace", 14)

    map_surface = pygame.Surface((WINDOW_SIZE, WINDOW_SIZE))
    draw_map(map_surface, road_polys, drive_polys, centerlines, junction_pts,
             globalpath=globalpath, checkpoints=checkpoints)

    idx = 0
    playing = True
    speed = 1

    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    playing = not playing
                elif event.key == pygame.K_RIGHT:
                    speed = min(speed * 2, 64)
                elif event.key == pygame.K_LEFT:
                    speed = max(speed // 2, 1)
                elif event.key == pygame.K_r:
                    idx = 0

        if playing and idx < len(trail):
            idx = min(idx + speed, len(trail))

        screen.blit(map_surface, (0, 0))

        # Trail
        visible = trail[:idx]
        if len(visible) > 1:
            screen_pts = [world_to_screen(x, y) for x, y in visible]
            pygame.draw.lines(screen, (0, 200, 0), False, screen_pts, 2)

        # Current position
        if visible:
            cx, cy = visible[-1]
            sx, sy = world_to_screen(cx, cy)
            pygame.draw.circle(screen, (255, 50, 50), (sx, sy), 2)
            label = font.render(f"x:{cx:.1f}  y:{cy:.1f}", True, (255, 255, 255))
            screen.blit(label, (sx - 200, sy - 10))

        info = font.render(
            f"{idx}/{len(trail)}  speed:{speed}x  SPACE:pause  R:reset  LEFT/RIGHT:speed  ESC:quit",
            True, (150, 150, 150))
        screen.blit(info, (10, 10))

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


if __name__ == '__main__':
    main()
