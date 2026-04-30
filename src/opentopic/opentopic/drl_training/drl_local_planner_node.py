"""
drl_local_planner_node — DRL local controller for the live ROS 2 / CARLA stack.

Fits into the existing launch setup:
  ros2 launch carla_ros_bridge carla_ros_bridge_with_example_ego_vehicle.launch.py ...
  ros2 launch opentopic opentopic.launch.py   (starts this node AND opentopic_node)

Role in the HMP-DRL architecture:
  opentopic_node   — global path (Hybrid A*) — published for visualisation / reference
  drl_local_planner — local control (PPO policy) — outputs CarlaEgoVehicleControl

The DRL node plans its own GlobalRoutePlanner route internally (matching the training
configuration exactly, i.e. 10 m checkpoint spacing).  It does NOT consume opentopic's
trajectory_cmd because the Hybrid A* step size (≈1.5 m) would put checkpoint distances
far outside the training distribution.

State is read via the CARLA Python-API client so that coordinate frames, velocity
components and angular rates are identical to what the policy saw during training.
A horizontal LiDAR sensor is attached to the existing ego vehicle actor by this node;
the bridge does not know about it and is unaffected.

Control is published on /carla/<role>/vehicle_control_cmd — the bridge reads this topic
and forwards it to the simulator on every world.tick().
"""

import math
import pickle
import sys
import threading
import weakref
from pathlib import Path as FilePath
from typing import List, Optional, Tuple

import carla
import numpy as np

import rclpy
from rclpy.node import Node
from carla_msgs.msg import CarlaEgoVehicleControl
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path
from rclpy.qos import DurabilityPolicy, QoSProfile

from .carla_env import _subsample_route


class DRLLocalPlannerNode(Node):

    def __init__(self) -> None:
        super().__init__("drl_local_planner")

        # ------------------------------------------------------------------
        # Parameters  (values come from opentopic.yaml)
        # ------------------------------------------------------------------
        self.declare_parameter("role_name",                "ego_vehicle")
        self.declare_parameter("model_path",               "")
        self.declare_parameter("vecnorm_path",             "")
        # Shared with opentopic_node — both planners navigate to the same goal
        self.declare_parameter("goal_x",                   50.0)
        self.declare_parameter("goal_y",                    0.0)
        self.declare_parameter("carla_host",               "localhost")
        self.declare_parameter("carla_port",               2000)
        self.declare_parameter("carla_timeout",            20.0)
        self.declare_parameter("carla_pythonapi_path",
                               "/home/fibo3/carla/PythonAPI/carla")
        # Sensor / route — must match training config exactly
        self.declare_parameter("n_lidar_rays",             36)
        self.declare_parameter("lidar_range",              30.0)
        self.declare_parameter("lidar_rotation_frequency", 10.0)
        self.declare_parameter("lidar_points_per_second",  720)
        self.declare_parameter("lidar_z_offset",           1.8)
        self.declare_parameter("n_checkpoints",            2)
        self.declare_parameter("checkpoint_spacing",       10.0)
        self.declare_parameter("checkpoint_radius",        4.0)
        self.declare_parameter("grp_sampling_resolution",  2.0)
        # Step period — set equal to fixed_delta_seconds in synchronous mode
        self.declare_parameter("step_period",              0.1)
        # Static obstacles spawned along the route for testing
        self.declare_parameter("n_obstacles",              0)
        self.declare_parameter("obstacle_filter",          "static.prop.trafficcone01")
        self.declare_parameter("obstacle_lateral_offset",  1.5)

        role         = self.get_parameter("role_name").value
        model_path   = self.get_parameter("model_path").value
        vecnorm_path = self.get_parameter("vecnorm_path").value

        self._role_name          = role
        self._n_lidar_rays       = int(self.get_parameter("n_lidar_rays").value)
        self._lidar_range        = float(self.get_parameter("lidar_range").value)
        self._n_checkpoints      = int(self.get_parameter("n_checkpoints").value)
        self._checkpoint_spacing = float(self.get_parameter("checkpoint_spacing").value)
        self._checkpoint_radius  = float(self.get_parameter("checkpoint_radius").value)
        self._goal_x             = float(self.get_parameter("goal_x").value)
        self._goal_y             = float(self.get_parameter("goal_y").value)

        # ------------------------------------------------------------------
        # Shared sensor state
        # ------------------------------------------------------------------
        self._lidar_lock   = threading.Lock()
        self._latest_lidar = np.full(
            self._n_lidar_rays, self._lidar_range, dtype=np.float32)

        self._global_route:   List[Tuple[float, float, float]] = []
        self._checkpoint_idx  = 0
        self._goal_loc:       Optional[Tuple[float, float, float]] = None
        self._route_ready     = False
        self._goal_reached    = False

        # ------------------------------------------------------------------
        # CARLA connection
        # ------------------------------------------------------------------
        self._inject_api_path()
        self._connect_carla()

        self._ego_vehicle: Optional[carla.Actor] = self._find_ego_vehicle()
        if self._ego_vehicle is None:
            self.get_logger().error(
                f"No vehicle with role_name='{role}' in CARLA. "
                "Start carla_spawn_objects before this node.")
            raise RuntimeError("Ego vehicle not found")

        self._lidar_sensor: Optional[carla.Actor] = None
        self._obstacle_actors: List[carla.Actor] = []

        # ------------------------------------------------------------------
        # ROS output
        # ------------------------------------------------------------------
        self._ctrl_pub = self.create_publisher(
            CarlaEgoVehicleControl,
            f"/carla/{role}/vehicle_control_cmd",
            1,
        )
        _latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._checkpoint_pub  = self.create_publisher(PointStamped, "/checkpoints", 1)
        self._global_path_pub = self.create_publisher(Path, "/globalpath", _latch)

        self._setup_lidar()
        self._plan_route()
        self._spawn_obstacles()

        # ------------------------------------------------------------------
        # Policy
        # ------------------------------------------------------------------
        (self._model,
         self._obs_mean,
         self._obs_var,
         self._clip_obs) = self._load_policy(model_path, vecnorm_path)

        period = float(self.get_parameter("step_period").value)
        self.create_timer(period, self._inference_cb)

        self.get_logger().info(
            f"DRL local planner ready | "
            f"goal ({self._goal_x:.1f}, {self._goal_y:.1f}) | "
            f"{len(self._global_route)} checkpoints | "
            f"{1/period:.0f} Hz")

    # ------------------------------------------------------------------
    # CARLA helpers
    # ------------------------------------------------------------------

    def _inject_api_path(self) -> None:
        path = self.get_parameter("carla_pythonapi_path").value
        if path and path not in sys.path:
            sys.path.insert(0, path)

    def _connect_carla(self) -> None:
        host    = self.get_parameter("carla_host").value
        port    = int(self.get_parameter("carla_port").value)
        timeout = float(self.get_parameter("carla_timeout").value)
        self._client    = carla.Client(host, port)
        self._client.set_timeout(timeout)
        self._world     = self._client.get_world()
        self._carla_map = self._world.get_map()
        self.get_logger().info(f"Connected to CARLA {host}:{port}")

    def _find_ego_vehicle(self) -> Optional[carla.Actor]:
        for actor in self._world.get_actors():
            if (actor.type_id.startswith("vehicle.") and
                    actor.attributes.get("role_name") == self._role_name):
                return actor
        return None

    def _setup_lidar(self) -> None:
        bp = self._world.get_blueprint_library().find("sensor.lidar.ray_cast")
        bp.set_attribute("channels",           "1")
        bp.set_attribute("range",              str(self._lidar_range))
        bp.set_attribute("rotation_frequency",
                         str(self.get_parameter("lidar_rotation_frequency").value))
        bp.set_attribute("points_per_second",
                         str(int(self.get_parameter("lidar_points_per_second").value)))
        bp.set_attribute("upper_fov",            "0")
        bp.set_attribute("lower_fov",            "0")
        bp.set_attribute("dropoff_general_rate", "0.0")
        bp.set_attribute("noise_stddev",         "0.0")
        bp.set_attribute("sensor_tick",          "0.0")

        z = float(self.get_parameter("lidar_z_offset").value)
        self._lidar_sensor = self._world.spawn_actor(
            bp, carla.Transform(carla.Location(z=z)),
            attach_to=self._ego_vehicle)

        weak_self = weakref.ref(self)
        self._lidar_sensor.listen(
            lambda data: DRLLocalPlannerNode._on_lidar(weak_self, data))

    # ------------------------------------------------------------------
    # LiDAR callback  (CARLA sensor thread)
    # ------------------------------------------------------------------

    @staticmethod
    def _on_lidar(weak_self, data: carla.LidarMeasurement) -> None:
        self = weak_self()
        if self is None:
            return
        raw = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)
        if raw.shape[0] == 0:
            return
        x, y     = raw[:, 0], raw[:, 1]
        dists    = np.hypot(x, y)
        angles   = np.arctan2(y, x)
        n        = self._n_lidar_rays
        ray_bins = (
            np.floor((angles + math.pi) / (2 * math.pi) * n).astype(int) % n
        )
        scan = np.full(n, self._lidar_range, dtype=np.float32)
        np.minimum.at(scan, ray_bins, dists)
        with self._lidar_lock:
            self._latest_lidar = scan

    # ------------------------------------------------------------------
    # Route planning
    # ------------------------------------------------------------------

    def _plan_route(self) -> None:
        start = self._ego_vehicle.get_transform().location
        goal  = carla.Location(x=self._goal_x, y=self._goal_y, z=0.0)
        res   = float(self.get_parameter("grp_sampling_resolution").value)

        try:
            from agents.navigation.global_route_planner import GlobalRoutePlanner
            grp   = GlobalRoutePlanner(self._carla_map, res)
            route = grp.trace_route(start, goal)
            locs  = [wp.transform.location for wp, _ in route]
        except Exception as exc:
            self.get_logger().warn(
                f"GlobalRoutePlanner failed ({exc}), straight-line fallback.")
            locs = self._straight_line(start, goal, res)

        checkpoints = _subsample_route(locs, self._checkpoint_spacing)
        self._global_route   = [(c.x, c.y, c.z) for c in checkpoints]
        self._goal_loc       = (self._goal_x, self._goal_y, 0.0)
        self._checkpoint_idx = 0
        self._route_ready    = True
        self._publish_global_path(locs)
        self._publish_current_checkpoint()
        self.get_logger().info(
            f"Route: {len(self._global_route)} checkpoints "
            f"→ ({self._goal_x:.1f}, {self._goal_y:.1f})")

    def _straight_line(self,
                       start: carla.Location,
                       goal:  carla.Location,
                       res:   float) -> List[carla.Location]:
        total = start.distance(goal)
        n     = max(2, int(total / res))
        return [
            carla.Location(
                x=start.x + i / n * (goal.x - start.x),
                y=start.y + i / n * (goal.y - start.y),
                z=start.z + i / n * (goal.z - start.z),
            )
            for i in range(n + 1)
        ]

    # ------------------------------------------------------------------
    # Policy loading
    # ------------------------------------------------------------------

    def _load_policy(self, model_path: str, vecnorm_path: str):
        from stable_baselines3 import PPO
        model_path = self._resolve_workspace_path(model_path)
        vecnorm_path = self._resolve_workspace_path(vecnorm_path)

        if not model_path:
            raise ValueError(
                "model_path is empty — set it in opentopic.yaml under drl_local_planner")
        if not vecnorm_path:
            raise ValueError(
                "vecnorm_path is empty — set it in opentopic.yaml under drl_local_planner")

        model = PPO.load(model_path)
        self.get_logger().info(f"Policy loaded: {model_path}.zip")

        with open(vecnorm_path, "rb") as f:
            vn = pickle.load(f)
        obs_mean = vn.obs_rms.mean.copy().astype(np.float32)
        obs_var  = vn.obs_rms.var.copy().astype(np.float32)
        clip_obs = float(vn.clip_obs)
        self.get_logger().info(f"VecNormalize stats: {vecnorm_path}")

        return model, obs_mean, obs_var, clip_obs

    def _resolve_workspace_path(self, path: str) -> str:
        if not path:
            return path

        candidate = FilePath(path)
        if candidate.is_absolute() and candidate.exists():
            return str(candidate)

        if candidate.exists():
            return str(candidate.resolve())

        module_path = FilePath(__file__).resolve()
        for parent in module_path.parents:
            candidate = parent / path
            if candidate.exists():
                return str(candidate)

        return str(module_path.parents[-1] / path)

    # ------------------------------------------------------------------
    # Observation  (identical to CarlaEnv._get_obs)
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        t    = self._ego_vehicle.get_transform()
        v    = self._ego_vehicle.get_velocity()
        av   = self._ego_vehicle.get_angular_velocity()
        ctrl = self._ego_vehicle.get_control()

        ego_loc = t.location
        yaw_rad = math.radians(t.rotation.yaw)
        vx, vy  = float(v.x), float(v.y)
        speed   = math.hypot(vx, vy)
        omega_z = float(av.z)

        gx, gy, _ = self._goal_loc
        dg            = math.hypot(gx - ego_loc.x, gy - ego_loc.y)
        goal_bearing  = math.atan2(gy - ego_loc.y, gx - ego_loc.x)
        angle_to_goal = (goal_bearing - yaw_rad + math.pi) % (2 * math.pi) - math.pi

        robot_state = np.array(
            [dg, angle_to_goal, vx, vy, speed, omega_z, ctrl.steer],
            dtype=np.float32,
        )
        checkpoint_feats = self._checkpoint_features(ego_loc, yaw_rad)

        with self._lidar_lock:
            lidar_norm = (self._latest_lidar / self._lidar_range).copy()

        return np.concatenate([robot_state, checkpoint_feats, lidar_norm])

    def _checkpoint_features(self,
                              ego_loc: carla.Location,
                              ego_yaw: float) -> np.ndarray:
        K     = self._n_checkpoints
        feats = np.zeros(K * 4, dtype=np.float32)
        cos_y = math.cos(ego_yaw)
        sin_y = math.sin(ego_yaw)

        for k in range(K):
            idx = self._checkpoint_idx + k
            if idx >= len(self._global_route):
                continue
            cx, cy, _ = self._global_route[idx]
            dx_w = cx - ego_loc.x
            dy_w = cy - ego_loc.y

            dx_local   =  cos_y * dx_w + sin_y * dy_w
            dy_local   = -sin_y * dx_w + cos_y * dy_w
            dist       = math.hypot(dx_w, dy_w)
            angle_diff = math.atan2(dy_w, dx_w)
            angle_diff = (angle_diff - ego_yaw + math.pi) % (2 * math.pi) - math.pi

            feats[k * 4 + 0] = dist
            feats[k * 4 + 1] = angle_diff
            feats[k * 4 + 2] = dx_local
            feats[k * 4 + 3] = dy_local

        return feats

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        normed = (obs - self._obs_mean) / np.sqrt(self._obs_var + 1e-8)
        return np.clip(normed, -self._clip_obs, self._clip_obs).astype(np.float32)

    # ------------------------------------------------------------------
    # Checkpoint advancement
    # ------------------------------------------------------------------

    def _advance_checkpoints(self, ego_loc: carla.Location) -> None:
        while self._checkpoint_idx < len(self._global_route):
            cx, cy, _ = self._global_route[self._checkpoint_idx]
            if math.hypot(cx - ego_loc.x, cy - ego_loc.y) < self._checkpoint_radius:
                self._checkpoint_idx += 1
                self.get_logger().info(
                    f"Checkpoint {self._checkpoint_idx}/{len(self._global_route)}")
            else:
                break

    def _publish_current_checkpoint(self) -> None:
        if not self._route_ready or self._goal_loc is None:
            return
        if self._checkpoint_idx < len(self._global_route):
            cx, cy, cz = self._global_route[self._checkpoint_idx]
        else:
            cx, cy, cz = self._goal_loc
        msg = PointStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.point.x = float(cx)
        msg.point.y = float(cy)
        msg.point.z = float(cz)
        self._checkpoint_pub.publish(msg)

    def _publish_global_path(self, route_locs: List[carla.Location]) -> None:
        msg = Path()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()

        for loc in route_locs:
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.header.stamp = msg.header.stamp
            pose.pose.position.x = float(loc.x)
            pose.pose.position.y = float(loc.y)
            pose.pose.position.z = float(loc.z)
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)

        self._global_path_pub.publish(msg)

    # ------------------------------------------------------------------
    # Inference timer
    # ------------------------------------------------------------------

    def _inference_cb(self) -> None:
        if not self._route_ready:
            return

        if self._goal_reached:
            self._publish_stop()
            return

        try:
            obs       = self._get_obs()
            obs_norm  = self._normalize_obs(obs)[None]       # (1, obs_dim)
            action, _ = self._model.predict(obs_norm, deterministic=True)
            action    = action[0]                            # (2,)
        except Exception as exc:
            self.get_logger().error(f"Inference error: {exc}", throttle_duration_sec=2.0)
            return

        tb    = float(np.clip(action[0], -1.0, 1.0))
        steer = float(np.clip(action[1], -1.0, 1.0))

        msg = CarlaEgoVehicleControl()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.throttle     = float(np.clip( tb, 0.0, 1.0)) if tb >= 0.0 else 0.0
        msg.brake        = float(np.clip(-tb, 0.0, 1.0)) if tb <  0.0 else 0.0
        msg.steer        = steer
        msg.hand_brake   = False
        msg.reverse      = False
        self._ctrl_pub.publish(msg)

        ego_loc = self._ego_vehicle.get_transform().location
        self._advance_checkpoints(ego_loc)
        self._publish_current_checkpoint()

        gx, gy, _ = self._goal_loc
        if math.hypot(gx - ego_loc.x, gy - ego_loc.y) < self._checkpoint_radius:
            self._goal_reached = True
            self.get_logger().info(
                f"Goal reached at ({ego_loc.x:.1f}, {ego_loc.y:.1f})!")
            self._publish_stop()

    def _publish_stop(self) -> None:
        msg = CarlaEgoVehicleControl()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.throttle   = 0.0
        msg.brake      = 1.0
        msg.steer      = 0.0
        msg.hand_brake = False
        msg.reverse    = False
        self._ctrl_pub.publish(msg)

    # ------------------------------------------------------------------
    # Static obstacle spawning
    # ------------------------------------------------------------------

    def _spawn_obstacles(self) -> None:
        n = int(self.get_parameter("n_obstacles").value)
        if n == 0 or len(self._global_route) < 3:
            return

        filt    = self.get_parameter("obstacle_filter").value
        lat_off = float(self.get_parameter("obstacle_lateral_offset").value)
        bp_lib  = self._world.get_blueprint_library()

        # Accept wildcard filter (e.g. "static.prop.trafficcone*")
        bps = bp_lib.filter(filt)
        if not bps:
            self.get_logger().warn(f"No blueprints found for filter '{filt}'")
            return

        # Eligible positions: skip the first 3 and last checkpoint so the car
        # has room to start and the goal area stays clear.
        eligible = self._global_route[3:-1]
        if not eligible:
            return

        rng      = np.random.default_rng(0)
        indices  = rng.choice(len(eligible),
                              size=min(n, len(eligible)),
                              replace=False)
        spawned  = 0

        for idx in indices:
            cx, cy, cz = eligible[idx]

            # Road-forward direction from adjacent checkpoint
            nxt_idx = min(idx + 1, len(eligible) - 1)
            nx, ny, _ = eligible[nxt_idx]
            dx, dy    = nx - cx, ny - cy
            norm      = math.hypot(dx, dy) + 1e-8

            # Perpendicular unit vector, random side
            side   = float(rng.choice([-1, 1]))
            px     = -dy / norm * lat_off * side
            py     =  dx / norm * lat_off * side

            loc = carla.Location(x=cx + px, y=cy + py, z=cz + 0.05)

            # Snap z to road surface
            wp = self._carla_map.get_waypoint(loc, project_to_road=False)
            if wp is not None:
                loc.z = wp.transform.location.z + 0.05

            bp      = rng.choice(bps)
            yaw     = float(rng.uniform(0, 360))
            actor   = self._world.try_spawn_actor(
                bp, carla.Transform(loc, carla.Rotation(yaw=yaw)))
            if actor is not None:
                self._obstacle_actors.append(actor)
                spawned += 1

        self.get_logger().info(
            f"Spawned {spawned}/{n} obstacles ({filt}) along route")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def destroy_node(self) -> None:
        if self._lidar_sensor is not None:
            try:
                if self._lidar_sensor.is_listening:
                    self._lidar_sensor.stop()
                self._lidar_sensor.destroy()
            except Exception:
                pass
            self._lidar_sensor = None
        for obs in self._obstacle_actors:
            try:
                obs.destroy()
            except Exception:
                pass
        self._obstacle_actors.clear()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DRLLocalPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
