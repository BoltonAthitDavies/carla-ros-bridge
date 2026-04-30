"""
CARLA gymnasium environment for Ackermann-steered vehicle DRL training.

Observation (51-dim):
  [dg, angle_to_goal, vx, vy, speed, omega_z, steer_prev]    (7)  robot state
  [dist_k, angle_k, dx_local_k, dy_local_k] * K              (K*4) checkpoints
  [lidar_0, ..., lidar_N-1]                                   (N)  normalised distances

Action (2-dim continuous [-1, 1]):
  [0] throttle_brake  — positive → throttle, negative → brake
  [1] steer           — positive → right, negative → left

Parallelism:
  Each subprocess worker connects to the same CARLA server independently.
  Workers get disjoint subsets of spawn points (round-robin) so vehicles
  start in different areas of the map.
"""

import math
import sys
import threading
import time
import weakref
from typing import List, Optional, Tuple

import carla
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

from .config import DRLConfig


# ---------------------------------------------------------------------------
# Module-level route helper
# ---------------------------------------------------------------------------

def _subsample_route(locs: List[carla.Location],
                     spacing: float) -> List[carla.Location]:
    """Return a list of locations sampled every `spacing` metres along locs."""
    if not locs:
        return []
    checkpoints = [locs[0]]
    acc = 0.0
    for i in range(1, len(locs)):
        d = locs[i - 1].distance(locs[i])
        acc += d
        if acc >= spacing:
            checkpoints.append(locs[i])
            acc = 0.0
    if locs[-1] != checkpoints[-1]:
        checkpoints.append(locs[-1])
    return checkpoints


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class CarlaEnv(gym.Env):
    """
    Single-agent CARLA env.  One instance per parallel worker.
    Static obstacles only — no other vehicles or walkers are spawned.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: DRLConfig, worker_id: int = 0) -> None:
        super().__init__()
        self._cfg = config
        self._worker_id = worker_id
        self._rng = np.random.default_rng(worker_id)

        # Ensure agents.navigation is importable
        self._inject_agents_path()

        # Spaces
        obs_dim = (7
                   + config.n_checkpoints * 4
                   + config.n_lidar_rays)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim,), dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # CARLA handles — all None until reset()
        self._client: Optional[carla.Client] = None
        self._world: Optional[carla.World] = None
        self._carla_map: Optional[carla.Map] = None
        self._vehicle: Optional[carla.Actor] = None
        self._lidar_sensor: Optional[carla.Actor] = None
        self._collision_sensor: Optional[carla.Actor] = None

        # Thread-safe sensor state
        self._lidar_lock = threading.Lock()
        self._latest_lidar = np.full(
            config.n_lidar_rays, config.lidar_range, dtype=np.float32)
        self._collision_flag = threading.Event()

        # Route / episode state
        self._global_route: List[carla.Location] = []
        self._checkpoint_idx: int = 0
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._step_count: int = 0
        self._goal_loc: Optional[carla.Location] = None

        # Spawn points allocated to this worker
        self._spawn_points: List[carla.Transform] = []

        self._connect()
        self._build_spawn_subset()

    # ------------------------------------------------------------------
    # CARLA initialisation
    # ------------------------------------------------------------------

    def _inject_agents_path(self) -> None:
        path = self._cfg.carla_pythonapi_path
        if path and path not in sys.path:
            sys.path.insert(0, path)

    def _connect(self) -> None:
        self._client = carla.Client(self._cfg.carla_host, self._cfg.carla_port)
        self._client.set_timeout(self._cfg.carla_timeout)
        self._world = self._client.get_world()
        self._carla_map = self._world.get_map()

        # Bird-eye spectator — only worker 0 sets it (others would fight over it)
        if self._worker_id == 0:
            spectator = self._world.get_spectator()
            spectator.set_transform(carla.Transform(
                carla.Location(x=100.0, y=0.0, z=5.0),
                carla.Rotation(pitch=-45.0, yaw=90.0),
            ))


    def _build_spawn_subset(self) -> None:
        all_pts = self._carla_map.get_spawn_points()
        # Round-robin partition: worker i gets indices i, i+n, i+2n, …
        subset = all_pts[self._worker_id::self._cfg.n_envs]
        if not subset:
            # Fallback: all points (shouldn't happen unless map < n_envs points)
            subset = all_pts
        self._spawn_points = subset

    # ------------------------------------------------------------------
    # Actor lifecycle
    # ------------------------------------------------------------------

    def _spawn_vehicle(self) -> bool:
        bp_lib = self._world.get_blueprint_library()
        bp = bp_lib.find(self._cfg.vehicle_filter)
        bp.set_attribute(
            "role_name",
            f"{self._cfg.vehicle_role_name}_{self._worker_id}",
        )
        indices = list(range(len(self._spawn_points)))
        self._rng.shuffle(indices)
        for idx in indices:
            actor = self._world.try_spawn_actor(bp, self._spawn_points[idx])
            if actor is not None:
                self._vehicle = actor
                return True
        return False

    def _setup_lidar(self) -> None:
        cfg = self._cfg
        bp = self._world.get_blueprint_library().find("sensor.lidar.ray_cast")
        bp.set_attribute("channels", "1")
        bp.set_attribute("range", str(cfg.lidar_range))
        bp.set_attribute("rotation_frequency", str(cfg.lidar_rotation_frequency))
        bp.set_attribute("points_per_second", str(cfg.lidar_points_per_second))
        bp.set_attribute("upper_fov", "0")
        bp.set_attribute("lower_fov", "0")
        bp.set_attribute("dropoff_general_rate", str(cfg.lidar_dropoff_rate))
        bp.set_attribute("noise_stddev", str(cfg.lidar_noise_stddev))
        bp.set_attribute("sensor_tick", "0.0")

        transform = carla.Transform(carla.Location(z=cfg.lidar_z_offset))
        self._lidar_sensor = self._world.spawn_actor(
            bp, transform, attach_to=self._vehicle)

        weak_self = weakref.ref(self)
        self._lidar_sensor.listen(
            lambda data: CarlaEnv._on_lidar(weak_self, data))

    def _setup_collision_sensor(self) -> None:
        bp = self._world.get_blueprint_library().find("sensor.other.collision")
        self._collision_sensor = self._world.spawn_actor(
            bp, carla.Transform(), attach_to=self._vehicle)

        weak_self = weakref.ref(self)
        self._collision_sensor.listen(
            lambda event: CarlaEnv._on_collision(weak_self, event))

    # ------------------------------------------------------------------
    # Sensor callbacks  (called from CARLA's C++ thread)
    # ------------------------------------------------------------------

    @staticmethod
    def _on_lidar(weak_self, data: carla.LidarMeasurement) -> None:
        self = weak_self()
        if self is None:
            return
        cfg = self._cfg
        # raw_data: float32 array, layout [x, y, z, intensity] per point
        raw = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)
        if raw.shape[0] == 0:
            return  # no returns this tick — keep previous scan

        x, y = raw[:, 0], raw[:, 1]
        dists = np.hypot(x, y)
        angles = np.arctan2(y, x)  # [-pi, pi]; x=forward, y=left in sensor frame

        n = cfg.n_lidar_rays
        # Map angle to ray index (ray 0 = front, counter-clockwise)
        ray_bins = (
            np.floor((angles + math.pi) / (2 * math.pi) * n).astype(int) % n
        )
        scan = np.full(n, cfg.lidar_range, dtype=np.float32)
        np.minimum.at(scan, ray_bins, dists)

        with self._lidar_lock:
            self._latest_lidar = scan

    @staticmethod
    def _on_collision(weak_self, event: carla.CollisionEvent) -> None:
        self = weak_self()
        if self is None:
            return
        imp = event.normal_impulse
        magnitude = math.sqrt(imp.x ** 2 + imp.y ** 2 + imp.z ** 2)
        if magnitude > self._cfg.collision_impulse_threshold:
            self._collision_flag.set()

    # ------------------------------------------------------------------
    # Global route planning
    # ------------------------------------------------------------------

    def _plan_route(self,
                    start: carla.Location,
                    goal: carla.Location) -> List[carla.Location]:
        try:
            from agents.navigation.global_route_planner import GlobalRoutePlanner
            grp = GlobalRoutePlanner(
                self._carla_map, self._cfg.grp_sampling_resolution)
            route = grp.trace_route(start, goal)
            locs = [wp.transform.location for wp, _ in route]
        except Exception as exc:
            print(
                f"[CarlaEnv w={self._worker_id}] GlobalRoutePlanner failed "
                f"({exc}), using straight-line fallback."
            )
            locs = self._straight_line_fallback(start, goal)

        return _subsample_route(locs, self._cfg.checkpoint_spacing)

    def _straight_line_fallback(self,
                                start: carla.Location,
                                goal: carla.Location) -> List[carla.Location]:
        total = start.distance(goal)
        n = max(2, int(total / self._cfg.grp_sampling_resolution))
        return [
            carla.Location(
                x=start.x + i / n * (goal.x - start.x),
                y=start.y + i / n * (goal.y - start.y),
                z=start.z + i / n * (goal.z - start.z),
            )
            for i in range(n + 1)
        ]

    def _pick_goal(self, start: carla.Location) -> carla.Location:
        candidates = [
            sp.location for sp in self._spawn_points
            if sp.location.distance(start) >= self._cfg.min_start_goal_dist
        ]
        if not candidates:
            candidates = [sp.location for sp in self._spawn_points]
        idx = int(self._rng.integers(len(candidates)))
        return candidates[idx]

    # ------------------------------------------------------------------
    # Observation helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        t = self._vehicle.get_transform()
        v = self._vehicle.get_velocity()
        av = self._vehicle.get_angular_velocity()
        ctrl = self._vehicle.get_control()

        ego_loc = t.location
        yaw_rad = math.radians(t.rotation.yaw)
        vx, vy = float(v.x), float(v.y)
        speed = math.hypot(vx, vy)
        omega_z = float(av.z)  # yaw rate [rad/s]

        # Distance and bearing to final goal
        dg = ego_loc.distance(self._goal_loc)
        goal_bearing = math.atan2(
            self._goal_loc.y - ego_loc.y,
            self._goal_loc.x - ego_loc.x,
        )
        angle_to_goal = (goal_bearing - yaw_rad + math.pi) % (2 * math.pi) - math.pi

        robot_state = np.array(
            [dg, angle_to_goal, vx, vy, speed, omega_z, ctrl.steer],
            dtype=np.float32,
        )

        checkpoint_feats = self._checkpoint_features(ego_loc, yaw_rad)

        with self._lidar_lock:
            lidar_norm = (self._latest_lidar / self._cfg.lidar_range).copy()

        return np.concatenate([robot_state, checkpoint_feats, lidar_norm])

    def _checkpoint_features(self,
                              ego_loc: carla.Location,
                              ego_yaw: float) -> np.ndarray:
        K = self._cfg.n_checkpoints
        feats = np.zeros(K * 4, dtype=np.float32)
        cos_yaw = math.cos(ego_yaw)
        sin_yaw = math.sin(ego_yaw)

        for k in range(K):
            idx = self._checkpoint_idx + k
            if idx >= len(self._global_route):
                # Past the end of route — leave as zeros (zero dist = goal)
                continue
            cp = self._global_route[idx]
            dx_w = cp.x - ego_loc.x
            dy_w = cp.y - ego_loc.y

            # Rotate world offset to ego-local frame (x=forward, y=left)
            dx_local = cos_yaw * dx_w + sin_yaw * dy_w
            dy_local = -sin_yaw * dx_w + cos_yaw * dy_w

            dist = math.hypot(dx_w, dy_w)
            angle_diff = math.atan2(dy_w, dx_w)
            angle_diff = (angle_diff - ego_yaw + math.pi) % (2 * math.pi) - math.pi

            feats[k * 4 + 0] = dist
            feats[k * 4 + 1] = angle_diff
            feats[k * 4 + 2] = dx_local
            feats[k * 4 + 3] = dy_local

        return feats

    # ------------------------------------------------------------------
    # Reward helpers
    # ------------------------------------------------------------------

    def _advance_checkpoints(self, ego_loc: carla.Location) -> float:
        reward = 0.0
        while self._checkpoint_idx < len(self._global_route):
            cp = self._global_route[self._checkpoint_idx]
            if ego_loc.distance(cp) < self._cfg.checkpoint_radius:
                reward += self._cfg.reward_per_checkpoint
                self._checkpoint_idx += 1
            else:
                break
        return reward

    def _discomfort_reward(self) -> float:
        with self._lidar_lock:
            min_dist = float(np.min(self._latest_lidar))
        reward = 0.0
        d_disc = self._cfg.obstacle_discomfort_dist
        if 0.0 < min_dist < d_disc:
            reward += (min_dist - d_disc) * abs(self._cfg.obstacle_discomfort_k) * self._cfg.sim_step_time
        return reward

    def _jerk_penalty(self, action: np.ndarray) -> float:
        steer_mag = abs(float(action[1]))
        d_throttle = abs(float(action[0]) - float(self._prev_action[0]))
        return self._cfg.jerk_penalty_k * (steer_mag + d_throttle)

    # ------------------------------------------------------------------
    # Gym interface
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        if hasattr(super(), "reset"):
            super().reset(seed=seed)

        self._cleanup_actors()
        self._collision_flag.clear()
        self._step_count = 0
        self._prev_action = np.zeros(2, dtype=np.float32)
        with self._lidar_lock:
            self._latest_lidar = np.full(
                self._cfg.n_lidar_rays, self._cfg.lidar_range, dtype=np.float32)

        # Spawn with retry
        for attempt in range(10):
            if self._spawn_vehicle():
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(
                f"Worker {self._worker_id}: could not spawn vehicle after 10 attempts")

        # Let vehicle settle before setting up sensors (avoids spurious collisions)
        for _ in range(4):
            self._world.wait_for_tick(seconds=5.0)

        # Plan route
        start_loc = self._vehicle.get_transform().location
        self._goal_loc = self._pick_goal(start_loc)
        self._global_route = self._plan_route(start_loc, self._goal_loc)
        self._checkpoint_idx = 0

        # Attach sensors
        self._setup_lidar()
        self._setup_collision_sensor()

        # Wait for first lidar scan to arrive (at least 2 full rotations worth of ticks)
        n_ticks = max(4, int(2.0 / (self._cfg.lidar_rotation_frequency
                                    * self._cfg.fixed_delta_seconds)))
        for _ in range(n_ticks):
            self._world.wait_for_tick(seconds=5.0)

        obs = self._get_obs()
        return obs, {}

    def step(self, action: np.ndarray):
        self._step_count += 1

        tb = float(np.clip(action[0], -1.0, 1.0))
        steer = float(np.clip(action[1], -1.0, 1.0))
        throttle = float(np.clip(tb, 0.0, 1.0)) if tb >= 0 else 0.0
        brake = float(np.clip(-tb, 0.0, 1.0)) if tb < 0 else 0.0

        ctrl = carla.VehicleControl()
        ctrl.throttle = throttle
        ctrl.brake = brake
        ctrl.steer = steer
        ctrl.hand_brake = False
        ctrl.reverse = False
        self._vehicle.apply_control(ctrl)

        # Block until the global ticker (train.py) advances the world by one step.
        # All workers wake on the same tick — no fighting over world.tick().
        self._world.wait_for_tick(seconds=self._cfg.fixed_delta_seconds * 20)

        # ---- Termination checks ----
        collision = self._collision_flag.is_set()
        ego_loc = self._vehicle.get_transform().location
        goal_reached = (self._checkpoint_idx >= len(self._global_route)
                        or ego_loc.distance(self._goal_loc) < self._cfg.checkpoint_radius)
        timeout = self._step_count >= self._cfg.max_episode_steps

        terminated = collision or goal_reached
        truncated = (not terminated) and timeout

        # ---- Reward ----
        r = self._cfg.reward_step_alive
        r += self._advance_checkpoints(ego_loc)
        r += self._discomfort_reward()
        r += self._jerk_penalty(action)

        if collision:
            r += self._cfg.reward_collision
        elif goal_reached:
            r += self._cfg.reward_goal_reached
        elif truncated:
            r += self._cfg.reward_timeout

        self._prev_action = action.copy()
        obs = self._get_obs()
        info = {
            "collision": collision,
            "goal_reached": goal_reached,
            "timeout": timeout,
            "checkpoints_hit": self._checkpoint_idx,
            "dist_to_goal": float(ego_loc.distance(self._goal_loc)),
        }
        return obs, float(r), terminated, truncated, info

    def close(self) -> None:
        self._cleanup_actors()

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _cleanup_actors(self) -> None:
        for sensor in (self._lidar_sensor, self._collision_sensor):
            if sensor is not None:
                try:
                    if sensor.is_listening:
                        sensor.stop()
                    sensor.destroy()
                except Exception:
                    pass
        self._lidar_sensor = None
        self._collision_sensor = None

        if self._vehicle is not None:
            try:
                self._vehicle.destroy()
            except Exception:
                pass
            self._vehicle = None

        self._collision_flag.clear()
