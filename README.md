# HMP-DRL: Hybrid Motion Planning with Deep Reinforcement Learning

Autonomous vehicle navigation in CARLA using a hierarchical two-layer architecture:

- **Global layer** — Hybrid A\* plans a kinematically feasible, road-constrained path from any spawn point to a fixed goal.
- **Local layer** — A PPO (Proximal Policy Optimization) neural network drives the vehicle in real time, using LiDAR and route information as input.

Built on **ROS 2 Humble** + **CARLA 0.9.x (Unreal Engine 4.26.2)** with the CARLA ROS Bridge.

---

## System Requirements

| Component | Version / Spec |
|-----------|---------------|
| OS | Ubuntu 22.04 LTS |
| ROS | ROS 2 Humble |
| CARLA | 0.9.x (UE4 4.26.2) |
| Python | 3.10 |
| CUDA | Optional (GPU accelerates training) |
| stable-baselines3 | ≥ 2.0 |
| gymnasium | ≥ 0.26 |
| pygame | ≥ 2.0 (visualiser only) |

```bash
pip install stable-baselines3[extra] gymnasium pygame
```

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                     CARLA Simulator (Town01)                      │
│   Physics engine: Unreal Engine 4.26.2 — synchronous mode        │
└───────────────────────────┬──────────────────────────────────────┘
                            │  Python API (TCP localhost:2000)
              ┌─────────────┴──────────────────────┐
              │         CARLA ROS Bridge            │
              │   tick owner in synchronous mode    │
              │   publishes sensor & state topics   │
              └──────┬──────────────────────┬───────┘
                     │ /odometry            │ vehicle_control_cmd
                     ▼                      ▲
        ┌────────────────────┐   ┌──────────────────────────┐
        │   opentopic_node   │   │  drl_local_planner_node  │
        │   (Global Planner) │   │   (Local Controller)     │
        │                    │   │                          │
        │   Hybrid A*        │   │   PPO Neural Network     │
        │   + OpenDRIVE      │   │   + LiDAR sensor         │
        │   road constraint  │   │   + GlobalRoutePlanner   │
        │                    │   │                          │
        │   → /trajectory_cmd│   │   → /checkpoints         │
        │     (visualisation)│   │   → /globalpath          │
        └────────────────────┘   └──────────────────────────┘
```

The two nodes launch together but are **independent controllers**.
- `opentopic_node` publishes a Hybrid A\* reference path for visualisation only — it does **not** actuate the vehicle.
- `drl_local_planner_node` is the **sole actuator**: it publishes `CarlaEgoVehicleControl` at 10 Hz.

---

## Global Planner — Hybrid A\*

### Algorithm

| Property | Value |
|----------|-------|
| State space | (x, y, θ) — continuous position, discretised for visited-node detection |
| Motion model | Bicycle (Ackermann steering) |
| Heuristic | Euclidean distance to goal (admissible → complete) |
| Road constraint | Optional — OpenDRIVE `.xodr` centreline grid, O(1) lookup |
| Grid cell | 1.0 m (configurable `xy_resolution`) |
| Step size | 1.5 m arc length per expansion |
| Steering samples | 5 discrete angles from −70° to +70° |

### Vehicle Model (Tesla Model 3)

```
wheelbase    = 2.875 m
max_steer    = 70.0°
min_radius   = wheelbase / tan(max_steer) ≈ 1.5 m
```

### Inputs / Outputs

| | Detail |
|--|--------|
| **Input** | Start pose from `/carla/ego_vehicle/odometry`; goal `(x, y)` from config |
| **Output** | `/carla/ego_vehicle/trajectory_cmd` (`geometry_msgs/Pose2D`) — one waypoint at a time at 10 Hz |
| **Road map** | `map/Town01.xodr` parsed at startup; centrelines sampled at 1 m intervals |

---

## DRL Local Planner — PPO

### Neural Network

| Property | Value |
|----------|-------|
| Algorithm | PPO (Proximal Policy Optimization) |
| Library | Stable Baselines3 |
| Policy | `MlpPolicy` — fully connected |
| Rollout steps | 2048 steps × N envs per update |
| Batch size | 256 |
| Update epochs | 10 per rollout |
| Discount γ | 0.99 |
| GAE λ | 0.95 |
| Clip range | 0.2 |
| Entropy coef | 0.005 |
| Learning rate | 3 × 10⁻⁴ |
| Obs normalisation | `VecNormalize` (running mean/var, clip ±10) |

### Observation Space — 51-dimensional vector (float32)

```
Index   Feature                         Notes
─────────────────────────────────────────────────────────────────
0       dist_to_goal                    [m], Euclidean to final goal
1       angle_to_goal                   [rad], in ego frame, range (−π, π]
2       vx                              [m/s], world-frame longitudinal velocity
3       vy                              [m/s], world-frame lateral velocity
4       speed                           [m/s], hypot(vx, vy)
5       omega_z                         [rad/s], yaw rate
6       steer_prev                      [-1, 1], previous steer command

── Checkpoint features (K=2 lookahead, 4 values each) ──────────
7       dist to checkpoint 0            [m]
8       angle to checkpoint 0           [rad], ego frame
9       dx_local to checkpoint 0        [m], ego-forward component
10      dy_local to checkpoint 0        [m], ego-left component
11      dist to checkpoint 1            [m]
12      angle to checkpoint 1           [rad]
13      dx_local to checkpoint 1        [m]
14      dy_local to checkpoint 1        [m]

── LiDAR (N=36 rays, 10° bins, horizontal plane) ───────────────
15–50   lidar[0] … lidar[35]            normalised 0–1 (0=obstacle, 1=free)
                                        ray 0 = forward, counter-clockwise
```

> Observation is normalised online by `VecNormalize` during training. At deployment the saved `obs_rms` stats are applied manually: `obs_norm = clip((obs − mean) / sqrt(var + ε), ±clip_obs)`.

### Action Space — 2-dimensional continuous \[−1, 1\]

| Index | Name | Meaning |
|-------|------|---------|
| 0 | throttle\_brake | > 0 → throttle; < 0 → brake |
| 1 | steer | > 0 → right; < 0 → left |

The action is decoded in `step()`:
```python
throttle = clip(tb,  0, 1)  if tb >= 0 else 0.0
brake    = clip(-tb, 0, 1)  if tb <  0 else 0.0
steer    = clip(action[1], -1, 1)
```

### Reward Function

| Component | Value | Trigger |
|-----------|-------|---------|
| Step alive | −0.05 | Every step (encourages speed) |
| Checkpoint collected | +10.0 | Within 4 m of next checkpoint |
| Goal reached | +200.0 | Within 4 m of final goal |
| Collision | −200.0 | Impulse > 10 N·s |
| Timeout | −50.0 | Step count ≥ 1000 |
| Obstacle discomfort | `(d − 2.0) × 1.0 × Δt` | Nearest LiDAR return < 2 m |
| Jerk penalty | `−0.1 × (|steer| + |Δthrottle|)` | Every step |

### Episode Lifecycle

```
reset()
  ├── destroy previous vehicle + sensors
  ├── spawn Tesla Model 3 at random spawn point (worker subset)
  ├── wait 4 ticks for physics settle
  ├── plan GlobalRoutePlanner route → subsample at 10 m → checkpoints[]
  ├── attach horizontal LiDAR + collision sensor
  └── wait ≥ 4 ticks for first LiDAR scan

step(action)  [called once per world.tick()]
  ├── apply_control(throttle, brake, steer)
  ├── world.wait_for_tick()          ← blocks until CarlaTickerThread fires
  ├── read ego state + LiDAR
  ├── compute reward
  ├── check termination: collision | goal_reached | timeout
  └── return (obs, reward, terminated, truncated, info)
```

---

## Sensors

### Horizontal LiDAR

| Parameter | Value |
|-----------|-------|
| Channels | 1 (single horizontal plane) |
| Range | 30 m |
| Rotation frequency | 10 Hz |
| Points per second | 720 |
| Upper / lower FoV | 0° / 0° (perfectly horizontal) |
| Mount height | 1.8 m above vehicle origin |
| Noise std | 0.0 (clean during training) |
| Dropoff rate | 0.0 |

The raw point cloud is projected into **36 angular bins** (10°/bin). Each bin stores the **minimum distance** of any return in that sector, normalised by `lidar_range`. Missing returns default to 1.0 (free space).

### Collision Sensor

Fires a callback when an impulse event magnitude exceeds `collision_impulse_threshold = 10 N·s`. Spawn-settle bumps (vehicle falling onto the road) are filtered out by this threshold.

---

## Training Infrastructure

### Synchronous Mode

CARLA synchronous mode advances physics **only when** `world.tick()` is called, giving reproducible fixed timesteps (`fixed_delta_seconds = 0.05 s → 20 Hz`).

```
Main process  ─── CarlaTickerThread ───► world.tick()  every 0.05 s
                                              │
                     ┌────────────┬──────────┴──────────┬────────────┐
                 Worker 0     Worker 1     ...       Worker N-1
               wait_for_tick  wait_for_tick        wait_for_tick
               (all wake simultaneously on the same tick)
```

**TickerGateCallback** (SB3 callback) pauses `world.tick()` during the gradient-update phase so CARLA physics freeze while the neural network trains — vehicles hold their last control and no state corruption enters the next rollout.

```
Rollout phase   ──► ticker RUNNING  ──► workers step environments
Update phase    ──► ticker PAUSED   ──► SB3 trains network
Rollout phase   ──► ticker RUNNING  ──► continue
```

### Parallel Environments

- `N` worker subprocesses share **one CARLA server** (no multi-server needed).
- Workers connect as independent CARLA clients; spawn points are partitioned round-robin so vehicles start in different map areas.
- `SubprocVecEnv` uses `start_method='spawn'` (required for CARLA's C++ extension with background sensor threads).

### VecNormalize

Running observation statistics are maintained by `VecNormalize(norm_obs=True, norm_reward=False, clip_obs=10.0)`. After training the stats are saved as `<name>_vecnorm.pkl` alongside the model zip and must be used at deployment for correct inference.

---

## Route Planning (both layers)

Both planners use CARLA's `GlobalRoutePlanner` internally (via CARLA Python API) to plan an on-road route, then subsample it into **checkpoints every 10 m**. The DRL policy is trained to navigate from checkpoint to checkpoint; it does not know road geometry between checkpoints.

```
GlobalRoutePlanner (2 m sampling resolution)
        │
        ▼
dense waypoint list  (every 2 m along roads)
        │
  _subsample_route(spacing=10 m)
        │
        ▼
checkpoints[]  — the targets the policy drives toward
```

---

## ROS Interface

### Subscribed Topics

| Topic | Type | Used by |
|-------|------|---------|
| `/carla/ego_vehicle/odometry` | `nav_msgs/Odometry` | opentopic\_node (start pose) |

### Published Topics

| Topic | Type | QoS | Publisher | Description |
|-------|------|-----|-----------|-------------|
| `/carla/ego_vehicle/trajectory_cmd` | `geometry_msgs/Pose2D` | default | opentopic\_node | Current Hybrid A\* waypoint target |
| `/carla/ego_vehicle/vehicle_control_cmd` | `CarlaEgoVehicleControl` | depth=1 | drl\_local\_planner | Throttle / brake / steer to bridge |
| `/globalpath` | `nav_msgs/Path` | TRANSIENT\_LOCAL | drl\_local\_planner | Full GRP route (published once, latched) |
| `/checkpoints` | `geometry_msgs/PointStamped` | depth=1 | drl\_local\_planner | Current DRL target checkpoint (10 Hz) |

---

## Configuration Reference

All parameters live in [`src/opentopic/config/opentopic.yaml`](src/opentopic/config/opentopic.yaml) and [`src/opentopic/opentopic/drl_training/config.py`](src/opentopic/opentopic/drl_training/config.py).

### Goal

```yaml
goal_x: 200.0   # [m] CARLA world frame
goal_y:   0.0   # [m] must match in both opentopic and drl_local_planner sections
```

### DRL Local Planner

```yaml
model_path:              "drl_log/.../ppo_carla_final.zip"
vecnorm_path:            "drl_log/.../ppo_carla_final_vecnorm.pkl"
step_period:             0.1        # [s] must equal fixed_delta_seconds of bridge
n_lidar_rays:            36         # must match training
lidar_range:             30.0       # [m] must match training
checkpoint_spacing:      10.0       # [m] must match training
checkpoint_radius:       4.0        # [m] collection trigger
n_checkpoints:           2          # lookahead in observation
```

### Training

```python
n_envs              = 24        # parallel workers (reduce for low-RAM machines)
fixed_delta_seconds = 0.05      # simulation step [s]
max_episode_steps   = 1000      # steps before timeout
min_start_goal_dist = 50.0      # [m] minimum route length per episode
total_timesteps     = 2_000_000
ppo_n_steps         = 2048
ppo_batch_size      = 256
ppo_learning_rate   = 3e-4
```

---

## Quick Start

### 1. Start CARLA

```bash
~/carla-package/CarlaUE4.sh -RenderOffScreen -quality-level=Low
```

### 2. Start the ROS Bridge

```bash
ros2 launch carla_ros_bridge carla_ros_bridge_with_example_ego_vehicle.launch.py \
    synchronous_mode:=True \
    town:=/Game/Carla/Maps/Town01 \
    fixed_delta_seconds:=0.1
```

### 3. Start the planners

```bash
source install/setup.bash
ros2 launch opentopic opentopic.launch.py
```

---

## Training

```bash
source install/setup.bash
cd ~/carla-ros-bridge

python3 -m opentopic.drl_training.train \
    --n-envs 4          \   # reduce if VRAM is limited
    --timesteps 2000000 \
    --delta 0.05        \
    --model-dir ./drl_log/run1/drl_models \
    --tb-log    ./drl_log/run1/drl_tb_logs
```

Monitor with TensorBoard:
```bash
tensorboard --logdir ./drl_log
```

Checkpoints are saved every `save_freq = 50 000` steps. Final model saved as `ppo_carla_final.zip` + `ppo_carla_final_vecnorm.pkl`.

---

## Deploy Trained Model

1. Fill in `model_path` and `vecnorm_path` in `opentopic.yaml`.
2. Set `goal_x` / `goal_y` in both sections of the yaml.
3. Launch as Quick Start step 3.

---

## Offline Visualiser

Records can be made with `ros2 bag record -a` and replayed with:

```bash
# Edit BAG_PATH at the top of the script first
python3 visualize/plot_result.py
```

| Layer | Colour | Source |
|-------|--------|--------|
| Road surface | Grey polygon | Town01.xodr |
| Driving lanes | Lighter grey | Town01.xodr |
| Road centrelines | Yellow | Town01.xodr |
| Junctions | Cyan circles | Town01.xodr |
| Odometry trail | Green line | `/carla/ego_vehicle/odometry` |
| Ego vehicle | Red dot | latest odometry position |
| Global path | Red line | `/globalpath` |
| DRL checkpoints | Purple dot + 4 m circle | `/checkpoints` (unique positions) |

Controls: `SPACE` pause · `→` / `←` 2× / ½× speed · `R` reset · `ESC` quit

---

## Repository Structure

```
carla-ros-bridge/
├── README.md
├── src/
│   ├── opentopic/                         ROS 2 package (this project)
│   │   ├── config/opentopic.yaml          All runtime parameters
│   │   ├── launch/opentopic.launch.py     Launches both planner nodes
│   │   └── opentopic/
│   │       ├── hybrid_astar.py            Hybrid A* + bicycle model + OpenDRIVE constraint
│   │       ├── opentopic_node.py          Global planner ROS node
│   │       └── drl_training/
│   │           ├── config.py              DRLConfig dataclass (all training params)
│   │           ├── carla_env.py           Gymnasium environment (training)
│   │           ├── train.py               PPO training entry point + CarlaTickerThread
│   │           └── drl_local_planner_node.py  Deployment ROS node
│   └── ros-bridge/                        CARLA ROS Bridge (upstream, unmodified)
├── map/
│   └── Town01.xodr                        OpenDRIVE road network for Town01
├── visualize/
│   └── plot_result.py                     Pygame offline bag replayer
└── drl_log/                               Training outputs (auto-created)
    └── <timestamp>/
        ├── drl_models/
        │   ├── ppo_carla_final.zip         Trained policy weights
        │   └── ppo_carla_final_vecnorm.pkl  Observation normalisation stats
        └── drl_tb_logs/                    TensorBoard event files
```

---

## Known Limitations

| Issue | Cause | Notes |
|-------|-------|-------|
| Ego drives point-to-point, not on-road | Policy has no lane geometry in observation | Add lane-deviation penalty to reward for road-following |
| 24 envs on one CARLA server may SIGSEGV | VRAM exhaustion on mobile GPU | Reduce `n_envs` to 4–8 for laptop training |
| Checkpoints advance only when vehicle gets within 4 m | Hard distance threshold | Reduce `checkpoint_radius` if vehicle overshoots |
| CARLA physics continue ticking during SB3 update | Fixed by `TickerGateCallback` | Ticker pauses on `rollout_end`, resumes on `rollout_start` |
