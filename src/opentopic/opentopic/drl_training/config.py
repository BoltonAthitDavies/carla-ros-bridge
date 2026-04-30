from dataclasses import dataclass
import time

@dataclass
class DRLConfig:
    # ------------------------------------------------------------------ CARLA
    carla_host: str = "localhost"
    carla_port: int = 2000
    carla_timeout: float = 20.0
    # Path to CARLA's PythonAPI/carla dir so agents.navigation can be imported.
    # Adjust to your CARLA installation path.
    carla_pythonapi_path: str = "/home/fibo3/carla/PythonAPI/carla"

    # -------------------------------------------------------- Vehicle / world
    vehicle_filter: str = "vehicle.tesla.model3"
    # Use a non-default role name to avoid clashing with a running ROS bridge.
    vehicle_role_name: str = "drl_ego"

    # ---------------------------------------------------------- Parallel envs
    n_envs: int = 2*12 # must be a power of 2 for stable batch sizes (e.g. 8192 envs * 2048 steps/env = 16,777,216 total steps per update)
    # 'spawn' is mandatory for multi-client CARLA: 'fork' is unsafe with the
    # CARLA C++ extension and background sensor threads.
    spawn_start_method: str = "spawn"

    # ------------------------------------------------------- Simulation timing
    # Fixed simulation step fed to CARLA synchronous mode.
    # The global ticker in train.py calls world.tick() at this rate;
    # workers call world.wait_for_tick() instead of sleeping.
    fixed_delta_seconds: float = 0.05   # seconds  →  20 Hz

    # ------------------------------------------------------------- Perception
    n_lidar_rays: int = 36         # horizontal resolution (10-deg bins)
    lidar_range: float = 30.0      # metres
    lidar_rotation_frequency: float = 10.0   # Hz
    lidar_points_per_second: int = 720       # 2x minimum for safe margin
    lidar_z_offset: float = 1.8    # sensor mount height above vehicle origin [m]
    lidar_noise_stddev: float = 0.0
    lidar_dropoff_rate: float = 0.0

    # ------------------------------------------------- Global path / checkpoints
    grp_sampling_resolution: float = 2.0   # metres, CARLA GlobalRoutePlanner
    checkpoint_spacing: float = 10.0       # metres between route checkpoints
    checkpoint_radius: float = 4.0         # metres, collection trigger radius

    # K lookahead checkpoints fed to the network each step.
    n_checkpoints: int = 2

    # --------------------------------------------------------- Episode params
    max_episode_steps: int = 1000
    min_start_goal_dist: float = 50.0      # metres
    # Impulse threshold below which collisions are ignored (filters spawn-settle
    # bumps before the vehicle reaches road surface).
    collision_impulse_threshold: float = 10.0  # N·s

    # ----------------------------------------------------------------- Reward
    reward_goal_reached: float = 200.0
    reward_collision: float = -200.0
    reward_timeout: float = -50.0
    reward_per_checkpoint: float = 10.0
    reward_step_alive: float = -0.05      # small per-step cost to encourage speed
    # Discomfort: proximity-based (lidar) + jerk-based (control smoothness)
    obstacle_discomfort_dist: float = 2.0  # metres; penalty zone near obstacles
    obstacle_discomfort_k: float = -1.0    # scales (dist - d_disc) * dt
    jerk_penalty_k: float = -0.1          # scales |steer| + |Δthrottle|

    # ----------------------------------------------------- PPO hyperparameters
    ppo_policy: str = "MlpPolicy"
    ppo_n_steps: int = 2048        # steps per env per update rollout
    ppo_batch_size: int = 256      # must divide n_steps * n_envs (8192 / 256 = 32 ✓)
    ppo_n_epochs: int = 10
    ppo_gamma: float = 0.99
    ppo_gae_lambda: float = 0.95
    ppo_clip_range: float = 0.2
    ppo_ent_coef: float = 0.005
    ppo_learning_rate: float = 3e-4
    total_timesteps: int = 2_000_000

    # ---------------------------------------------------------------- Logging
    tensorboard_log: str = f"./drl_log/{time.strftime('%Y-%m-%d_%H-%M-%S')}/drl_tb_logs"
    model_save_dir: str = f"./drl_log/{time.strftime('%Y-%m-%d_%H-%M-%S')}/drl_models"
    model_name: str = "ppo_carla"
    save_freq: int = 50_000   # env steps between checkpoint saves
    verbose: int = 1
