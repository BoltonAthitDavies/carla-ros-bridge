"""
PPO training entry point.

Usage:
    python -m opentopic.drl_training.train
    python -m opentopic.drl_training.train --n-envs 4 --timesteps 2000000
    python -m opentopic.drl_training.train --host 192.168.1.10 --port 2000

Requirements:
    pip install stable-baselines3[extra] gymnasium
    PYTHONPATH must include CARLA's PythonAPI dist-egg (or set carla_pythonapi_path
    in DRLConfig to the directory containing agents/navigation/).

Synchronous-mode parallelism:
    A single CarlaTickerThread in the main process owns synchronous mode and
    calls world.tick() at a fixed rate (fixed_delta_seconds).  Each worker
    subprocess connects as an independent CARLA client and calls
    world.wait_for_tick() in step() — they all wake on the same tick with no
    fighting over the world clock.

    Workers are assigned disjoint spawn-point subsets (round-robin) so
    vehicles start in different areas of the map.

    SubprocVecEnv is launched with start_method='spawn' which is mandatory
    when using CARLA's C++ extension with background sensor threads.

    The ticker is PAUSED during SB3's gradient-update phase (rollout_end →
    rollout_start) via TickerGateCallback.  While paused, no tick() calls are
    made so CARLA physics freeze — vehicles hold their last control, no state
    corruption accumulates between rollouts.
"""

import argparse
import os
import sys
import threading
import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from .config import DRLConfig
from .carla_env import CarlaEnv


# ---------------------------------------------------------------------------
# Global ticker
# ---------------------------------------------------------------------------

class CarlaTickerThread(threading.Thread):
    """
    Owns CARLA synchronous mode for the duration of training.

    Enables sync mode, then calls world.tick() at a fixed rate.
    Worker subprocesses call world.wait_for_tick() and wake on every tick
    without ever calling tick() themselves — so the world advances exactly
    once per logical timestep regardless of how many workers are running.

    Call pause() / resume() to freeze / unfreeze physics (e.g. during the
    gradient-update phase so vehicles don't drift while the network trains).
    """

    def __init__(self, host: str, port: int, fixed_delta_seconds: float,
                 api_path: str = "") -> None:
        super().__init__(daemon=True, name="carla-ticker")
        if api_path and api_path not in sys.path:
            sys.path.insert(0, api_path)
        import carla
        self._delta   = fixed_delta_seconds
        client        = carla.Client(host, port)
        client.set_timeout(20.0)
        self._world   = client.get_world()
        settings      = self._world.get_settings()
        settings.synchronous_mode    = True
        settings.fixed_delta_seconds = fixed_delta_seconds
        self._world.apply_settings(settings)
        self._running   = True
        self._gate      = threading.Event()
        self._gate.set()   # start in running (unpaused) state
        print(f"[ticker] Sync mode ON  Δt={fixed_delta_seconds}s  "
              f"({1/fixed_delta_seconds:.0f} Hz)")

    def pause(self) -> None:
        self._gate.clear()

    def resume(self) -> None:
        self._gate.set()

    def run(self) -> None:
        period    = self._delta
        next_tick = time.perf_counter()
        while self._running:
            self._gate.wait()          # blocks while paused; instant when running
            if not self._running:
                break
            self._world.tick()
            next_tick += period
            sleep_dur  = next_tick - time.perf_counter()
            if sleep_dur > 0:
                time.sleep(sleep_dur)
            else:
                next_tick = time.perf_counter()   # re-sync after a long pause

    def stop(self) -> None:
        self._running = False
        self._gate.set()               # unblock run() so it can exit
        self.join(timeout=2.0)
        settings = self._world.get_settings()
        settings.synchronous_mode    = False
        settings.fixed_delta_seconds = 0.0
        self._world.apply_settings(settings)
        print("[ticker] Sync mode OFF")


# ---------------------------------------------------------------------------
# SB3 callback — gates the ticker around the gradient-update phase
# ---------------------------------------------------------------------------

class TickerGateCallback(BaseCallback):
    """
    Pauses the CARLA ticker while SB3 is updating the network weights so that
    CARLA physics are frozen during that window (no vehicles drift uncontrolled).
    The ticker is resumed immediately before the next rollout begins.
    """

    def __init__(self, ticker: CarlaTickerThread) -> None:
        super().__init__(verbose=0)
        self._ticker = ticker

    def _on_rollout_end(self) -> None:
        self._ticker.pause()

    def _on_rollout_start(self) -> None:
        self._ticker.resume()

    def _on_step(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _make_env(config: DRLConfig, worker_id: int):
    def _init() -> CarlaEnv:
        return CarlaEnv(config=config, worker_id=worker_id)
    return _init


def train(cfg: DRLConfig) -> None:
    os.makedirs(cfg.model_save_dir, exist_ok=True)
    os.makedirs(cfg.tensorboard_log, exist_ok=True)

    ticker = CarlaTickerThread(
        cfg.carla_host, cfg.carla_port,
        cfg.fixed_delta_seconds, cfg.carla_pythonapi_path)
    ticker.start()

    try:
        print(f"[train] Launching {cfg.n_envs} parallel environments "
              f"(start_method='{cfg.spawn_start_method}') ...")

        env_fns = [_make_env(cfg, i) for i in range(cfg.n_envs)]
        vec_env = SubprocVecEnv(env_fns, start_method=cfg.spawn_start_method)
        vec_env = VecMonitor(vec_env)
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False,
                               clip_obs=10.0)

        model = PPO(
            policy=cfg.ppo_policy,
            env=vec_env,
            n_steps=cfg.ppo_n_steps,
            batch_size=cfg.ppo_batch_size,
            n_epochs=cfg.ppo_n_epochs,
            gamma=cfg.ppo_gamma,
            gae_lambda=cfg.ppo_gae_lambda,
            clip_range=cfg.ppo_clip_range,
            ent_coef=cfg.ppo_ent_coef,
            learning_rate=cfg.ppo_learning_rate,
            tensorboard_log=cfg.tensorboard_log,
            verbose=cfg.verbose,
        )

        save_freq_per_env = max(cfg.save_freq // cfg.n_envs, 1)
        callbacks = CallbackList([
            CheckpointCallback(
                save_freq=save_freq_per_env,
                save_path=cfg.model_save_dir,
                name_prefix=cfg.model_name,
                save_vecnormalize=True,
            ),
            TickerGateCallback(ticker),
        ])

        print(f"[train] Training for {cfg.total_timesteps:,} timesteps ...")
        model.learn(
            total_timesteps=cfg.total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )

        final_path = os.path.join(cfg.model_save_dir, cfg.model_name + "_final")
        model.save(final_path)
        vec_env.save(final_path + "_vecnorm.pkl")
        vec_env.close()
        print(f"[train] Done. Model saved to {final_path}.zip")

    finally:
        ticker.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> DRLConfig:
    parser = argparse.ArgumentParser(description="CARLA PPO DRL training")
    parser.add_argument("--host",           default="localhost")
    parser.add_argument("--port",           type=int,   default=2000)
    parser.add_argument("--n-envs",         type=int,   default=4)
    parser.add_argument("--timesteps",      type=int,   default=2_000_000)
    parser.add_argument("--delta",          type=float, default=0.05,
                        help="fixed_delta_seconds for sync mode (default 0.05 = 20 Hz)")
    parser.add_argument("--carla-api-path",
                        default="/home/fibo3/carla/PythonAPI/carla",
                        help="Path containing agents/navigation/")
    parser.add_argument("--model-dir",
                        default=f"./drl_log/{time.strftime('%Y-%m-%d_%H-%M-%S')}/drl_models")
    parser.add_argument("--tb-log",
                        default=f"./drl_log/{time.strftime('%Y-%m-%d_%H-%M-%S')}/drl_tb_logs")
    args = parser.parse_args()

    return DRLConfig(
        carla_host=args.host,
        carla_port=args.port,
        n_envs=args.n_envs,
        total_timesteps=args.timesteps,
        fixed_delta_seconds=args.delta,
        carla_pythonapi_path=args.carla_api_path,
        model_save_dir=args.model_dir,
        tensorboard_log=args.tb_log,
    )


if __name__ == "__main__":
    train(_parse_args())
