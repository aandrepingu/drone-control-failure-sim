import argparse
import os
import time
from collections import deque

import numpy as np

from gym_env.drone_env import DroneEnv, load_model
from sim.controllers.tile_q_controller import PlanarTileQController


def _lerp(a: float, b: float, t: float) -> float:
    return float(a + (b - a) * t)


def get_curriculum_options(episode: int, random_azimuth: bool) -> dict:
    """
    3-Stage Climb-and-Approach Curriculum:
      Stage 1 (0-999): Hover & brake near goal
      Stage 2 (1000-3499): Smooth ramp to climb + forward approach
      Stage 3 (3500+): Full distribution polish
    """
    if episode < 1000:
        prog = 0.0
    elif episode < 3500:
        prog = (episode - 1000) / 2500.0
    else:
        prog = 1.0

    horiz_dist_range = (_lerp(0.0, 0.15, prog), _lerp(0.25, 1.0, prog))
    z_offset_range = (_lerp(-0.25, -0.80, prog), _lerp(0.15, 0.20, prog))
    pitch_bound = _lerp(0.08, 0.15, prog)
    pitch_rate_bound = _lerp(0.10, 0.20, prog)
    vel_fwd_range = (_lerp(-0.10, -0.25, prog), _lerp(0.10, 0.25, prog))
    vel_z_range = (_lerp(-0.10, -0.25, prog), _lerp(0.10, 0.25, prog))
    azimuth_range = (-np.pi, np.pi) if random_azimuth else (np.pi, np.pi)

    return {
        "facing_goal_init": True,
        "disable_wind": True,
        "disable_sensor_noise": True,
        "horiz_dist_range": horiz_dist_range,
        "z_offset_range": z_offset_range,
        "azimuth_range": azimuth_range,
        "vel_fwd_range": vel_fwd_range,
        "vel_z_range": vel_z_range,
        "pitch_bound": pitch_bound,
        "pitch_rate_bound": pitch_rate_bound,
    }


def evaluate_greedy(
    eval_env: DroneEnv,
    controller: PlanarTileQController,
    target_state: dict,
    random_azimuth: bool,
    num_eval_episodes: int = 10,
) -> dict:
    """
    Run deterministic greedy evaluation across full-distribution initial states.
    """
    was_training = controller.training
    controller.training = False

    eval_options = get_curriculum_options(episode=3500, random_azimuth=random_azimuth)
    rewards = []
    lengths = []
    final_dists = []
    min_dists = []
    max_lat_drift = 0.0

    try:
        for idx in range(num_eval_episodes):
            obs, info = eval_env.reset(seed=10_000 + idx, options=eval_options)
            eval_env.set_target(target_state)
            controller.reset()

            ep_reward = 0.0
            steps = 0
            min_dist = float(info.get("dist", np.inf))
            max_lat_drift = max(max_lat_drift, float(info.get("lat_drift", 0.0)))
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = controller.compute_control(
                    obs=obs, info=info, target_state=target_state
                )
                obs, reward, terminated, truncated, info = eval_env.step(action)
                ep_reward += reward
                steps += 1
                min_dist = min(min_dist, float(info.get("dist", np.inf)))
                max_lat_drift = max(max_lat_drift, float(info.get("lat_drift", 0.0)))

            rewards.append(ep_reward)
            lengths.append(steps)
            final_dists.append(float(info.get("dist", 0.0)))
            min_dists.append(min_dist)
    finally:
        controller.training = was_training

    reach_pct = 100.0 * sum(1 for d in min_dists if d < 0.20) / len(min_dists)
    return {
        "avg_reward": float(np.mean(rewards)),
        "avg_len": float(np.mean(lengths)),
        "avg_final_dist": float(np.mean(final_dists)),
        "avg_min_dist": float(np.mean(min_dists)),
        "reach_pct": float(reach_pct),
        "max_lat_drift": float(max_lat_drift),
    }


def train(
    num_episodes: int = 5000,
    substeps: int = 10,
    checkpoint_dir: str = "checkpoints",
    load_weights: str | None = None,
    random_azimuth: bool = False,
    n_step: int = 10,
    alpha: float = 0.10,
    init_q: float = -25.0,
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(
        checkpoint_dir, "planar_pitch_thrust_best.npz"
    )
    final_checkpoint_path = os.path.join(
        checkpoint_dir, "planar_pitch_thrust_final.npz"
    )

    # Load physics models and initialize headless training & deterministic eval envs
    model, data = load_model()
    env = DroneEnv(
        render=False,
        model=model,
        data=data,
        fault_prob=0.0,
        substeps=substeps,
        reward_mode="simple_xyz",
    )
    eval_model, eval_data = load_model()
    eval_env = DroneEnv(
        render=False,
        model=eval_model,
        data=eval_data,
        fault_prob=0.0,
        substeps=substeps,
        reward_mode="simple_xyz",
    )

    mass = float(model.body_mass.sum())
    target_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    target_state = {"pos": target_pos, "yaw": 0.0}
    env.set_target(target_state)
    eval_env.set_target(target_state)

    # Instantiate pure pitch + thrust Q-learning controller (zero PID)
    controller = PlanarTileQController(
        mass=mass,
        dt=0.02,
        num_tilings=16,
        alpha=alpha,
        gamma=0.98,
        epsilon=0.25,
        init_q=init_q,
        training=True,
    )

    if load_weights and os.path.exists(load_weights):
        controller.load(load_weights)
        print(f"Loaded existing weights from {load_weights}")

    # Exponential epsilon decay from 0.25 to 0.02 over the first 3500 episodes
    eps_start = 0.25
    eps_min = 0.02
    eps_decay_episodes = 3500

    # Sliding 50-episode diagnostic windows
    reward_window = deque(maxlen=50)
    length_window = deque(maxlen=50)
    final_dist_window = deque(maxlen=50)
    min_dist_window = deque(maxlen=50)
    lat_drift_window = deque(maxlen=50)

    best_eval_score = -float("inf")
    best_eval_reward = -float("inf")
    start_time = time.time()

    print("=" * 90)
    print("Starting Pure Pitch + Thrust 6D Planar Tile-Coded Q-Learning Training (v2)")
    print(
        f"Episodes: {num_episodes} | Substeps: {substeps} (50 Hz) | "
        f"n_step: {n_step} | alpha: {alpha} | init_q: {init_q} | Random Azimuth: {random_azimuth}"
    )
    print(
        f"Action Space: {controller.num_actions} actions | "
        f"Weights Shape: {controller.weights.shape} ({controller.weights.size:,} params)"
    )
    print(f"Goal: Reach & hover at {target_pos} | Checkpoints -> {checkpoint_dir}/")
    print("=" * 90)

    for episode in range(num_episodes):
        options = get_curriculum_options(episode, random_azimuth=random_azimuth)

        decay_factor = min(episode, eps_decay_episodes) / float(eps_decay_episodes)
        controller.epsilon = float(
            max(eps_min, eps_start * ((eps_min / eps_start) ** decay_factor))
        )

        obs, info = env.reset(options=options)
        env.set_target(target_state)
        controller.reset()

        ep_reward = 0.0
        step_count = 0
        min_dist = float(info.get("dist", np.inf))
        ep_max_lat_drift = float(info.get("lat_drift", 0.0))
        terminated = False
        truncated = False
        trajectory = [] if n_step > 1 else None

        while not (terminated or truncated):
            action = controller.compute_control(
                obs=obs, info=info, target_state=target_state
            )
            next_obs, reward, terminated, truncated, info = env.step(action)
            if trajectory is not None:
                next_state_6d = controller.extract_planar_state(next_obs, target_state)
                trajectory.append(
                    (
                        controller.last_state,
                        controller.last_action_idx,
                        reward,
                        next_state_6d,
                        terminated,
                    )
                )
            else:
                controller.update(
                    next_obs=next_obs,
                    reward=reward,
                    terminated=terminated,
                    target_state=target_state,
                )
            obs = next_obs
            ep_reward += reward
            step_count += 1
            min_dist = min(min_dist, float(info.get("dist", np.inf)))
            ep_max_lat_drift = max(ep_max_lat_drift, float(info.get("lat_drift", 0.0)))

        if trajectory is not None:
            controller.update_nstep_trajectory(trajectory, n_step=n_step)

        reward_window.append(ep_reward)
        length_window.append(step_count)
        final_dist_window.append(float(info.get("dist", 0.0)))
        min_dist_window.append(min_dist)
        lat_drift_window.append(ep_max_lat_drift)

        # Training diagnostic logging every 50 episodes
        if (episode + 1) % 50 == 0:
            avg_reward = float(np.mean(reward_window))
            avg_len = float(np.mean(length_window))
            avg_final_dist = float(np.mean(final_dist_window))
            avg_min_dist = float(np.mean(min_dist_window))
            reach_pct = (
                100.0 * sum(1 for d in min_dist_window if d < 0.20) / len(min_dist_window)
            )
            max_lat_drift = float(np.max(lat_drift_window))
            elapsed = time.time() - start_time
            eps_per_sec = (episode + 1) / max(elapsed, 1e-3)

            print(
                f"Ep {episode + 1:4d}/{num_episodes:4d} | eps: {controller.epsilon:.3f} | "
                f"Avg Rew: {avg_reward:7.1f} | Avg Len: {avg_len:5.1f}/500 | "
                f"Final Dist: {avg_final_dist:.3f}m | Min Dist: {avg_min_dist:.3f}m | "
                f"Reach%: {reach_pct:5.1f}% | Max Lat Drift: {max_lat_drift:.2e}m | "
                f"{eps_per_sec:.1f} ep/s"
            )

        # Periodic greedy evaluation on full task distribution every 250 episodes
        if (episode + 1) % 250 == 0 or episode + 1 == num_episodes:
            eval_stats = evaluate_greedy(
                eval_env=eval_env,
                controller=controller,
                target_state=target_state,
                random_azimuth=random_azimuth,
                num_eval_episodes=10,
            )
            print(
                f"  [Greedy Eval @ Ep {episode + 1:4d}] "
                f"Avg Rew: {eval_stats['avg_reward']:7.1f} | "
                f"Avg Len: {eval_stats['avg_len']:5.1f}/500 | "
                f"Final Dist: {eval_stats['avg_final_dist']:.3f}m | "
                f"Min Dist: {eval_stats['avg_min_dist']:.3f}m | "
                f"Reach%: {eval_stats['reach_pct']:5.1f}% | "
                f"Max Lat Drift: {eval_stats['max_lat_drift']:.2e}m"
            )
            eval_score = eval_stats["avg_reward"] + 0.5 * eval_stats["avg_len"]
            if eval_score > best_eval_score:
                best_eval_score = eval_score
                best_eval_reward = eval_stats["avg_reward"]
                controller.save(best_checkpoint_path)
                print(
                    f"  --> Saved new best model checkpoint: {best_checkpoint_path} "
                    f"(Greedy Avg Rew: {best_eval_reward:.1f}, Len: {eval_stats['avg_len']:.1f}/500, Reach%: {eval_stats['reach_pct']:.1f}%)"
                )

    controller.save(final_checkpoint_path)
    if not os.path.exists(best_checkpoint_path):
        controller.save(best_checkpoint_path)

    env.close()
    eval_env.close()

    total_time = time.time() - start_time
    print("=" * 90)
    print(
        f"Training completed in {total_time:.1f} s ({total_time / 60.0:.2f} min). "
        f"Final weights saved to {final_checkpoint_path}"
    )
    print(f"Best greedy evaluation Avg Rew: {best_eval_reward:.2f}")
    print("=" * 90)
    return controller


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Pure Pitch + Thrust 6D Planar Tile-Coded Q-Learning Agent (v2)"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5000,
        help="Number of training episodes (default: 5000)",
    )
    parser.add_argument(
        "--substeps",
        type=int,
        default=10,
        help="Physics substeps per RL step (default: 10)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory to save weights (default: checkpoints)",
    )
    parser.add_argument(
        "--load-weights",
        type=str,
        default=None,
        help="Path to initial weights file to resume training from",
    )
    parser.add_argument(
        "--random-azimuth",
        action="store_true",
        help="Randomize starting azimuth in [-pi, pi] around target instead of starting along -X",
    )
    parser.add_argument(
        "--n-step",
        type=int,
        default=10,
        help="Multi-step TD return horizon (default: 10)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.10,
        help="Q-learning step size (default: 0.10)",
    )
    parser.add_argument(
        "--init-q",
        type=float,
        default=-25.0,
        help="Initial Q-value across all tiles (default: -25.0)",
    )
    args = parser.parse_args()

    train(
        num_episodes=args.episodes,
        substeps=args.substeps,
        checkpoint_dir=args.checkpoint_dir,
        load_weights=args.load_weights,
        random_azimuth=args.random_azimuth,
        n_step=args.n_step,
        alpha=args.alpha,
        init_q=args.init_q,
    )
