import argparse
import os

import numpy as np

from controllers.quadrotor_pid import QuadrotorPIDController
from controllers.tile_q_controller import PlanarTileQController
from gym_env.drone_env import DroneEnv, load_model
from telemetry import TelemetryLogger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate drone controller in MuJoCo viewer"
    )
    parser.add_argument(
        "--controller",
        type=str,
        default="tile_q",
        choices=["tile_q", "pid"],
        help="Controller type: 'tile_q' or 'pid' (default: tile_q)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="checkpoints/planar_pitch_thrust_best.npz",
        help="Path to trained weights file for tile_q controller",
    )
    parser.add_argument(
        "--log",
        type=str,
        default="logs/planar_tile_q_5x5.parquet",
        help="Path to parquet telemetry logs",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Run headless without opening MuJoCo viewer",
    )
    parser.add_argument(
        "--random-azimuth",
        action="store_true",
        help="Randomize starting azimuth around goal instead of starting along -X",
    )
    args = parser.parse_args()

    render = not args.no_render
    model, data = load_model()
    env = DroneEnv(
        render=render,
        model=model,
        data=data,
        fault_prob=0.0,
        substeps=10,
        reward_mode="simple_xyz",
    )
    mass = float(model.body_mass.sum())

    target_pos = np.array([0.0, 0.0, 0.0])
    target_state = {"pos": target_pos, "yaw": 0.0}
    env.set_target(target_state)

    if args.controller == "tile_q":
        controller = PlanarTileQController(mass=mass, dt=0.02, training=False)
        if os.path.exists(args.weights):
            controller.load(args.weights)
            print(f"Loaded controller weights from {args.weights}")
        else:
            print(
                f"Warning: Checkpoint {args.weights} not found. Running with initial weights."
            )
    else:
        controller = QuadrotorPIDController(mass=mass, dt=0.02)
        print("Using QuadrotorPIDController")

    obs, info = env.reset(
        options={
            "facing_goal_init": True,
            "disable_wind": True,
            "disable_sensor_noise": True,
            "horiz_dist_range": (0.6, 1.0),
            "z_offset_range": (-0.6, -0.2),
            "azimuth_range": (-np.pi, np.pi) if args.random_azimuth else (np.pi, np.pi),
        }
    )
    controller.reset()

    done = False
    truncated = False
    total_reward = 0.0
    steps_survived = 0
    min_dist = float(info.get("dist", np.inf))
    max_lat_drift = float(info.get("lat_drift", 0.0))

    logger = TelemetryLogger(
        controller_name="planar_tile_q_learning",
        dt=0.02,
        metadata={"seed": 42},
    )
    logger.start_episode(0)

    try:
        while not (done or truncated):
            if env.sim_loop.viewer and not env.sim_loop.viewer.is_running():
                break
            env.set_target(target_state)
            action = controller.compute_control(
                obs=obs, info=info, target_state=target_state
            )
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            steps_survived += 1
            min_dist = min(min_dist, float(info.get("dist", np.inf)))
            max_lat_drift = max(max_lat_drift, float(info.get("lat_drift", 0.0)))
            logger.log_step(obs, action, reward, target_state, info, done, truncated)

        final_dist = float(info.get("dist", 0.0))
        print(
            f"Evaluation finished | Total Reward: {total_reward:.2f} | "
            f"Steps Survived: {steps_survived}/500 | "
            f"Min Dist: {min_dist:.3f}m | Final Dist: {final_dist:.3f}m | "
            f"Max Lateral Drift: {max_lat_drift:.2e}m"
        )
        logger.save(args.log)
        print(logger.summary())
    finally:
        env.close()
