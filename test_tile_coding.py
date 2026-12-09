import os
import tempfile
import unittest

import numpy as np

from gym_env.drone_env import DroneEnv, load_model
from sim.controllers.tile_q_controller import PlanarTileQController, TileCoder


class TestTileCodingV2(unittest.TestCase):
    def setUp(self):
        self.tile_coder = TileCoder()

    def test_tile_coder_offsets_and_bounds(self):
        """
        Verify offsets are strictly in [0, tile_widths), extreme/out-of-bounds states
        map to valid bin indices [0, bins_per_dim - 1], and nearby states generalize.
        """
        self.assertEqual(self.tile_coder.offsets.shape, (16, 6))
        self.assertTrue(np.all(self.tile_coder.offsets >= 0.0))
        self.assertTrue(np.all(self.tile_coder.offsets < self.tile_coder.tile_widths))

        test_states = [
            np.zeros(6, dtype=np.float32),
            self.tile_coder.low.copy(),
            self.tile_coder.high.copy(),
            self.tile_coder.low - 10.0,
            self.tile_coder.high + 10.0,
        ]
        for state in test_states:
            t_idx, *dim_bins = self.tile_coder.get_tile_indices(state)
            self.assertEqual(len(t_idx), 16)
            self.assertTrue(np.array_equal(t_idx, np.arange(16)))
            for d, bins in enumerate(dim_bins):
                self.assertEqual(len(bins), 16)
                self.assertTrue(np.all(bins >= 0))
                self.assertTrue(np.all(bins < self.tile_coder.bins_per_dim[d]))

        s0 = np.zeros(6, dtype=np.float32)
        s_near = np.array([0.04, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        s_far = np.array([1.2, -1.2, 1.5, -1.5, 0.7, -3.0], dtype=np.float32)

        tiles_s0 = self.tile_coder.get_tiles(s0)
        tiles_near = self.tile_coder.get_tiles(s_near)
        tiles_far = self.tile_coder.get_tiles(s_far)

        matching_near = sum(1 for t1, t2 in zip(tiles_s0, tiles_near) if t1 == t2)
        matching_far = sum(1 for t1, t2 in zip(tiles_s0, tiles_far) if t1 == t2)

        self.assertGreater(matching_near, 8)
        self.assertLess(matching_far, 4)

    def test_zero_pid_symmetry_in_mujoco(self):
        """
        Verify zero-PID pure thrust + pitch actions keep lateral drift < 1e-3 m
        and |roll| < 1e-3 rad across arbitrary starting azimuths.
        """
        model, data = load_model()
        env = DroneEnv(
            render=False,
            model=model,
            data=data,
            fault_prob=0.0,
            substeps=10,
            reward_mode="simple_xyz",
        )
        mass = float(model.body_mass.sum())
        target_state = {"pos": np.zeros(3, dtype=np.float32), "yaw": 0.0}
        env.set_target(target_state)

        controller = PlanarTileQController(mass=mass, dt=0.02, training=False)

        try:
            for az in (np.pi, np.pi / 3.0):
                obs, info = env.reset(
                    seed=42,
                    options={
                        "facing_goal_init": True,
                        "disable_wind": True,
                        "disable_sensor_noise": True,
                        "horiz_dist_range": (0.7, 0.7),
                        "z_offset_range": (-0.4, -0.4),
                        "azimuth_range": (az, az),
                        "vel_fwd_range": (0.0, 0.0),
                        "vel_z_range": (0.0, 0.0),
                        "pitch_bound": 0.0,
                        "pitch_rate_bound": 0.0,
                    },
                )
                controller.reset()

                s_init = controller.extract_planar_state(obs, target_state)
                self.assertGreater(s_init[0], 0.0)
                self.assertLess(info["lat_drift"], 1e-5)
                self.assertLess(abs(info["roll"]), 1e-5)

                max_lat_drift = info["lat_drift"]
                max_abs_roll = abs(info["roll"])

                # Alternate pure thrust + pitch actions directly through the mixer
                test_actions = [
                    controller.action_table[8],  # +thrust, +pitch
                    controller.action_table[6],  # +thrust, -pitch
                    controller.action_table[2],  # -thrust, +pitch
                    controller.action_table[0],  # -thrust, -pitch
                ]
                hover_thrust = (mass * 9.81) / 4.0

                for step_idx in range(25):
                    dt_val, pc_val = test_actions[step_idx % len(test_actions)]
                    cmd = np.array(
                        [hover_thrust + dt_val, 0.0, float(pc_val), 0.0], dtype=float
                    )
                    motor_thrusts = np.clip(
                        controller.mixer_matrix @ cmd, 0.0, 7.0
                    ).astype(np.float32)

                    obs, _, terminated, truncated, info = env.step(motor_thrusts)
                    max_lat_drift = max(max_lat_drift, info["lat_drift"])
                    max_abs_roll = max(max_abs_roll, abs(info["roll"]))
                    self.assertFalse(terminated or truncated)

                self.assertLess(max_lat_drift, 1e-3)
                self.assertLess(max_abs_roll, 1e-3)
        finally:
            env.close()

    def test_controller_no_pid_and_action_limits(self):
        """
        Verify helper_pid is completely removed and all 9 discrete actions produce
        symmetric motor thrusts in [0.0, 7.0].
        """
        controller = PlanarTileQController(mass=0.4, dt=0.02, training=False)
        self.assertFalse(hasattr(controller, "helper_pid"))
        self.assertEqual(controller.action_table.shape, (9, 2))
        self.assertEqual(controller.weights.shape, (16, 4, 4, 4, 4, 4, 4, 9))

        obs = np.zeros(12, dtype=np.float32)
        target_state = {"pos": np.zeros(3), "yaw": 0.0}

        for action_idx in range(controller.num_actions):
            # Force selection of each discrete action via Q-value bias
            controller.weights.fill(0.0)
            tile_idx = controller.tile_coder.get_tile_indices(
                controller.extract_planar_state(obs, target_state)
            )
            controller.weights[tile_idx + (action_idx,)] = 1.0

            motor_thrusts = controller.compute_control(obs, {}, target_state)
            self.assertEqual(motor_thrusts.shape, (4,))
            self.assertTrue(
                np.all(motor_thrusts >= 0.0) and np.all(motor_thrusts <= 7.0)
            )
            self.assertAlmostEqual(float(motor_thrusts[0]), float(motor_thrusts[1]))
            self.assertAlmostEqual(float(motor_thrusts[2]), float(motor_thrusts[3]))

    def test_simple_xyz_reward_and_td_update(self):
        """
        Verify simple_xyz reward equals -||p - p*||_2 regardless of pitch/pitch-rate,
        and verify TD updates decrease error on repeated transitions and skip bootstrap when terminated.
        """
        model, data = load_model()
        env = DroneEnv(
            render=False,
            model=model,
            data=data,
            fault_prob=0.0,
            substeps=10,
            reward_mode="simple_xyz",
        )
        target_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        target_state = {"pos": target_pos, "yaw": 0.0}
        env.set_target(target_state)

        try:
            env.reset(
                seed=7,
                options={
                    "facing_goal_init": True,
                    "disable_wind": True,
                    "disable_sensor_noise": True,
                },
            )
            pos = np.array([0.3, -0.4, 0.5], dtype=float)
            expected_dist = float(np.linalg.norm(pos - target_pos))

            # Verify reward ignores pitch angle and pitch rate when non-terminal
            env.state_board.dynamics_state.position[:] = pos
            env.state_board.dynamics_state.euler_angles[:] = [0.0, 0.0, 0.0]
            env.state_board.dynamics_state.angular_velocity[:] = [0.0, 0.0, 0.0]
            r_flat = env._compute_reward()

            env.state_board.dynamics_state.euler_angles[:] = [0.0, 0.8, 0.0]
            env.state_board.dynamics_state.angular_velocity[:] = [0.0, 3.5, 0.0]
            r_pitched = env._compute_reward()

            self.assertAlmostEqual(r_flat, -expected_dist, places=6)
            self.assertAlmostEqual(r_pitched, -expected_dist, places=6)

            # Terminal crash penalty check
            env.state_board.dynamics_state.euler_angles[:] = [0.0, 1.25, 0.0]
            self.assertTrue(env._check_done())
            self.assertEqual(env._compute_reward(), -200.0)
        finally:
            env.close()

        # TD update verification: repeated transition for the same (S, A) decreases TD error
        controller = PlanarTileQController(
            mass=0.4, dt=0.02, alpha=0.20, gamma=0.98, training=False
        )
        obs = np.array([0.5, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        next_obs = np.array([0.4, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        # Bias action 0 at obs so greedy selection keeps choosing action 0 across updates
        obs_tiles = controller.tile_coder.get_tile_indices(
            controller.extract_planar_state(obs, target_state)
        )
        controller.weights[obs_tiles + (0,)] = 0.5

        controller.compute_control(obs, {}, target_state)
        td_err_1 = controller.update(next_obs, reward=-0.5, terminated=False, target_state=target_state)
        controller.compute_control(obs, {}, target_state)
        td_err_2 = controller.update(next_obs, reward=-0.5, terminated=False, target_state=target_state)
        self.assertLess(td_err_2, td_err_1)

        # Terminal update skips bootstrapping (target == reward even if next_obs has huge Q)
        controller_term = PlanarTileQController(
            mass=0.4, dt=0.02, alpha=0.20, gamma=0.98, training=False
        )
        far_next_obs = np.array(
            [-0.8, 0.0, 0.8, 1.5, 0.0, 0.0, 0.0, -0.6, 0.0, 0.0, -2.5, 0.0],
            dtype=np.float32,
        )
        next_tile_idx = controller_term.tile_coder.get_tile_indices(
            controller_term.extract_planar_state(far_next_obs, target_state)
        )
        controller_term.weights[next_tile_idx + (0,)] = 100.0  # Would corrupt target if bootstrapped
        controller_term.compute_control(obs, {}, target_state)
        self.assertAlmostEqual(
            float(controller_term.get_q_values(controller_term.last_state)[controller_term.last_action_idx]),
            0.0,
            places=6,
        )
        td_err_term = controller_term.update(
            far_next_obs, reward=-200.0, terminated=True, target_state=target_state
        )
        self.assertAlmostEqual(td_err_term, 200.0, places=4)

        # n-step trajectory update propagates terminal penalty back across n steps
        ctrl_nstep = PlanarTileQController(
            mass=0.4, dt=0.02, alpha=0.10, gamma=0.98, init_q=-25.0, training=False
        )
        s_a = np.array([0.8, 0.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        s_b = np.array([-0.8, -0.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(ctrl_nstep.get_q_values(s_a), np.full(9, -25.0), atol=1e-4)
        traj = [
            (s_a, 0, -1.0, s_b, False),
            (s_b, 0, -200.0, s_b, True),
        ]
        mean_err = ctrl_nstep.update_nstep_trajectory(traj, n_step=10)
        self.assertGreater(mean_err, 0.0)
        # s_a saw return (-1.0 + 0.98 * -200.0) = -197.0 < -25.0, so Q(s_a, 0) must decrease
        self.assertLess(float(ctrl_nstep.get_q_values(s_a)[0]), -25.0)

    def test_checkpoint_roundtrip(self):
        """
        Save and reload weights & metadata to verify identical Q-values and metadata,
        and verify legacy checkpoints missing metadata raise ValueError.
        """
        controller = PlanarTileQController(mass=0.4, dt=0.02, alpha=0.20, gamma=0.98)
        rng = np.random.default_rng(123)
        controller.weights[:] = rng.normal(0.0, 1.0, size=controller.weights.shape).astype(
            np.float32
        )

        test_state = np.array([0.4, -0.3, 0.2, -0.1, 0.05, -0.2], dtype=np.float32)
        expected_q = controller.get_q_values(test_state)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "test_v2.npz")
            controller.save(ckpt_path)

            loaded_ctrl = PlanarTileQController(mass=0.4, dt=0.02, training=False)
            loaded_ctrl.load(ckpt_path)

            np.testing.assert_allclose(loaded_ctrl.weights, controller.weights)
            np.testing.assert_allclose(loaded_ctrl.action_table, controller.action_table)
            np.testing.assert_allclose(loaded_ctrl.tile_coder.low, controller.tile_coder.low)
            np.testing.assert_allclose(loaded_ctrl.tile_coder.high, controller.tile_coder.high)
            np.testing.assert_array_equal(
                loaded_ctrl.tile_coder.bins_per_dim, controller.tile_coder.bins_per_dim
            )
            self.assertEqual(loaded_ctrl.num_tilings, controller.num_tilings)
            np.testing.assert_allclose(loaded_ctrl.get_q_values(test_state), expected_q)

            # Verify legacy v1 checkpoint without metadata raises ValueError
            legacy_path = os.path.join(tmpdir, "legacy_v1.npz")
            np.savez_compressed(legacy_path, weights=np.zeros((16, 6, 6, 6, 6, 8, 8, 25)))
            with self.assertRaises(ValueError):
                loaded_ctrl.load(legacy_path)


if __name__ == "__main__":
    unittest.main()
