import os

import numpy as np

from sim.controllers.base import BaseController


class TileCoder:
    """
    Multi-grid offset tilings feature extractor for 6D heading-aligned planar quadrotor state:
    s_planar = [e_fwd, e_z, v_fwd, v_z, theta, q]
    """

    def __init__(
        self,
        low: tuple[float, ...] = (-1.5, -1.5, -2.5, -2.5, -0.9, -4.0),
        high: tuple[float, ...] = (1.5, 1.5, 2.5, 2.5, 0.9, 4.0),
        bins_per_dim: tuple[int, ...] = (4, 4, 4, 4, 4, 4),
        num_tilings: int = 16,
    ):
        self.low = np.array(low, dtype=np.float32)
        self.high = np.array(high, dtype=np.float32)
        self.bins_per_dim = np.array(bins_per_dim, dtype=np.int32)
        self.num_tilings = int(num_tilings)

        if self.low.shape != self.high.shape or self.low.shape != self.bins_per_dim.shape:
            raise ValueError(
                "low, high, and bins_per_dim must have matching dimensionality."
            )
        if self.num_tilings <= 0:
            raise ValueError("num_tilings must be positive.")

        self.tile_widths = (self.high - self.low) / np.maximum(
            self.bins_per_dim - 1, 1
        )

        # Asymmetric displacement multipliers across the 6 dimensions (Sutton & Barto Ch. 9.5.4)
        self.displacements = np.array([1, 3, 5, 7, 9, 11], dtype=np.int32)

        # Precompute tiling offsets in [0, tile_widths[d])
        self.offsets = np.zeros((self.num_tilings, len(self.low)), dtype=np.float32)
        for t in range(self.num_tilings):
            for d in range(len(self.low)):
                self.offsets[t, d] = (
                    ((t * self.displacements[d]) % self.num_tilings)
                    / float(self.num_tilings)
                ) * self.tile_widths[d]

        self.t_indices = np.arange(self.num_tilings, dtype=np.int32)

    def _compute_coords(self, state_6d: np.ndarray) -> np.ndarray:
        """Clip state_6d to [low, high] and map each tiling to integer bin coordinates."""
        s = np.clip(np.asarray(state_6d, dtype=np.float32), self.low, self.high)
        coords = np.floor((s - self.low + self.offsets) / self.tile_widths).astype(
            np.int32
        )
        return np.clip(coords, 0, self.bins_per_dim - 1)

    def get_tiles(self, state_6d: np.ndarray) -> list[tuple]:
        """
        Return the active index tuples (t, b0, b1, b2, b3, b4, b5) for all tilings.
        """
        coords = self._compute_coords(state_6d)
        return [
            (
                t,
                int(coords[t, 0]),
                int(coords[t, 1]),
                int(coords[t, 2]),
                int(coords[t, 3]),
                int(coords[t, 4]),
                int(coords[t, 5]),
            )
            for t in range(self.num_tilings)
        ]

    def get_tile_indices(self, state_6d: np.ndarray) -> tuple:
        """
        Fast tensor indexing tuple for numpy: (t_indices, b0, b1, b2, b3, b4, b5).
        """
        coords = self._compute_coords(state_6d)
        return (
            self.t_indices,
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            coords[:, 3],
            coords[:, 4],
            coords[:, 5],
        )


class PlanarTileQController(BaseController):
    """
    Pure pitch + collective-thrust Linear Semi-Gradient Q-Learning controller with Tile Coding.
    Uses zero PID stabilization: motor mixer symmetry keeps roll and yaw torques zero.
    """

    def __init__(
        self,
        mass: float,
        dt: float = 0.02,
        num_tilings: int = 16,
        bins_per_dim: tuple[int, ...] = (4, 4, 4, 4, 4, 4),
        alpha: float = 0.20,
        gamma: float = 0.98,
        epsilon: float = 0.25,
        delta_thrust_levels: tuple[float, ...] = (-0.35, -0.15, 0.0, 0.15, 0.35),
        pitch_cmd_levels: tuple[float, ...] = (-0.12, -0.06, 0.0, 0.06, 0.12),
        init_q: float = 0.0,
        training: bool = True,
    ):
        self.mass = mass
        self.dt = dt
        self.num_tilings = int(num_tilings)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.training = training

        # Discrete grid of (delta_thrust, pitch_cmd) pairs (default 5x5 = 25 actions)
        thrust_levels = np.asarray(delta_thrust_levels, dtype=np.float32)
        pitch_levels = np.asarray(pitch_cmd_levels, dtype=np.float32)
        self.action_table = np.array(
            [
                [dt_val, pc_val]
                for dt_val in thrust_levels
                for pc_val in pitch_levels
            ],
            dtype=np.float32,
        )
        self.num_actions = len(self.action_table)

        # Feature extractor
        self.tile_coder = TileCoder(
            bins_per_dim=bins_per_dim,
            num_tilings=self.num_tilings,
        )

        # Weights table: (num_tilings, b0, b1, b2, b3, b4, b5, num_actions)
        self.weights = np.zeros(
            (self.num_tilings, *self.tile_coder.bins_per_dim, self.num_actions),
            dtype=np.float32,
        )
        if init_q != 0.0:
            self.weights.fill(float(init_q) / float(self.num_tilings))

        # Motor mixer matrix: [F_motor, roll_cmd, pitch_cmd, yaw_cmd] -> [m0, m1, m2, m3]
        self.mixer_matrix = np.array(
            [
                [1.0, 1.0, -1.0, 1.0],
                [1.0, -1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, -1.0],
            ],
            dtype=float,
        )

        # History for TD learning
        self.last_state = None
        self.last_action_idx = None

    def reset(self):
        """Reset step history between episodes."""
        self.last_state = None
        self.last_action_idx = None

    def extract_planar_state(self, obs: np.ndarray, target_state: dict) -> np.ndarray:
        """
        Extracts heading-aligned 6D planar state [e_fwd, e_z, v_fwd, v_z, theta, q]
        from 12D observation vector [x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r].
        """
        pos = obs[0:3]
        vel = obs[3:6]
        euler = obs[6:9]
        gyro = obs[9:12]
        target_pos = target_state.get("pos", np.zeros(3))

        dx = target_pos[0] - pos[0]
        dy = target_pos[1] - pos[1]
        yaw = euler[2]
        cos_y, sin_y = np.cos(yaw), np.sin(yaw)

        e_fwd = dx * cos_y + dy * sin_y
        e_z = target_pos[2] - pos[2]
        v_fwd = vel[0] * cos_y + vel[1] * sin_y
        v_z = vel[2]
        theta = euler[1]
        q = gyro[1]

        return np.array([e_fwd, e_z, v_fwd, v_z, theta, q], dtype=np.float32)

    def get_q_values(self, state_6d: np.ndarray) -> np.ndarray:
        """
        Computes Q(s, a) = sum_{t=1}^{num_tilings} w[t, tile_t(s), a] for all actions.
        """
        tile_idx = self.tile_coder.get_tile_indices(state_6d)
        return self.weights[tile_idx].sum(axis=0)

    def select_action_index(
        self, state_6d: np.ndarray, training: bool | None = None
    ) -> int:
        """
        Epsilon-greedy action selection.
        """
        if training is None:
            training = self.training

        if training and np.random.rand() < self.epsilon:
            return int(np.random.randint(0, self.num_actions))

        q_values = self.get_q_values(state_6d)
        return int(np.argmax(q_values))

    def compute_control(
        self, obs: np.ndarray, info: dict, target_state: dict
    ) -> np.ndarray:
        """
        Compute pure mixer motor thrusts from collective thrust offset and pitch torque command.
        roll_cmd = 0.0, yaw_cmd = 0.0 (zero PID).
        """
        if obs is None or len(obs) == 0:
            return np.zeros(4, dtype=np.float32)

        state_6d = self.extract_planar_state(obs, target_state)
        action_idx = self.select_action_index(state_6d, training=self.training)

        self.last_state = state_6d
        self.last_action_idx = action_idx

        delta_thrust, pitch_cmd = self.action_table[action_idx]
        hover_thrust = (self.mass * 9.81) / 4.0
        total_thrust = hover_thrust + delta_thrust

        command_vector = np.array([total_thrust, 0.0, pitch_cmd, 0.0], dtype=float)
        motor_thrusts = self.mixer_matrix @ command_vector
        return np.clip(motor_thrusts, 0.0, 7.0).astype(np.float32)

    def _apply_td_update(
        self, tile_idx: tuple, action_idx: int, td_target: float
    ) -> float:
        """Apply semi-gradient TD weight update toward td_target and return |td_error|."""
        q_current = float(self.weights[tile_idx + (action_idx,)].sum())
        td_error = td_target - q_current
        step_size = (self.alpha / float(self.num_tilings)) * td_error
        self.weights[tile_idx + (action_idx,)] += step_size
        return float(abs(td_error))

    def update(
        self,
        next_obs: np.ndarray,
        reward: float,
        terminated: bool,
        target_state: dict,
    ) -> float:
        """
        1-step semi-gradient Q-learning weight update:
        delta = R + gamma * (1 - terminated) * max_{a'} Q(S', a') - Q(S, A)
        w[tile_t(S), A] += (alpha / num_tilings) * delta
        """
        if self.last_state is None or self.last_action_idx is None:
            return 0.0

        last_tile_idx = self.tile_coder.get_tile_indices(self.last_state)
        if terminated:
            td_target = reward
        else:
            next_state_6d = self.extract_planar_state(next_obs, target_state)
            next_tile_idx = self.tile_coder.get_tile_indices(next_state_6d)
            q_next = self.weights[next_tile_idx].sum(axis=0)
            td_target = reward + self.gamma * float(np.max(q_next))

        return self._apply_td_update(last_tile_idx, self.last_action_idx, td_target)

    def update_nstep_trajectory(
        self,
        trajectory: list[tuple[np.ndarray, int, float, np.ndarray, bool]],
        n_step: int = 10,
    ) -> float:
        """
        Perform n-step semi-gradient Q-learning updates over an episode's transitions
        [(state_6d, action_idx, reward, next_state_6d, terminated), ...].
        Returns the mean absolute TD error across the episode.
        """
        if n_step < 1:
            raise ValueError("n_step must be >= 1.")
        if not trajectory:
            return 0.0

        state_tiles = [
            self.tile_coder.get_tile_indices(item[0]) for item in trajectory
        ]
        next_tiles = [
            self.tile_coder.get_tile_indices(item[3]) for item in trajectory
        ]

        total_abs_td = 0.0
        total_steps = len(trajectory)
        for k in range(total_steps):
            discounted_return = 0.0
            discount = 1.0
            end = min(total_steps, k + n_step)
            boot_tile_idx = None

            for j in range(k, end):
                discounted_return += discount * trajectory[j][2]
                discount *= self.gamma
                if trajectory[j][4]:
                    boot_tile_idx = None
                    break
            else:
                boot_tile_idx = next_tiles[end - 1]

            if boot_tile_idx is not None:
                q_boot = self.weights[boot_tile_idx].sum(axis=0)
                discounted_return += discount * float(np.max(q_boot))

            total_abs_td += self._apply_td_update(
                state_tiles[k], trajectory[k][1], discounted_return
            )

        return float(total_abs_td / float(total_steps))

    def save(self, filepath: str):
        """Save weights table and tile-coder / action-space metadata to compressed .npz."""
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        np.savez_compressed(
            filepath,
            weights=self.weights,
            action_table=self.action_table,
            low=self.tile_coder.low,
            high=self.tile_coder.high,
            bins_per_dim=self.tile_coder.bins_per_dim,
            num_tilings=np.array(self.tile_coder.num_tilings, dtype=np.int32),
        )

    def load(self, filepath: str):
        """Load weights table and reconstruct TileCoder / action_table from saved metadata."""
        required_keys = (
            "weights",
            "action_table",
            "low",
            "high",
            "bins_per_dim",
            "num_tilings",
        )
        with np.load(filepath) as data:
            missing = [k for k in required_keys if k not in data]
            if missing:
                raise ValueError(
                    f"Checkpoint '{filepath}' is missing required v2 metadata keys: {missing}. "
                    "Legacy v1 checkpoints without tile-coder metadata are incompatible."
                )

            weights = np.array(data["weights"], dtype=np.float32)
            action_table = np.array(data["action_table"], dtype=np.float32)
            low = tuple(float(x) for x in data["low"])
            high = tuple(float(x) for x in data["high"])
            bins_per_dim = tuple(int(x) for x in data["bins_per_dim"])
            num_tilings = int(np.asarray(data["num_tilings"]).item())

        if action_table.ndim != 2 or action_table.shape[1] != 2:
            raise ValueError(
                f"Invalid action_table shape {action_table.shape} in '{filepath}'; expected (N, 2)."
            )

        expected_shape = (num_tilings, *bins_per_dim, len(action_table))
        if weights.shape != expected_shape:
            raise ValueError(
                f"Weights shape {weights.shape} in '{filepath}' does not match metadata shape {expected_shape}."
            )

        self.tile_coder = TileCoder(
            low=low,
            high=high,
            bins_per_dim=bins_per_dim,
            num_tilings=num_tilings,
        )
        self.num_tilings = num_tilings
        self.action_table = action_table
        self.num_actions = len(action_table)
        self.weights = weights
        self.reset()
