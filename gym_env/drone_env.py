from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation as R

from gym_env.core.sim_loop import SimLoop
from gym_env.core.state import *
from gym_env.modules.fault import FaultModule
from gym_env.modules.mujoco_dynamics import MujocoDynamicsModule
from gym_env.modules.sensors import SensorModule
from gym_env.modules.wind import WindModule
from gym_env.sim_config import SimConfig

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def load_model(xml_name="quadrotor.xml"):
    """
    Load model from xml file and extract the mujoco MjData object.

    :param xml_name: name of the xml model you want to load
    """
    xml_path = ASSETS / xml_name
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    return model, data


def launch_viewer(model, data):
    return mujoco.viewer.launch_passive(model, data)


class DroneEnv(gym.Env):
    """Custom Gymnasium environment for quadrotor control failure simulation."""

    # metadata = {"render_modes": ["human"]}
    def init_modules(
        self,
    ):
        """
        Initialize sim modules with shared state objects.

        Pipeline Data Flow

        FaultModule

        - Intercepts commands, applies actuator loss or scaling failures.
        - Writes modified motor commands to VehicleState, which MujocoDynamicsModule applies immediately after

        MujocoDynamicsModule

        - Steps MuJoCo physics.
        - Writes Ground Truth (true position, velocity, orientation quaternion, acceleration, and angular velocity) to VehicleState.

        SensorModule

        - Reads Ground Truth from VehicleState.
        - Applies noise, biases, latency, and drift.
        - Writes Sensor Data to VehicleState.

        RewardModule

        - Computes reward for RL purposes
        """

        # fault module
        self.fault_module = FaultModule(
            actuator_state=self.state_board.actuator_state,
            fault_status=self.state_board.fault_status,
        )
        self.sim_loop.add_module(self.fault_module)
        # wind module
        self.wind_module = WindModule(
            wind_state=self.state_board.wind_state,
            dynamics_state=self.state_board.dynamics_state,
        )
        self.sim_loop.add_module(self.wind_module)
        # dynamics module
        self.dynamics_module = MujocoDynamicsModule(
            model=self.mj_model,
            data=self.mj_data,
            dynamics_state=self.state_board.dynamics_state,
            actuator_state=self.state_board.actuator_state,
            wind_state=self.state_board.wind_state,
        )
        self.sim_loop.add_module(self.dynamics_module)

        # sensor module
        self.sensor_module = SensorModule(
            dynamics_state=self.state_board.dynamics_state,
            sensor_data=self.state_board.sensor_data,
        )
        self.sim_loop.add_module(self.sensor_module)

    def apply_init_config(
        self,
        config: SimConfig,
    ):
        self.mj_data.qpos[0:3] = config.position
        self.mj_data.qpos[3:7] = config.quat
        self.mj_data.qvel[0:3] = config.velocity

        mujoco.mj_forward(self.mj_model, self.mj_data)

        # sync state board to new initial data
        self.state_board.dynamics_state.position[:] = self.mj_data.qpos[0:3]
        quat_wxyz = self.mj_data.qpos[3:7]
        self.state_board.dynamics_state.quaternion[:] = quat_wxyz
        quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        self.state_board.dynamics_state.euler_angles[:] = R.from_quat(
            quat_xyzw
        ).as_euler("xyz")
        self.state_board.dynamics_state.linear_velocity[:] = self.mj_data.qvel[0:3]
        self.state_board.dynamics_state.angular_velocity[:] = self.mj_data.qvel[3:6]

        # forward wind force into WindState and WindModule
        self.state_board.wind_state.force[:] = config.wind_force
        if hasattr(self, "wind_module"):
            self.wind_module.reset(config.wind_force)

    def generate_init_config(self, options: dict | None = None) -> SimConfig:
        return SimConfig.sample(rng=self.np_random, options=options)

    def __init__(
        self,
        render: bool | None,
        model,
        data,
        fault_prob=0.4,
        substeps: int = 10,
        reward_mode: str = "simple_xyz",
    ):
        super().__init__()
        if reward_mode not in ("simple_xyz", "dense_planar"):
            raise ValueError(
                f"Unsupported reward_mode '{reward_mode}'. Expected 'simple_xyz' or 'dense_planar'."
            )

        # Action: 4 motor thrusts in [0.0, 7.0] N
        self.action_space = gym.spaces.Box(
            low=0.0, high=7.0, shape=(4,), dtype=np.float32
        )
        # Observation: position + velocity + orientation + angular rates
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32
        )

        self.fault_prob = fault_prob
        self.substeps = substeps
        self.reward_mode = reward_mode
        self.noiseless_obs = False
        self.episode_start_yaw = 0.0
        self.max_sim_time_ms = 10_000
        self.sim_timestamp = 0

        # Load MuJoCo model
        self.mj_model = model
        self.mj_data = data
        viewer = launch_viewer(self.mj_model, self.mj_data) if render else None

        self.sim_loop = SimLoop(viewer)
        self.state_board = StateBoard()
        self.init_modules()
        self.apply_init_config(self.generate_init_config())

        print("Gym env initialization complete")

    def set_target(self, target_state: dict):
        if "pos" in target_state and target_state["pos"] is not None:
            self.state_board.control_targets.target_pos[:] = target_state["pos"]
        if "yaw" in target_state and target_state["yaw"] is not None:
            self.state_board.control_targets.target_attitude[2] = target_state["yaw"]

    def _setup_fault(self, options: dict | None = None):
        fault_index = -1
        fault_start_time = -1
        inject_fault = self.np_random.random() < self.fault_prob
        if inject_fault:
            fault_index = int(self.np_random.integers(0, 4))
            fault_start_time = float(self.np_random.uniform(1000, 5000))

        if options and "fault_start_time" in options:
            inject_fault = True
            fault_index = options.get("fault_index", 0)
            fault_start_time = options["fault_start_time"]

        if inject_fault:
            self.state_board.fault_status.fault_active = True
            thrusts = np.ones(4, dtype=float)
            thrusts[fault_index] = 0.0
            self.state_board.fault_status.actuator_effectiveness[:] = thrusts
            self.state_board.fault_status.fault_start_time = fault_start_time

    def _apply_facing_goal_init(self, options: dict):
        """
        Initialize drone in a yaw-aligned vertical plane facing target_pos with
        zero roll and zero out-of-plane lateral/angular velocity.
        """
        target_pos = self.state_board.control_targets.target_pos

        # Preserve compatibility with legacy v1 pos_bound option if provided
        default_horiz = (
            (0.0, float(options["pos_bound"])) if "pos_bound" in options else (0.2, 1.0)
        )
        default_z = (
            (-float(options["pos_bound"]), float(options["pos_bound"]))
            if "pos_bound" in options
            else (-0.8, 0.2)
        )

        horiz_dist_range = options.get("horiz_dist_range", default_horiz)
        z_offset_range = options.get("z_offset_range", default_z)
        azimuth_range = options.get("azimuth_range", (np.pi, np.pi))
        vel_fwd_range = options.get("vel_fwd_range", (-0.15, 0.15))
        vel_z_range = options.get("vel_z_range", (-0.15, 0.15))
        pitch_bound = float(options.get("pitch_bound", 0.12))
        pitch_rate_bound = float(options.get("pitch_rate_bound", 0.15))

        r_horiz = float(self.np_random.uniform(*horiz_dist_range))
        az = float(self.np_random.uniform(*azimuth_range))

        x_init = float(target_pos[0] + r_horiz * np.cos(az))
        y_init = float(target_pos[1] + r_horiz * np.sin(az))
        z_init = float(target_pos[2] + self.np_random.uniform(*z_offset_range))

        dx_to_goal = float(target_pos[0] - x_init)
        dy_to_goal = float(target_pos[1] - y_init)
        if np.hypot(dx_to_goal, dy_to_goal) < 1e-6:
            yaw_init = 0.0
        else:
            yaw_init = float(np.arctan2(dy_to_goal, dx_to_goal))

        pitch_init = float(self.np_random.uniform(-pitch_bound, pitch_bound))
        pitch_rate_init = float(
            self.np_random.uniform(-pitch_rate_bound, pitch_rate_bound)
        )
        v_fwd_init = float(self.np_random.uniform(*vel_fwd_range))
        v_z_init = float(self.np_random.uniform(*vel_z_range))

        # Intrinsic Z-Y-X quaternion R_z(yaw_init) * R_y(pitch_init) * R_x(0) in [w, x, y, z]
        half_yaw = 0.5 * yaw_init
        half_pitch = 0.5 * pitch_init
        qw = float(np.cos(half_yaw) * np.cos(half_pitch))
        qx = float(-np.sin(half_yaw) * np.sin(half_pitch))
        qy = float(np.cos(half_yaw) * np.sin(half_pitch))
        qz = float(np.sin(half_yaw) * np.cos(half_pitch))
        quat = np.array([qw, qx, qy, qz], dtype=float)

        vx = float(v_fwd_init * np.cos(yaw_init))
        vy = float(v_fwd_init * np.sin(yaw_init))
        vz = float(v_z_init)

        self.mj_data.qpos[0:3] = [x_init, y_init, z_init]
        self.mj_data.qpos[3:7] = quat
        self.mj_data.qvel[0:3] = [vx, vy, vz]
        self.mj_data.qvel[3:6] = [0.0, pitch_rate_init, 0.0]

        mujoco.mj_forward(self.mj_model, self.mj_data)

        # Sync state board dynamics state
        dyn = self.state_board.dynamics_state
        dyn.position[:] = self.mj_data.qpos[0:3]
        quat_wxyz = self.mj_data.qpos[3:7]
        dyn.quaternion[:] = quat_wxyz
        quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        dyn.euler_angles[:] = R.from_quat(quat_xyzw).as_euler("xyz")
        dyn.linear_velocity[:] = self.mj_data.qvel[0:3]
        dyn.angular_velocity[:] = self.mj_data.qvel[3:6]

        self.episode_start_yaw = yaw_init

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sim_timestamp = 0
        mujoco.mj_resetData(self.mj_model, self.mj_data)

        self.noiseless_obs = bool(
            options.get("disable_sensor_noise", False) if options else False
        )

        # call self.state_board.reset()
        self.state_board.reset()
        self._setup_fault(options=options)

        # sample episode configuration
        config = SimConfig.sample(rng=self.np_random, options=options)

        # apply config and reset simulation modules cleanly
        self.apply_init_config(config)
        for module in self.sim_loop.modules:
            if isinstance(module, SensorModule):
                module.reset(rng=self.np_random)
            else:
                module.reset()

        if options and options.get("disable_wind", False):
            self.wind_module.set_constant_wind(np.zeros(3))

        if options and (
            options.get("facing_goal_init", False)
            or options.get("planar_init", False)
        ):
            self._apply_facing_goal_init(options)
        else:
            self.episode_start_yaw = float(
                self.state_board.dynamics_state.euler_angles[2]
            )

        # evaluate initial sensor readings and return (obs, info)
        self.sensor_module.HandleDispatch(0)

        return self._get_obs(), self._get_info()

    def step(self, action):
        self.state_board.actuator_state.motor_thrusts[:] = np.clip(action, 0.0, 7.0)
        for _ in range(self.substeps):
            if self.sim_loop.viewer and not self.sim_loop.viewer.is_running():
                break
            self.sim_loop.step(self.sim_timestamp)
            self.sim_timestamp += 2
        obs = self._get_obs()
        terminated = self._check_done()
        reward = self._compute_reward()
        truncated = self.sim_timestamp >= self.max_sim_time_ms
        return obs, reward, terminated, truncated, self._get_info()

    def _get_obs(self):
        """
        State in the form of:
        [x, y, z, vx, vy, vz, roll, pitch, yaw, roll rate, pitch rate, yaw_rate]
        """
        if self.noiseless_obs:
            dyn = self.state_board.dynamics_state
            return np.concatenate(
                [
                    dyn.position,
                    dyn.linear_velocity,
                    dyn.euler_angles,
                    dyn.angular_velocity,
                ]
            ).astype(np.float32)

        sensors = self.state_board.sensor_data
        obs = np.concatenate(
            [
                sensors.gps_position,
                sensors.gps_velocity,
                sensors.estimated_attitude,
                sensors.imu_gyro,
            ]
        ).astype(np.float32)

        return obs

    def _is_crashed(self) -> bool:
        dyn = self.state_board.dynamics_state
        target = self.state_board.control_targets.target_pos
        dist = float(np.linalg.norm(dyn.position - target))
        theta = dyn.euler_angles[1]
        phi = dyn.euler_angles[0]
        return bool(dist > 2.5 or abs(theta) > 1.2 or abs(phi) > 1.0)

    def _compute_reward(self) -> float:
        dyn = self.state_board.dynamics_state
        target = self.state_board.control_targets.target_pos

        if self.reward_mode == "simple_xyz":
            if self._is_crashed():
                return -200.0
            return -float(np.linalg.norm(dyn.position - target))

        # dense_planar (v1 6-term reward preserved for comparison)
        ex = dyn.position[0] - target[0]
        ez = dyn.position[2] - target[2]
        vx = dyn.linear_velocity[0]
        vz = dyn.linear_velocity[2]
        theta = dyn.euler_angles[1]
        q = dyn.angular_velocity[1]

        reward = 2.0 - (
            2.5 * (ex**2)
            + 4.0 * (ez**2)
            + 0.3 * (vx**2)
            + 0.5 * (vz**2)
            + 2.0 * (theta**2)
            + 0.1 * (q**2)
        )

        if abs(ex) < 0.1 and abs(ez) < 0.1 and abs(theta) < 0.1:
            reward += 2.0

        if self._is_crashed():
            reward -= 50.0

        return float(reward)

    def _check_done(self) -> bool:
        if self.sim_loop.viewer and not self.sim_loop.viewer.is_running():
            return True
        return self._is_crashed()

    def _get_info(self) -> dict:
        dyn = self.state_board.dynamics_state
        target = self.state_board.control_targets.target_pos
        fault = self.state_board.fault_status

        dx = float(dyn.position[0] - target[0])
        dy = float(dyn.position[1] - target[1])
        ez = float(dyn.position[2] - target[2])
        dist = float(np.linalg.norm(dyn.position - target))
        lat_drift = float(
            abs(
                -dx * np.sin(self.episode_start_yaw)
                + dy * np.cos(self.episode_start_yaw)
            )
        )
        fault_triggered = bool(
            fault.fault_active
            and fault.fault_start_time >= 0
            and self.sim_timestamp >= fault.fault_start_time
        )

        return {
            # Existing keys (preserved for train_planar_q.py compatibility)
            "pos": dyn.position.copy(),
            "target_pos": target.copy(),
            "ex": dx,
            "ez": ez,
            "dist": dist,
            "lat_drift": lat_drift,
            "pitch": float(dyn.euler_angles[1]),
            "roll": float(dyn.euler_angles[0]),
            # Ground-truth kinematics & clock
            "sim_time": self.sim_timestamp / 1000.0,
            "true_pos": dyn.position.copy(),
            "true_vel": dyn.linear_velocity.copy(),
            "true_euler": dyn.euler_angles.copy(),
            "true_rates": dyn.angular_velocity.copy(),
            # Actuator, fault, wind, and termination diagnostics
            "actual_motor_thrusts": self.state_board.actuator_state.motor_thrusts.copy(),
            "fault_active": bool(fault.fault_active),
            "fault_triggered": fault_triggered,
            "fault_start_time": float(fault.fault_start_time) / 1000.0 if fault.fault_start_time else np.nan,
            "actuator_effectiveness": fault.actuator_effectiveness.copy(),
            "wind_force": self.state_board.wind_state.force.copy(),
            "is_crashed": self._is_crashed(),
        }

    def close(self):
        """Cleanly close MuJoCo viewer and release graphics resources."""
        if hasattr(self, "sim_loop") and self.sim_loop is not None:
            self.sim_loop.close()
