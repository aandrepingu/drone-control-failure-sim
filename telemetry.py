from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class TelemetryLogger:
    """
    Lightweight evaluation telemetry logger for DroneEnv.

    Buffers per-step records in memory during rollouts and exports to Parquet
    (or CSV) on save(). Falls back to `obs` whenever ground-truth fields are
    not present in `info`, so it works immediately with your current DroneEnv.
    """

    UNITS: dict[str, str] = {
        "sim_time": "s",
        "x": "m",
        "y": "m",
        "z": "m",
        "target_x": "m",
        "target_y": "m",
        "target_z": "m",
        "err_x": "m",
        "err_y": "m",
        "err_z": "m",
        "pos_error": "m",
        "lat_drift": "m",
        "vx": "m/s",
        "vy": "m/s",
        "vz": "m/s",
        "roll": "rad",
        "pitch": "rad",
        "yaw": "rad",
        "target_yaw": "rad",
        "p": "rad/s",
        "q": "rad/s",
        "r": "rad/s",
        "m0": "N",
        "m1": "N",
        "m2": "N",
        "m3": "N",
        "wind_fx": "N",
        "wind_fy": "N",
        "wind_fz": "N",
    }

    def __init__(
        self,
        controller_name: str,
        dt: float = 0.02,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.controller_name = controller_name
        self.dt = dt
        self.metadata = metadata or {}
        self._rows: list[dict[str, Any]] = []
        self._episode: int = 0
        self._step: int = 0

    def start_episode(self, episode: int | None = None) -> None:
        """Reset per-episode step counter and advance episode index."""
        if episode is not None:
            self._episode = episode
        elif self._rows:
            self._episode += 1
        self._step = 0

    def log_step(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        target_state: dict[str, Any],
        info: dict[str, Any] | None = None,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Record a single control-rate transition after env.step(action)."""
        info = info or {}

        # Prefer ground-truth state from info if exposed; otherwise use obs
        pos = np.asarray(info.get("true_pos", obs[0:3]), dtype=float)
        vel = np.asarray(info.get("true_vel", obs[3:6]), dtype=float)
        euler = np.asarray(info.get("true_euler", obs[6:9]), dtype=float)
        rates = np.asarray(info.get("true_rates", obs[9:12]), dtype=float)

        target_pos = np.asarray(target_state.get("pos", np.zeros(3)), dtype=float)
        target_yaw = target_state.get("yaw", np.nan)
        target_yaw = np.nan if target_yaw is None else float(target_yaw)

        action_arr = np.asarray(action, dtype=float).ravel()
        pos_error = float(info.get("dist", np.linalg.norm(pos - target_pos)))
        sim_time = float(info.get("sim_time", self._step * self.dt))
        wind = np.asarray(info.get("wind_force", np.zeros(3)), dtype=float)

        row: dict[str, Any] = {
            "controller": self.controller_name,
            "episode": self._episode,
            "step": self._step,
            "sim_time": sim_time,
            # Position & tracking error
            "x": pos[0],
            "y": pos[1],
            "z": pos[2],
            "target_x": target_pos[0],
            "target_y": target_pos[1],
            "target_z": target_pos[2],
            "target_yaw": target_yaw,
            "err_x": pos[0] - target_pos[0],
            "err_y": pos[1] - target_pos[1],
            "err_z": pos[2] - target_pos[2],
            "pos_error": pos_error,
            "lat_drift": float(info.get("lat_drift", np.nan)),
            # Velocity
            "vx": vel[0],
            "vy": vel[1],
            "vz": vel[2],
            # Attitude & body rates
            "roll": euler[0],
            "pitch": euler[1],
            "yaw": euler[2],
            "p": rates[0],
            "q": rates[1],
            "r": rates[2],
            # Raw motor thrusts (N)
            "m0": action_arr[0],
            "m1": action_arr[1],
            "m2": action_arr[2],
            "m3": action_arr[3],
            # RL & disturbance context
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "fault_active": bool(info.get("fault_active", False)),
            "wind_fx": wind[0],
            "wind_fy": wind[1],
            "wind_fz": wind[2],
        }

        # Attach any run-level tags (e.g., action_grid="3x3", seed=42)
        for key, val in self.metadata.items():
            row[key] = val

        self._rows.append(row)
        self._step += 1

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows)

    def summary(self, hover_tail_steps: int = 200) -> dict[str, float]:
        """Compute quick poster-ready metrics across the logged run(s)."""
        df = self.to_dataframe()
        if df.empty:
            return {}

        tail = df.groupby("episode").tail(hover_tail_steps)
        motor_cols = ["m0", "m1", "m2", "m3"]
        action_deltas = (
            df.groupby("episode")[motor_cols].diff().abs().mean(axis=1).dropna()
        )

        return {
            "episodes": int(df["episode"].nunique()),
            "mean_steps": float(df.groupby("episode")["step"].count().mean()),
            "mean_total_reward": float(df.groupby("episode")["reward"].sum().mean()),
            "mean_min_pos_error": float(
                df.groupby("episode")["pos_error"].min().mean()
            ),
            "mean_final_pos_error": float(
                df.groupby("episode")["pos_error"].last().mean()
            ),
            "hover_pos_error_std": float(tail["pos_error"].std()),
            "hover_mean_abs_pitch": float(tail["pitch"].abs().mean()),
            "hover_mean_abs_q": float(tail["q"].abs().mean()),
            "mean_action_delta": float(action_deltas.mean())
            if len(action_deltas)
            else 0.0,
        }

    def save(self, path: str | Path, also_csv: bool = False) -> Path:
        """Write buffered telemetry to Parquet (and optionally CSV)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        df = self.to_dataframe()
        if out_path.suffix == ".csv":
            df.to_csv(out_path, index=False)
        else:
            if out_path.suffix != ".parquet":
                out_path = out_path.with_suffix(".parquet")
            df.to_parquet(out_path, index=False)
            if also_csv:
                df.to_csv(out_path.with_suffix(".csv"), index=False)

        return out_path

    def clear(self) -> None:
        self._rows.clear()
        self._episode = 0
        self._step = 0
