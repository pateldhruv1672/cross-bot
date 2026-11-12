"""Sensor noise models with their sources.

IMU (per axis, continuous-time parameters as in Kalibr / the IEEE-STD-952 Allan model):
    measurement = truth + bias + n_white,  n_white ~ N(0, (noise_density / sqrt(dt))^2)
    bias_{k+1}  = bias_k + N(0, (random_walk * sqrt(dt))^2)
noise_density is the datasheet "noise density" (rate noise spectral density). Datasheets do not give the bias random
walk; those values are marked as estimates in the suite YAML.

Lidar: Gaussian range noise along the ray with the vendor's 1-sigma range precision, then the vendor's near/far
limits are applied. Isaac's RTX lidar already applies rangeAccuracyM from the profile, so use LidarRangeNoise only on
non-RTX clouds (or with sigma 0) to avoid double noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

G0 = 9.80665  # standard gravity [m/s^2]
DEG = np.pi / 180.0

# Datasheet noise densities. gyro in rad/s/sqrt(Hz), accel in m/s^2/sqrt(Hz).
DATASHEETS = {
    # TDK InvenSense ICM-40609-D (Livox MID-360 built-in IMU): gyro 4.5 mdps/sqrt(Hz), accel 100 ug/sqrt(Hz)
    "ICM-40609-D": {"gyro_noise_density": 4.5e-3 * DEG, "accel_noise_density": 100e-6 * G0,
                    "source": "https://invensense.tdk.com/products/6-axis/icm-40609-d/ (DS-000330 v1.2)"},
    # Bosch BMI055 (Intel RealSense D435i IMU): gyro 0.014 deg/s/sqrt(Hz), accel 150 ug/sqrt(Hz)
    "BMI055": {"gyro_noise_density": 0.014 * DEG, "accel_noise_density": 150e-6 * G0,
               "source": "https://www.mouser.com/datasheet/2/783/BST-BMI055-DS000-08-786482.pdf"},
}


@dataclass
class ImuNoiseModel:
    gyro_noise_density: float          # rad/s/sqrt(Hz)
    accel_noise_density: float         # m/s^2/sqrt(Hz)
    gyro_random_walk: float = 0.0      # rad/s^2/sqrt(Hz)  (bias random walk)
    accel_random_walk: float = 0.0     # m/s^3/sqrt(Hz)
    gyro_bias_init_std: float = 0.0    # rad/s, turn-on bias
    accel_bias_init_std: float = 0.0   # m/s^2
    seed: Optional[int] = None

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.gyro_bias = self.rng.normal(0.0, self.gyro_bias_init_std, 3)
        self.accel_bias = self.rng.normal(0.0, self.accel_bias_init_std, 3)

    @classmethod
    def from_spec(cls, spec: dict, seed: Optional[int] = None) -> "ImuNoiseModel":
        """spec keys (SI units): gyro_noise_density, accel_noise_density, gyro_random_walk, accel_random_walk,
        gyro_bias_init_std, accel_bias_init_std; or chip: <name in DATASHEETS> plus optional overrides."""
        base = dict(DATASHEETS.get(spec.get("chip", ""), {}))
        base.update({k: v for k, v in spec.items() if k not in ("chip", "source", "status", "notes")})
        base.pop("source", None)
        keys = ("gyro_noise_density", "accel_noise_density", "gyro_random_walk", "accel_random_walk",
                "gyro_bias_init_std", "accel_bias_init_std")
        return cls(**{k: float(base[k]) for k in keys if k in base}, seed=seed)

    def apply(self, gyro: np.ndarray, accel: np.ndarray, dt: float):
        """One sample. gyro [rad/s] and accel [m/s^2] are ideal body-frame readings; dt is the IMU sample period."""
        if dt <= 0:
            raise ValueError("dt must be > 0")
        sg = self.gyro_noise_density / np.sqrt(dt)
        sa = self.accel_noise_density / np.sqrt(dt)
        self.gyro_bias = self.gyro_bias + self.rng.normal(0.0, self.gyro_random_walk * np.sqrt(dt), 3)
        self.accel_bias = self.accel_bias + self.rng.normal(0.0, self.accel_random_walk * np.sqrt(dt), 3)
        g = np.asarray(gyro, dtype=float) + self.gyro_bias + self.rng.normal(0.0, sg, 3)
        a = np.asarray(accel, dtype=float) + self.accel_bias + self.rng.normal(0.0, sa, 3)
        return g, a


@dataclass
class LidarRangeNoise:
    sigma_m: float
    near_m: float
    far_m: float
    seed: Optional[int] = None

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def apply(self, xyz: np.ndarray):
        """xyz: (N,3) points in the sensor frame. Returns (noisy points, keep mask) with out-of-range points removed."""
        xyz = np.asarray(xyz, dtype=np.float64)
        r = np.linalg.norm(xyz, axis=1)
        valid = r > 0
        dirs = np.zeros_like(xyz)
        dirs[valid] = xyz[valid] / r[valid, None]
        rn = r + self.rng.normal(0.0, self.sigma_m, r.shape)
        keep = valid & (rn >= self.near_m) & (rn <= self.far_m)
        return dirs[keep] * rn[keep, None], keep


def ideal_accelerometer(R_world_body: np.ndarray, accel_world: np.ndarray) -> np.ndarray:
    """Specific force measured by a body-fixed accelerometer: R^T (a - g), g = (0, 0, -9.80665). At rest it reads +g up."""
    return np.asarray(R_world_body).T @ (np.asarray(accel_world, dtype=float) - np.array([0.0, 0.0, -G0]))
