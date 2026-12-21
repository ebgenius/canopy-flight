"""Trajectory tracking, wrench allocation and payload-specific residual learning."""

from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from .scene import ARM, MASS, MAX_THRUST, REACTION, ROTORS

GRAVITY = np.array([0.0, 0.0, 9.81])
MIX = np.linalg.inv(
    np.array([np.ones(4), ARM * ROTORS[:, 1], -ARM * ROTORS[:, 0], REACTION * ROTORS[:, 2]])
)


@dataclass
class Adapter:
    payload: float
    weights: np.ndarray

    @staticmethod
    def features(collective, slide):
        return np.array([collective, collective * slide])

    def residual(self, collective, slide):
        return self.features(collective, slide) @ self.weights

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez(stream, version=1, payload=self.payload, weights=self.weights)

    @classmethod
    def load(cls, path, payload):
        with np.load(path, allow_pickle=False) as archive:
            weights = archive["weights"]
            if (
                archive["version"] != 1
                or archive["payload"] != payload
                or weights.shape != (2, 4)
                or not np.isfinite(weights).all()
            ):
                raise ValueError("Adapter version, mass or weights mismatch")
            return cls(payload, weights)


def fit_adapter(model, samples):
    """Distill inverse-dynamics thrust and torque corrections at sampled flight loads."""
    data = mj.MjData(model)
    features, targets = [], []
    for thrust, slide in samples:
        data.qpos[7] = slide
        mj.mj_forward(model, data)
        data.qacc[:] = 0
        data.qacc[2] = thrust / MASS - GRAVITY[2]
        mj.mj_inverse(model, data)
        features.append(Adapter.features(thrust, slide))
        targets.append(data.qfrc_inverse[2:6] - [thrust, 0, 0, 0])
    weights, _, rank, _ = np.linalg.lstsq(features, targets, rcond=None)
    if rank != 2:
        raise ValueError("Training requires different carriage positions")
    return Adapter(float(model.body("carriage").mass[0]), weights)


def allocate(data, reference, adapter=None):
    position, velocity, accel = reference
    desired = accel + GRAVITY + 16 * (position - data.qpos[:3]) + 7 * (velocity - data.qvel[:3])
    # Keep vertical authority when the depth planner asks for a steep descent.
    desired[2] = max(desired[2], 6.0)
    desired[:2] *= min(1.0, 1.35 * desired[2] / max(1e-8, np.linalg.norm(desired[:2])))
    rot = data.body("quad").xmat.reshape(3, 3)
    z = desired / max(1e-8, np.linalg.norm(desired))
    y = np.array([0.0, z[2], -z[1]])
    y /= max(1e-8, np.linalg.norm(y))
    target = np.column_stack(([y[1] * z[2] - y[2] * z[1], y[2] * z[0], -y[1] * z[0]], y, z))
    skew = rot.T @ target - target.T @ rot
    error = 0.5 * skew[[2, 0, 1], [1, 2, 0]]
    torque = error * [12.0, 12.0, 2.0] - data.qvel[3:6] * [0.56, 0.56, 0.31]
    thrust = MASS * (rot[:, 2] @ desired)
    wrench = np.array([thrust, *torque])
    if adapter is not None:
        wrench += adapter.residual(thrust, data.qpos[7])
    return mix(wrench), thrust


def mix(wrench):
    """Preserve collective and tilt authority before allocating reaction torque."""
    base = MIX[:, :3] @ wrench[:3]
    yaw = MIX[:, 3] * wrench[3]
    if np.min(base) < 0 or np.max(base) > MAX_THRUST:
        return np.clip(base, 0.0, MAX_THRUST)
    available = np.where(yaw > 0, MAX_THRUST - base, base)
    scale = min(1.0, np.min(available / np.maximum(np.abs(yaw), 1e-12)))
    return base + yaw * scale
