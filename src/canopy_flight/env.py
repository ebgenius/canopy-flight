"""Gymnasium environment. Actions are additive motor thrusts in newtons."""

import gymnasium as gym
import mujoco as mj
import numpy as np
from gymnasium import spaces

from .control import allocate
from .navigation import Navigator
from .scene import DT, MAX_THRUST, Course, build

STEPS = 5
PLAN_INTERVAL = 5


class FlightEnv(gym.Env):
    def __init__(self, *, speed=7.0, payload=0.0, policy=None, adapter=None, timeout=20.0):
        if not 4 <= speed <= 15:
            raise ValueError("speed must be 4 to 15 m/s")
        if adapter is not None and adapter.payload != payload:
            raise ValueError("Adapter mass mismatch")
        self.speed = speed
        self.payload = payload
        self.policy = policy
        self.adapter = adapter
        self.timeout = timeout
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = spaces.Dict(
            {
                "state": spaces.Box(-np.inf, np.inf, (13,), np.float32),
                "imu": spaces.Box(-np.inf, np.inf, (6,), np.float32),
                "slide": spaces.Box(-np.inf, np.inf, (2,), np.float32),
                "goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),
                "touch": spaces.Box(0.0, np.inf, (1,), np.float32),
                "depth": spaces.Box(0.0, 20.0, (48, 80), np.float32),
                "depth_age": spaces.Box(0.0, np.inf, (1,), np.float32),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.course = Course.forest(int(self.np_random.integers(2**31)))
        self.m = build(self.course, self.payload)
        self.d = mj.MjData(self.m)
        mj.mj_forward(self.m, self.d)
        self.nav = Navigator(self.course, self.speed, self.policy)
        self.nav.plan(self.m, self.d, 0)
        self.tick = self.gates = 0
        self.peak = self.touch = self.error_sum = self.depth_time = 0.0
        self.done = False
        return self.observe(), {}

    def observe(self):
        d = self.d
        target = self.course.gates[min(self.gates, len(self.course.gates) - 1)]
        return {
            "state": np.concatenate((d.qpos[:7], d.qvel[:6])).astype(np.float32),
            "imu": np.concatenate((d.sensor("accel").data, d.sensor("gyro").data)).astype(
                np.float32
            ),
            "slide": np.array([d.qpos[7], d.qvel[6]] if self.payload else [0, 0], np.float32),
            "goal": (target - d.qpos[:3]).astype(np.float32),
            "touch": np.array([self.touch], np.float32),
            "depth": self.nav.depth.copy(),
            "depth_age": np.array([self.d.time - self.depth_time], np.float32),
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("reset after episode termination")
        if not self.action_space.contains(action):
            raise ValueError("Expected four float32 residuals in [-1, 1] N")
        d, m = self.d, self.m
        before = d.qpos[:3].copy()
        self.touch = 0.0
        old = self.gates
        reason = "running"
        for sub in range(STEPS):
            elapsed = ((self.tick % PLAN_INTERVAL) * STEPS + sub + 1) * DT
            ref = self.nav.advance(elapsed)
            command, self.thrust = allocate(d, ref, self.adapter)
            d.ctrl[:4] = np.clip(command + action, 0.0, MAX_THRUST)
            if self.payload:
                d.ctrl[4] = 0.09 * np.sin(3 * d.time)
            prev = d.qpos[:3].copy()
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
            self.peak = max(self.peak, float(np.linalg.norm(d.qvel[:3])))
            self.touch = max(self.touch, float(d.sensor("touch").data[0]))
            if d.ncon:
                reason = "contact"
                break
            if d.body("quad").xmat[8] <= 0:
                reason = "inverted"
                break
            if self.course.crossed(self.gates, prev, d.qpos[:3]):
                self.gates += 1
                if self.gates == len(self.course.gates):
                    reason = "finished"
                    break
            elif d.qpos[0] >= self.course.gates[self.gates][0]:
                reason = "missed_gate"
                break
        self.tick += 1
        error = float(np.linalg.norm(d.qpos[:3] - ref[0]))
        self.error_sum += error**2
        terminated = reason != "running"
        truncated = not terminated and d.time + 1e-9 >= self.timeout
        if truncated:
            reason = "timeout"
        self.done = terminated or truncated
        if not self.done and self.tick % PLAN_INTERVAL == 0:
            self.nav.plan(m, d, self.gates)
            self.depth_time = d.time
        reward = float(
            d.qpos[0] - before[0] + 5 * (self.gates - old) - 0.1 * error - 0.01 * (action @ action)
        )
        if terminated and reason != "finished":
            reward -= 20
        info = {
            "result": reason,
            "gates": self.gates,
            "seconds": round(d.time, 4),
            "peak_mps": round(self.peak, 3),
            "tracking_rmse_m": round((self.error_sum / self.tick) ** 0.5, 5),
            "plans": self.nav.plans,
        }
        return self.observe(), reward, terminated, truncated, info
