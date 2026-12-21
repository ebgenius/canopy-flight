"""Receding-horizon planning and a map-based reference for controlled comparisons."""

import numpy as np

from .scene import START
from .sensors import Depth


def segment(start, end, duration, dt):
    """Interpolate boundary position, velocity and acceleration with a quintic."""
    p, v, a = start
    dp, dv, da = end - np.array([p + v * duration + a * duration**2 / 2, v + a * duration, a])
    dv = dv * duration
    da = da * duration**2
    b = 10 * dp - 4 * dv + da / 2
    c = -15 * dp + 7 * dv - da
    e = 6 * dp - 3 * dv + da / 2
    u = dt / duration
    return np.array(
        [
            p + v * dt + a * dt**2 / 2 + u**3 * (b + u * c + u * u * e),
            v + a * dt + u**2 * (3 * b + 4 * u * c + 5 * u * u * e) / duration,
            a + u * (6 * b + 12 * u * c + 20 * u * u * e) / duration**2,
        ]
    )


class Navigator:
    def __init__(self, course, speed, policy=None):
        self.course = course
        self.speed = speed
        self.policy = policy
        self.reference = np.array([START, np.zeros(3), np.zeros(3)])
        self.camera = Depth()
        self.plans = 0
        self.depth = None

    def plan(self, m, d, index):
        self.start = self.reference.copy()
        p, v, a = self.start
        self.plans += 1
        self.depth = self.camera.read(m, d)
        if self.policy is None:
            # Privileged reference. Route around the centreline trunks on the left.
            knots = sorted(
                [
                    *self.course.gates,
                    *[(x, y + 1.9, 3.0) for x, y, _ in self.course.trees if abs(y) < 3],
                ]
            )
            self.knots = [*knots, (80.0, 0.0, 3.0)]
            self.offset = d.time
        else:
            goal = np.array(self.course.gates[index]) - p
            goal[0] = max(goal[0], 6.0)
            states, costs = self.policy.predict(self.depth, Depth.frame(d), v, a, goal, self.speed)
            self.duration = 10.0 / self.speed
            # Penalize predicted gate error only inside the last planning horizon.
            distance = self.course.gates[index][0] - p[0]
            if 0 < distance < 11 and v[0] > 1:
                fraction = min(1.0, distance / (v[0] * self.duration))
                miss = states[:, 0, 1:] * fraction - goal[1:]
                costs = costs + 0.25 * np.linalg.norm(miss, axis=1)
            self.end = states[costs.argmin()].copy()
            self.end[0] += p

    def advance(self, elapsed):
        if self.policy is None:
            t = elapsed + self.offset
            start = np.array([START, np.zeros(3), np.zeros(3)])
            for waypoint in self.knots:
                duration = 2 * (waypoint[0] - start[0, 0]) / (self.speed + start[1, 0])
                end = np.array([waypoint, [self.speed, 0.0, 0.0], [0.0, 0.0, 0.0]])
                if t <= duration:
                    self.reference = segment(start, end, duration, t)
                    break
                t -= duration
                start = end
        else:
            self.reference = segment(self.start, self.end, self.duration, elapsed)
        return self.reference
