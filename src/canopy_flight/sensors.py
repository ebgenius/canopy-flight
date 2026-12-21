"""Headless pinhole depth. Geometry group 0 is the outside world."""

import mujoco as mj
import numpy as np


class Depth:
    def __init__(self, height=48, width=80):
        self.shape = height, width
        y, x = np.indices(self.shape)
        focal = height / (2 * np.tan(np.pi / 6))
        directions = np.stack(
            ((x + 0.5 - width / 2) / focal, (height / 2 - y - 0.5) / focal, -np.ones_like(x)),
            axis=-1,
        ).reshape(-1, 3)
        self.length = np.linalg.norm(directions, axis=1)
        self.unit = directions / self.length[:, None]
        self.mask = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)

    def read(self, m, d):
        camera = d.camera("depth")
        rays = self.unit @ camera.xmat.reshape(3, 3).T
        n = len(rays)
        ids = np.empty(n, dtype=np.int32)
        dist = np.empty(n)
        mj.mj_multiRay(
            m, d, camera.xpos, rays.ravel(), self.mask, True, -1, ids, dist, None, n, 40.0
        )
        axial = np.where(ids < 0, 20.0, np.minimum(dist / self.length, 20.0))
        return axial.reshape(self.shape).astype(np.float32)

    @staticmethod
    def frame(d):
        # MuJoCo camera (right, up, backward) -> YOPO (forward, left, up)
        right, up, back = d.camera("depth").xmat.reshape(3, 3).T
        return np.column_stack((-back, -right, up))
