"""Inference adapter for the YOPO-Simple 15 m/s release (see NOTICE.md)."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

URL = "https://github.com/TJU-Aerial-Robotics/YOPO/releases/download/v1.0/epoch50.pth"
SHA256 = "ac56a9350b6d679f6b32f802ef3f1d881c3c19ec2c10254ed8c88bf554916684"
DEFAULT_PATH = Path("models/yopo-15.pth")


def verify(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run canopy fetch first.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected checkpoint digest for {path}")


def fetch(path=DEFAULT_PATH):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".pth.part")
        try:
            urllib.request.urlretrieve(URL, temp)
            verify(temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    verify(path)


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = (
            nn.Identity()
            if stride == 1
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        )

    def forward(self, x):
        residual = self.bn2(self.conv2(self.bn1(self.conv1(x)).relu()))
        return (residual + self.downsample(x)).relu()


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        # Match the checkpoint names. Stage one downsamples instead of a max pool.
        self.image_backbone = nn.Module()
        cnn = nn.Sequential()
        self.image_backbone.cnn = cnn
        cnn.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        cnn.bn1 = nn.BatchNorm2d(64)
        cnn.relu = nn.ReLU()
        cin = 64
        for i, cout in enumerate((64, 128, 256, 512), start=1):
            cnn.add_module(f"layer{i}", nn.Sequential(Block(cin, cout, 2), Block(cout, cout, 1)))
            cin = cout
        cnn.output_layer = nn.Conv2d(512, 64, 1, bias=False)
        self.yopo_head = nn.Module()
        self.yopo_head.model = nn.Sequential(
            nn.Conv2d(73, 256, 1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 1),
            nn.ReLU(),
            nn.Conv2d(256, 10, 1),
        )

    def forward(self, image, state):
        features = self.image_backbone.cnn(image)
        return self.yopo_head.model(torch.cat((state, features), dim=1))


def rotations(yaw, pitch):
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(pitch), np.sin(pitch)
    return np.stack((c * a, -s, -c * b, s * a, c, -s * b, b, np.zeros_like(c), a), axis=-1).reshape(
        -1, 3, 3
    )


class Yopo:
    def __init__(self, path=DEFAULT_PATH):
        verify(path)
        self.net = Network()
        self.net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.net.requires_grad_(False).eval()
        self.yaw = np.tile(np.deg2rad([36, 18, 0, -18, -36]), 3)
        self.pitch = np.repeat(np.deg2rad([20, 0, -20]), 5)
        self.frames = rotations(self.yaw, self.pitch)

    @torch.inference_mode()
    def predict(self, depth, frame, velocity, accel, goal, speed):
        amax = 8 * (speed / 15) ** 2
        vectors = np.array([velocity / speed, accel / amax, goal / max(10, np.linalg.norm(goal))])
        state = (vectors @ frame @ self.frames).reshape(15, 9).T.reshape(1, 9, 3, 5)
        image = torch.as_tensor(depth, dtype=torch.float32)[None, None]
        image = nn.functional.interpolate(image, size=(96, 160), mode="nearest")
        image = (image.clamp(0, 20) * 12.75).floor() / 255
        raw = self.net(image, torch.tensor(state, dtype=torch.float32))[0].reshape(10, 15).T
        pred = raw[:, :9].tanh().numpy()
        cost = nn.functional.softplus(raw[:, 9]).numpy()
        yaw = self.yaw + np.deg2rad(15) * pred[:, 0]
        pitch = self.pitch + np.deg2rad(15) * pred[:, 1]
        delta = rotations(yaw, pitch)[:, :, 0] * (5 * (pred[:, 2:3] + 1))
        vel = np.einsum("ijk,ik->ij", self.frames, pred[:, 3:6]) * speed
        acc = np.einsum("ijk,ik->ij", self.frames, pred[:, 6:9]) * amax
        return np.stack((delta, vel, acc), axis=1) @ frame.T, cost
