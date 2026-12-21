"""Procedural course and SI-unit MuJoCo plant. All distances in metres."""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

MASS = 0.8
ARM = 0.14
REACTION = 0.018
DT = 0.002
MAX_THRUST = 8.0
START = np.array([0.0, 0.0, 3.0])
ROTORS = np.array([[1, 1, 1], [-1, 1, -1], [-1, -1, 1], [1, -1, -1]])
HALF_GATE = 2.2
RADIUS = 0.30


@dataclass(frozen=True)
class Course:
    gates: tuple[tuple[float, float, float], ...]
    trees: tuple[tuple[float, float, float], ...]  # x, y, radius

    @classmethod
    def forest(cls, seed: int):
        rng = np.random.default_rng(seed)
        gates = ((21.0, 0.0, 3.0), (42.0, 1.5, 3.4), (63.0, -1.0, 3.0))
        trees = [(11.0, 0.0, 0.42), (32.0, 0.8, 0.45), (53.0, 0.2, 0.4)]
        for x in range(3, 70, 3):
            for side in (-1, 1):
                trees.append(
                    (x + rng.uniform(-1, 1), side * rng.uniform(4.5, 9), rng.uniform(0.2, 0.6))
                )
        return cls(gates, tuple(trees))

    def crossed(self, index, before, after):
        x, y, z = self.gates[index]
        if not before[0] < x <= after[0]:
            return False
        hit = before + (after - before) * ((x - before[0]) / (after[0] - before[0]))
        return max(abs(hit[1] - y), abs(hit[2] - z)) < HALF_GATE - RADIUS


def vec(values):
    return " ".join(str(float(v)) for v in values)


def build(course: Course, payload: float):
    if not 0 <= payload <= 0.35:
        raise ValueError("payload must be in [0, 0.35] kg")
    root = ET.fromstring(f"""
<mujoco model="Canopy Flight">
  <option timestep="{DT}" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="720"/><map znear=".0005"/></visual>
  <asset>
    <texture name="tiles" type="2d" builtin="checker" rgb1=".13 .20 .17" rgb2=".16 .24 .20" width="128" height="128"/>
    <material name="ground" texture="tiles" texrepeat="35 15" texuniform="false"/>
  </asset>
  <worldbody>
    <light pos="20 -10 30" dir="0 .3 -1" type="directional"/>
    <geom type="plane" size="80 35 .1" pos="30 0 0" material="ground"/>
    <body name="quad" pos="{vec(START)}">
      <freejoint/>
      <inertial pos="0 0 0" mass="{MASS}" diaginertia=".009 .009 .016"/>
      <geom type="box" group="1" size=".105 .072 .035" rgba=".1 .16 .24 1"/>
      <site name="imu" size=".004"/>
      <site name="mount" pos="0 0 .04" size=".006" rgba="1 .6 .1 1"/>
      <site name="bumper" type="box" size=".24 .24 .14" rgba="0 0 0 0"/>
      <camera name="depth" pos=".12 0 .015" xyaxes="0 -1 0 -.173648 0 .984808" fovy="60"/>
    </body>
  </worldbody>
  <actuator/>
  <sensor>
    <accelerometer site="imu" name="accel"/>
    <gyro site="imu" name="gyro"/>
    <touch site="bumper" name="touch"/>
  </sensor>
</mujoco>""")
    world = root.find("worldbody")
    quad = world.find("body")
    actuators = root.find("actuator")
    for i, (x, y, spin) in enumerate(ROTORS):
        pos = vec((x * ARM, y * ARM, 0))
        ET.SubElement(
            quad,
            "geom",
            type="capsule",
            fromto=f"0 0 0 {pos}",
            size=".014",
            group="1",
            rgba=".24 .32 .39 1",
        )
        ET.SubElement(
            quad,
            "geom",
            type="cylinder",
            pos=pos,
            size=".084 .009",
            group="1",
            rgba=".11 .75 .82 .8" if x == 1 else ".96 .42 .12 .8",
        )
        ET.SubElement(quad, "site", name=f"motor{i}", pos=pos, size=".008")
        ET.SubElement(
            actuators,
            "motor",
            name=f"thrust{i}",
            site=f"motor{i}",
            gear=f"0 0 1 0 0 {spin * REACTION}",
            ctrlrange=f"0 {MAX_THRUST}",
        )
    if payload:
        rail = ET.SubElement(quad, "body", name="carriage", pos="0 0 .081")
        ET.SubElement(
            rail, "joint", name="slide", type="slide", axis="1 0 0", range="-.1 .1", damping="1"
        )
        ET.SubElement(
            rail,
            "geom",
            type="box",
            mass=str(payload),
            size=".043 .045 .036",
            group="1",
            rgba="1 .65 .12 1",
        )
        ET.SubElement(
            actuators,
            "position",
            joint="slide",
            name="servo",
            kp="80",
            kv="5",
            ctrlrange="-.1 .1",
            forcerange="-5 5",
        )
    for i, (x, y, r) in enumerate(course.trees):
        ET.SubElement(
            world,
            "geom",
            type="cylinder",
            name=f"trunk{i}",
            pos=vec((x, y, 5)),
            size=vec((r, 5)),
            rgba=".38 .24 .13 1",
        )
    for i, (x, y, z) in enumerate(course.gates):
        for axis in (1, 2):
            for sign in (-1, 1):
                center = [x, y, z]
                center[axis] += sign * (HALF_GATE + 0.07)
                size = [0.07, 0.07, 0.07]
                size[3 - axis] = HALF_GATE + 0.14
                ET.SubElement(
                    world,
                    "geom",
                    name=f"gate{i}_{axis}_{sign}",
                    type="box",
                    pos=vec(center),
                    size=vec(size),
                    rgba="1 .45 .09 1" if axis == 1 else ".95 .98 1 1",
                )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
