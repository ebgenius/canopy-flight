import mujoco as mj
import numpy as np
import pytest

from canopy_flight.control import MIX, Adapter, fit_adapter, mix
from canopy_flight.navigation import segment
from canopy_flight.scene import MASS, MAX_THRUST, Course, build
from canopy_flight.sensors import Depth


def test_gate_requires_forward_crossing_inside_clearance():
    course = Course.forest(3)
    a = np.array([20.0, -3.0, 3.0])
    b = np.array([22.0, 3.0, 3.0])
    assert course.crossed(0, a, b)
    assert not course.crossed(0, b, a)
    assert not course.crossed(0, a + np.array([0, 2, 0]), b + np.array([0, 2, 0]))
    assert not course.crossed(1, a, b)


def test_quintic_boundaries():
    a, b = np.random.default_rng(42).normal(size=(2, 3, 3))
    np.testing.assert_allclose(segment(a, b, 0.8, 0.0), a)
    np.testing.assert_allclose(segment(a, b, 0.8, 0.8), b, atol=1e-10)


def test_wrench_and_hover():
    m = build(Course.forest(0), 0.0)
    d = mj.MjData(m)
    d.ctrl[:] = MASS * 9.81 / 4
    mj.mj_step(m, d, nstep=500)
    np.testing.assert_allclose(d.qvel, 0, atol=1e-10)
    wrench = np.array([8.0, 0.1, -0.2, 0.02])
    d.ctrl[:] = mix(wrench)
    mj.mj_forward(m, d)
    np.testing.assert_allclose(d.qfrc_actuator[2:6], wrench, atol=1e-8)


def test_yaw_saturation_preserves_collective_and_tilt():
    wrench = np.array([8.0, 0.1, -0.2, 2.0])
    motors = mix(wrench)
    assert motors.min() >= 0 and motors.max() <= MAX_THRUST
    np.testing.assert_allclose(np.linalg.solve(MIX, motors)[:3], wrench[:3])


def test_depth_detects_obstacle_and_excludes_carriage():
    camera = Depth()
    for payload in (0.0, 0.20):
        m = build(Course.forest(0), payload)
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        depth = camera.read(m, d)
        assert depth[24, 40] == pytest.approx(10.62, abs=0.1)
        assert np.all((depth > 0) & (depth <= 20))
        frame = camera.frame(d)
        np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-8)
        assert frame[2, 0] > 0
        d.qpos[0] += 2.0
        mj.mj_forward(m, d)
        assert camera.read(m, d)[24, 40] < 9.0


def test_adapter_fit_and_round_trip(tmp_path):
    model = build(Course.forest(1), 0.15)
    adapter = fit_adapter(model, [(8.0, 0.0), (10.0, 0.06), (8.0, -0.08)])
    path = tmp_path / "a.npz"
    adapter.save(path)
    restored = Adapter.load(path, 0.15)
    np.testing.assert_allclose(
        restored.residual(MASS * 9.81, 0.03), [0.15 * 9.81, 0, -0.03 * 0.15 * 9.81, 0], atol=1e-7
    )
    with pytest.raises(ValueError, match="mismatch"):
        Adapter.load(path, 0.12)
    with pytest.raises(ValueError, match="different"):
        fit_adapter(model, [(8.0, 0.0), (10.0, 0.0)])


@pytest.mark.parametrize("kg", [-0.01, 0.36, float("nan")])
def test_bad_mass(kg):
    with pytest.raises(ValueError):
        build(Course.forest(1), kg)
