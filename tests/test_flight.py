import mujoco as mj
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from canopy_flight.cli import fly
from canopy_flight.control import fit_adapter
from canopy_flight.env import FlightEnv

ZERO = np.zeros(4, np.float32)


def test_gym_api_and_sensor_cadence():
    env = FlightEnv(payload=0.1)
    check_env(env, skip_render_check=True)
    env.reset(seed=7)
    for i in range(1, 6):
        obs, *_ = env.step(ZERO)
        assert obs["depth_age"][0] == pytest.approx(0.01 * (i % 5), abs=1e-6)
    assert obs["slide"][0] > 0
    assert np.isfinite(obs["imu"]).all()


def test_timeout():
    env = FlightEnv(timeout=0.02)
    env.reset(seed=3)
    env.step(ZERO)
    _, _, term, trunc, info = env.step(ZERO)
    assert not term and trunc and info["result"] == "timeout"
    with pytest.raises(RuntimeError):
        env.step(ZERO)


def test_contact_is_sensed_and_ends_episode():
    env = FlightEnv()
    env.reset(seed=0)
    env.d.qpos[2] = 0.032
    env.d.qvel[2] = -1.0
    mj.mj_forward(env.m, env.d)
    obs, _, term, _, info = env.step(ZERO)
    assert info["result"] == "contact" and term
    assert obs["touch"][0] > 0


def test_inverted_is_failure():
    env = FlightEnv()
    env.reset(seed=1)
    env.d.qpos[3:7] = [0, 1, 0, 0]
    mj.mj_forward(env.m, env.d)
    assert env.step(ZERO)[-1]["result"] == "inverted"


def test_map_baseline_and_transfer(tmp_path):
    training = FlightEnv(payload=0.15)
    samples = []
    first = fly(training, 10, samples=samples)
    assert first["gates"] == 3
    adapter = fit_adapter(training.m, samples)
    before = fly(FlightEnv(payload=0.15), 0)
    after = fly(FlightEnv(payload=0.15, adapter=adapter), 0, trace=tmp_path / "a.csv")
    assert before["result"] == after["result"] == "finished"
    assert after["tracking_rmse_m"] < 0.5 * before["tracking_rmse_m"]
    assert (tmp_path / "a.csv").read_text().splitlines()[-1].endswith("finished")
