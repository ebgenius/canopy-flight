import os
from pathlib import Path

import numpy as np
import pytest

from canopy_flight.env import FlightEnv

pytestmark = pytest.mark.yopo


def test_wrong_weights_rejected_before_loading(tmp_path):
    pytest.importorskip("torch")
    from canopy_flight.yopo import Yopo

    path = tmp_path / "bad.pth"
    path.write_bytes(b"not weights")
    with pytest.raises(ValueError, match="digest"):
        Yopo(path)


def test_frozen_depth_policy():
    torch = pytest.importorskip("torch")
    from canopy_flight.sensors import Depth
    from canopy_flight.yopo import DEFAULT_PATH, Yopo

    weights = Path(os.environ.get("CANOPY_WEIGHTS", DEFAULT_PATH))
    if not weights.is_file():
        pytest.skip("Run canopy fetch to enable inference")
    torch.set_num_threads(2)
    policy = Yopo(weights)
    assert not any(p.requires_grad for p in policy.net.parameters())
    env = FlightEnv(speed=15.0, policy=policy)
    obs, _ = env.reset(seed=0)
    inputs = (Depth.frame(env.d), np.zeros(3), np.zeros(3), obs["goal"], 15.0)
    states, costs = policy.predict(obs["depth"], *inputs)
    _, clear_costs = policy.predict(np.full((48, 80), 20.0), *inputs)
    assert states.shape == (15, 3, 3)
    assert np.isfinite(states).all()
    assert np.max(abs(clear_costs - costs)) > 0.01
    while not env.done:
        _, _, _, _, info = env.step(np.zeros(4, np.float32))
    assert info["peak_mps"] > 10
    assert info["gates"] >= 1, info
