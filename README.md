# Canopy Flight

A MuJoCo lab for testing how a moving mechanism changes a quadrotor's flight through obstacles and gates. Start with a pretrained depth planner, mount a sliding mass on top, then measure whether a learned thrust and torque correction helps the drone follow its planned path.

![Measured flight path around three central trunks through gates G1, G2 and G3](docs/flight.svg)

The turquoise line is one recorded flight with the 150 g carriage. Orange marks show gate openings. Green circles show trunks. The first trunk blocks the straight line to gate one.

## Fly the course

Install [uv](https://docs.astral.sh/uv/). The lockfile supports Python 3.11–3.13 and the checkout selects 3.12. Run these commands from the repository root.

```sh
uv sync --locked --extra yopo
uv run --locked --extra yopo canopy fetch
uv run --locked --extra yopo canopy fly --planner yopo --view
```

Omit `--view` for headless execution. The viewer needs a desktop with OpenGL. On macOS, use MuJoCo's `mjpython` launcher for the passive viewer. The optional [YOPO v1.0](https://github.com/TJU-Aerial-Robotics/YOPO/releases/tag/v1.0) download is about 45 MB. The loader verifies its digest. CPU inference requires neither ROS nor CUDA.

For a lightweight first flight without learned weights, run `uv run --locked canopy fly`. This uses a known-map trajectory at a 7 m/s setting. YOPO uses live depth for obstacles and known gate centres for goals. Its default 15 m/s setting scales the planning horizon. The CLI reports actual peak speed separately.

## Adapt to a moving payload

The bare vehicle weighs 800 g. The following commands add a 150 g carriage, record a baseline, fit a correction on a separate seed and replay the evaluation seed. Mass is in kilograms.

```sh
uv run --locked --extra yopo canopy fly --planner yopo --payload 0.15 --seed 0 --trace runs/before.csv
uv run --locked --extra yopo canopy train --planner yopo --payload 0.15 --seed 10 --output runs/slide.npz
uv run --locked --extra yopo canopy fly --planner yopo --payload 0.15 --seed 0 --adapter runs/slide.npz --trace runs/after.csv
```

The navigation network stays frozen. Training fits a small linear controller from MuJoCo inverse dynamics at loads sampled during flight. An incomplete calibration flight can still provide useful training samples. The saved adapter is specific to the carriage mass and geometry. A separate Gymnasium interface accepts bounded motor corrections for future reinforcement learning.

## Reference results

In a local Windows CPU run, 26 of 30 flights cleared all three gates. The 63 m course has fixed gates and three central trunks. Seeds vary the surrounding trees. Each cell below covers seeds 0–4. Tracking error is the mean of per-flight position RMSEs against each flight's own reference, including partial flights.

| Speed setting | Bare | Loaded | Loaded + adapter |
| --- | --- | --- | --- |
| 15 m/s | 5/5 finished | 5/5 · 12.28 cm | 4/5 · 5.40 cm |
| 12 m/s | 4/5 finished | 4/5 · 11.72 cm | 4/5 · 2.83 cm |

**Better tracking did not guarantee better racing.** Across both settings the adapter lowered mean error from 12.00 cm to 4.12 cm. It also missed one more gate than the unadapted system. All four failed flights missed a gate. The calibration run on seed 10 missed the last gate. These are development results on one course family, with ideal state, simplified thrust, no wind or motor lag and no wall-clock latency model. They do not establish real-world performance.

[Inspect the 30 runs](docs/results.csv) or reproduce the comparison and plot with the following commands. Platform-dependent rounding can change which trajectory wins.

```sh
uv run --locked --extra yopo python experiments/evaluate.py
uv run --locked --extra yopo python experiments/plot.py runs/evaluation
```

A single `fly` command returns zero for completion and one for a failed flight. Read the terminal JSON for gate count, elapsed simulation time, peak speed, tracking RMSE and cause. The evaluation script retains failures.

## Extend the lab

- [Plant, control, observations and sensor roadmap](docs/architecture.md) covers the top mount, simulated IMU, touch bumper and depth camera. Touch and IMU are exposed for future fusion.
- [Planner selection and model provenance](docs/decisions/001-planner.md) explains the 15 m/s checkpoint, newer MINCO branch and local gate scoring.
- [Payload transfer design](docs/decisions/002-transfer.md) describes the training labels, assumptions and next experiments.
- [Contributing](CONTRIBUTING.md) · [Agent instructions](AGENTS.md) · [Security](SECURITY.md) · [MIT license](LICENSE) · [Third-party notices](NOTICE.md)
