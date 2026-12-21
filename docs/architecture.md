# Flight and sensor interfaces

All quantities use SI units. World Z points up. At reset body X points along the course, Y left and Z up. MuJoCo free-joint quaternions use w, x, y, z. Free-joint linear velocity is in world coordinates and angular velocity is in body coordinates.

| Component | Rate | Interface |
| --- | ---: | --- |
| [Plant](../src/canopy_flight/scene.py) | 500 Hz | Four site thrusts, alternating reaction torque and optional position servo |
| [Control](../src/canopy_flight/control.py) | 500 Hz | Reference position, velocity and acceleration to thrust and body moments |
| [Environment](../src/canopy_flight/env.py) | 100 Hz | Four float32 residuals in [−1, 1] N, added to motor thrust and clipped to [0, 8] N |
| [Depth](../src/canopy_flight/sensors.py) and [planning](../src/canopy_flight/navigation.py) | 20 Hz | 48 × 80 axial depth in metres, 60° vertical FOV, 10° upward mount |

## Gymnasium

```python
import numpy as np
from canopy_flight.env import FlightEnv

env = FlightEnv(payload=0.15)
obs, info = env.reset(seed=0)
while True:
    obs, reward, terminated, truncated, info = env.step(np.zeros(4, np.float32))
    if terminated or truncated:
        print(info)
        break
env.close()
```

Pass a loaded `canopy_flight.yopo.Yopo` as `policy` and set `speed=15` for the learned planner. A replacement policy implements `predict(depth, frame, velocity, accel, goal, speed)` and returns world-frame [position delta, terminal velocity, terminal acceleration] for each candidate and its cost. Lower cost wins. The map baseline has direct access to tree positions.

| Observation | Shape | Meaning |
| --- | --- | --- |
| state | 13 | Privileged position, quaternion, linear and angular velocity |
| goal | 3 | Privileged displacement to current gate in world coordinates |
| imu | 6 | Specific force and angular rate at the body origin |
| slide | 2 | Measured carriage displacement and rate, zero when absent |
| depth | 48 × 80 | Last pinhole frame, rays without hits return 20 m |
| depth_age | 1 | Time since the last frame in seconds |
| touch | 1 | Peak normal contact force in N from the body bumper during this action |

Reward is forward progress in metres plus five per gate, less 0.1 times tracking error and 0.01 times squared action norm. A failed termination costs 20. Crossing a gate requires forward plane intersection with a 0.30 m clearance margin. Contact, inversion or missing a gate terminates the race. Timeout truncates it. The last gate ends the run immediately.

## Add a mechanism

1. In `scene.build`, attach the moving body to `quad` relative to the `mount` site 40 mm above the body origin. Use physical mass, inertia, joint limits and a bounded actuator. The current example uses a ±100 mm slide at 81 mm height, with a sinusoidal ±90 mm demand.
2. Preserve the free joint and motor order. Replace the example's fixed slide indices in control, observation and training with named joint addresses when adding degrees of freedom. Update observation shapes and document version changes. Geometry group 1 is excluded from external depth.
3. Check collisions, full travel, thrust reserve, hover and the actual centre of mass before racing. Test off-centre loads, actuator saturation and sign conventions. Refit and evaluate against identical seeds.

## Add sensor fusion

The planner sees ideal depth and reference motion. The controller reads exact state. The IMU and bumper are available for experiments. Only depth affects learned navigation today. The body touch sensor does not cover every attached child body. Add a dedicated site and sensor per contact surface.

For contact-aware navigation, add a separate task where light contact is allowed and terminal impacts have an explicit threshold. The race ends at first contact, so a recurrent policy cannot learn post-contact recovery there. Buffer timestamped IMU samples, depth with a validity mask and touch events. Fuse those with a small recurrent encoder and compare depth-only, depth plus IMU and all modalities on matched seeds. Keep privileged state available only to a teacher or evaluator during a sensor-only experiment.

Seed variation currently changes peripheral trunks. Expand to new centreline layouts, gate angles, branch overhangs, thin geometry, occlusion and dropped frames before drawing conclusions about forests.
