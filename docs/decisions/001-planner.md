# 001 · Use the YOPO high-speed release for navigation

Accepted on 2026-12-21.

The first experiment needs public weights, an explicit training speed and a depth input that works without ROS or GPU rendering. [YOPO v1.0](https://github.com/TJU-Aerial-Robotics/YOPO/releases/tag/v1.0) publishes a 15 m/s forest checkpoint. Its planner predicts candidate trajectories. Our gate cost, controller and carriage are separate simulation components.

The [newer MINCO branch](https://github.com/TJU-Aerial-Robotics/YOPO/blob/d81e9c0dcefc3b5e422a07dba118659fd45c5399/YOPO/config/traj_opt.yaml) specifies 6 m/s training and different trajectory parameters. Treat that branch as a separate model. [LSY's racing PPO](https://github.com/learnsyslab/lsy_drone_racing/blob/b68b703351f7c964197a1bf8e2d871dc7079674e/lsy_drone_racing/control/attitude_rl.py) takes state history and trajectory samples, which would still require an obstacle planner.

## Model contract

- Source reference [YOPO-Simple bd8a7f9](https://github.com/TJU-Aerial-Robotics/YOPO/tree/bd8a7f91953cfef9f1aa9a48d7ff0ab7bceee132/YOPO). See [attribution](../../NOTICE.md).
- Weight file [epoch50.pth](https://github.com/TJU-Aerial-Robotics/YOPO/releases/download/v1.0/epoch50.pth), 45,264,872 bytes. SHA-256 `ac56a9350b6d679f6b32f802ef3f1d881c3c19ec2c10254ed8c88bf554916684`. Download explicitly, verify before loading, use CPU and frozen evaluation mode.
- Nearest-neighbor upsample axial depth to 96 × 160. Clip at 20 m and quantize to 8 bits. Use reference velocity, acceleration and displacement to the current gate in the camera frame. The forward goal component has a 6 m world-X floor to keep moving through the gate.
- The 3 × 5 grid starts at upper left. Rotate each normalized state into its anchor frame. Decode position, velocity and acceleration back to world coordinates. At speed setting s, use acceleration scale 8(s/15)² and horizon 10/s seconds.
- Inside 11 m, add 0.25 times estimated transverse gate miss in metres to each learned cost when forward speed exceeds 1 m/s. This uses a linear endpoint approximation. Interpolate the winning candidate with a quintic and replan every 50 ms.

The sensor, goal shaping and gate penalty differ from the upstream demo. For an inference-only parity check, compare all 15 decoded candidates and costs against upstream `YopoNetwork.inference` with identical quantized inputs, training speed 15 and acceleration 8. Require absolute error below 1e-4 on a fixed CPU fixture. Re-evaluate the course after any model, precision or frame change.
