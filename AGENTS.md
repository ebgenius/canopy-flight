# Canopy Flight contributor guidance

- Keep changes within the assigned simulation or research task. Use a separate topic worktree. Keep experimental logs, virtual environments, downloaded weights and generated adapters out of version control.
- Read [the interface guide](docs/architecture.md) and [decision records](docs/decisions) before changing an observation, planner or actuator contract. Record units, reference frames, rates and compatibility consequences.
- Keep the CPU baseline runnable without PyTorch, network access or a display after installation. Download checkpoints only on explicit request. Keep their source revision, licensing and expected digest in the model record.
- Update the regression tests for changed behavior. Run the checks in [CONTRIBUTING.md](CONTRIBUTING.md). Use the learned-planner tests for model changes. Report skipped checks and why.
- When reporting results, separate simulation time from wall time, calibration seeds from evaluation seeds, and privileged inputs from sensor observations. Include misses, contact and inversion. Do not select only successful runs.
- Preserve the simulation-only scope. Avoid adding device access or hardware commands to simulation entry points.
