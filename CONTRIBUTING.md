# Contributing to Canopy Flight

Use an issue to describe a new experiment or a reproducible failure. For code changes, work on a topic branch and open a pull request against the default branch. Contributions are licensed under MIT.

## Local checks

```sh
uv sync --locked --extra yopo
uv run --locked --extra yopo canopy fetch
uv run --locked --extra yopo ruff format --check
uv run --locked --extra yopo ruff check
uv run --locked --extra yopo pytest -q
uv build
```

For offline work after a core sync, use `uv run --locked pytest -m "not yopo"`. CI also exercises the optional planner on Linux and the core on Windows. The Gymnasium checker may warn about unbounded state and force observations.

## Evidence

Include a failing test or a recorded seed for fixes. Report both task completion and error for controller changes, including failures and shortened episodes. Keep calibration and evaluation seeds separate. Record the platform and package versions. Floating-point changes can switch which candidate wins, so avoid asserting identical trajectories across machines.

Run `uv lock` after changing dependencies. Document checkpoint origin, configuration, digest, redistribution terms and a parity check before accepting another model. Use a short decision record in [docs/decisions](docs/decisions) for incompatible observation, control or benchmark changes.
