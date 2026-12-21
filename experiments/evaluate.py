"""Reproduce the 30-run, held-out payload comparison. Requires the yopo extra."""

import argparse
import csv
from pathlib import Path

import torch

from canopy_flight.cli import fly
from canopy_flight.control import fit_adapter
from canopy_flight.env import FlightEnv
from canopy_flight.yopo import DEFAULT_PATH, Yopo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    policy = Yopo(args.weights)
    samples = []
    training = FlightEnv(speed=15.0, payload=0.15, policy=policy)
    print("Calibration", fly(training, 10, samples=samples))
    adapter = fit_adapter(training.m, samples)
    adapter.save(args.out / "slide.npz")
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = None
        for speed in (15.0, 12.0):
            for seed in range(5):
                for name, payload, correction in [
                    ("bare", 0.0, None),
                    ("loaded", 0.15, None),
                    ("adapted", 0.15, adapter),
                ]:
                    env = FlightEnv(speed=speed, policy=policy, payload=payload, adapter=correction)
                    result = fly(env, seed, trace=args.out / f"{speed:g}-{seed}-{name}.csv")
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(result))
                        writer.writeheader()
                    writer.writerow(result)
                    file.flush()
                    print(result, flush=True)


if __name__ == "__main__":
    main()
