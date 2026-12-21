"""Command-line experiments. No implicit downloads or training."""

import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .control import Adapter, fit_adapter
from .env import FlightEnv


def fly(env, seed, *, view=False, trace=None, samples=None):
    env.reset(seed=seed)
    with ExitStack() as stack:
        if trace:
            trace.parent.mkdir(parents=True, exist_ok=True)
            writer = csv.writer(stack.enter_context(trace.open("w", newline="", encoding="utf-8")))
            writer.writerow(
                [
                    "time_s",
                    "x",
                    "y",
                    "z",
                    "ref_x",
                    "ref_y",
                    "ref_z",
                    "speed_mps",
                    "slide_m",
                    "touch_n",
                    "gates",
                    "result",
                ]
            )
        if view:
            import mujoco.viewer

            viewer = stack.enter_context(
                mujoco.viewer.launch_passive(env.m, env.d, show_left_ui=False, show_right_ui=False)
            )
            viewer.cam.distance = 4
            viewer.cam.azimuth = 100
            viewer.cam.elevation = -15
            start = time.monotonic()
        while True:
            obs, _, terminated, truncated, info = env.step(np.zeros(4, np.float32))
            if samples is not None:
                samples.append((env.thrust, float(obs["slide"][0])))
            if trace:
                writer.writerow(
                    [
                        env.d.time,
                        *obs["state"][:3],
                        *env.nav.reference[0],
                        np.linalg.norm(obs["state"][7:10]),
                        obs["slide"][0],
                        obs["touch"][0],
                        info["gates"],
                        info["result"],
                    ]
                )
            if view:
                if not viewer.is_running():
                    raise KeyboardInterrupt
                with viewer.lock():
                    viewer.cam.lookat[:] = env.d.qpos[:3]
                viewer.sync()
                time.sleep(max(0, start + env.d.time - time.monotonic()))
            if terminated or truncated:
                return {
                    "seed": seed,
                    "speed_setting": env.speed,
                    "payload_kg": env.payload,
                    "planner": "yopo" if env.policy else "map",
                    "adapted": env.adapter is not None,
                    **info,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download and verify YOPO v1.0")
    fly_cmd = commands.add_parser("fly", help="run one flight")
    train = commands.add_parser("train", help="fit a payload adapter on a frozen-planner rollout")
    for p in (fetch, fly_cmd, train):
        p.add_argument("--weights", type=Path, default=Path("models/yopo-15.pth"))
    for p in (fly_cmd, train):
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--speed", type=float, help="planning speed in m/s (4 to 15)")
        p.add_argument("--planner", choices=("map", "yopo"), default="map")
    fly_cmd.add_argument("--payload", type=float, default=0.0, help="carriage mass in kg")
    fly_cmd.add_argument("--adapter", type=Path)
    fly_cmd.add_argument("--trace", type=Path)
    fly_cmd.add_argument("--view", action="store_true")
    train.add_argument("--payload", type=float, required=True)
    train.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy = None
    if args.command == "fetch" or args.planner == "yopo":
        try:
            from . import yopo
        except ModuleNotFoundError as e:
            parser.error(f"{e}. Install the yopo extra with uv sync --extra yopo.")
        if args.command == "fetch":
            yopo.fetch(args.weights)
            print(f"Verified {args.weights} ({yopo.SHA256})")
            return 0
        yopo.torch.set_num_threads(2)
        policy = yopo.Yopo(args.weights)
    speed = args.speed if args.speed is not None else (15.0 if policy else 7.0)
    if args.command == "train":
        if not 0 < args.payload <= 0.35:
            parser.error("Choose a nonzero payload up to 0.35 kg.")
        env = FlightEnv(speed=speed, payload=args.payload, policy=policy)
        samples = []
        result = fly(env, args.seed, samples=samples)
        if len(samples) < 100:
            parser.error("Less than 1 s of flight data. Try another seed or speed.")
        adapter = fit_adapter(env.m, samples)
        adapter.save(args.output)
        print(
            json.dumps(
                {"training_rollout": result, "samples": len(samples), "saved": str(args.output)}
            )
        )
        return 0
    adapter = Adapter.load(args.adapter, args.payload) if args.adapter else None
    env = FlightEnv(speed=speed, payload=args.payload, policy=policy, adapter=adapter)
    result = fly(env, args.seed, view=args.view, trace=args.trace)
    print(json.dumps(result))
    return 0 if result["result"] == "finished" else 1
