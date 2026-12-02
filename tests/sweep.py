#!/usr/bin/env python3
"""Batch sweep runner: reads YAML config, runs all parameter combos."""

import argparse
import itertools
import subprocess
import sys
import time
from datetime import datetime

import yaml
from pathlib import Path

KEY_ABBREV = {
    "pkt_size": "pktsize",
    "num_flows": "nflows",
    "rate": "rate",
    "mult": "mult",
    "latency_pps": "latpps",
}


def make_tag(combo):
    parts = []
    for k in sorted(combo):
        abbr = KEY_ABBREV.get(k, k)
        val = str(combo[k]).replace("%", "pct")
        parts.append(f"{abbr}-{val}")
    return "_".join(parts)


def build_cmd(cfg, combo, output_dir=None):
    cmd = [
        sys.executable, "run_test.py",
        "--mode", cfg["mode"],
        "--profile", cfg["profile"],
        "--duration", str(cfg.get("duration", 30)),
        "--warmup", str(cfg.get("warmup", 5)),
        "--tag", make_tag(combo),
    ]
    if output_dir:
        cmd.extend(["--output-dir", output_dir])
    else:
        cmd.append("--no-save")
    for k, v in cfg.get("fixed", {}).items():
        cmd.extend([f"--{k.replace('_', '-')}", str(v)])
    for k, v in combo.items():
        cmd.extend([f"--{k.replace('_', '-')}", str(v)])
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Batch sweep runner")
    parser.add_argument("config", help="Path to sweep YAML")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--save", action="store_true", help="Save results to output dir")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)["sweep"]

    sweep_dir = None
    if args.save:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sweep_dir = Path(args.output_dir) / f"{cfg['profile']}_{cfg['mode']}_{timestamp}"
        sweep_dir.mkdir(parents=True, exist_ok=True)

    params = cfg.get("params", {})
    keys = sorted(params.keys())
    values = [params[k] for k in keys]
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*values)]

    print(f"Sweep: {len(combos)} runs ({cfg['profile']}/{cfg['mode']})")

    failed = 0
    completed = 0
    try:
        for i, combo in enumerate(combos, 1):
            cmd = build_cmd(cfg, combo, str(sweep_dir) if sweep_dir else None)
            tag = make_tag(combo)
            print(f"\n[{i}/{len(combos)}] {tag}")

            if args.dry_run:
                print(f"  {' '.join(cmd)}")
                continue

            t0 = time.time()
            result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
            elapsed = time.time() - t0

            if result.returncode != 0:
                print(f"  FAILED (exit {result.returncode}, {elapsed:.1f}s)")
                failed += 1
            else:
                print(f"  OK ({elapsed:.1f}s)")
            completed += 1
            cooldown = cfg.get("cooldown", 0)
            if cooldown and i < len(combos):
                print(f"  Cooldown: {cooldown}s")
                time.sleep(cooldown)
    except KeyboardInterrupt:
        print(f"\n\nInterrupted after {completed}/{len(combos)} runs.")

    if not args.dry_run and completed > 0:
        print(f"\nSweep: {completed - failed}/{completed} succeeded ({len(combos) - completed} skipped).")
        if sweep_dir:
            print(f"Results: {sweep_dir}")


if __name__ == "__main__":
    main()
