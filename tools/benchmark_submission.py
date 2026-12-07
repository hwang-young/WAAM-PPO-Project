"""Generate and officially validate the public models with one common command."""

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil


ROOT = Path(__file__).resolve().parents[1]
LIMIT_S = 300.0


def remaining_seconds(until):
    return (until - datetime.now(timezone.utc)).total_seconds() if until else float("inf")


def evaluate(scenario, run, environment, mode, solver_args=(), until=None):
    job = run / scenario.name
    log = run / f"{scenario.name}.log"
    command = [sys.executable, str(ROOT / "src" / "solve.py"), str(scenario), str(job)]
    if mode == "legacy":
        command.append("--legacy-search")
    else:
        command.extend(solver_args)
    with log.open("w", encoding="utf-8") as stream:
        start = time.perf_counter()
        available = remaining_seconds(until)
        try:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                    env=environment, timeout=max(0.01, min(LIMIT_S, available)))
            status = "OK" if result.returncode == 0 and (job / "trajectory.csv").is_file() else "ERROR"
        except subprocess.TimeoutExpired:
            status = "CUTOFF" if available < LIMIT_S else "TIMEOUT"
        elapsed = time.perf_counter() - start
    row = dict(model=scenario.name, mode=mode, generation_s=elapsed, generation=status,
               within_limit=status == "OK" and elapsed <= LIMIT_S,
               validator="NOT_RUN", makespan_s=None, collisions=None, iou=None)
    if status != "OK":
        return row

    report = run / f"{scenario.name}-validation"
    available = remaining_seconds(until)
    if available <= 0:
        row["validator"] = "CUTOFF"
        return row
    with log.open("a", encoding="utf-8") as stream:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "waam_validator.cli", "run", str(job), "--output", str(report), "--json"],
                stdout=stream, stderr=subprocess.STDOUT, env=environment, timeout=available if until else None,
            )
        except subprocess.TimeoutExpired:
            row["validator"] = "CUTOFF"
            return row
    summary = report / "summary.json"
    if summary.is_file():
        data = json.loads(summary.read_text(encoding="utf-8"))
        row.update(validator=data["status"], makespan_s=data.get("schedule", {}).get("makespan_s"),
                   collisions=data.get("collision", {}).get("collision_event_count"),
                   iou=data.get("shape", {}).get("iou"))
    else:
        row["validator"] = f"ERROR_{result.returncode}"
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, default=ROOT / "WAAM_Validator" / "tests")
    parser.add_argument("--compare", action="store_true", help="measure both search orders on the same CPU")
    parser.add_argument("--solver-arg", action="append", default=[], help="argument for the budget solver")
    parser.add_argument("--models", nargs="+", default=[f"{n:02d}" for n in range(1, 7)])
    parser.add_argument("--until", type=datetime.fromisoformat, help="stop at an ISO 8601 timestamp with UTC offset")
    args = parser.parse_args()
    if args.until is not None and args.until.utcoffset() is None:
        parser.error("--until requires a UTC offset")
    if importlib.metadata.version("waam-validator") != "1.0.2":
        parser.error("WAAM Validator 1.0.2 is required")
    if any(Path(model).name != model or model in (".", "..") for model in args.models):
        parser.error("Model arguments must be directory names")
    scenarios = [args.scenarios.resolve() / model for model in args.models]
    for scenario in scenarios:
        if not all((scenario / name).is_file() for name in ("config.yaml", "target.stl")):
            parser.error(f"Missing scenario inputs: {scenario}")
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    available = process.cpu_affinity()
    environment = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", POLARS_MAX_THREADS="1")
    rows = []
    print(f"Python {sys.version.split()[0]}, Validator 1.0.2, logical CPU {available[0]}", flush=True)
    try:
        process.cpu_affinity(available[:1])
        with (run / "results.csv").open("w", encoding="utf-8", newline="") as stream:
            for index, scenario in enumerate(scenarios):
                modes = ("legacy", "budget") if index % 2 == 0 else ("budget", "legacy")
                for mode in modes if args.compare else ("budget",):
                    if remaining_seconds(args.until) <= 0:
                        return 1
                    parent = run / mode if args.compare else run
                    parent.mkdir(exist_ok=True)
                    row = evaluate(scenario, parent, environment, mode, args.solver_arg, args.until)
                    if not rows:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    print(f"{row['model']} {mode} {row['generation_s']:.2f}s <=300s={row['within_limit']} "
                          f"validator={row['validator']} makespan={row['makespan_s']}", flush=True)
    finally:
        process.cpu_affinity(available)
    return int(any(not row["within_limit"] or row["validator"] != "PASS" for row in rows))


if __name__ == "__main__":
    sys.exit(main())
