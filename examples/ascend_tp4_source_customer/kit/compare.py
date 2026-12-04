"""Extract both original traces and report their overlap and held-out endpoints."""
import json
import math
from pathlib import Path
import re
import sys

from replay_compare import grade, rank_differences, scalar_series

STEP = re.compile(r"\biteration\s+(\d+)\s*/\s*100\s*\|")
ENDPOINT = re.compile(r"loss at iteration 100 on (validation|test) set\s*\|")
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|inf|nan)"
FIELDS = re.compile(rf"\|\s*([^|:]+):\s*({NUMBER})\s*(?=\||$)", re.I)


def fields(line):
    return {name.strip(): float(value) for name, value in FIELDS.findall(line)}


def read_run(output, first):
    steps = {}
    endpoints = {}
    identities = {}
    text = (output / "train.log").read_text(errors="replace")
    for line in text.splitlines():
        step = STEP.search(line)
        endpoint = ENDPOINT.search(line)
        if step:
            iteration = int(step.group(1))
            if iteration in steps:
                raise ValueError(f"{output.name} repeated step {iteration}")
            steps[iteration] = fields(line[step.start():])
        if endpoint:
            endpoints[endpoint.group(1)] = fields(line[endpoint.start():])
        if line.startswith("KIT_IDENTITY "):
            identity = json.loads(line.removeprefix("KIT_IDENTITY "))
            identities[identity["rank"]] = identity

    if set(steps) != set(range(first, 101)):
        raise ValueError(f"{output.name} expected steps {first}–100, saw {sorted(steps)}")
    for iteration, metrics in steps.items():
        if (
            not math.isfinite(metrics.get("lm loss", math.nan))
            or metrics.get("number of skipped iterations") != 0
            or metrics.get("number of nan iterations") != 0
            or metrics.get("consumed samples") != iteration * 32
        ):
            raise ValueError(f"{output.name} invalid update at step {iteration}: {metrics}")
    if set(endpoints) != {"validation", "test"}:
        raise ValueError(f"{output.name} missing held-out endpoint: {endpoints}")
    for metrics in endpoints.values():
        if not all(math.isfinite(metrics.get(key, math.nan)) for key in ("lm loss value", "lm loss PPL")):
            raise ValueError(f"{output.name} invalid held-out metrics: {metrics}")

    if set(identities) != set(range(4)):
        raise ValueError(f"{output.name} missing worker import identities")
    if "Ascend unfused attention:" not in text:
        raise ValueError(f"{output.name} missing unfused attention selection")
    if first == 51 and not re.search(r"successfully loaded checkpoint .* at iteration 50\b", text):
        raise ValueError("resume log does not show a successful checkpoint 50 load")

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    checkpoints = output / "checkpoints"
    if (checkpoints / "latest_checkpointed_iteration.txt").read_text().strip() != "100":
        raise ValueError(f"{output.name} did not publish checkpoint 100")
    if not (checkpoints / "iter_0000100" / ".metadata").is_file():
        raise ValueError(f"{output.name} is missing distributed checkpoint 100 metadata")

    directory = output / "tensorboard"
    events = [str(file.relative_to(output)) for file in directory.glob("events.out.tfevents.*")
              if file.stat().st_size]
    accumulator = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
    series = scalar_series(accumulator, steps)

    return {
        "steps": steps,
        "endpoints": endpoints,
        "identities": identities,
        "tensorboard": events,
        "tensorboard_loss": series["lm loss"],
        "scalars": series,
        "execution": json.loads((output / "exit.json").read_text()),
    }


def compare(output):
    fresh = read_run(output / "fresh", 1)
    resume = read_run(output / "resume", 51)
    per_step = {
        step: resume["tensorboard_loss"][step] - fresh["tensorboard_loss"][step]
        for step in range(51, 101)
    }
    endpoint_delta = {
        split: {
            metric: resume["endpoints"][split][metric] - value
            for metric, value in fresh["endpoints"][split].items()
            if metric in resume["endpoints"][split]
        }
        for split in ("validation", "test")
    }
    scores = grade(fresh["scalars"], resume["scalars"])
    matched = all(score["unequal"] == 0 for score in scores.values())
    return {
        "perTagResumeSteps51to100": scores,
        "exactMatches": sum(50 - row["unequal"] for row in scores.values()),
        "totalComparisons": 350,
        "matched_cold_replay": matched and all(v == 0 for split in endpoint_delta.values() for v in split.values()),
        "fresh": fresh, "resume": resume,
        "resume_minus_fresh_train_loss": per_step,
        "max_absolute_train_loss_delta": max(map(abs, per_step.values())),
        "resume_minus_fresh_held_out_metrics": endpoint_delta,
    }


if __name__ == "__main__":
    output = Path(sys.argv[1])
    from checkpoint_receipt import record
    report = compare(output)
    result = output / "comparison.json"
    result.write_text(json.dumps(report, indent=2) + "\n")
    record(output / "fresh/checkpoints/iter_0000050", output)
    report["rank_differences"] = rank_differences(output)
    scratch = result.with_suffix(".tmp")
    scratch.write_text(json.dumps(report, indent=2) + "\n")
    scratch.replace(result)
    print("Maximum absolute overlap loss delta:", report["max_absolute_train_loss_delta"])
    print("Held-out deltas:", report["resume_minus_fresh_held_out_metrics"])
    if not report["matched_cold_replay"]:
        raise SystemExit("Cold replay diverged. See comparison.json and the rank receipts.")
