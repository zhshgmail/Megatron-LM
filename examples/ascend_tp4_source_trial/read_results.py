"""Check native completion and compare held-out and checkpoint replay results."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean
import struct

FLOAT = r"[-+\d.eE]+"
UPDATE = re.compile(
    r"iteration\s+(\d+)\s*/\s*100\s*\|\s*consumed samples:\s*(\d+).*?"
    rf"lm loss:\s*({FLOAT}).*?number of skipped iterations:\s*(\d+).*?"
    r"number of nan iterations:\s*(\d+)"
)
HELD_OUT = re.compile(
    rf"loss at iteration (\d+) on (validation|test) set \|\s*lm loss value:\s*({FLOAT})"
    rf"\s*\|\s*lm loss PPL:\s*({FLOAT})"
)
SCHEDULE = {"baseline": (0, 0), "train": (0, 100), "replay": (50, 100)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_native(log, stage):
    start, end = SCHEDULE[stage]
    updates = {}
    for step, samples, loss, skipped, nan in UPDATE.findall(log):
        step, loss = int(step), float(loss)
        require(step not in updates and int(samples) == step * 32 and
                int(skipped) == int(nan) == 0 and math.isfinite(loss),
                f"{stage}: invalid update at iteration {step}")
        updates[step] = loss
    require(list(updates) == list(range(start + 1, end + 1)),
            f"{stage}: incomplete update trace")
    metrics = {}
    for step, split, loss, ppl in HELD_OUT.findall(log):
        require(int(step) == end and split not in metrics, f"{stage}: unexpected {split} row")
        loss, ppl = float(loss), float(ppl)
        require(math.isfinite(loss) and math.isfinite(ppl) and
                math.isclose(ppl, math.exp(min(20, loss)), rel_tol=1e-5),
                f"{stage}: invalid {split} metric")
        metrics[split] = {"loss": loss, "ppl": ppl}
    require(set(metrics) == {"validation", "test"}, f"{stage}: missing held-out rows")
    return updates, metrics


def read_events(folder, expected_steps, end):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    rows = {}
    for tag, steps in {
        "lm loss": list(expected_steps),
        "lm loss validation": [end],
        "lm loss test": [end],
        "lm loss validation ppl": [end],
        "lm loss test ppl": [end],
    }.items():
        values = events.Scalars(tag) if tag in events.Tags()["scalars"] else []
        require([row.step for row in values] == steps and
                all(math.isfinite(row.value) for row in values),
                f"{folder}: missing or invalid {tag} events")
        rows[tag] = {row.step: row.value for row in values}
    return rows


def reconcile_loss_windows(updates, scalars, stage):
    """Match Megatron's stdout accumulator for the kit's --log-interval 1."""
    start, _ = SCHEDULE[stage]
    windows = {}
    for step, loss in updates.items():
        first = step
        expected = scalars[step]
        if step == start + 2:
            # Megatron logs the first update without resetting the FP32 accumulator.
            first -= 1
            summed = struct.unpack("<f", struct.pack("<f", scalars[first] + expected))[0]
            expected = summed / 2
        require(math.isclose(loss, expected, rel_tol=1e-6, abs_tol=1e-7),
                f"{stage}: log window {first}–{step} disagrees with TensorBoard")
        windows[step] = {"first_step": first, "last_step": step, "logged_mean": loss,
                         "expected_mean": expected}
    return windows


def compare_rank_digests(left, right):
    rows = []
    for rank, (expected, observed) in enumerate(zip(left, right, strict=True)):
        require(all(re.fullmatch(r"[0-9a-f]{64}", value) for value in (expected, observed)),
                f"invalid model SHA-256 for rank {rank}")
        rows.append({"rank": rank, "expected_sha256": expected, "observed_sha256": observed,
                     "equal": expected == observed})
    equal_count = sum(row["equal"] for row in rows)
    return {"equal_count": equal_count, "mismatch_count": len(rows) - equal_count,
            "per_rank": rows}


def checkpoint_inventory(folder):
    files = [path for path in sorted(folder.iterdir()) if path.is_file()]
    return {
        "captured_file_count": len(files),
        "distcp_shard_count": sum(path.suffix == ".distcp" for path in files),
        "metadata_file_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                                 for path in files if path.name in (".metadata", "metadata.json")},
    }


def collect(root):
    result = {}
    losses = {}
    initial_hashes = {}
    for stage, (start, end) in SCHEDULE.items():
        folder = root / stage
        command = json.loads((folder / "command.json").read_text())
        require(command["returncode"] == 0, f"{stage}: original command failed")
        workers = [json.loads((folder / f"rank-{rank}.json").read_text()) for rank in range(4)]
        require(all(
            worker["rank"] == rank and worker["backend"] == "hccl" and worker["iteration"] == start and
            worker["consumed_train_samples"] == start * 32 for rank, worker in enumerate(workers)
        ), f"{stage}: incorrect worker or checkpoint identity")
        initial_hashes[stage] = [worker["model_sha256"] for worker in workers]
        updates, held_out = read_native((folder / "native.log").read_text(errors="replace"), stage)
        events = read_events(folder / "tensorboard", range(start + 1, end + 1), end)
        windows = reconcile_loss_windows(updates, events["lm loss"], stage)
        for split, metrics in held_out.items():
            for metric, tag in (("loss", f"lm loss {split}"), ("ppl", f"lm loss {split} ppl")):
                require(math.isclose(metrics[metric], events[tag][end], rel_tol=1e-6),
                        f"{stage}: log and TensorBoard disagree on {split} {metric}")
        losses[stage] = events["lm loss"]
        result[stage] = {"updates": len(updates), "held_out": held_out,
                         "elapsed_seconds": command["elapsed_seconds"],
                         "native_returncode": command["returncode"],
                         "stdout_loss_windows": windows,
                         "tensorboard_step_loss": losses[stage]}

    def saved_hashes(stage, step):
        return [(root / stage / f"model-{step}-rank-{rank}.sha256").read_text().strip()
                for rank in range(4)]

    checkpoints = {
        "baseline_start_vs_train_start": compare_rank_digests(initial_hashes["baseline"],
                                                             initial_hashes["train"]),
        "train_save_50_vs_replay_load_50": compare_rank_digests(saved_hashes("train", 50),
                                                               initial_hashes["replay"]),
        "train_save_100_vs_replay_save_100": compare_rank_digests(saved_hashes("train", 100),
                                                                 saved_hashes("replay", 100)),
    }
    result["model_parameter_digest_comparison"] = checkpoints
    result["checkpoint_file_inventory"] = {
        f"{stage}_{step}": checkpoint_inventory(root / stage / "checkpoints" / f"iter_{step:07d}")
        for stage, step in (("train", 50), ("train", 100), ("replay", 100))
    }
    result["required_model_identity_checks_passed"] = all(
        checkpoints[key]["mismatch_count"] == 0
        for key in ("baseline_start_vs_train_start", "train_save_50_vs_replay_load_50")
    )
    deltas = {step: losses["replay"][step] - losses["train"][step] for step in range(51, 101)}
    result["comparison"] = {
        "final_model_bitwise_equal": checkpoints["train_save_100_vs_replay_save_100"]["mismatch_count"] == 0,
        "replay_exact_loss_match_count": sum(delta == 0 for delta in deltas.values()),
        "replay_loss_mismatch_count": sum(delta != 0 for delta in deltas.values()),
        "replay_loss_delta_by_step": deltas,
        "replay_max_abs_loss_delta": max(map(abs, deltas.values())),
        "replay_held_out_loss_delta": {
            split: result["replay"]["held_out"][split]["loss"] - result["train"]["held_out"][split]["loss"]
            for split in ("validation", "test")
        },
        "train_mean_loss_steps_1_10": mean(losses["train"][step] for step in range(1, 11)),
        "train_mean_loss_steps_91_100": mean(losses["train"][step] for step in range(91, 101)),
        "train_held_out_loss_delta_vs_step_zero": {
            split: result["train"]["held_out"][split]["loss"] - result["baseline"]["held_out"][split]["loss"]
            for split in ("validation", "test")
        },
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory containing the captured run")
    parser.add_argument("--result", type=Path, help="new result file outside a read-only capture")
    cli = parser.parse_args()
    result = collect(cli.output)
    report = json.dumps(result, indent=2) + "\n"
    with (cli.result or cli.output / "results.json").open("x") as output:
        output.write(report)
    print(report, end="")
    if not result["required_model_identity_checks_passed"]:
        parser.exit(1, "Required initial or step-50 model identity failed. See the per-rank result.\n")


if __name__ == "__main__":
    main()
