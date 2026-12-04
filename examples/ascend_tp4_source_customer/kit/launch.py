"""Run an uninterrupted job and a fresh job loading its iteration 50."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import os

KIT = Path(__file__).resolve().parent
OUTPUT = Path(sys.argv[1])
WORKLOAD = json.loads((OUTPUT / "effective-workload.json").read_text())
TORCHRUN = [
    sys.executable, "-u", "-m", "torch.distributed.run",
    "--nnodes=1", "--nproc-per-node=4", "--max-restarts=0",
    "--master-addr=127.0.0.1", f"--master-port={os.environ['MASTER_PORT']}",
]


def launch(name, extra):
    output = OUTPUT / name
    output.mkdir()
    command = [
        *TORCHRUN, str(KIT / "worker.py"), *WORKLOAD,
        "--async-strategy", "mcore",
        "--data-cache-path", str(OUTPUT / "dataset-cache"),
        "--save", str(output / "checkpoints"),
        "--tensorboard-dir", str(output / "tensorboard"), *extra,
    ]
    (output / "command.txt").write_text(shlex.join(command) + "\n")
    started = time.monotonic()
    with (output / "train.log").open("wb") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in iter(process.stdout.readline, b""):
            log.write(line)
            log.flush()
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        status = process.wait()
    (output / "exit.json").write_text(json.dumps({
        "exit_code": status, "wall_seconds": time.monotonic() - started,
    }, indent=2) + "\n")
    if status:
        raise SystemExit(status if status > 0 else 128 - status)
    return output


if __name__ == "__main__":
    first = launch("fresh", [])
    load = first / "checkpoints"
    if not (load / "iter_0000050" / ".metadata").is_file():
        raise RuntimeError(f"checkpoint 50 is missing or incomplete under {load}")
    # Recreating the fixed WikiText loaders must preserve the restored training CPU RNG.
    worker_seed = WORKLOAD[WORKLOAD.index("--seed") + 1]
    launch("resume", ["--load", str(load), "--ckpt-step", "50",
                      "--dataloader-worker-seed", worker_seed])
