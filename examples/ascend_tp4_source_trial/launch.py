"""Construct and run the three native torchrun commands, with receipts."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

KIT = Path(__file__).resolve().parent
STAGES = ("baseline", "train", "replay")


def build_commands(data, output, port):
    workload = json.loads((KIT / "inputs/workload.json").read_text())
    for i, arg in enumerate(workload):
        if arg.startswith("/inputs/data/"):
            workload[i] = str(data / arg.removeprefix("/inputs/data/"))
        elif arg == "--distributed-backend":
            assert workload[i + 1] == "nccl"
            workload[i + 1] = "hccl"
    common = [
        sys.executable, "-m", "torch.distributed.run", "--nnodes=1",
        "--nproc-per-node=4", "--master-addr=127.0.0.1", f"--master-port={port}",
        str(output / "source/mcore/pretrain_gpt.py"), *workload,
        "--data-cache-path", str(output / "dataset-cache"),
        "--no-masked-softmax-fusion",
    ]
    train = output / "train/checkpoints"
    extra = {
        "baseline": ["--skip-train", "--no-load-optim"],
        "train": ["--save", str(train)],
        "replay": ["--load", str(train), "--ckpt-step", "50",
                   "--save", str(output / "replay/checkpoints")],
    }
    return {
        stage: [*common, "--tensorboard-dir", str(output / stage / "tensorboard"),
                *extra[stage]]
        for stage in STAGES
    }


def run_stage(stage, argv, output):
    folder = output / stage
    folder.mkdir(exist_ok=False)
    env = dict(os.environ, PORT_STAGE=stage, PORT_EVIDENCE=str(folder))
    if stage == "replay":
        env["PORT_REPLICA_PROOFS"] = str(Path(argv[argv.index("--load") + 1]).parent)
    start = time.monotonic()
    receipt = {"argv": argv, "start_utc": datetime.now(timezone.utc).isoformat(),
               "cwd": str(output / "source/mcore")}
    receipt_path = folder / "command.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Starting {stage}. Native log: {folder / 'native.log'}", flush=True)
    rc = None
    try:
        with (folder / "native.log").open("wb") as log:
            with subprocess.Popen(argv, cwd=receipt["cwd"], env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as command:
                for line in command.stdout:
                    log.write(line)
                    log.flush()
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                rc = command.wait()
    finally:
        receipt.update(returncode=rc, elapsed_seconds=time.monotonic() - start,
                       end_utc=datetime.now(timezone.utc).isoformat())
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    if rc:
        raise SystemExit(rc if rc > 0 else 128 - rc)
    if stage != "baseline":
        ckpt = folder / "checkpoints"
        expected = (50, 100) if stage == "train" else (100,)
        if (ckpt / "latest_checkpointed_iteration.txt").read_text().strip() != "100":
            raise RuntimeError(f"{stage}: missing final iteration 100")
        for step in expected:
            path = ckpt / f"iter_{step:07d}"
            if not (path / "common.pt").is_file() or not list(path.glob("*.distcp")):
                raise RuntimeError(f"Incomplete torch_dist checkpoint at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", action="store_true")
    cli = parser.parse_args()
    port = int(os.environ.get("MASTER_PORT", "29500")) if cli.plan else int(os.environ["MASTER_PORT"])
    if not 0 < port < 65536:
        parser.error("MASTER_PORT must be between 1 and 65535")
    output = cli.output.resolve()
    commands = build_commands(cli.data.resolve(), output, port)
    if cli.plan:
        print(json.dumps(commands, indent=2))
        return
    for stage, argv in commands.items():
        run_stage(stage, argv, output)


if __name__ == "__main__":
    main()
