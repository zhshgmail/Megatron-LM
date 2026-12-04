"""Exercise pristine source preparation, launch invariants and result validation."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

from launch import KIT, build_commands, run_stage
from prepare import prepare, prepare_adaptor
from read_results import read_native


def local_test():
    subprocess.run(["bash", "-n", str(KIT / "run.sh")], check=True)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=KIT / "inputs", check=True)
    # Keep all local writes within the customer workspace.
    with TemporaryDirectory(dir=KIT.parent) as directory:
        root = Path(directory)
        subprocess.run(["tar", "-xf", str(KIT / "inputs/mcore.tar.gz"), "-C", directory],
                       check=True)
        prepare(root)
        main = ast.parse((root / "pretrain_gpt.py").read_text())
        assert any(isinstance(node, ast.Import) and node.names[0].name == "megatron_adaptor"
                   for node in main.body)
        assert '"hccl"' in (root / "megatron/training/config/common_config.py").read_text()
        try:
            prepare(root)
        except ValueError:
            pass
        else:
            raise AssertionError("preparation accepted a modified source tree")

        adaptor = root / "adaptor"
        adaptor.mkdir()
        subprocess.run(["tar", "-xf", str(KIT / "inputs/adaptor.tar.gz"), "-C", str(adaptor)],
                       check=True)
        prepare_adaptor(adaptor)
        spec = importlib.util.spec_from_file_location(
            "trial2_patch_manager", adaptor / "megatron_adaptor/patches/patch_manager.py"
        )
        manager = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(manager)
        target, alias, lazy = (ModuleType(name) for name in
                               ("trial2_target", "trial2_alias", "trial2_lazy"))
        target.version = alias.version = lambda: "before"

        def reject_lazy_import(name):
            raise AssertionError(f"Unexpected lazy import of {name}")

        lazy.__getattr__ = reject_lazy_import
        modules = (target, alias, lazy)
        sys.modules.update((module.__name__, module) for module in modules)
        try:
            patch = manager.Patch("trial2_target.version", lambda: "after", False)
            patch.apply_patch()
            assert target.version() == alias.version() == "after"
        finally:
            for module in modules:
                del sys.modules[module.__name__]

        native = build_commands(Path("/inputs/data"), root, 28701)
        workload = json.loads((KIT / "inputs/workload.json").read_text())
        workload[workload.index("nccl")] = "hccl"
        for command in native.values():
            assert command[8:8 + len(workload)] == workload
            assert "--nproc-per-node=4" in command
        assert "--load" not in native["train"] and "--load" not in native["baseline"]
        assert "--skip-train" in native["baseline"]
        assert native["replay"][-6:] == ["--load", str(root / "train/checkpoints"),
                                        "--ckpt-step", "50", "--save",
                                        str(root / "replay/checkpoints")]
        assert "--no-load-optim" not in native["replay"] and "--no-load-rng" not in native["replay"]

        rows = [
            f"iteration {i}/100 | consumed samples: {i*32} | lm loss: 2.000000E+00 | "
            "number of skipped iterations: 0 | number of nan iterations: 0"
            for i in range(51, 101)
        ]
        rows.extend(f"validation loss at iteration 100 on {split} set | "
                    " lm loss value: 2.000000E+00 | lm loss PPL: 7.389056E+00 |"
                    for split in ("validation", "test"))
        updates, metrics = read_native("\n".join(rows), "replay")
        assert list(updates) == list(range(51, 101)) and metrics["test"]["loss"] == 2
        for invalid in (rows[1:], rows[:-1], [*rows, rows[0]]):
            try:
                read_native("\n".join(invalid), "replay")
            except ValueError:
                pass
            else:
                raise AssertionError("incomplete or repeated native evidence accepted")

        (root / "source/mcore").mkdir(parents=True)
        try:
            run_stage("baseline", [sys.executable, "-c", "print('native test'); raise SystemExit(7)"], root)
        except SystemExit as error:
            assert error.code == 7
        else:
            raise AssertionError("native exit did not propagate")
        receipt = json.loads((root / "baseline/command.json").read_text())
        assert receipt["returncode"] == 7 and receipt["elapsed_seconds"] > 0
        assert (root / "baseline/native.log").read_text() == "native test\n"
    print("Local archive, preparation, command, evidence and exit propagation tests passed")


if __name__ == "__main__":
    local_test()
