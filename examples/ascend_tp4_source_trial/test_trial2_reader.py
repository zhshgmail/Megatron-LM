"""Regression against the untouched trial-two evidence and its custody tar."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from read_results import reconcile_loss_windows


def verify_capture(root, archive):
    prefix = "output/port/"
    with tarfile.open(archive) as package:
        members = [member for member in package if member.isfile() and member.name.startswith(prefix)]
        names = {member.name.removeprefix(prefix) for member in members}
        assert len(members) == len(names)
        assert names == {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
        for member in members:
            path = root / member.name.removeprefix(prefix)
            with package.extractfile(member) as original, path.open("rb") as captured:
                assert sha256(original.read()).digest() == sha256(captured.read()).digest(), path
    return len(members)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("custody_tar", type=Path)
    cli = parser.parse_args()
    files = verify_capture(cli.capture, cli.custody_tar)
    reader = Path(__file__).resolve().with_name("read_results.py")
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        output = Path(directory) / "report.json"
        run = subprocess.run(
            [sys.executable, "-B", str(reader), str(cli.capture), "--result", str(output)],
            capture_output=True, text=True,
        )
        assert run.returncode == 1, run.stderr
        assert "Required initial or step-50 model identity failed" in run.stderr
        result = json.loads(output.read_text())

    for stage, first, second in (("train", 1, 2), ("replay", 51, 52)):
        windows = result[stage]["stdout_loss_windows"]
        scalars = {int(step): value for step, value in result[stage]["tensorboard_step_loss"].items()}
        row = windows[str(second)]
        assert (row["first_step"], row["last_step"]) == (first, second)
        assert not math.isclose(row["logged_mean"], scalars[second], rel_tol=1e-6)
        assert math.isclose(row["logged_mean"], (scalars[first] + scalars[second]) / 2, rel_tol=1e-6)
        try:
            reconcile_loss_windows({second: scalars[second]}, scalars, stage)
        except ValueError as error:
            assert "disagrees with TensorBoard" in str(error)
        else:
            raise AssertionError("A per-step substitution for the logged window was accepted")

    assert [result[stage]["updates"] for stage in ("baseline", "train", "replay")] == [0, 100, 50]
    hashes = result["model_parameter_digest_comparison"]
    assert hashes["baseline_start_vs_train_start"]["equal_count"] == 4
    assert [row["rank"] for row in hashes["train_save_50_vs_replay_load_50"]["per_rank"]
            if not row["equal"]] == [2, 3]
    assert hashes["train_save_100_vs_replay_save_100"]["mismatch_count"] == 4
    assert result["comparison"]["replay_loss_mismatch_count"] == 49
    assert not result["comparison"]["final_model_bitwise_equal"]
    assert verify_capture(cli.capture, cli.custody_tar) == files
    print(f"PASS: {files} raw files match custody before and after; both stdout windows reconcile; "
          "true step-50 mismatches remain a failed identity check with a complete report")


if __name__ == "__main__":
    main()
