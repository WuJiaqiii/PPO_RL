"""Launch the V2 cooperative flight curriculum from the archived simulator."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pursuit_rl.curriculum.native_runtime import BUNDLE, REPO, prepare_runner

CONFIG = REPO / "configs/cooperative_flight_curriculum_v2_3km_30mps.yaml"


def main():
    with TemporaryDirectory(prefix="cooperative-v2-") as temporary:
        runner = prepare_runner(Path(temporary))
        command = [
            sys.executable,
            "-u",
            str(runner),
            "--repo",
            str(REPO),
            "--config",
            str(CONFIG),
            *sys.argv[1:],
        ]
        return subprocess.run(command).returncode


if __name__ == "__main__":
    raise SystemExit(main())
