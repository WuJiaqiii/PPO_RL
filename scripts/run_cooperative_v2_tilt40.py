"""Launch the from-scratch 40-degree simulation curriculum."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from run_cooperative_v2 import REPO, prepare_runner


CONFIG = REPO / "configs/cooperative_flight_curriculum_v2_3km_30mps_tilt40.yaml"
PATCH = REPO / "scripts/cooperative_v2_tilt40.patch"
RETENTION_PATCH = REPO / "scripts/cooperative_v2_retention_warnings.patch"


def main():
    with TemporaryDirectory(prefix="cooperative-v2-tilt40-") as directory:
        runner = prepare_runner(Path(directory))
        for patch in (PATCH, RETENTION_PATCH):
            subprocess.run(["git", "apply", str(patch)], cwd=directory, check=True)
        result = subprocess.run(
            [
                sys.executable,
                "-u",
                str(runner),
                "--repo",
                str(REPO),
                "--config",
                str(CONFIG),
                *sys.argv[1:],
            ]
        )
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
