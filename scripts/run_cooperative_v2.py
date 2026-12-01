"""Launch the V2 cooperative flight curriculum from the archived simulator."""

from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

REPO = Path(__file__).resolve().parent.parent
BUNDLE = PurePosixPath("runs/cooperative_curriculum_runner_20261201/bundle")
CONFIG = REPO / "configs/cooperative_flight_curriculum_v2_3km_30mps.yaml"


def prepare_runner(directory):
    bundle = directory.joinpath(*BUNDLE.parts)
    bundle.mkdir(parents=True)
    archive_path = REPO / "docs/cooperative-flight/source_snapshot.zip"
    with ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if path.parent == BUNDLE and not entry.is_dir():
                with archive.open(entry) as source:
                    (bundle / path.name).write_bytes(source.read())

    patch = REPO / "scripts/cooperative_v2_runner.patch"
    subprocess.run(["git", "apply", str(patch)], cwd=directory, check=True)
    return bundle / "cooperative_curriculum.py"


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
