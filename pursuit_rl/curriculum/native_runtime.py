"""Load the bundled V2 simulation without retaining temporary modules."""

from contextlib import contextmanager
from importlib import import_module
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import RLock
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[2]
BUNDLE = PurePosixPath("runs/cooperative_curriculum_runner_20261201/bundle")
SOURCE_ARCHIVE = REPO / "docs/cooperative-flight/source_snapshot.zip"
RUNNER_PATCH = REPO / "scripts/cooperative_v2_runner.patch"
_IMPORT_LOCK = RLock()


def prepare_runner(directory):
    bundle = directory.joinpath(*BUNDLE.parts)
    bundle.mkdir(parents=True)
    with ZipFile(SOURCE_ARCHIVE) as archive:
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if path.parent == BUNDLE and not entry.is_dir():
                with archive.open(entry) as source:
                    (bundle / path.name).write_bytes(source.read())

    subprocess.run(["git", "apply", str(RUNNER_PATCH)], cwd=directory, check=True)
    return bundle / "cooperative_curriculum.py"


@contextmanager
def native_api():
    """Give a caller a fresh copy of the original simulator modules."""
    with _IMPORT_LOCK, TemporaryDirectory(prefix="task-conditioned-flight-") as temporary:
        directory = prepare_runner(Path(temporary)).parent
        names = {file.stem for file in directory.glob("*.py")}
        previous_modules = {name: sys.modules.pop(name) for name in names if name in sys.modules}
        previous_path = sys.path.copy()
        sys.path.insert(0, str(directory))
        try:
            api = import_module("cooperative_curriculum")
            api.integrated.configure(REPO)
            yield api
        finally:
            sys.path[:] = previous_path
            sys.path_importer_cache.pop(str(directory), None)
            for name in names:
                sys.modules.pop(name, None)
            sys.modules.update(previous_modules)
