"""Source identity for Course 19 training, resume, and evaluation."""

from pathlib import Path

from pursuit_rl.artifacts.io import file_sha256

ROOT = Path(__file__).resolve().parents[2]
LEGACY_REVISION = "217a60dc7b8a531ddc3f0217878b45a939ecd635"
ORIGINAL_CODE_HINT = (
    "Use the matching checkout recorded for the run. For Course 19 runs from "
    f"before the cleanup, see docs/legacy_experiments.md (checkout {LEGACY_REVISION})."
)


def code_identity():
    paths = [
        Path(__file__),
        ROOT / "scripts/run_task_conditioned_curriculum.py",
        ROOT / "pursuit_rl/learning/ppo.py",
        ROOT / "pursuit_rl/learning/buffers.py",
        ROOT / "pursuit_rl/simulation/torch_backend.py",
        ROOT / "pursuit_rl/simulation/torch_device.py",
        ROOT / "pursuit_rl/simulation/rescue_control.py",
        ROOT / "pursuit_rl/training/task_conditioned.py",
        ROOT / "pursuit_rl/config/defaults.yaml",
        ROOT / "pursuit_rl/config/loader.py",
        ROOT / "pursuit_rl/config/schema.py",
        ROOT / "pursuit_rl/config/rescue.py",
        ROOT / "pursuit_rl/artifacts/io.py",
        ROOT / "pursuit_rl/evaluation/pairing.py",
        ROOT / "scripts/cooperative_v2_runner.patch",
        ROOT / "docs/cooperative-flight/source_snapshot.zip",
    ]
    paths.extend((ROOT / "pursuit_rl/curriculum").glob("*.py"))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted(paths)}
