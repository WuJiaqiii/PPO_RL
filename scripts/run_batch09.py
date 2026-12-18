"""Batch09: frozen-policy, paired camera ablations and independent trace replay."""

import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import torch
from scripts.b09_boxes import Panel, METHODS, PROFILES, load_gain
from scripts.batch03_metrics import write_csv


def replay(src, case):
    with zipfile.ZipFile(src) as z:
        names = sorted(
            n
            for n in z.namelist()
            if "/" + case + "/" in n and n.endswith(".csv") and "__MACOSX" not in n
        )
        if not names:
            raise ValueError("Expected Batch08 archive, unmodified camera traces")
        clips = []
        for name in names:
            data = np.genfromtxt(z.open(name), names=True, delimiter=",")
            if len(data) != 1500 or data["terminated"].any():
                raise ValueError("Expected 1500 live frames: " + name)
            clips.append(np.stack([data[k] for k in ["cx", "cy", "w", "h"]], 1))
        return torch.tensor(np.stack(clips, 1), dtype=torch.float32)


def audit(clips, panel):
    live = torch.ones(len(METHODS) * panel.n, dtype=torch.bool, device=clips.device)
    out = torch.stack([panel(b.repeat(len(METHODS), 1), live) for b in clips])
    rows = []
    for method, boxes in zip(METHODS, out.chunk(len(METHODS), 1)):
        rel = (boxes[:, :, 2:].mean(-1) / clips[:, :, 2:].mean(-1) - 1) * 100
        rows.append(
            dict(
                method=method,
                bias_pct=rel.mean().item(),
                mae_pct=rel.abs().mean().item(),
                p95_pct=rel.abs().quantile(0.95).item(),
            )
        )
    return rows


def closed(model, case, seed, n, h, device, folder, panel):
    from scripts.run_batch07 import film_panel
    from scripts.b07_env import filming_observation

    def sensor(env, obs):
        measured = panel(env.box, env.visible)
        return filming_observation(measured, obs[:, 3:], env.visible)

    folder.mkdir(exist_ok=True)
    rows = film_panel(
        dict.fromkeys(METHODS, model),
        int(case[1]),
        seed,
        n,
        h,
        device,
        folder,
        sensor=sensor,
    )
    for row in rows:
        row["method"] = row.pop("stage")
    return rows


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--weights", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--profiles", nargs="+", choices=list(PROFILES), default=list(PROFILES)
    )
    p.add_argument("--cases", nargs="+", choices=["F4", "F5"], default=["F4", "F5"])
    p.add_argument("--seeds", type=int, nargs="+", default=[139001, 139002, 139003])
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.n < 1 or any(len(set(x)) != len(x) for x in (a.profiles, a.cases, a.seeds)):
        p.error("Use n>=1 and unique cases, profiles and seeds")
    if a.smoke:
        a.n, a.seeds = 4, [139001]
    torch.set_num_threads(1)
    source = a.archive or a.weights
    gain = load_gain(a.calibration) if a.calibration else None
    model = None
    if a.weights:
        from scripts.run_position_hold import Policy

        model = Policy("scratch")
        model.load_state_dict(
            torch.load(a.weights, map_location="cpu", weights_only=True)["model"]
        )
        model.to(a.device).eval()
    cfg = dict(
        args={k: str(v) for k, v in vars(a).items() if k not in ("out", "resume")},
        sha=hashlib.sha256(source.read_bytes()).hexdigest(),
        gain=gain.tolist() if gain is not None else "synthetic camera calibration",
        code={
            f: hashlib.sha256(
                Path(__file__).with_name(f + ".py").read_bytes()
            ).hexdigest()
            for f in [
                "run_batch09",
                "b09_boxes",
                "b07_env",
                "run_batch07",
                "run_position_hold",
            ]
        },
    )
    manifest = a.out / "manifest.json"
    if a.resume:
        if json.loads(manifest.read_text()) != cfg:
            p.error("Incompatible run")
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(cfg, indent=2))
    rows = []
    total = len(a.cases) * len(a.profiles) * len(a.seeds)
    for case in a.cases:
        clips = replay(a.archive, case).to(a.device) if a.archive else None
        if a.smoke and a.archive:
            clips = clips[:60, :4]
        n = clips.shape[1] if a.archive else a.n
        for profile in a.profiles:
            for seed in a.seeds:
                panel = Panel(profile, seed, n, a.device, gain)
                cache = a.out / f"{case}_{profile}_{seed}.json"
                if cache.exists():
                    output = json.loads(cache.read_text())
                else:
                    output = (
                        audit(clips, panel)
                        if a.archive
                        else closed(
                            model,
                            case,
                            seed,
                            n,
                            60 if a.smoke else 1500,
                            a.device,
                            a.out / profile,
                            panel,
                        )
                    )
                    tmp = cache.with_suffix(".tmp")
                    tmp.write_text(json.dumps(output, allow_nan=False))
                    tmp.replace(cache)
                rows.extend(
                    dict(
                        case=case,
                        profile=profile,
                        seed=seed,
                        n=n,
                        gain_w=panel.gain[0].item(),
                        gain_h=panel.gain[1].item(),
                        **r,
                    )
                    for r in output
                )
                write_csv(a.out / "metrics.csv", rows)
                print(
                    f"[{len(rows)//len(METHODS)}/{total}] {case} {profile} {seed}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
