"""Rebuild the Batch09 PPO checkpoints, without importing archived experiments."""

import argparse, hashlib, json
from pathlib import Path
import torch
from .ppo import Policy, collect, update, save
from .scene import FOLLOW
from .camera import CameraTraining
from .evaluate import write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", type=Path, default=Path("feedback"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=[901, 902, 903])
    p.add_argument(
        "--arms", nargs="+", choices=["clean", "frame", "episode"], default=["clean"]
    )
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.envs, a.updates, a.seeds = 8, 4, [901]
    if (
        min(a.envs, *a.seeds) < 1
        or not 4 <= a.updates <= 10000
        or a.updates % 4
        or len(set(a.seeds)) != len(a.seeds)
        or len(set(a.arms)) != len(a.arms)
    ):
        p.error(
            "Positive sizes, distinct seeds and arms, updates divisible by four (4..10000)"
        )
    torch.set_num_threads(1)
    horizon = 12 if a.smoke else 300
    c = dict(epochs=1 if a.smoke else 4, batch=2048)
    cfg = {k: str(v) for k, v in vars(a).items() if k not in ("resume", "out")}
    if str(a.init) != "feedback":
        cfg["init_sha"] = hashlib.sha256(a.init.read_bytes()).hexdigest()
    cfg["code"] = {
        name: hashlib.sha256(
            Path(__file__).with_name(name + ".py").read_bytes()
        ).hexdigest()
        for name in ("train", "plant", "scene", "camera", "ppo")
    }
    manifest = a.out / "manifest.json"
    if a.resume:
        if json.loads(manifest.read_text()) != cfg:
            p.error("Configuration mismatch")
    else:
        a.out.mkdir(parents=True)
        manifest.write_text(json.dumps(cfg, indent=2))
    total = len(a.arms) * len(a.seeds) * a.updates
    done = 0
    for seed in a.seeds:
        for arm in a.arms:
            folder = a.out / f"{arm}_{seed}"
            folder.mkdir(exist_ok=True)
            latest = folder / "latest.pt"
            torch.manual_seed(71)
            model = Policy("feedback").to(a.device)
            opt = torch.optim.Adam(
                [
                    dict(
                        params=[
                            v
                            for k, v in model.named_parameters()
                            if not k.startswith("critic.")
                        ],
                        lr=3e-5,
                    ),
                    dict(params=model.critic.parameters(), lr=0.001),
                ]
            )
            log = []
            if latest.exists():
                ck = torch.load(latest, weights_only=True, map_location="cpu")
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                log = ck["log"]
            else:
                if str(a.init) != "feedback":
                    model.load_state_dict(
                        torch.load(a.init, weights_only=True, map_location="cpu")[
                            "model"
                        ]
                    )
                save(folder / "stage0.pt", dict(model=model.state_dict()))
            done += len(log)
            for i in range(len(log), a.updates):
                key = 7000000 + seed * 10000 + i
                torch.manual_seed(key)
                env = CameraTraining(a.envs, a.device, key, horizon, FOLLOW, arm)
                batch, r, bad = collect(env, model, horizon)
                log.append(
                    dict(
                        step=i + 1,
                        decisions=(i + 1) * horizon * a.envs,
                        reward=r,
                        failures=bad,
                        **update(model, opt, batch, c),
                    )
                )
                if (i + 1) % (a.updates // 4) == 0:
                    save(
                        folder / f"stage{(i+1)*4//a.updates}.pt",
                        dict(model=model.state_dict()),
                    )
                save(
                    latest,
                    dict(model=model.state_dict(), opt=opt.state_dict(), log=log),
                )
                write(folder / "train.csv", log)
                done += 1
                print(
                    f"[{done}/{total}] {arm} seed {seed} update {i+1}, reward {r:.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
