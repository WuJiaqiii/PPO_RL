"""Test transfer to new box errors without calibration at inference."""

import argparse, hashlib, json
from pathlib import Path
import torch
from scripts.b07_env import Filming, FOLLOW, filming_observation
from scripts.b09_boxes import Detector, PROFILES
from scripts.run_batch07 import (
    Policy,
    train,
    load,
    save,
    film_panel,
    write_csv,
    hold_panel,
)

ARMS = ("clean", "frame", "episode")


class CameraTraining:
    """A sensor wrapper: true geometry, reward, termination and actor size stay unchanged."""

    def __init__(self, n, d, key, h, slots, arm):
        self.env = Filming(n, d, key, h, slots)
        self.rng = torch.Generator(device=d).manual_seed(key + 35000)
        self.arm = arm
        self.bias = torch.zeros(n, 1, device=d)
        self.noise = torch.zeros_like(self.bias)
        self.reset_camera(torch.ones(n, dtype=torch.bool, device=d))

    def draw_bias(self):
        u = torch.rand(self.bias.shape, device=self.bias.device, generator=self.rng)
        # Equal marginal gain distribution for frame and episode arms.
        return torch.where(u < 0.25, 0.0, (u - 0.625) * (0.16 / 0.75))

    def reset_camera(self, mask):
        if self.arm == "clean":
            return
        self.bias = torch.where(mask[:, None], self.draw_bias(), self.bias)
        self.noise = torch.where(
            mask[:, None], torch.zeros_like(self.noise), self.noise
        )

    def reset(self, mask):
        self.env.reset(mask)
        self.reset_camera(mask)

    def privileged(self):
        return self.env.privileged()

    def encode(self, obs):
        if self.arm == "clean":
            return obs
        box = self.env.box.clone()
        box[:, 2:] *= 1 + self.bias + self.noise
        return filming_observation(box, obs[:, 3:], self.env.visible)

    def observe(self):
        return self.encode(self.env.observe())

    def transition(self, a):
        obs, r, b, t = self.env.transition(a)
        if self.arm != "clean":
            gain = self.draw_bias()
            if self.arm == "frame":
                self.bias = gain
            self.noise = 0.02 * torch.randn(
                self.bias.shape, device=self.bias.device, generator=self.rng
            ).clamp(-3, 3)
        return self.encode(obs), r, b, t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[901, 902, 903])
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--updates", type=int, default=15)
    p.add_argument("--eval-n", type=int, default=64)
    for k in ["smoke", "resume", "plan"]:
        p.add_argument("--" + k, action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.seeds, a.updates, a.envs, a.eval_n = [901], 1, 8, 4
    if (
        min(*a.seeds, a.envs, a.updates, a.eval_n) < 1
        or len(set(a.seeds)) != len(a.seeds)
        or a.updates >= 2500
    ):
        p.error("Check budgets and seeds")
    a.task = "follow"
    tests = [149001] if a.smoke else [149001, 149002, 149003]
    cases = (
        [("F4", k) for k in PROFILES if k != "unseen"]
        + [("F5", k) for k in ("clean", "small", "large", "combined")]
        + [("R11", "clean")]
    )
    c = dict(h=12 if a.smoke else 300, epochs=1 if a.smoke else 4, batch=2048)
    total = len(a.seeds) * (len(ARMS) * 4 * a.updates + len(cases) * len(tests))
    print(
        len(a.seeds) * len(ARMS),
        "runs,",
        4 * c["h"] * a.updates * a.envs,
        "decisions/run",
    )
    if a.plan:
        return
    torch.set_num_threads(1)
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    src = Path(__file__).parent
    files = [
        src / (name + ".py")
        for name in (
            "train_batch09",
            "b09_boxes",
            "b07_env",
            "run_batch07",
            "run_position_hold",
            "b04_precision",
            "run_basic_hover",
        )
    ]
    files.append(src.parent / "pursuit_rl/simulation/torch_backend.py")
    cfg = dict(
        args={k: str(v) for k, v in vars(a).items() if k not in ("out", "resume")},
        tests=tests,
        init=(
            "feedback"
            if str(a.init) == "feedback"
            else hashlib.sha256(a.init.read_bytes()).hexdigest()
        ),
        code={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )
    manifest = a.out / "manifest.json"
    if a.resume:
        if json.loads(manifest.read_text()) != cfg:
            p.error("Config mismatch")
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(cfg, indent=2))
    done = 0

    def tick(msg):
        nonlocal done
        done += 1
        print(f"[{done}/{total} {done/total:.1%}] {msg}", flush=True)

    rows = []
    for seed in a.seeds:
        models = {}
        for arm in ARMS:
            folder = a.out / f"{arm}_{seed}"
            train(
                a,
                folder,
                "mixed",
                seed,
                FOLLOW,
                c,
                tick,
                lambda *args: CameraTraining(*args, arm),
            )
            m = Policy("scratch")
            m.load_state_dict(load(folder / "stage4.pt")["model"])
            models[arm] = m.to(a.device).eval()
        for route, profile in cases:
            folder = a.out / f"{seed}_{route}_{profile}"
            folder.mkdir(exist_ok=True)
            for test in tests:
                cache = folder / f"{test}.pt"
                if not cache.exists():
                    h = 60 if a.smoke else 1500
                    if route == "R11":
                        result = hold_panel(
                            models, 11, test, a.eval_n, h, a.device, folder
                        )
                    else:
                        detector = Detector(profile, test, a.device)

                        def sensor(e, obs):
                            b = e.box.clone()
                            b[:, 2:] *= detector.sample(a.eval_n).repeat(len(models), 1)
                            return filming_observation(b, obs[:, 3:], e.visible)

                        result = film_panel(
                            models,
                            int(route[1]),
                            test,
                            a.eval_n,
                            h,
                            a.device,
                            folder,
                            sensor=sensor,
                        )
                    save(
                        cache,
                        [
                            {
                                k: v if v is None or k == "stage" else float(v)
                                for k, v in row.items()
                            }
                            for row in result
                        ],
                    )
                for row in load(cache):
                    arm = row.pop("stage")
                    rows.append(
                        dict(
                            seed=seed,
                            test=test,
                            arm=arm,
                            route=route,
                            profile=profile,
                            strict=None,
                            lost=None,
                            near=None,
                            center=None,
                        )
                        | row
                    )
                write_csv(a.out / "cross_eval.csv", rows)
                tick(f"{seed} {route} {profile} {test}")
        summary = []
        for route, profile in cases:
            scores = {}
            for arm in ARMS:
                group = [
                    r
                    for r in rows
                    if (r["route"], r["profile"], r["arm"]) == (route, profile, arm)
                ]
                scores[arm] = sum(r["score"] for r in group) / len(group)
                summary.append(
                    dict(
                        route=route,
                        profile=profile,
                        arm=arm,
                        seeds=len(group) // len(tests),
                        score=scores[arm],
                        delta_pp=100 * (scores[arm] - scores["clean"]),
                        success=sum(r["success"] for r in group) / len(group),
                        exit=sum(r["exit"] for r in group) / len(group),
                    )
                )
        write_csv(a.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
