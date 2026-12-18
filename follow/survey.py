"""Paired large-world trials. All routes and sensor profiles share initial conditions."""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from .config import load, validate, validate_large, ROUTES, integer, between, check
from .large import Wide
from .evaluate import write, longest
from .features import History, restore

PROFILES = ("clean", "small", "large", "jitter", "drift", "combined")


def settings(path):
    cfg = load(path)
    # Resolve relative to the YAML that declares the training preset.
    base = load(cfg.pop("training"))
    validate(base)
    keys = "depth follow_m cruise size_px center_px warmup_s duration_s".split()
    check(
        set(cfg) == set(keys + ["routes", "profiles", "n", "seeds", "tolerance_m"]),
        "survey fields",
    )
    validate_large({k: cfg[k] for k in keys}, base["world"])
    for k, allowed in [("routes", ROUTES), ("profiles", PROFILES), ("seeds", None)]:
        v = cfg[k]
        check(
            isinstance(v, list)
            and v
            and len(set(v)) == len(v)
            and all(integer(x) if allowed is None else x in allowed for x in v),
            k,
        )
    check(integer(cfg["n"]) and between(cfg["tolerance_m"], 0.1, 15), "n or tolerance")
    cfg["world"] = base["world"]
    cfg["course"] = base["courses"][-1]
    cfg["course"].pop("large")
    return cfg


def build(c, seed, device, h):
    n = c["n"]
    pairs = [(r, p) for r in c["routes"] for p in c["profiles"]]
    courses = [
        dict(
            c["course"],
            large={
                k: c[k]
                for k in "depth follow_m cruise size_px center_px warmup_s duration_s".split()
            },
            routes=[r],
            bbox=dict(mode="clean", bias=0, jitter=0),
        )
        for r, p in pairs
    ]
    ids = torch.arange(len(pairs), device=device).repeat_interleave(n)
    e = Wide(courses, ids, device, seed, h, c["world"])
    # Sample once with n rows, regardless of selection and ordering.
    base = Wide(
        courses,
        torch.zeros(n, dtype=torch.long, device=device),
        device,
        seed,
        h,
        c["world"],
    )

    def tile(x):
        return x.repeat((len(pairs),) + (1,) * (x.ndim - 1))

    for name, value in vars(base.u).items():
        setattr(e.u, name, tile(value))
    for name in ("start", "ref", "speed", "phase"):
        setattr(e, name, tile(getattr(base, name)))
    e.copies = len(pairs)
    e.rng = torch.Generator(device=device).manual_seed(seed + 6001)

    def mask(*names):
        return torch.tensor([p in names for _, p in pairs], device=device)[ids]

    e.size_noise *= mask("jitter", "combined")
    e.center_noise *= mask("jitter", "combined")
    e.profile = (1.0 - 0.1 * mask("small", "combined") + 0.1 * mask("large"))[:, None]
    e.drifting = mask("drift")[:, None]
    return pairs, e


@torch.no_grad()
def simulate(model, c, seed, device, smoke):
    h = 32 if smoke else c["duration_s"] * 50
    pairs, e = build(c, seed, device, h)
    obs = e.observe()
    history = History(getattr(model, "feature", "raw"))
    static = e.profile
    data = torch.empty(h, e.n, 26, device=device)
    for i in range(h):
        a = model(history.step(obs)).tanh()
        e.profile = static + e.drifting * (0.10 * np.sin(2 * np.pi * (i + 1) / 1500))
        obs, _, bad, _ = e.transition(a)
        R = e.u.rot
        angles = torch.stack(
            [
                torch.atan2(R[:, 2, 1], R[:, 2, 2]),
                torch.asin((-R[:, 2, 0]).clamp(-1, 1)),
                torch.atan2(R[:, 1, 0], R[:, 0, 0]),
            ],
            1,
        )
        scalar = torch.stack(
            [e.err, (e.box[:, :2] - 0.5).norm(dim=1), e.range, e.visible, bad], 1
        )
        data[i] = torch.cat([scalar, e.u.pos, e.ref, e.box, e.sensed, angles, a], 1)
        if (i + 1) % 1500 == 0:
            print(f"  {i+1}/{h} steps", flush=True)
    for j, (route, profile) in enumerate(pairs):
        x = data[:, j * c["n"] : (j + 1) * c["n"]].cpu().numpy()
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite rollout")
        yield route, profile, x


def record(folder, x, c, task, smoke):
    folder.mkdir(exist_ok=True, parents=True)
    warm = 0 if smoke else 50 * c["warmup_s"]
    live = ~np.maximum.accumulate(x[:, :, 4] > 0, axis=0)
    good = live & (x[:, :, 0] < c["tolerance_m"]) & (x[:, :, 1] < 0.1)
    score = good[warm:].mean(0)
    longest_s = longest(good)
    rows = []
    for j in range(x.shape[1]):
        z = x[:, j]
        active = live[:, j]
        valid = active.copy()
        valid[:warm] = False
        times = np.flatnonzero(good[:, j])

        def mean(v):
            return float(v.mean()) if len(v) else None

        rows.append(
            dict(
                slot=j,
                complete=int(active[-1]),
                score=float(score[j]),
                success=int(active[-1] and score[j] >= 0.9),
                first_good_s=(int(times[0]) + 1) / 50 if len(times) else None,
                longest_s=float(longest_s[j]),
                near=int(
                    (
                        (z[:, 2] < c["world"]["min_range"]) & np.r_[True, active[:-1]]
                    ).any()
                ),
                lost=int(((z[:, 3] == 0) & np.r_[True, active[:-1]]).any()),
                rmse_m=(
                    float(np.sqrt((z[valid, 0] ** 2).mean())) if valid.any() else None
                ),
                range_mae_m=mean(abs(z[valid, 2] - c["follow_m"])),
                width_px=mean(z[active, 13] * c["world"]["camera"]["resolution"][0]),
                score_1m=float(
                    (live[warm:, j] & (z[warm:, 0] < 1) & (z[warm:, 1] < 0.1)).mean()
                ),
            )
        )
    write(folder / "episodes.csv", rows)
    order = np.argsort(score, kind="stable")
    for label, j in (
        ("first", 0),
        ("median", order[len(order) // 2]),
        ("worst", order[0]),
    ):
        stop = int(live[:, j].sum()) + 1
        np.savez_compressed(
            folder / f"{label}.npz",
            x=x[:stop, j],
            task=task,
            slot=j,
            smoke=smoke,
            gap=c["follow_m"],
            tol=c["tolerance_m"],
            warm=warm,
            resolution=c["world"]["camera"]["resolution"],
        )
    return rows


def summarize(root, rows):
    write(root / "episodes.csv", rows)
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["route"], r["profile"]), []).append(r)
    summary = []
    for (m, r, p), group in groups.items():
        entry = dict(
            model=m,
            route=r,
            profile=p,
            n=len(group),
            n_scored=sum(x["rmse_m"] is not None for x in group),
        )
        for k in group[0]:
            if k in ("model", "route", "profile", "seed", "slot"):
                continue
            vals = [x[k] for x in group if x[k] is not None]
            entry[k] = np.mean(vals) if vals else None
        summary.append(entry)
    write(root / "summary.csv", summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config", type=Path, default=Path("configs/evaluation/large_scale.yaml")
    )
    p.add_argument("--weights", nargs="+", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    c = settings(a.config)
    if a.smoke:
        c.update(n=3, seeds=c["seeds"][:1])
    torch.set_num_threads(1)
    files = a.weights + [
        Path(__file__).with_name(x + ".py")
        for x in (
            "config",
            "survey",
            "large",
            "curriculum",
            "scene",
            "plant",
            "ppo",
            "evaluate",
            "features",
        )
    ]
    manifest = dict(
        config=c,
        device=a.device,
        smoke=a.smoke,
        weights=list(map(str, a.weights)),
        hashes=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files],
    )
    meta = a.out / "manifest.json"
    if a.resume:
        if json.loads(meta.read_text()) != manifest:
            p.error("Configuration mismatch")
    else:
        a.out.mkdir(parents=True)
        meta.write_text(json.dumps(manifest, indent=2))
    rows = []
    for j, path in enumerate(a.weights):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("smoke") and not a.smoke:
            p.error("Smoke weights require --smoke")
        model = restore(ck)
        model.to(a.device).eval()
        for seed in c["seeds"]:
            print(f"Model {j+1}/{len(a.weights)} seed {seed}", flush=True)
            folder = a.out / f"model{j}" / str(seed)
            done = folder / "done.json"
            if not done.exists():
                block = []
                for r, profile, x in simulate(model, c, seed, a.device, a.smoke):
                    task = r + "_" + profile
                    block.extend(
                        dict(model=j, seed=seed, route=r, profile=profile, **row)
                        for row in record(folder / task, x, c, task, a.smoke)
                    )
                tmp = done.with_suffix(".tmp")
                tmp.write_text(json.dumps(block, allow_nan=False))
                tmp.replace(done)
            rows.extend(json.loads(done.read_text()))
            summarize(a.out, rows)


if __name__ == "__main__":
    main()
