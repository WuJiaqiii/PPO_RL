"""Sequential, restartable Batch15 campaign."""

import argparse, csv, hashlib, json, math
from collections import defaultdict
from pathlib import Path
from statistics import mean
import torch
from .config import load, validate
from .b15_env import Stream, Trials, cases
from .b15_train import MODES, train, retention, build_model
from .evaluate import write, simulate, report, TASKS
from .ppo import save, Policy

BASE = {"C0": ("F1", "best"), "C1": ("F4", "best"), "R0": ("R0", "last")}
LEARN = [a for a in MODES if a not in BASE]


@torch.inference_mode()
def evaluate(m, c, base, rows, seed, device, group, smoke):
    n = c["n"]
    h = (c["long_duration"] if group == "long" else c["duration"]) * 50
    warm = (c["B"]["warmup"] if group == "B" else c["warmup"]) * 50
    if smoke:
        h, warm = 10, 2
    if not 0 <= warm < h:
        raise ValueError("warmup")
    e = Trials(c, base, rows, n, seed, device, h)
    stream = Stream(e, m.feature)
    live = torch.ones_like(e.visible)
    lost = ~live
    first = torch.full_like(e.age, -1)
    streak = torch.zeros_like(e.age)
    longest = streak.clone()
    totals = torch.zeros(e.n, 10, device=device)
    held = torch.zeros_like(e.age)
    invalid = torch.zeros_like(live)
    for i in range(h):
        a = m(stream.obs).tanh()
        prev = e.range
        _, _, bad, _ = stream.transition(a)
        invalid |= live & ~torch.isfinite(e.err)
        lost |= live & ~e.visible
        live &= ~bad
        center = (e.box[:, :2] - 0.5).norm(dim=1)
        good = live & (center < 0.1) & (e.err < c["tolerance"])
        first = torch.where(good & (first < 0), i + 1, first)
        held += good
        streak = (streak + 1) * good
        longest = torch.maximum(longest, streak)
        if i >= warm:
            dr = e.range - e.gap
            speed = e.u.vel.norm(dim=1)
            values = torch.stack(
                [
                    live,
                    good,
                    e.err.square(),
                    dr,
                    dr.square(),
                    speed,
                    (e.range - prev) / e.dt,
                    speed >= 0.95 * base["world"]["speed_limit"],
                    e.sensed[:, 2] * e.res[0],
                    center,
                ],
                1,
            )
            totals += torch.where(live[:, None], values, 0.0)
        if (i + 1) % 5000 == 0:
            print(f"  {i+1}/{h} ticks", flush=True)
    if invalid.any():
        raise FloatingPointError("Nonfinite trajectory")
    data = torch.cat(
        [
            totals,
            torch.stack(
                [live, lost, first, longest, e.initial_depth, e.speed, held], 1
            ),
        ],
        1,
    )
    if not torch.isfinite(data).all():
        raise FloatingPointError("Nonfinite episode stats")
    for j, v in enumerate(data.tolist()):
        (
            count,
            hits,
            sq,
            dr,
            ds,
            spd,
            vr,
            sat,
            width,
            center,
            end,
            lost,
            first,
            longest,
            depth,
            speed,
            held,
        ) = v

        def avg(x):
            return x / count if count else None

        yield dict(
            case=json.dumps(rows[j // n], sort_keys=True, separators=(",", ":")),
            slot=j % n,
            depth_m=depth,
            cruise=speed,
            complete=int(end),
            lost=int(lost),
            success=int(end and hits * 10 >= 9 * (h - warm)),
            score=hits / (h - warm),
            entered=int(first > 0),
            first_good_s=first / 50 if first > 0 else None,
            longest_s=longest / 50,
            post_entry_score=held / (h - first + 1) if first > 0 else None,
            rmse_m=math.sqrt(sq / count) if count else None,
            signed_range_m=avg(dr),
            range_m=avg(dr) + c["gap"] if count else None,
            range_std_m=math.sqrt(max(0, avg(ds) - avg(dr) ** 2)) if count else None,
            speed_mps=avg(spd),
            range_rate_mps=avg(vr),
            saturation=avg(sat),
            width_px=avg(width),
            center=avg(center),
        )


class NearAdapter:
    """Invert the near camera's unsaturated depth channel to recover log scale."""

    def __init__(self, m):
        self.m = m
        self.frames = None
        self.mode = m.feature
        self.consistency = False

    def __call__(self, o):
        log = (2 / (2 - o[:, 0]).clamp_min(0.001)).log()
        extra = Stream.features(self, log)
        return self.m(torch.cat([o, extra], 1))


def benchmark(folder, m, c, base, device, groups, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    for key in c["test_seeds"]:
        for group in groups:
            if group == "near":
                path = folder / f"near_{key}_0.csv"
                if not path.exists():
                    rows = []
                    for task, x in simulate(
                        NearAdapter(m), list(TASKS), c["n"], key, device, smoke
                    ):
                        for r in report(x, 0 if smoke else 250):
                            rows.append(
                                dict(
                                    case=task,
                                    success=r["pass30"],
                                    score=r["score30"],
                                    **r,
                                )
                            )
                    write(path, rows)
                continue
            if group == "history":
                path = folder / f"history_{key}_0.csv"
                if not path.exists():
                    write(
                        path,
                        [
                            dict(case=r["course"], slot=0, **r)
                            for r in retention(m, c, base, device, key, smoke)
                        ],
                    )
                continue
            variants = list(cases(c, group))
            if smoke:
                variants = variants[:2] + variants[-1:]
            for j in range(0, len(variants), c["chunk"]):
                path = folder / f"{group}_{key}_{j}.csv"
                if path.exists():
                    continue
                print(
                    f'{folder} {group} seed={key} cases {j+1}-{min(j+c["chunk"],len(variants))}/{len(variants)}',
                    flush=True,
                )
                write(
                    path,
                    list(
                        evaluate(
                            m,
                            c,
                            base,
                            variants[j : j + c["chunk"]],
                            key,
                            device,
                            group,
                            smoke,
                        )
                    ),
                )


def summarize(root):
    groups = defaultdict(dict)
    for path in sorted(root.glob("bench/*/*/*.csv")):
        group, seed, _ = path.stem.split("_")
        with path.open() as f:
            for r in csv.DictReader(f):
                k = (path.parent.parent.name, group, r["case"], path.parent.name)
                idx = (seed, r["slot"])
                if idx in groups[k]:
                    raise ValueError(f"Duplicate {k} {idx}")
                groups[k][idx] = r
    summary = []
    pairs = []
    for (tr, g, case, arm), rows in groups.items():
        meta = dict(train_seed=tr, group=g, case=case, arm=arm, n=len(rows))
        stats = {}
        for (
            col
        ) in "success rmse_m score complete lost entered first_good_s longest_s post_entry_score signed_range_m range_m range_std_m speed_mps saturation range_rate_mps width_px pass35 pass40".split():
            v = [float(r[col]) for r in rows.values() if r.get(col)]
            stats[col] = mean(v) if v else None
            if col == "rmse_m":
                stats["n_rmse"] = len(v)
        summary.append(dict(**meta, **stats))
        for ref in ("C0", "C1", "R0", "plain-last", "fixed-last"):
            control = groups.get((tr, g, case, ref))
            if not control or arm == ref:
                continue
            if rows.keys() != control.keys():
                continue
            delta = [
                float(r["rmse_m"]) - float(control[k]["rmse_m"])
                for k, r in rows.items()
                if r["rmse_m"] and control[k]["rmse_m"]
            ]
            pairs.append(
                dict(
                    **meta,
                    baseline=ref,
                    delta_success_pp=100
                    * mean(
                        float(r["success"]) - float(control[k]["success"])
                        for k, r in rows.items()
                    ),
                    n_rmse=len(delta),
                    delta_rmse_m=mean(delta) if delta else None,
                )
            )
    if summary:
        write(root / "summary.csv", summary)
        overall = defaultdict(list)
        for row in summary:
            overall[row["group"], row["arm"]].append(row)
        table = []
        for (g, a), block in sorted(overall.items()):
            n = sum(v["n"] for v in block)
            valid = sum(v["n_rmse"] for v in block)
            table.append(
                dict(
                    group=g,
                    arm=a,
                    n=n,
                    train_seeds=len({v["train_seed"] for v in block}),
                    success=sum(v["success"] * v["n"] for v in block) / n,
                    n_rmse=valid,
                    rmse_m=(
                        sum((v["rmse_m"] or 0) * v["n_rmse"] for v in block) / valid
                        if valid
                        else None
                    ),
                )
            )
        write(root / "overall.csv", table)
    if pairs:
        write(root / "paired.csv", pairs)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group",
        choices=["A", "B", "C", "D", "all", "compare", "plan"],
        nargs="?",
        default="all",
    )
    parser.add_argument("--config", default="configs/ablation/b15.yaml")
    parser.add_argument("--out", type=Path, default=Path("runs/b15"))
    parser.add_argument("--source", type=Path, default=Path("runs/b14"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--retest",
        action="store_true",
        help="Include A/B sweeps for trained checkpoints in D",
    )
    parser.add_argument("--arms", choices=list(MODES), nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    root = args.out / "smoke" if args.smoke else args.out
    if args.group == "compare":
        return summarize(root)
    c = load(args.config)
    base = load(c.pop("training"))
    validate(base)
    if args.smoke:
        c.update(n=2, train_seeds=[901], test_seeds=[350001])
        c["C"].update(envs=8, horizon=6, val_n=2, epochs=1, batch=24, every=1)
        for st in c["C"]["stages"]:
            st["updates"] = 1
    seeds = args.seeds or c["train_seeds"]
    if len(set(c["test_seeds"])) != len(c["test_seeds"]) or set(c["test_seeds"]) & {
        345001,
        345002,
    }:
        raise ValueError("test seeds")
    for g in ("A", "B", "D", "long"):
        rows = list(cases(c, g))
        if not rows or len(set(map(str, rows))) != len(rows):
            raise ValueError(g)
        print(g, len(rows), "cases per test seed", flush=True)
        if any(
            r["profile"]
            not in {
                "clean",
                "jitter",
                "minus",
                "plus",
                "mixed",
                "drift",
                "gust",
                "walk",
                "neg_noise",
                "pos_noise",
                "wide_box",
                "tall_box",
            }
            and "bias" not in r
            and "period" not in r
            for r in rows
        ):
            raise ValueError("Unknown profile")
    if (
        min(c["chunk"], c["n"], c["C"]["every"], c["C"]["val_n"]) < 1
        or not c["test_seeds"]
        or not c["C"]["stages"]
    ):
        raise ValueError("Empty schedule")
    if (
        not 0 < c["warmup"] < min(c["duration"], c["long_duration"])
        or not 0 < c["B"]["warmup"] < c["duration"]
    ):
        raise ValueError("warmup")
    if args.group == "plan":
        return
    if args.device == "cpu":
        torch.set_num_threads(1)
    root.mkdir(exist_ok=True, parents=True)
    signature = dict(
        config=c,
        base=base,
        smoke=args.smoke,
        device=args.device,
        code={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    )
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError("Changed configuration or code. Choose a new --out.")
    if not manifest.exists():
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(signature, indent=2))
        temp.replace(manifest)
    arms = args.arms or list(MODES)
    steps = ["A", "B", "C", "D"] if args.group == "all" else [args.group]

    checked = set()

    def source(seed, tag):
        arm, label = BASE.get(tag, BASE["C0"])
        path = args.source / f"seed_{seed}" / arm / f"{label}.pt"
        if args.smoke:
            path = root / f"fake_{seed}_{arm}.pt"
            if not path.exists():
                torch.manual_seed(seed)
                save(path, dict(model=Policy("feedback").state_dict(), feature="raw"))
        if not path.is_file():
            raise FileNotFoundError(path)
        if path in checked:
            return path
        if not args.smoke:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if ck.get("smoke") or ck.get("seed") != seed or ck.get("arm") != arm:
                raise ValueError(f"Expected Batch14 full {arm} seed {seed}: {path}")
            Policy("feedback").load_state_dict(ck["model"])
        checked.add(path)
        stamp = root / f"source_{seed}_{arm}.sha256"
        val = digest(path)
        if stamp.exists() and stamp.read_text() != val:
            raise ValueError(f"Changed source {path}")
        if not stamp.exists():
            stamp.write_text(val)
        return path

    jobs = []
    for step in steps:
        for seed in seeds:
            for tag in arms:
                if step in ("A", "B") and tag not in BASE:
                    continue
                if step == "C" and tag in BASE:
                    continue
                src = source(seed, tag)
                folder = root / "train" / str(seed) / tag
                if (
                    step == "D"
                    and tag in LEARN
                    and "C" not in steps
                    and not (folder / "last.pt").exists()
                ):
                    raise ValueError(f"Train {tag} first with C")
                jobs.append((step, seed, tag, src, folder))
    if not jobs:
        parser.error("No arms selected for requested stage")
    for i, (step, seed, tag, src, folder) in enumerate(jobs, 1):
        if i > 1 and jobs[i - 2][0] != step and step in ("B", "C"):
            summarize(root)
        print(f"[{i}/{len(jobs)}] {step} seed={seed} {tag}", flush=True)
        if step == "C":
            train(folder, tag, src, seed, c, base, args.device, args.smoke)
            continue
        models = (
            [(tag, src)]
            if tag in BASE
            else [
                (tag + "-" + label, folder / (label + ".pt"))
                for label in ("best", "last")
            ]
        )
        for name, path in models:
            m = build_model(tag, path, args.device).eval()
            benchmark(
                root / "bench" / str(seed) / name,
                m,
                c,
                base,
                args.device,
                (
                    ["history", "near", "D", "long"]
                    + (["A", "B"] if args.retest else [])
                    if step == "D"
                    else [step]
                ),
                args.smoke,
            )
    summarize(root)


if __name__ == "__main__":
    main()
