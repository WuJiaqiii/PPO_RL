"""Pair the same frozen controllers across CPU Torch and AirLib."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from follow.io import write
from follow.runner import report


def read(path):
    return json.loads(path.read_text())


def collect(root, kind, backend):
    meta = read(root / "manifest.json")
    cfg = meta["config"]
    if cfg.pop("backend", "torch") != backend or meta["device"] != "cpu":
        raise ValueError(f"unexpected backend/device in {root}")
    scale = cfg.pop("wind_mps", None)
    folder = root / kind
    frozen = read(folder / "manifest.json")
    report(folder, cfg, frozen["models"])
    rows = {}
    for seed in cfg["long_range"]["seeds"]:
        with (folder / f"episodes_{seed}.csv").open() as f:
            for r in csv.DictReader(f):
                key = tuple(r[x] for x in ("model","profile","depth","seed","family","slot","start"))
                if key in rows:
                    raise ValueError(f"duplicate {key}")
                rows[key] = r
    meta["code"] = {k:v for k,v in meta["code"].items() if k.startswith("follow/")}
    return (meta, frozen), rows, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("torch", type=Path)
    parser.add_argument("airlib", type=Path)
    parser.add_argument("--kind", choices=["baseline","transfer"], default="transfer")
    a = parser.parse_args()
    left, t, _ = collect(a.torch, a.kind, "torch")
    right, b, scale = collect(a.airlib, a.kind, "airlib")
    if left != right or t.keys() != b.keys():
        raise ValueError("mismatched protocol, software, controllers or episodes")
    windows = left[0]["config"]["long_range"]["windows_s"]
    out = []
    for key in sorted(t):
        x, y = t[key], b[key]
        identity = ("model","profile","depth","seed","family","slot","start","mass",
                    "drag","final_drag","delay_steps","gust","phase","target_max")
        if any(x[k] != y[k] for k in identity):
            raise ValueError(f"unpaired draw {key}")
        row = {k:x[k] for k in identity}
        row["airlib_wind_scale_mps"] = scale
        fields = ["acquired","acquired_s","failure","peak_speed","peak_tilt"]
        for w in windows:
            fields.extend(f"{m}_{w}" for m in ("success","complete","score","rmse"))
        for field in fields:
            row["torch_"+field], row["airlib_"+field] = x[field], y[field]
            if field != "failure":
                row["delta_"+field] = float(y[field])-float(x[field]) if x[field] and y[field] else ""
        out.append(row)
    path = a.airlib / a.kind / "paired_backends.csv"
    write(path, out)
    for name in left[1]["models"]:
        group = [r for r in out if r["model"] == name]
        print(name, len(group), "AirLib minus Torch", {
            f"success_{w}":mean(r[f"delta_success_{w}"] for r in group) for w in windows})
    print(path)


if __name__ == "__main__":
    main()
