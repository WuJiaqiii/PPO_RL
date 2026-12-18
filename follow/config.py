"""Safe, relative YAML inheritance. Mappings merge, lists replace."""

from pathlib import Path
import yaml


class Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        obj = super().construct_mapping(node, deep)
        if len(obj) != len(node.value) or any(type(k) != str for k in obj):
            raise ValueError("Duplicate or non-string YAML key")
        return obj


def merge(old, new):
    out = old.copy()
    for k, v in new.items():
        out[k] = (
            merge(old[k], v)
            if isinstance(old.get(k), dict) and isinstance(v, dict)
            else v
        )
    return out


def load(path, chain=()):
    path = Path(path).resolve()
    if path in chain or len(chain) > 20:
        raise ValueError(f"Invalid inheritance: {path}")
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping: {path}")
    if isinstance(data.get("training"), str):
        data["training"] = str((path.parent / data["training"]).resolve())
    for k in ("world", "camera"):
        if isinstance(data.get(k), str):
            data[k] = load(path.parent / data[k], chain + (path,))
    if "courses" in data:
        if not isinstance(data["courses"], list):
            raise ValueError("Expected course paths")
        data["courses"] = [
            load(path.parent / file, chain + (path,)) for file in data["courses"]
        ]
    if "extends" in data:
        data = merge(load(path.parent / data.pop("extends"), chain + (path,)), data)
    return data


def check(ok, where):
    if not ok:
        raise ValueError(f"Invalid configuration: {where}")


def integer(x):
    return type(x) == int and x > 0


def between(x, lo, hi):
    return type(x) in (float, int) and lo <= x <= hi


def options(parser, validators):
    import argparse

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    parser.add_argument("--config", type=Path)
    path = pre.parse_known_args()[0].config
    if path:
        cfg = load(path)
        for k, v in cfg.items():
            if k not in validators or not validators[k](v):
                parser.error(f"Invalid config field {k}")
        parser.set_defaults(**cfg)
    return parser.parse_args()


ROUTES = ("still", "line", "sine", "circle", "eight", "tour")


def validate(c):
    mode = c.get("mode")
    check(mode in ("sequential", "replay", "mixed"), "mode")
    if "world" in c:
        check(mode != "mixed", "world mode")
        validate_world(c["world"])
    fields = "envs seeds horizon epochs batch actor_lr critic_lr mode "
    check(
        set(c) - {"world"}
        == set(
            (
                fields + ("updates arms" if mode == "mixed" else "courses validation")
            ).split()
        ),
        "top-level fields",
    )
    for k in ("envs", "horizon", "epochs", "batch"):
        check(integer(c[k]), k)
    for k in ("actor_lr", "critic_lr"):
        check(between(c[k], 1e-10, 1), k)
    s = c["seeds"]
    check(
        isinstance(s, list)
        and s
        and all(integer(i) and i < 10**9 for i in s)
        and len(set(s)) == len(s),
        "seeds",
    )
    if mode == "mixed":
        arms = c["arms"]
        check(
            isinstance(arms, list)
            and arms
            and len(set(arms)) == len(arms)
            and set(arms) <= set(("clean", "frame", "episode")),
            "arms",
        )
        check(
            integer(c["updates"]) and c["updates"] % 4 == 0 and c["updates"] <= 10000,
            "updates",
        )
        return
    v = c["validation"]
    check(
        set(v) == set("every n steps warmup max_drop max_replay".split())
        and all(integer(v[k]) for k in ("every", "n", "steps"))
        and type(v["warmup"]) == int
        and 0 <= v["warmup"] < v["steps"]
        and between(v["max_drop"], 0, 1)
        and between(v["max_replay"], 0, 0.9),
        "validation",
    )
    check(c["courses"] and c["envs"] >= 2, "courses or envs")
    for i, a in enumerate(c["courses"], 1):
        name = f"C{i:02}"
        wide = "world" in c and i > 8
        check(("large" in a) == wide and (wide or "tour" not in a["routes"]), name)
        if wide:
            validate_large(a["large"], c["world"])
            check(
                a["sensor"] == "camera" and a["speed"] == [1, 1],
                name + " camera/cruise",
            )
        check(
            set(a) - {"large"}
            == set(
                "name routes sensor initial speed wind bbox training promotion replay".split()
            )
            and a["name"] == name,
            name,
        )
        check(
            isinstance(a["routes"], list)
            and a["routes"]
            and set(a["routes"]) <= set(ROUTES)
            and a["sensor"] in ("position", "camera")
            and between(a["initial"], 0, 0.8)
            and type(a["wind"]) == bool
            and between(a["replay"], 0, v["max_replay"]),
            name,
        )
        check(
            isinstance(a["speed"], list)
            and len(a["speed"]) == 2
            and all(between(x, 0.1, 2) for x in a["speed"])
            and a["speed"][0] <= a["speed"][1],
            name + " speed",
        )
        b, t, p = a["bbox"], a["training"], a["promotion"]
        check(
            set(b) == {"mode", "bias", "jitter"}
            and b["mode"] in ("clean", "frame", "episode")
            and between(b["bias"], 0, 0.3)
            and between(b["jitter"], 0, 0.15)
            and (a["sensor"] == "camera" or b["mode"] == "clean"),
            name + " bbox",
        )
        check(
            set(t) == {"min_updates", "max_updates"}
            and all(integer(x) for x in t.values())
            and t["min_updates"] <= t["max_updates"] <= 10000,
            name + " training",
        )
        check(
            set(p) == {"success_rate", "rmse_m", "tolerance_m", "consecutive"}
            and integer(p["consecutive"])
            and between(p["success_rate"], 0, 1)
            and all(
                between(p[k], 0.001, 15 if wide else 2)
                for k in ("rmse_m", "tolerance_m")
            ),
            name + " promotion",
        )
        check(
            (t["max_updates"] - 1) // v["every"] + 1 >= p["consecutive"],
            name + " validation count",
        )


def interval(v, lo, hi):
    return (
        isinstance(v, list)
        and len(v) == 2
        and all(between(x, lo, hi) for x in v)
        and v[0] <= v[1]
    )


def validate_world(w):
    check(
        set(w)
        == set("bounds_m altitude_m speed_limit min_range max_error camera".split()),
        "world",
    )
    b = w["bounds_m"]
    check(
        len(b) == 3
        and all(between(x, 100, 10000) for x in b)
        and interval(w["altitude_m"], 10, b[2] - 10),
        "bounds",
    )
    check(
        between(w["speed_limit"], 2, 15)
        and between(w["min_range"], 1, 4)
        and between(w["max_error"], 10, 500),
        "limits",
    )
    cam = w["camera"]
    check(
        set(cam) == set("resolution focal_px target_m min_px".split())
        and len(cam["resolution"]) == 2
        and all(integer(x) for x in cam["resolution"])
        and between(cam["target_m"], 0.05, 2)
        and between(cam["focal_px"], 10, 5000)
        and between(cam["min_px"], 0.1, 100),
        "camera",
    )


def validate_large(a, w):
    check(
        set(a)
        == set("depth follow_m cruise size_px center_px warmup_s duration_s".split()),
        "large fields",
    )
    check(
        interval(a["depth"], w["min_range"] + 0.1, w["max_error"])
        and between(a["follow_m"], 5, 15)
        and interval(a["cruise"], 0.1, 5),
        "large distances",
    )
    check(
        all(between(a[k], 0, 10) for k in ("size_px", "center_px"))
        and integer(a["warmup_s"])
        and integer(a["duration_s"])
        and a["warmup_s"] < a["duration_s"] <= 600,
        "large timing/noise",
    )
