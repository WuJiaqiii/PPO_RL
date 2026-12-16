"""Per-episode records for the fixed-point hold audit."""

import csv
import numpy as np
import torch


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


class Recorder:
    def __init__(self):
        self.data = []

    def __call__(self, env, o, action, bad):
        self.data.append(
            torch.cat(
                [
                    o,
                    action,
                    env.u.rot[:, 2, 2, None],
                    env.u.rot[:, 0, 0, None],
                    bad[:, None],
                ],
                1,
            )
        )

    def finish(self, folder, names, n, case, seed, stats):
        data = torch.stack(self.data).cpu().numpy()
        rows = []
        for m, name in enumerate(names):
            episodes = []
            for i in range(n):
                x = data[:, m * n + i]
                hits = np.flatnonzero(x[:, 19])
                end = int(hits[0] + 1) if hits.size else len(x)
                y = x[:end]
                if not np.isfinite(y).all():
                    raise FloatingPointError("Nonfinite state")
                p, v, r = [np.linalg.norm(y[:, k : k + 3], axis=1) for k in (0, 3, 6)]
                limits = [
                    ("position", p[-1] > 2),
                    ("speed", v[-1] > 2),
                    ("tilt", y[-1, 17] < 0.866),
                    ("heading_proxy", y[-1, 18] < 0.7),
                ]
                tail = [
                    ("position", max(p[-50:]) >= 0.1),
                    ("speed", max(v[-50:]) >= 0.1),
                    ("rotation", max(r[-50:]) >= 0.087),
                ]
                reasons = "+".join(k for k, b in (limits if hits.size else tail) if b)
                status = (
                    "boundary" if hits.size else ("unsettled" if reasons else "stable")
                )
                file = f"A{case}_{seed}_{name}_{i:04d}.npz"
                row = dict(
                    case=case,
                    seed=seed,
                    method=name,
                    slot=i,
                    status=status,
                    reason=reasons or ("threshold" if hits.size else ""),
                    first_exit_s=end * 0.02 if hits.size else "",
                    peak_m=max(p),
                    peak_speed=max(v),
                    peak_tilt_deg=np.rad2deg(np.arccos(np.clip(y[:, 17], -1, 1))).max(),
                    action_rms=np.sqrt(np.mean(y[:, 13:17] ** 2)),
                    final_m=p[-1],
                    trace="",
                )
                episodes.append((row, file, y))
            worst = max(episodes, key=lambda item: item[0]["final_m"])
            stable = [e for e in episodes if e[0]["status"] == "stable"]
            median = (
                sorted(stable, key=lambda item: item[0]["final_m"])[len(stable) // 2]
                if stable
                else None
            )
            for item in episodes:
                row, file, y = item
                if row["status"] != "stable" or item is worst or item is median:
                    np.savez_compressed(
                        folder / file,
                        state=y[:, :13],
                        action=y[:, 13:17],
                        R33=y[:, 17],
                        R11=y[:, 18],
                    )
                    row["trace"] = file
                rows.append(row)
            stat = stats[m]
            stat.update(
                unsettled=sum(e[0]["status"] == "unsettled" for e in episodes) / n,
                worst_trace=worst[1],
                typical_trace=median[1] if median else "",
            )
            if sum(e[0]["status"] == "stable" for e in episodes) != round(
                n * stat["stable"]
            ):
                raise ValueError("Mismatch with Batch02 stable counts")
        write_csv(folder / f"A{case}_{seed}.csv", rows)
