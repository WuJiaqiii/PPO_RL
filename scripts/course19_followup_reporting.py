"""Local log, progress state, and standalone HTML for Course 19 experiments."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from html import escape
from math import ceil
import os
from pathlib import Path
import socket
from statistics import mean
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pursuit_rl.artifacts.io import read_json, write_json

STAGE_NAMES = {"handoff": "PPO 切换", "alignment": "时序对齐", "trim": "高速配平"}
STEP_NAMES = {"ppo": "PPO 训练块", "labels": "标签采集", "fit": "监督拟合",
              "eval": "配对评估单元", "report": "阶段报告"}
STATUS_NAMES = {"running": "运行中", "completed": "已完成", "failed": "失败", "interrupted": "已中断"}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.log.write(value)
        return self.console.write(value)

    def flush(self):
        self.log.flush()
        self.console.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


@contextmanager
def capture_log(out):
    with (out / "run.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f"\n=== Course 19 · {now()} ===", flush=True)
            yield


class Progress:
    def __init__(self, out, totals, courses, settings, identity):
        self.out = out
        self.courses = courses
        self.results = {name: {} for name in STAGE_NAMES}
        self.comparisons = {}
        for stage in STAGE_NAMES.keys() - totals.keys():
            path = out / stage / "comparison.json"
            if path.exists():
                self.comparisons[stage] = read_json(path)["courses"]
        self.last_html = float("-inf")
        self.state = {
            "status": "running", "host": socket.gethostname(), "pid": os.getpid(),
            "started_at": now(), "preset": identity["preset"], "training_seed": identity["training_seed"],
            "smoke": identity["smoke"], "scenario_seeds": settings["scenario_seeds"],
            "episodes_per_seed": settings["episodes_per_seed"], "current": None,
            "stages": {stage: {step: {"planned": amount, "done": 0, "reused": 0}
                                for step, amount in steps.items() if amount}
                       for stage, steps in totals.items()},
        }
        self.publish(force=True)

    def begin(self, stage, step, description):
        self.state["current"] = {"stage": stage, "step": step, "description": description}
        self.publish()
        print(f"[{self.state['done']}/{self.state['planned']}] {stage} · {description}", flush=True)

    def complete(self, stage, step, amount=1, reused=False, refresh_report=False):
        counter = self.state["stages"][stage][step]
        counter["done"] += amount
        if reused:
            counter["reused"] += amount
        if counter["done"] > counter["planned"]:
            raise RuntimeError(f"Progress exceeds the plan for {stage}/{step}")
        self.publish(force=refresh_report)

    def evaluate_cell(self, stage, course, method, seed, rows, reused):
        cells = self.results[stage].setdefault(course, {}).setdefault(method, {})
        cells[seed] = (sum(bool(row["success"]) for row in rows),
                       [row["path_error_p95_m"] for row in rows])
        self.complete(stage, "eval", reused=reused, refresh_report=True)

    def stage_report(self, stage, data):
        self.comparisons[stage] = data
        self.complete(stage, "report", refresh_report=True)

    def close(self, status, error=None):
        if status == "completed" and self.state["done"] != self.state["planned"]:
            raise RuntimeError("The experiment finished before all planned work was recorded")
        self.state["status"] = status
        if error:
            self.state["error"] = error
        if status == "completed":
            self.state["current"] = None
        self.publish(force=True)

    def publish(self, force=False):
        state = self.state
        steps = [counter for stage in state["stages"].values() for counter in stage.values()]
        for key in ("planned", "done", "reused"):
            state[key] = sum(counter[key] for counter in steps)
        state["remaining"] = state["planned"] - state["done"]
        state["updated_at"] = now()
        write_json(self.out / "progress.json", state)
        tick = time.monotonic()
        if force or tick - self.last_html >= 2:
            self.last_html = tick
            content = html_report(state, self.courses, self.results, self.comparisons)
            temporary = self.out / "report.html.tmp"
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(self.out / "report.html")


def terminal_status(state):
    done, planned = state["done"], state["planned"]
    ratio = done / max(planned, 1)
    width = 28
    bar = "#" * round(width * ratio) + "-" * (width - round(width * ratio))
    status = STATUS_NAMES[state["status"]]
    if state["status"] == "running" and state["host"] == socket.gethostname():
        try:
            os.kill(state["pid"], 0)
        except ProcessLookupError:
            status = "运行进程已退出，等待续跑"
        except PermissionError:
            pass
    lines = [f"{status} · 种子 {state['training_seed']} · {state['preset']}"
             + (" · 冒烟" if state["smoke"] else ""),
             f"[{bar}] {ratio:.1%}  已完成 {done}/{planned}  待运行 {state['remaining']}  复用 {state['reused']}"]
    if state["current"]:
        current = state["current"]
        lines.append(f"当前位置  {STAGE_NAMES[current['stage']]} / {current['description']}")
    for name, steps in state["stages"].items():
        row = "  ".join(f"{STEP_NAMES[key]} {v['done']}/{v['planned']}" for key, v in steps.items())
        lines.append(f"{STAGE_NAMES[name]}  {row}")
    if "error" in state:
        lines.append(state["error"])
    lines.append(f"更新 {state['updated_at']}")
    return "\n".join(lines)


def result_table(course, live, final, cell_count):
    methods = []
    for key, cells in live.items():
        hits = sum(cell[0] for cell in cells.values())
        errors = sorted(error for cell in cells.values() for error in cell[1])
        tail = mean(errors[-ceil(len(errors) / 10):]) if errors else None
        methods.append((key, hits, len(errors), tail, f"{len(cells)}/{cell_count}"))
    for key, saved in final.get("methods", {}).items():
        if key not in live:
            methods.append((key, saved["successes"], saved["episodes"],
                            saved.get("worst_decile_p95_m"), "已汇总"))
    heading = f"<h3>{escape(course)}</h3>"
    if not methods:
        return f'<section class="course">{heading}<p class="muted">待评估</p></section>'
    rows = []
    for key, hits, count, tail, coverage in methods:
        ratio = hits / max(count, 1)
        error = f"{tail:.3f} m" if tail is not None else "—"
        rows.append(f'<tr><th scope="row">{escape(key)}</th><td class="rate">'
                    f'<progress aria-label="成功率" max="1" value="{ratio:.5f}"></progress> {ratio:.1%}</td>'
                    f'<td>{hits}/{count}</td><td>{error}</td><td>{coverage}</td></tr>')
    contrasts = ""
    if final.get("paired"):
        items = "".join(f"<li>{escape(key)} <span>+{value['gained']} / −{value['lost']}</span></li>"
                        for key, value in final["paired"].items())
        contrasts = f"<details><summary>配对成败变化</summary><ul>{items}</ul></details>"
    return (f'<section class="course">{heading}<div class="scroll"><table><thead><tr><th>方法</th>'
            '<th>成功率</th><th>成功 / 回合</th><th>最差一成 P95 均值</th><th>评估种子</th>'
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>{contrasts}</section>")


def html_report(state, courses, results, comparisons):
    current = state["current"]
    done, planned, pending = (state[key] for key in ("done", "planned", "remaining"))
    status = STATUS_NAMES[state["status"]]
    state_line = (f"{STAGE_NAMES[current['stage']]} / {current['description']}" if current else
                  "所选阶段已生成汇总报告" if state["status"] == "completed" else "正在准备实验")
    if state.get("error"):
        state_line += " · " + state["error"]
    title = "Course 19 实验进度与评估"
    nav, sections, stage_progress = [], [], []
    for stage, name in STAGE_NAMES.items():
        steps = state["stages"].get(stage, {})
        if steps:
            stage_progress.append(f'<li><strong>{name}</strong> ' + " · ".join(
                f"{STEP_NAMES[key]} {value['done']}/{value['planned']}" for key, value in steps.items()) + "</li>")
        names = courses.get(stage) or list(comparisons.get(stage, {}))
        if not names:
            continue
        nav.append(f'<a href="#{stage}">{name}</a>')
        cards = "".join(result_table(course, results[stage].get(course, {}),
                                     comparisons.get(stage, {}).get(course, {}), len(state["scenario_seeds"]))
                        for course in names)
        sections.append(f'<section id="{stage}"><h2>{name}</h2>{cards}</section>')
    refresh = '<meta http-equiv="refresh" content="15">' if state["status"] == "running" else ""
    smoke = " · 冒烟，本页成功率仅用于流程检查" if state["smoke"] else ""
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
{refresh}<title>{title}</title>
<style>
:root {{color-scheme: light; font-family: system-ui,sans-serif; color:#172635; background:#f0f4f5}}
body {{margin:0 auto;max-width:1120px;padding:32px 20px 64px}}
h1 {{margin:8px 0;font-size:clamp(26px,5vw,43px)}} h2 {{margin:36px 0 12px}} h3 {{margin:0 0 12px}}
header,.course {{background:white;border:1px solid #d4dee1;border-radius:12px;padding:20px;margin:0 0 12px}}
header {{border-top:5px solid #096b64}} .muted {{color:#435968}}
.status {{display:inline-block;border-radius:18px;background:#e1efec;color:#07564f;padding:4px 12px;font-weight:700}}
progress {{accent-color:#13766b;vertical-align:middle}} header progress {{width:100%;height:18px}}
.stat {{font-size:19px;font-weight:700}} nav {{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}}
nav a {{color:#095952;background:white;border:1px solid #d4dee1;border-radius:8px;padding:8px 14px}}
ul {{padding-left:24px;line-height:1.75}} .scroll {{overflow:auto}} table {{width:100%;border-collapse:collapse;text-align:left}}
td,th {{padding:9px 12px;border-bottom:1px solid #e3ebed}} thead {{background:#edf4f5}}
.rate {{min-width:135px}} .rate progress {{width:78px}} details {{margin-top:12px}} summary {{cursor:pointer}}
details span {{color:#095952;font-weight:700}} a:focus,summary:focus {{outline:2px solid #095952}}
</style></head><body>
<header><span class="status">{status}</span><h1>{title}</h1>
<p class="muted">种子 {state['training_seed']} · {escape(state['preset'])}{smoke}</p>
<p class="stat">已完成 {done} / {planned} · 待运行 {pending} · 复用 {state['reused']}</p>
<progress max="{max(planned, 1)}" value="{done}" aria-label="整体进度"></progress>
<p>{escape(state_line)}</p><ul>{''.join(stage_progress)}</ul>
<small class="muted">更新 {escape(state['updated_at'])} · 每个评估单元对应一种方法、一个课程和一个场景种子</small></header>
<nav aria-label="实验阶段">{''.join(nav)}</nav>{''.join(sections)}</body></html>"""


def main():
    parser = argparse.ArgumentParser(description="View the saved Course 19 progress")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    path = args.directory / "progress.json"
    previous = None
    while True:
        try:
            content = terminal_status(read_json(path))
        except FileNotFoundError:
            log = args.directory / "run.log"
            content = f"等待进度文件 {path}"
            if log.exists():
                lines = log.read_text(encoding="utf-8").strip().splitlines()
                if lines:
                    content += f"\n最近日志  {lines[-1]}\n完整日志  {log}"
        if content != previous:
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(content, flush=True)
            previous = content
        if not args.watch:
            return
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
