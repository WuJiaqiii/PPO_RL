"""Persist progress and an offline per-course chart for visual framing."""

from html import escape

from pursuit_rl.artifacts.io import write_json


def publish(out, progress):
    write_json(out / "progress.json", progress)
    rows = []
    for split, data in (("开发集", progress.get("validation", {})), ("冻结评估", progress.get("holdout", {}))):
        for course, result in data.items():
            for method, score in result["methods"].items():
                rate = score["success_rate"]
                p95 = score["median_episode_p95_deg"]
                error = f"{p95:.2f}°" if p95 is not None else "—"
                rows.append(f'<tr><td>{split}</td><th>{escape(course)}</th><td>{escape(method)}</td>'
                            f'<td><progress max="1" value="{rate:.5f}"></progress> {rate:.1%}</td>'
                            f'<td>{score["successes"]}/{score["episodes"]}</td>'
                            f'<td>{score["mean_visible_fraction"]:.1%}</td>'
                            f'<td>{score["mean_centered_fraction"]:.1%}</td><td>{error}</td>'
                            f'<td>{score["mean_longest_loss_s"]:.2f} s</td></tr>')
    status = escape(progress["status"])
    current = escape(str(progress.get("current", "—")))
    total, done = progress["planned_rounds"], progress["completed_rounds"]
    passed = escape(", ".join(progress["passed"])) or "—"
    note = " · 冒烟测试" if progress["smoke"] else ""
    refresh = '<meta http-equiv="refresh" content="8">' if progress["status"] == "running" else ""
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{refresh}<title>单目视觉取景实验</title>
<style>
body{{margin:0 auto;padding:30px 20px 60px;max-width:1150px;background:#f3f6f7;color:#172b38;font:16px system-ui}}
header,section{{background:#fff;border:1px solid #d5e0e3;border-radius:14px;padding:20px;margin-bottom:18px}}
header{{border-top:5px solid #16766e}}h1{{margin:8px 0 14px}}h2{{margin-top:0}}.scroll{{overflow:auto}}
table{{width:100%;min-width:790px;border-collapse:collapse;text-align:left}}th,td{{border-bottom:1px solid #dbe6e8;padding:10px}}
thead{{background:#e7f1f1}}progress{{width:90px;accent-color:#16766e;vertical-align:middle}}
</style></head><body>
<header><h1>单目视觉取景实验</h1><p>{status}{note} · {current}</p>
<p>已执行 {done} 轮 / 预算 {total} 轮 · 晋级 {passed}</p></header>
<section><h2>课程评估</h2><div class="scroll"><table><thead><tr><th>评估</th><th>课程</th><th>方法</th>
<th>成功率</th><th>成功 / 回合</th><th>检测可见率</th><th>居中占比</th><th>P95 中位数</th><th>平均最长丢失</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section></body></html>"""
    temporary = out / "report.html.tmp"
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(out / "report.html")
