"""Atomic progress and offline summaries for joint framing."""

from html import escape

from pursuit_rl.artifacts.io import write_json


def publish(out, state):
    write_json(out / "progress.json", state)
    labels = {
        "success_rate": "成功率", "flight_success_rate": "航线成功率", "framing_success_rate": "取景成功率",
        "in_band_fraction": "航线容差占比", "error_rms": "航线 RMS",
        "visible_fraction": "可见率", "inner_fraction": "边缘余量达标率",
        "mean_margin": "平均边缘余量", "median_episode_p95_deg": "中心偏差 P95 中位数",
        "longest_loss_s": "最长丢失均值",
        "visible_time_fraction": "可见时间占比", "inner_time_fraction": "边缘余量时间占比",
        "longest_unobserved_s": "最长未观测时长", "timing_gaps": "采样间隔异常数",
    }
    def render(key, value):
        if value is None:
            return "—"
        if key.endswith(("_rate", "_fraction", "_margin")):
            return f"{value:.1%}"
        return f"{value:.3g}" if isinstance(value, float) else escape(str(value))

    rows = "".join(f"<tr><th>{escape(str(row['course']))}</th><td>{escape(row['method'])}</td>" +
                   "".join(f"<td>{render(key, row.get(key))}</td>" for key in labels) + "</tr>"
                   for row in state["rows"])
    label = escape(state["current"])
    status = {"running": "运行中", "completed": "已完成", "failed": "失败", "interrupted": "已中断"}[state["status"]]
    refresh = '<meta http-equiv="refresh" content="8">' if state["status"] == "running" else ""
    headings = "".join(f"<th>{label}</th>" for label in labels.values())
    done, budget = state["done"], state["budget"]
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">{refresh}
<title>航线与相机取景实验</title><style>
body{{background:#eff5f6;color:#132a30;font:16px system-ui;margin:0 auto;max-width:1250px;padding:30px 16px}}
header,main{{background:#fff;padding:20px;border:1px solid #cbdde0;border-radius:12px;margin-bottom:16px}}
main{{overflow:auto}}h1{{margin:8px 0}}table{{border-collapse:collapse;text-align:left;min-width:900px}}
td,th{{padding:8px 12px;border-bottom:1px solid #dce8e7}}thead{{background:#e6f3f1}}progress{{accent-color:#127b70}}
</style></head><body><header><h1>航线与相机取景实验</h1><p>{status} · {label}</p>
<p>已执行 {done} / 预算 {budget} · 余量 {max(0, budget-done)}</p>
<progress max="{max(budget, 1)}" value="{done}" aria-label="任务进度"></progress></header>
<main><table><thead><tr><th>课程</th><th>方法</th>{headings}</tr></thead><tbody>{rows}</tbody></table></main></body></html>"""
    path = out / "report.html.tmp"
    path.write_text(html, encoding="utf-8")
    path.replace(out / "report.html")
