"""Offline progress and course summary for virtual envelope validation."""

from html import escape

from pursuit_rl.artifacts.io import write_json


COLUMNS = {
    "success_rate": "成功率", "flight_success_rate": "航线成功率", "framing_success_rate": "取景成功率",
    "horizontal_rms_m": "水平 RMS (m)", "altitude_rms_m": "高度 RMS (m)",
    "terminal_error_m": "终点误差 (m)", "peak_error_m": "最大轨迹误差 (m)", "out_of_bounds": "越界回合",
    "visible_fraction": "检测可见率", "inner_fraction": "边缘余量达标率", "longest_loss_s": "最长丢失均值 (s)",
}


def publish(out, state):
    write_json(out / "progress.json", state)
    cells = []
    for row in state["rows"]:
        values = []
        for key in COLUMNS:
            value = row.get(key)
            if value is None:
                values.append("—")
            elif key.endswith(("_rate", "_fraction")):
                values.append(f"{value:.1%}")
            else:
                values.append(f"{value:.3g}")
        cells.append(f'<tr><th>{escape(row["course"])}</th><td>{escape(row["method"])}</td>'
                     + "".join(f"<td>{item}</td>" for item in values) + "</tr>")
    head = "".join(f"<th>{key}</th>" for key in COLUMNS.values())
    current = escape(state["current"])
    status = {"running": "运行中", "completed": "已完成", "failed": "失败", "interrupted": "已中断"}[state["status"]]
    refresh = '<meta http-equiv="refresh" content="8">' if state["status"] == "running" else ""
    smoke = " · 冒烟测试" if state["smoke"] else ""
    done, budget = state["done"], state["budget"]
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">{refresh}
<title>三维场地课程</title><style>
body{{background:#eef4f6;color:#183039;font:16px system-ui;margin:0 auto;max-width:1250px;padding:28px 16px}}
header,main{{background:white;border:1px solid #cbdde0;border-radius:12px;padding:20px;margin-bottom:16px}}
header{{border-top:5px solid #10786f}}main{{overflow:auto}}table{{min-width:1080px;border-collapse:collapse;text-align:left}}
th,td{{padding:8px 10px;border-bottom:1px solid #dce8e7}}thead{{background:#e7f4f1}}progress{{accent-color:#127b70}}
</style></head><body><header><h1>三维场地课程</h1><p>{status}{smoke} · {current}</p>
<p>已执行 {done} / 预算 {budget} · 余量 {max(budget - done, 0)}</p>
<progress aria-label="进度" max="{max(budget, 1)}" value="{done}"></progress></header>
<main><table><thead><tr><th>课程</th><th>方法</th>{head}</tr></thead><tbody>{''.join(cells)}</tbody></table></main></body></html>"""
    tmp = out / "report.html.tmp"
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(out / "report.html")
