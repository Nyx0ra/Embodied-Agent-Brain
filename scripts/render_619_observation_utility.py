"""Render the local utility results as self-contained tables with exposure controls."""
import argparse
import json
from pathlib import Path

from scripts.evaluate_619_observation_utility import summary

POLICIES = {"archive": "陈的原朝向", "fixed": "固定起始朝向", "count": "按单次可见量", "new": "按新增覆盖"}
ROUTES = {"local": "全场覆盖", "pale": "浅色桌优先", "greedy": "单步选点"}


def panel(target, package, results):
    count = 3 if package == "view3" else 6
    group = results["summary"][target]
    folds = results["tasks"][target]
    if summary({target: folds})[target] != group:
        raise ValueError("summary does not match per-route evidence")
    intro = ("三站各取景一次。第 3 站均超出旧网线范围。" if count == 3 else
             "第 1 次是起点，第 3 次对应走完两步。全程移动五步。")
    title = "棕桌 374 · 原候选" if target == "374" else "浅色桌 373 · 单独指定的对照"
    html = f"<h2>{title}</h2><p>{intro} 路线保持原顺序，未执行移动。</p>"
    for n in range(1, count+1):
        checked = " checked" if n == 3 else ""
        html += f'<input class="budget" id="{package}-{target}-{n}" name="{package}-{target}" type="radio"{checked}>'
        html += f'<label for="{package}-{target}-{n}">{n} 次取景</label>'
    for n in range(1, count+1):
        row = group[f"default_{n}"]
        other = group[f"other_{n}"]
        total = row["cells"]
        html += f'<section class="exposure e{n}"><h3>累计覆盖 · 前 {n} 次取景</h3>'
        html += '<table><thead><tr><th>方向选择</th><th>留出体素覆盖率</th><th>覆盖计数</th><th>重复计数</th></tr></thead>'
        for p, label in POLICIES.items():
            hits = row["totals"][p]
            pct = 100*hits/total
            html += f'<tr class="{p}"><td>{label}</td><td><span class="track"><i style="width:{pct:.2f}%"></i></span>'
            html += f'{pct:.1f}%</td><td>{hits} / {total}</td><td>{row["repeats"][p]}</td></tr>'
        html += '</table><p>默认机位高 1.30 m、俯角 20°。分母为三条路线、两次交换来源帧后各自留出的体素数之和。重复计数可跨帧累加。</p>'
        html += '<details open><summary>逐路线核对 · 默认相机</summary><div class="scroll"><table>'
        html += '<tr><th>路线</th><th>用于选方向的帧</th><th>原朝向</th><th>固定</th><th>单次</th><th>新增</th><th>新增策略采用的朝向</th></tr>'
        for fold in folds:
            for key, route in fold["routes"].items():
                run, = (item for item in route["runs"] if (item["height"], item["pitch"]) == (1.3, 20))
                counts = [run["metrics"][k][n-1]["total"] for k in POLICIES]
                picked = ["原" if item["direction"] == "archive" else "固"
                          for item in route["choices"]["new"][:n]]
                cells = "".join(f'<td>{v}/{fold["withheld"]}</td>' for v in counts)
                frames = " ".join(str(int(x)) for x in fold["selection_frames"])
                html += f'<tr><td>{ROUTES[key]}</td><td>{frames}</td>{cells}<td>{" · ".join(picked)}</td></tr>'
        html += '</table></div><p>原为路线原朝向，固为起始朝向。两项相同时记作原。各行只在自身留出集合中计分。</p></details>'
        html += '<details><summary>相机变化 · 其余八种设置</summary><table><tr><th>新增覆盖策略对比</th><th>更高</th><th>相同</th><th>更低</th></tr>'
        for k, values in other["comparisons"].items():
            html += f'<tr><td>{POLICIES[k]}</td><td>{values["win"]}</td><td>{values["tie"]}</td><td>{values["loss"]}</td></tr>'
        html += '</table><p>沿用默认设置选好的方向。48 个配对比较来自同一历史场景。</p></details></section>'
    return html


def render(data):
    style = """
    *{box-sizing:border-box}body{margin:0;background:#f2f6f7;color:#142e40;font:15px/1.65 "Microsoft YaHei",sans-serif}
    main{max-width:1010px;margin:auto;padding:26px}h1{font-size:28px;margin:6px 0}
    h2{font-size:21px;margin:0}h3{font-size:17px;margin:22px 0 8px}p{color:#475d6a;margin:8px 0 14px}
    header{color:#127266;font-weight:bold;letter-spacing:2px}article{padding:22px;background:white;border-radius:12px}
    article,.exposure{display:none}input{position:absolute;opacity:0;width:1px}label{display:inline-block;cursor:pointer;
    padding:7px 12px;margin:0 4px 6px 0;border-radius:6px;background:#e2ebef}input:checked+label{background:#11685f;color:white}
    input:focus-visible+label{outline:3px solid #bf7218}table{width:100%;border-collapse:collapse;white-space:nowrap;
    font-variant-numeric:tabular-nums}td,th{padding:7px;text-align:right;border-bottom:1px solid #e0e7e9}
    th{font-size:13px;color:#536773}td:first-child,th:first-child{text-align:left}
    .track{display:inline-block;width:clamp(90px,25vw,295px);height:10px;background:#edf1f3;margin-right:12px}
    i{display:block;height:100%;background:#7891aa}.new{background:#e9f7f1;font-weight:bold}.new i{background:#117769}
    details{padding:10px 0;border-top:1px solid #ccdadd}summary{cursor:pointer;font-weight:bold}
    .scroll,.exposure{overflow-x:auto}footer{margin-top:12px;color:#64502b}
    @media(max-width:650px){main,article{padding:10px}td,th{padding:5px;font-size:12px}.track{display:none}}
    """
    tabs, content = "", ""
    for target in ("374", "373"):
        for package, name in (("view3", "三点"), ("view5", "五步")):
            key = f"t{target}{package}"
            checked = " checked" if not tabs else ""
            tabs += f'<input type="radio" name="tab" id="{key}"{checked}><label for="{key}">{target} · {name}</label>'
            style += f"#{key}:checked ~ .{key}{{display:block}}"
            for i in range(1, 7):
                style += f'[id="{package}-{target}-{i}"]:checked ~ .e{i}{{display:block}}'
            content += f'<article class="{key}">{panel(target, package, data["results"][package])}</article>'
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>619 观察效用对照</title><style>{style}</style><main><header>D3-619　/　离线回放</header>
    <h1>同样的取景次数，能多看到多少目标桌面？</h1>
    <p>比较同一站位的两种已有朝向。只统计带目标标签、有支持且无冲突的历史点所占的 5 cm 体素。</p>
    {tabs}{content}<footer>桌面是局部片段。覆盖率不代表整桌可见面积、找到碗的概率或到站成功率。</footer></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    page = render(json.loads(args.report.read_bytes()))
    with args.output.open("x", encoding="utf-8") as dst:
        dst.write(page)
