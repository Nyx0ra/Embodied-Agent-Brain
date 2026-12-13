"""Retrospective RGB-D component study. Visual regions are for scoring only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scene_memory.contact_review import adaptive, advise, segment
from scene_memory.sparse_reinspection import _colour, next_look
from scene_memory.surface_recovery import surface_samples
from scripts.check_619_returned_rgbd import capture, decode, pinned, GRID_SHA, WINDOWS_SHA, ZIP_SHA
from scripts.evaluate_619_sparse_reinspection import ROOT, TASKS, box_of, unpack
from scripts.evaluate_619_surface_recovery import metrics

# Conservative visible interiors traced by the developer on the supplied RGB.
# Not instance boundaries. Unmarked pixels (including uncertain edges) are ignored.
MARKS = {
    "green": {
        "surface": [
            [(221, 80), (239, 69), (260, 66), (284, 67), (306, 75),
             (320, 87), (322, 95), (278, 86), (240, 76), (225, 88)],
            [(217, 98), (226, 103), (252, 111), (280, 119), (300, 127),
             (284, 132), (252, 131), (228, 120), (218, 109)],
        ],
        "edge_surface": [
            [(254, 79), (289, 87), (317, 93), (317, 97), (290, 91), (254, 82)],
            [(233, 104), (266, 113), (293, 121), (293, 124), (266, 117), (233, 107)],
        ],
        "occluder": [[(232, 91), (240, 83), (255, 86), (322, 104),
                       (326, 109), (319, 119), (274, 107), (232, 96)]],
        "background": [[(207, 62), (219, 62), (207, 74)], [(210, 125), (224, 135), (210, 135)]],
    },
    "light_blue": {
        "surface": [
            [(425, 155), (443, 139), (472, 130), (482, 132), (459, 163),
             (452, 197), (433, 195), (422, 174)],
            [(539, 164), (550, 157), (570, 172), (581, 193), (574, 210),
             (551, 224), (539, 224)],
        ],
        "edge_surface": [[(477, 200), (485, 199), (475, 221), (468, 218)],
                         [(530, 174), (538, 171), (532, 187), (525, 186)]],
        "occluder": [[(530, 127), (545, 133), (504, 223), (489, 220)]],
        "background": [[(419, 123), (442, 123), (420, 138)], [(421, 207), (437, 224), (420, 224)]],
    },
}


def masks(name, shape):
    result = {}
    for role, polygons in MARKS[name].items():
        im = Image.new("1", shape[::-1])
        for points in polygons:
            ImageDraw.Draw(im).polygon(points, fill=1)
        result[role] = np.asarray(im)
    overlap = sum(a.astype(int) for a in result.values()) > 1
    return {k: v & ~overlap for k, v in result.items()}


def comparisons(rows):
    methods = ("nearest", "plane", "adaptive")
    paired = [r for r in rows if all(r[k] is not None for k in methods)]
    return dict(total=len(rows), choices=Counter(t["choice"] for t in rows),
                all={k: metrics(rows, k) for k in methods},
                paired={k: metrics(paired, k) for k in methods}, rows=rows)


def withheld(rgb, depth, box, colour, labels, size, *, offset=0):
    """Remove whole tiles before estimating depth support. RGB stays available."""
    x, y, r, b = box
    v, u = np.indices((b-y, r-x))
    folds = ((u+x+offset)//size % 3)*3 + (v+y+offset)//size % 3
    rows = []
    for fold in range(9):
        hidden = folds == fold
        z = depth.copy()
        z[y:b, x:r][hidden] = 0
        result = segment(rgb, z, box, colour)
        sy, sx = np.nonzero(result["stable"])
        samples = np.column_stack((sx, sy, z[sy, sx]))
        # A four-pixel lattice makes the query set independent of segmentation.
        for j, i in zip(*np.where(hidden & ((u+x) % 4 == 0) & ((v+y) % 4 == 0))):
            px, py = int(x+i), int(y+j)
            if not depth[py, px]:
                continue
            if result["surface"][py, px]:
                pred = adaptive(samples, (px, py))
            else:
                pred = dict(choice="unknown", nearest=None, plane=None, adaptive=None)
            role = next((k for k, vmask in labels.items() if vmask[py, px]), None)
            if role in ("surface", "edge_surface"):
                rows.append(dict(**pred, pixel=[px, py], fold=fold, role=role, actual_mm=int(depth[py, px])))
    return comparisons(rows)


def previous_grid(streams, maps, obs):
    frozen = json.loads(pinned(ROOT/"surface_validation.json", GRID_SHA))["surfaces"]["B2-2"]
    frame, owners = streams["B2"]
    review = dict(frozen["review"], box=tuple(frozen["review"]["box"]))
    samples = surface_samples(frame, review, owners == obs["B2-2"]["index"])
    rows = []
    for query in frozen["estimates"]["grid"]:
        u, v = query["u"], query["v"]
        pred = adaptive(samples, (u, v))
        if abs(pred["plane"]-query["estimated_mm"]) > 1e-6:
            raise ValueError("prior control drift")
        z = int(maps["B2"][v, u])
        if z:
            rows.append(dict(**pred, pixel=[u, v], actual_mm=z))
    return comparisons(rows)


def score(assigned, labels):
    return {k: dict(assigned=int((mask & assigned).sum()), n=int(mask.sum()))
            for k, mask in labels.items()}


def region_scores(rgb, z, box, colour, reference, labels, result):
    x, y, r, b = box
    inside = np.zeros_like(z, bool)
    inside[y:b, x:r] = True
    # Give depth-only a target-coloured seed, frozen before full depth arrived.
    a, c, right, bottom = reference
    patch = z[c:bottom, a:right]
    centre = np.median(patch[patch > 0])
    candidates = dict(depth=inside & (abs(z.astype(float)-centre) <= 45),
                      colour=inside & _colour(rgb, colour), surface=result["surface"],
                      competitor=result["competitor"], before_boundary=result["before_boundary"],
                      usable=result["stable"],
                      uncertain=result["uncertain"])
    return {k: score(mask, labels) for k, mask in candidates.items()}


def depth_diagnostics(z, labels, reference_mm):
    """Independent of the predicted masks. Positive gap means a nearer rival."""
    target = labels["surface"] | labels["edge_surface"]
    rival = labels["occluder"]
    gap = []
    for row, a, b in zip(z.astype(float), target, rival):
        p, q = row[a & (row > 0)], row[b & (row > 0)]
        if len(p) >= 10 and len(q) >= 5:
            gap.append(np.median(p)-np.median(q))

    def distribution(area):
        values = z[area & (z > 0)].astype(float)
        return dict(n=len(values), p10_50_90_mm=np.percentile(values, [10, 50, 90]).tolist(),
                    in_band={d: int((abs(values-reference_mm) <= d).sum()) for d in (5, 10, 20, 45)})

    return dict(target=distribution(target), rival=distribution(rival), rows=len(gap),
                row_gap_mm=np.percentile(gap, [10, 50, 90]).tolist() if gap else None)


def patch_score(box, z, labels):
    if box is None:
        return None
    x, y, r, b = box
    patch = z[y:b, x:r]
    return dict(box=box, median_mm=float(np.median(patch[patch > 0])) if patch.any() else None,
                valid=int(np.count_nonzero(patch)),
                marks={k: int(mask[y:b, x:r].sum()) for k, mask in labels.items()})


def decision(review, box, digest, stations, xy, recognition):
    actions = {}
    for task in ("surface", "order", "identity"):
        result = advise(review, box, question=task, recognition=recognition)
        if result["next"] == "request_new_view":
            states = {"layers_unresolved": "sample_conflict", "weak_surface": "missing_depth"}
            history = [dict(digest=digest, state=states.get(result["reason"], "uncertain"), order="unknown")]
            result["ranking"] = next_look(stations, xy, history, budget=2, lookalike=task == "identity")
        actions[task] = result
    return actions


def evaluate():
    streams, obs, stations, surfaces = unpack()
    maps, _ = capture(streams)
    old = json.loads(pinned(ROOT/"sparse_detector.json", WINDOWS_SHA))
    output = {}
    for colour in MARKS:
        table, key = TASKS[colour]
        name = obs[key]["frame"]
        frame, _ = streams[name]
        rgb, z = decode(frame.png), maps[name]
        box = box_of(obs[key])
        previous = old["tasks"][colour]
        if previous["result"]["digest"] != frame.digest or previous["source"] != key:
            raise ValueError("changed query")
        old_boxes = previous["patches"]["21"]
        review = segment(rgb, z, box, colour)
        recognition = obs[key].get("confidence")
        context = (review, box, frame.digest, stations, surfaces[table])
        routes = decision(*context, recognition)
        controls = {label: decision(*context, value) for label, value in (("low", .4), ("missing", None))}
        proposal = routes["surface"]["patch"]
        boxes = {k: v["box"] for k, v in old_boxes.items()}
        boxes["stable"] = proposal["box"] if proposal else None
        labels = masks(colour, z.shape)
        scores = region_scores(rgb, z, box, colour, boxes["requested"], labels, review)
        patches = {k: patch_score(area, z, labels) for k, area in boxes.items()}
        diagnostics = depth_diagnostics(z, labels, patches["requested"]["median_mm"])
        checks = []
        for dx, dy in ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)):
            shifted = [box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy]
            for offset in (0, -2, 2):
                # Controlled horizontal RGB-depth offset; never another exposure.
                test = z if not offset else np.roll(z, offset, axis=1)
                variant = segment(rgb, test, shifted, colour)
                report = advise(variant, shifted, question="order", recognition=recognition)
                checks.append(dict(dx=dx, dy=dy, offset=offset, order=report["reason"],
                                   patch=report["patch"], usable=score(variant["stable"], labels)))
        trials = {size: withheld(rgb, z, box, colour, labels, size) for size in (4, 12, 24)}
        shifted_blocks = {}
        for size in (4, 12, 24):
            shifted_run = withheld(rgb, z, box, colour, labels, size, offset=size//2)
            shifted_blocks[size] = shifted_run
        output[colour] = dict(digest=frame.digest, box=box, scores=scores, patches=patches,
                              depth_diagnostics=diagnostics,
                              shifted_blocks=shifted_blocks, recognition_controls=controls,
                              agreement=review["agreement"], routes=routes, controls=checks, trials=trials)
    return dict(input_sha=ZIP_SHA, previous=WINDOWS_SHA, frozen_grid=GRID_SHA,
                plates=output, bowl=previous_grid(streams, maps, obs))


def render(output):
    """Offline, switchable pixel maps. The source PNG is embedded unchanged."""
    from base64 import b64encode

    streams, _, _, _ = unpack()
    maps, _ = capture(streams)

    def path(mask, fill):
        runs = []
        for y in np.flatnonzero(mask.any(1)):
            edges = np.flatnonzero(np.diff(np.pad(mask[y], 1)))
            for start, end in edges.reshape(-1, 2):
                runs.append(f"M{start} {y}h{end-start}v1H{start}z")
        return f'<path fill="{fill}" opacity=".65" d="{"".join(runs)}"/>'

    def panel(colour, name, title, conclusion):
        trial = output["plates"][colour]
        frame = streams[name][0]
        rgb, z = decode(frame.png), maps[name]
        box = trial["box"]
        x, y, r, b = box
        review = segment(rgb, z, box, colour)
        region = np.zeros(z.shape, bool)
        region[y:b, x:r] = True
        ref = trial["patches"]["requested"]["median_mm"]
        depth = region & (abs(z.astype(float)-ref) <= 45)
        target, other, warn = "#19ddc0", "#ff8c45", "#ffdf62"
        a, c, right, bottom = trial["patches"]["stable"]["box"]
        return f"""<article><h2>{title}</h2>
<svg viewBox="{x-10} {y-10} {r-x+20} {b-y+20}" shape-rendering="crispEdges">
<image width="640" height="480" href="data:image/png;base64,{b64encode(frame.png).decode()}"/>
<g class="depth">{path(depth, target)}</g>
<g class="colour">{path(region & _colour(rgb, colour), target)}</g>
<g class="surface">{path(review["surface"], target)}{path(review["competitor"], other)}</g>
<g class="support">{path(review["uncertain"], warn)}{path(review["competitor"], other)}
{path(review["stable"], target)}
<rect x="{a}" y="{c}" width="{right-a}" height="{bottom-c}" fill="none" stroke="white" stroke-width="1"/>
</g></svg><p>{conclusion}</p>
<div>稳定取样区中位深度 <b>{trial["patches"]["stable"]["median_mm"]:.0f} mm</b>　
盘面估计中可稳定取样 <b>{trial["agreement"]:.1%}</b><br>
同一行标记区域的深度差中位数 <b>{trial["depth_diagnostics"]["row_gap_mm"][1]:.1f} mm</b><br>
原报告识别分 <b>{trial["routes"]["surface"]["recognition"]:.2f}</b>　若模拟降到 0.40，建议补看目标细节</div></article>"""

    options = [("raw", "原图"), ("depth", "深度带"), ("colour", "固定颜色"),
               ("surface", "可见轮廓"), ("support", "稳定取样")]
    controls = "".join(f'<input type="radio" id="{k}" name="mode" {"checked" if k=="support" else ""}>'
                       f'<label for="{k}">{label}</label>' for k, label in options)
    selectors = "".join(f'#{k}:checked ~ section .{k}{{display:inline}}' for k, _ in options)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>619 · 盘面与遮挡物</title><style>
body{margin:0;background:#eff4f6;color:#183346;font:16px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1280px;margin:auto;padding:28px}h1,h2{line-height:1.3;margin:10px 0 18px}h2{font-size:20px}
header{font-weight:bold;color:#156d65;letter-spacing:2px}label{cursor:pointer;padding:7px 13px;border-radius:6px;display:inline-block;margin:3px}
input{position:absolute;opacity:0}input:checked+label{background:#125d60;color:white}input:focus-visible+label{outline:3px solid #e18c27}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(450px,100%),1fr));gap:16px}
article{background:white;border-radius:14px;padding:20px;box-shadow:0 4px 12px #132e3910}
svg{display:block;width:100%;overflow:hidden;background:#152f3e}g{display:none}article div,footer{font-size:14px;color:#456274}
footer{margin-top:20px}i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px}
""" + selectors + """</style><main><header>619　/　RGB-D 离线复核</header>
<h1>盘面和遮挡物，哪些像素可以取深度？</h1>""" + controls + """
<p><i style="background:#19ddc0"></i>盘面候选或可用点　
<i style="background:#ff8c45"></i>相邻暗色区域　
<i style="background:#ffdf62"></i>不稳定区域　白框为选定取样窗口</p>
<section>""" + panel("green", "A4", "A4　绿盘与遥控器",
    "深度带包含大部分遥控器。利用相对颜色和相邻像素可分开可见区域。当前深度不足以确认前后顺序，判断层次需要另一个视角。") + panel(
    "light_blue", "B2", "B2　浅蓝盘与黑杆",
    "黑杆区域的深度明显较小。排除深度突变边缘后，可在原图复核盘面与前景的相对层次。") + """
</section><footer>切换上方标签可比较同一位置。深度带以此前补查窗口的中位数为中心，上下各 45 mm。
深度差取同一行的盘面中位数减相邻暗色区域中位数，再在符合样本量的行上取中位数。手工标记只用于评估。
稳定取样比例反映可见盘面中的测量支持，不代表识别准确率。图片为原始图局部，标色仅用于查看算法输出。
这两帧均未确认跨视角物理身份。</footer></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = evaluate()
    with args.output.open("x", encoding="utf-8") as fh:
        json.dump(results, fh, allow_nan=False, indent=2)
    with args.output.with_suffix(".html").open("x", encoding="utf8") as fh:
        fh.write(render(results))
    for name, item in results["plates"].items():
        print(name, {k: v["reason"] for k, v in item["routes"].items()})
