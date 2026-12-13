"""Check Chen's returned capture against the archived, pre-return queries.

All coordinates are original RGB pixel indices. Never fuse across exposures.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scene_memory.sparse_reinspection import _colour
from scene_memory.surface_recovery import estimate, surface_samples
from scripts.evaluate_619_sparse_reinspection import ROOT, SOURCE, unpack

ZIP_SHA = "df683714b24f1ee9560ff4f38b60fddf80c4b9dae30ee518ccd15485000a2e38"
GRID_SHA = "ecc10cbc3fb017669934f9b2ac041c35fa9bc8b0f0716622c3b04d93fd21981d"
WINDOWS_SHA = "a409a6c34038c13a5c0a9857162c0d62d280371f886f1da2bbf06d73fe0c6e5e"


def require(test, name):
    if not test:
        raise ValueError(name)


def pinned(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, "source drift: " + path.name)
    return data


def decode(data):
    with Image.open(BytesIO(data)) as image:
        require(image.format == "PNG" and image.size == (640, 480), "wrong raster")
        return np.asarray(image)


def validate_pixels(frame, colour, depth):
    require(depth.dtype == np.uint16 and depth.shape == (480, 640), "expected 16UC1")
    require(colour.dtype == np.uint8 and np.array_equal(decode(frame.png), colour), "foreign RGB")
    u, v, z = frame.samples[:, :3].T
    require(np.array_equal(depth[v, u], z), "sparse depth mismatch")


def capture(streams):
    raw = pinned(ROOT/"received/G1_RGBD_两组件_20261213.zip", ZIP_SHA)
    records, maps = {}, {}
    with ZipFile(BytesIO(raw)) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())) == 38, "bad members")
        manifest = archive.read("manifest.csv").decode("utf-8-sig")
        rows = list(csv.DictReader(manifest.splitlines()))
        require(len(rows) == 9 and archive.testzip() is None, "capture integrity")
        labels = ["起", "1", "2", "3", "4", "5", "起2", "G2_1", "G2_2"]
        frames = ["A0", "A1", "A2", "A3", "A4", "A5", "B0", "B1", "B2"]
        for name, label, entry in zip(frames, labels, rows):
            group = "group1_起点1" if name.startswith("A") else "group2_起点2"
            require((entry["group"], entry["label"]) == (group, label), "wrong capture order")
            base = group + "/" + label + "_"
            info = json.loads(archive.read(base+"camera_info.json"))
            pose = json.loads(archive.read(base+"pose.json"))
            rgb = decode(archive.read(base+"color.png"))
            z = decode(archive.read(base+"depth.png"))
            frame, _ = streams[name]
            validate_pixels(frame, rgb, z)
            maps[name] = z
            valid = z[z > 0]
            require(len(valid) and int(valid.min()) == int(entry["depth_min_mm"])
                    and int(valid.max()) == int(entry["depth_max_mm"])
                    and abs(len(valid)*100/z.size-float(entry["depth_valid_pct"])) <= .051,
                    "depth stats mismatch")
            require(pose["frame_id"] == "map" and np.isclose(np.linalg.norm(pose["quat"]), 1)
                    and np.isfinite([pose["stamp"], pose["server_time"], pose["z"]]).all()
                    and all(pose[k] == float(entry[col]) for k, col in
                            (("x", "x_m"), ("y", "y_m"), ("yaw_deg", "yaw_deg"))), "pose mismatch")
            require(pose["label"] == ("1" if name == "B1" else label), "unreviewed label conflict")
            k = np.asarray(info["K"]).reshape(3, 3)
            require((info["width"], info["height"]) == (640, 480) and np.isfinite(k).all()
                    and k[0, 0] > 0 and k[1, 1] > 0 and np.allclose(k[2], [0, 0, 1])
                    and np.array_equal(k, np.asarray(info["P"]).reshape(3, 4)[:, :3]), "intrinsics")
            records[name] = dict(base=base, rgb=frame.digest, sample_count=len(frame.samples),
                                 valid=len(valid), pose=pose, camera=info,
                                 label_mismatch=pose["label"] != label)
    require(all(r["camera"] == records["A0"]["camera"] for r in records.values()), "camera changed")
    return maps, records


def quantiles(values):
    if not len(values):
        return dict(n=0, median_mm=None)
    lo, med, hi = np.percentile(values, [10, 50, 90])
    return dict(n=len(values), median_mm=float(med), p10_mm=float(lo), p90_mm=float(hi))


def window(z, box):
    x, y, r, b = box
    require(0 <= x < r <= z.shape[1] and 0 <= y < b <= z.shape[0], "patch bounds")
    patch = z[y:b, x:r]
    return dict(box=box, missing=int((patch == 0).sum()), **quantiles(patch[patch > 0]))


def compare_grid(frame, owners, item, z, archived):
    require(item["estimates"]["digest"] == frame.digest, "wrong grid")
    review = dict(item["review"], box=tuple(item["review"]["box"]))
    samples = surface_samples(frame, review, owners == archived["index"])
    observed = set(map(tuple, frame.samples[:, :2]))
    rows = []
    for g in item["estimates"]["grid"]:
        pixel = (g["u"], g["v"])
        require(pixel not in observed, "duplicate or observed test pixel")
        observed.add(pixel)
        pred = estimate(samples, pixel, gap_px=0)
        require(pred["plane"] is not None and abs(pred["plane"]-g["estimated_mm"]) < 1e-6,
                "prior estimate changed")
        truth = int(z[g["v"], g["u"]])
        rows.append(dict(pixel=pixel, returned_mm=truth or None, plane=g["estimated_mm"],
                         nearest=pred["nearest"], median=pred["median"]))
    metrics = {}
    for method in ("nearest", "median", "plane"):
        errors = [abs(t[method]-t["returned_mm"]) for t in rows if t["returned_mm"] is not None]
        metrics[method] = dict(n=len(errors), mae_mm=float(np.mean(errors)),
                               p95_mm=float(np.percentile(errors, 95)), max_mm=max(errors))
    return dict(metrics=metrics, pixels=rows)


def evaluate():
    streams, obs, _, _ = unpack()
    prior = json.loads(pinned(ROOT/"surface_validation.json", GRID_SHA))
    sparse = json.loads(pinned(ROOT/"sparse_detector.json", WINDOWS_SHA))
    require(prior["chen"] == sparse["source"] == SOURCE, "wrong sparse report")
    maps, records = capture(streams)
    b2, owners = streams["B2"]
    grid = compare_grid(b2, owners, prior["surfaces"]["B2-2"], maps["B2"], obs["B2-2"])
    plates = {}
    for colour, name, key in (("green", "A4", "A4-3"), ("light_blue", "B2", "B2-4")):
        frame, _ = streams[name]
        task = sparse["tasks"][colour]
        require(task["source"] == key and task["result"]["digest"] == frame.digest, "wrong task")
        z = maps[name]
        boxes = task["patches"]["21"]
        result = {role: window(z, obj["box"]) for role, obj in boxes.items()}
        # Paired rows only: comparing raw medians across image heights can
        # confuse the table's slant with foreground separation.
        x, y, r, b = task["result"]["box"]
        u, v, right, bottom = boxes["centre"]["box"]
        rgb = decode(frame.png)
        target = _colour(rgb, colour)
        gaps = []
        for j in range(v, bottom):
            row = np.arange(x, r)
            side = ((row < u-5) | (row >= right+5)) & target[j, row] & (z[j, row] > 0)
            core = z[j, u:right]
            dark = (rgb[j, u:right].max(axis=1) < 70) & (core > 0)
            if dark.sum() >= 5 and side.sum() >= 10:
                gaps.append(float(np.median(z[j, row[side]])-np.median(core[dark])))
        result["same_row_colour_minus_dark"] = quantiles(gaps)
        result["sensitivity"] = [window(z, [u+dx, v+dy, right+dx, bottom+dy])
                                 for dx, dy in ((-4, 0), (4, 0), (0, -4), (0, 4))
                                 for u, v, right, bottom in [boxes["requested"]["box"]]]
        plates[key] = result
    return dict(source=ZIP_SHA, old_grid=GRID_SHA, old_windows=WINDOWS_SHA, frames=records,
                grid=grid, plates=plates, platform="unresolved", calibration="declared_only",
                scope="Same-capture consistency; no independent ground truth or physical association.")


def render(report, maps, streams):
    """Self-contained offline depth inspector; labels only mark frozen queries."""
    from base64 import b64encode
    def encoded(data):
        return b64encode(data).decode("ascii")

    def card(name, key, heading, note):
        frame = streams[name][0]
        values = report["plates"][key]
        boxes, stats = "", ""
        for role, label, colour in (("centre", "原框中心", "#ffab32"),
                                    ("requested", "补查区域", "#13e5bf")):
            result = values[role]
            x, y, r, b = result["box"]
            boxes += (f'<rect x="{x}" y="{y}" width="{r-x}" height="{b-y}" stroke="#152330" stroke-width="5"/>'
                      f'<rect x="{x}" y="{y}" width="{r-x}" height="{b-y}" stroke="{colour}" stroke-width="3"/>')
            stats += (f'<div><i style="background:{colour}"></i>{label}　<b>{result["median_mm"]:.0f} mm</b>'
                      f'<small>有效像素 {result["n"]} / 441</small></div>')
        return f"""<article><h2>{heading}</h2>
<div class="frame" data-z="{encoded(maps[name].astype('<u2').tobytes())}">
<img alt="{heading}" src="data:image/png;base64,{encoded(frame.png)}">
<svg viewBox="0 0 640 480" fill="none">{boxes}</svg></div>
<output>在图上移动鼠标或点按，读取该像素的深度</output>
<div class="stats">{stats}</div><p>{note}</p></article>"""

    metrics = report["grid"]["metrics"]
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>619 · 实拍深度复核</title>
<style>
*{box-sizing:border-box}body{background:#eef3f5;color:#182e40;font:16px/1.65 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1290px;margin:auto;padding:28px}h1,h2{margin:0 0 12px;line-height:1.4}
h1{font-size:30px}h2{font-size:20px}header{color:#11695d;letter-spacing:2px;font-size:14px}
.grid{display:grid;gap:18px;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr))}
article,section{background:#fff;padding:20px;border-radius:14px;box-shadow:0 3px 10px #162d4210}
section{margin-top:18px}.frame{position:relative;cursor:crosshair}
img,svg{display:block;width:100%}svg{position:absolute;inset:0;pointer-events:none}
output{display:block;background:#183047;color:white;font-size:14px;padding:6px 10px}
.stats{display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-top:16px}
i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:7px}
small{display:block;color:#516778}p{margin:12px 0 0}footer{font-size:14px;margin-top:14px;color:#496174}
</style><main><header>619　/　2026.12.13　/　同帧复核</header>
<h1>原框中心和补查区域，测到的是同一层吗？</h1>
<div class="grid">""" + card("B2", "B2-4", "B2　蓝盘与黑杆",
        "同一行比较浅蓝区域与中心暗色像素，21 行的深度差中位数为 168 mm。支持黑杆在前，不能解释为物体间的真实间距。") + card(
        "A4", "A4-3", "A4　绿盘与遥控器",
        "同一行的绿色区域与暗色像素深度差跨过零。补查区有实测深度，但仅凭深度不能稳定分开遥控器与盘面。") + f"""
</div><section><h2>B2　粉碗表面估计复核</h2>
原先的 313 个估计位置中，306 个有有效深度，另 7 个仍未知。在相同的 306 个位置，最近邻、局部平面、邻域中位数的平均绝对误差依次为
<b>{metrics["nearest"]["mae_mm"]:.2f}、{metrics["plane"]["mae_mm"]:.2f}、{metrics["median"]["mae_mm"]:.2f} mm</b>。
本次只比较同次采集的返回值，不能据此确定相机绝对精度。</section>
<footer>数据来自陈转交的两组原始 RGB-D。采集平台待确认。深度按包内说明以毫米读取，0 视为无效。两框为回件前选定的 21×21 像素区域。显示值为有效像素中位数。</footer></main>""" + """
<script>
for (const frame of document.querySelectorAll('.frame')){
 const raw=atob(frame.dataset.z), out=frame.nextElementSibling;
 function probe(event){
  const b=frame.getBoundingClientRect();
  const x=Math.floor((event.clientX-b.left)*640/b.width);
  const y=Math.floor((event.clientY-b.top)*480/b.height);
  if(x<0||y<0||x>=640||y>=480)return;
  const n=(y*640+x)*2, mm=raw.charCodeAt(n)+256*raw.charCodeAt(n+1);
  out.textContent='像素 ('+x+', '+y+')　'+(mm?mm+' mm':'无有效深度');
 }
 frame.addEventListener('pointermove',probe);
 frame.addEventListener('pointerdown',probe);
}
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate()
    with args.output.open("x", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, allow_nan=False)
    streams = unpack()[0]
    with args.output.with_suffix(".html").open("x", encoding="utf-8") as fh:
        fh.write(render(result, capture(streams)[0], streams))
    print(result["grid"]["metrics"])
    print(result["plates"])
