"""Plot the D3 zero-transform diagnostic from the two original local data files."""
import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene_memory.d3_scene import load_d3_scene
from scripts.review_619_stations import diagnose_identity


def chart(scene, raw, font):
    check = diagnose_identity(scene, [], raw)
    with np.load(BytesIO(raw), allow_pickle=False) as grid:
        cells = grid["occ"]
    # One square cell is 2x2 pixels. Positive map Y runs up on the page.
    scale = 2/check["resolution_m"]
    xmin, ymin = check["lower_xy_m"]
    xmax, ymax = check["upper_exclusive_xy_m"]
    outside = set(check["outside_ids"])
    nodes = {n["id"]: n["bbox_center"][:2] for n in scene.nodes}
    x0 = min(xmin, *(p[0] for p in nodes.values())) - 2
    y0 = max(ymax, *(p[1] for p in nodes.values()))

    def xy(x, y):
        return round(72 + scale*(x-x0)), round(150 + scale*(y0-y))

    left, top = xy(xmin, ymax)
    right, bottom = xy(xmax, ymin)
    image = Image.new("RGB", (right + 375, bottom + 112), "white")
    draw = ImageDraw.Draw(image)
    ink, gray, blue, red = "#132E46", "#476075", "#07669C", "#BC3E19"

    def label(x, y, text, size=21, color=ink, anchor="lt"):
        draw.text((x, y), text, color, font=ImageFont.truetype(str(font), size), anchor=anchor)

    label(66, 31, "619   /   新旧地图坐标检查", 39)
    label(68, 96, "假设沿用旧配置，直接叠加 12 月 22 日的对象中心与 10 月导航底图。两图的配准关系尚未核实。", 23, gray)
    draw.rectangle((72, top, left, bottom), fill="#FFF2EA")
    palette = np.array([[249, 251, 253], [208, 219, 228]], dtype=np.uint8)
    raster = Image.fromarray(palette[(cells[::-1] != 0).astype(int)])
    image.paste(raster.resize((right-left, bottom-top), Image.Resampling.NEAREST), (left, top))
    draw.rectangle((left, top, right, bottom), outline=gray, width=2)
    draw.line((left, top, left, bottom), red, 3)
    for x in range(-15, 11, 5):
        label(xy(x, 0)[0], bottom+13, str(x), 19, gray, "mt")
    for y in range(-10, 6, 5):
        label(56, xy(0, y)[1], str(y), 19, gray, "rm")
    label(72, bottom+61, "横轴 X、纵轴 Y，单位为米。灰色为旧栅格的占用区。点落在范围内，仍需核对地图版本、物体身份与现场净空。", 20, gray)
    for i, point in nodes.items():
        x, y = xy(*point)
        draw.ellipse((x-7, y-7, x+7, y+7), red if i in outside else blue, "white", 2)
    for i, tag, dx, dy in [(71, "#71  置物架候选", -183, -58), (88, "#48 箱 / #88 桌", -54, 68),
                           (73, "#73  置物架候选", 74, 56)]:
        if i not in nodes:
            continue
        x, y = xy(*nodes[i])
        color = red if i in outside else blue
        draw.ellipse((x-12, y-12, x+12, y+12), outline=color, width=3)
        draw.line((x, y, x+dx+48, y+dy+13), color, 2)
        draw.rounded_rectangle((x+dx-9, y+dy-9, x+dx+187, y+dy+30), radius=6, fill="white")
        label(x+dx, y+dy, tag, 21, color)
    side = right+39
    label(side, top+15, "零变换对照", 26)
    for i, (name, count, color) in enumerate([("栅格外", len(outside), red),
                                               ("范围内", len(nodes)-len(outside), blue)]):
        label(side, top+94+i*132, name, 23, color)
        label(side, top+130+i*132, f"{count} / {len(nodes)}", 44, color)
    draw.line((side, top+400, side+263, top+400), "#CCD8E1", 2)
    label(side, top+444, "旧底图的 X 范围", 21, gray)
    label(side, top+488, f"[{xmin:.3f}, {xmax:.3f})", 24)
    for row, i in enumerate((71, 88, 73)):
        if i in nodes:
            label(side, top+573+row*56, f"#{i}      X = {nodes[i][0]:.3f}", 22, red if i in outside else blue)
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    scene = load_d3_scene(args.folder / "D3-619_TopAgent_scene_graph_v1.zip")
    picture = chart(scene, (args.folder / "619_go2base.npz").read_bytes(), args.font)
    with (args.folder / "identity_check.png").open("xb") as output:
        picture.save(output, format="PNG")
