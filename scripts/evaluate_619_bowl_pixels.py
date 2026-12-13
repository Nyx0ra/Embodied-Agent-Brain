"""CPU-only size and directional occlusion probes on local development frames."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image

from scene_memory.tabletop_semantics import TabletopDetector, MODEL_SHA, REVISION
from scene_memory.target_visibility import overlap
from scripts.replay_619_v5 import offline, check


# Visual review in source pixels, not model boxes or physical extents.
BOXES = {2: (333, 197, 568, 399), 13: (462, 106, 629, 238), 14: (251, 191, 443, 355)}
NATURAL = {1: "cup_and_can", 3: "hand_in_front", 4: "two_teal_bowls"}
REPORT = "e8208fc3a77e383fefd6ec7fb048596598187bdd9136fe9a670a0669e45e8c9d"


def probe(data, box, width, side, fraction):
    """Keep input canvas fixed. Scale the whole scene, never crop around the label."""
    with Image.open(BytesIO(data)) as original:
        w, h = original.size
        scale = width*w/(640*(box[2]-box[0])) if width else 1
        if not 0 < scale <= 1:
            raise ValueError("invalid scale")
        a, b = round(w*scale), round(h*scale)
        dx, dy = (w-a)//2, (h-b)//2
        scene = Image.new("RGB", (w, h), (127,)*3)
        scene.paste(original.resize((a, b), Image.Resampling.LANCZOS), (dx, dy))
    x, y, r, t = roi = [round(coord*k)+shift for coord, k, shift in
                       zip(box, (a/w, b/h)*2, (dx, dy)*2, strict=True)]
    u, v = round((r-x)*fraction), round((t-y)*fraction)
    strip = {"left": (x, y, x+u, t), "right": (r-u, y, r, t),
             "top": (x, y, r, y+v), "bottom": (x, t-v, r, t),
             "control": (dx, dy, dx+r-x, dy+v), "clear": None}[side]
    if strip:
        if side == "control" and overlap(strip, roi):
            raise ValueError("control touches target")
        scene.paste((127,)*3, strip)
    if width or strip:
        encoded = BytesIO()
        scene.save(encoded, format="PNG")
        data = encoded.getvalue()
    return data, dict(roi=roi, width_input_px=(r-x)*640/w, height_input_px=(t-y)*640/h,
                      strip=strip, width_bin=width or "native", side=side, fraction=fraction)


def judge(result, roi):
    # Both orientations must localise the same ROI to accept a unique hit.
    ious = [[overlap(roi, c[k]) for k in ("bbox_xyxy", "reflected_box") if k in c]
            for c in result["candidates"]]
    return dict(ious=ious, proposal_at_roi=any(max(pair) >= .5 for pair in ious),
                unique_at_roi=result["status"] == "unique" and len(ious) == 1
                and len(ious[0]) == 2 and min(ious[0]) >= .5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/2026-12-12_619_v5/semantic_vision/household"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(offline)
    raw = (args.root/"report.json").read_bytes()
    check(sha256(raw).hexdigest() == REPORT, "wrong household set")
    detector = TabletopDetector(args.model)
    args.out.mkdir(parents=True, exist_ok=False)
    cases = []
    for i in [*NATURAL, *BOXES]:
        record = json.loads(raw)["frames"][i-1]
        data = (args.root/record["image"]).read_bytes()
        check(sha256(data).hexdigest() == record["image_sha256"], "wrong frame")
        masks = [("clear", 0)] + [(s, 1/3) for s in ("control", "left", "right", "top", "bottom")]
        masks += [("top", .5), ("bottom", .5)]
        settings = [(w, s, f) for w in (None, 96, 72, 48, 24) for s, f in masks]
        for width, side, fraction in settings if i in BOXES else [(None, "clear", 0)]:
            case = dict(frame=i, source=record["source"], source_image=record["image_sha256"],
                        raw=f"raw/{len(cases):03}", natural=NATURAL.get(i))
            sample = data
            if i in BOXES:
                sample, params = probe(data, BOXES[i], width, side, fraction)
                case.update(params)
            result = detector.inspect(sample, raw_dir=args.out/case["raw"])["bowl"]
            if sample == data:
                check(result["status"] == record["results"]["bowl"]["status"], "baseline drift")
            if i in BOXES:
                case.update(judge(result, case["roi"]))
            cases.append(dict(**case, result=result))
    with (args.out/"pixels.json").open("x", encoding="utf8") as out:
        json.dump(dict(model=MODEL_SHA, revision=REVISION, report=REPORT, cases=cases,
                       scope="development only, no metric range or identity"), out, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
