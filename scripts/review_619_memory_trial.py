"""Offline two-video review for the assisted 619 cup memory trial."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets
import shutil
import subprocess

from scene_memory.cup_memory_trial import FULL, SINGLE, UNKNOWN, remember, choose, score


def fingerprint(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_tool(folder, name, args):
    binary = str(folder / name) if folder else shutil.which(name)
    if not binary:
        raise ValueError("请用 --ffmpeg-dir 指定 FFmpeg 与 FFprobe 所在目录")
    return subprocess.run([binary, "-v", "error", "-protocol_whitelist", "file", *args],
                          check=True, timeout=150, capture_output=True).stdout


def inspect_video(path, folder):
    if path.suffix.lower() not in (".mp4", ".mov") or not path.is_file():
        raise ValueError("只读取本地 MP4 或 MOV 原片")
    raw = run_tool(folder, "ffprobe", ["-select_streams", "v:0", "-show_frames",
                   "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)])
    times = [float(f["best_effort_timestamp_time"]) for f in json.loads(raw)["frames"]]
    if (not times or not 6 <= times[-1] - times[0] <= 90
            or any(not 0 < b-a <= .5 for a, b in zip(times, times[1:]))):
        raise ValueError("需 6 至 90 秒连续原片，时间戳须递增且无超过半秒的缺口")
    result = dict(path=str(path), sha256=fingerprint(path))
    for phase, goal in (("start", times[0]+1.5), ("end", times[-1]-1.5)):
        n = min(range(len(times)), key=lambda i: abs(times[i]-goal))
        result[phase] = dict(index=n, pts_s=times[n])
    return result


def snapshot(clip, phase, folder):
    index = clip[phase]["index"]
    return run_tool(folder, "ffmpeg", [
        "-nostdin", "-xerror", "-threads", "2", "-i", clip["path"], "-map", "0:v:0",
        "-an", "-sn", "-dn", "-vf", rf"select=eq(n\,{index})", "-frames:v", "1",
        "-c:v", "png", "-f", "image2pipe", "pipe:1"])


def extract(out, clips, phase, folder, previous=()):
    images = [snapshot(clip, phase, folder) for clip in clips]
    if any(not data.startswith(b"\x89PNG\r\n\x1a\n") for data in images):
        raise ValueError("无法提取两张有效原帧")
    if images[0] == images[1] or any(sha256(data).hexdigest() in previous for data in images):
        raise ValueError("两段原片抽到了完全重复的帧，请检查是否重复交片")
    hashes = {}
    for label, data in zip("AB", images):
        name = f"{phase}-{label}.png"
        with (out / name).open("xb") as stream:
            stream.write(data)
        hashes[name] = sha256(data).hexdigest()
    return hashes


def check_files(out, hashes):
    for name, expected in hashes.items():
        if fingerprint(out / name) != expected:
            raise ValueError(f"复核输入已变更，请保留旧目录并另开一批。文件 {name}")


def prepare(out, videos, folder):
    if out.exists():
        raise ValueError("请指定新的输出目录，已有记录不覆盖")
    paths = [p.resolve(strict=True) for p in videos]
    if secrets.randbelow(2):
        paths.reverse()
    clips = [inspect_video(path, folder) for path in paths]
    if clips[0]["sha256"] == clips[1]["sha256"]:
        raise ValueError("需要两段独立录像")
    out.mkdir(parents=True)
    hashes = extract(out, clips, "start", folder)
    save(out / "sources.json", dict(clips=clips, images=hashes))
    print("只看 start-A.png 和 start-B.png，按 A、B 顺序记录出发观察。")


def freeze(out, clips, views, folder):
    path = out / "memory.json"
    data = dict(source_sha256=fingerprint(out / "sources.json"),
                departures=[dict(view=v, memory=remember(v)) for v in views])
    # Persist both memories before decoding either return image for review.
    if not path.exists():
        save(path, data)
    if read(path) != data:
        raise ValueError("不能修改已保存的出发记录")
    images = extract(out, clips, "end", folder, read(out / "sources.json")["images"].values())
    save(out / "returns.json", dict(memory_sha256=fingerprint(path), images=images))
    print("出发记忆已保存。只看 end-A.png 和 end-B.png，按相同顺序记录补齐观察。")


def decide(out, memory, views):
    decisions = []
    for row, view in zip(memory["departures"], views, strict=True):
        decisions.append(dict(view=view, choice=choose(row["memory"], view),
                              without_memory=choose(None, view)))
    path = out / "choices.json"
    save(path, dict(returns_sha256=fingerprint(out / "returns.json"), decisions=decisions))
    save(out / "sealed.json", dict(choices_sha256=fingerprint(path)))
    print("选择已保存。请先独立查看两段原片，记录实际补回位置和颜色，不查看选择文件。")


def report(out, decisions, args):
    result, reason = score(decisions, args.returned, args.same_layout, args.continuity)
    payload = dict(status=result, reason=reason, scope="assisted_manual_rgb_memory",
                   physical_result_verified=False, execution_authorized=False,
                   choices_sha256=fingerprint(out / "choices.json"), decisions=decisions,
                   returned=args.returned, same_layout=args.same_layout, continuity=args.continuity)
    save(out / "result.json", payload)
    lines = ["# 04 人工补杯记忆验证", "", f"**{result}**　{reason}", "",
             "|片段|出发|补齐|记忆选择|保护|无记忆|原片补回|连续且保护杯未动|",
             "|---|---|---|---|---|---|---|---|"]
    colors = {"blue": "蓝", "white": "白"}
    sides = {"left": "左", "right": "右"}
    for i, (label, row) in enumerate(zip("AB", decisions)):
        start = read(out / "memory.json")["departures"][i]["view"]
        choice = row["choice"]
        target = colors[choice["target"]] + sides[choice["selected"]] if choice else "未选择"
        leave = colors[choice["protected"]] + sides[choice["leave"]] if choice else "未指定"
        control = "未选择" if row["without_memory"] is None else "异常选择"
        lines.append(f"|{label}|[{start}](start-{label}.png)|[{row['view']}](end-{label}.png)|"
                     f"{target}|{leave}|{control}|{args.returned[i]}|{args.continuity[i]}|")
    lines += ["", "两轮同机位同布局复核为 " + args.same_layout + "。B 蓝，W 白，0 确认空位，? 未知，L 左，R 右。",
              "", "仅验证人工读取画面条件下的记忆选择。未验证自动识别、跨桌身份、空杯、抓取或倾倒。"]
    with (out / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print(result, reason, out / "report.md")
    return {"supported": 0, "failed": 1, "inconclusive": 2}[result]

def review(args):
    out, folder = args.out, args.ffmpeg_dir
    if args.stage == "prepare":
        return prepare(out, args.videos, folder)
    src = read(out / "sources.json")
    check_files(out, src["images"])
    for clip in src["clips"]:
        if fingerprint(Path(clip["path"])) != clip["sha256"]:
            raise ValueError("原片已变更")
    if args.stage == "remember":
        return freeze(out, src["clips"], args.views, folder)
    memory = read(out / "memory.json")
    check_files(out, {"sources.json": memory["source_sha256"]})
    final = read(out / "returns.json")
    check_files(out, {"memory.json": final["memory_sha256"], **final["images"]})
    if args.stage == "choose":
        decide(out, memory, args.views)
        for label, clip in zip("AB", src["clips"]):
            print(label, clip["path"])
        return
    check_files(out, {"choices.json": read(out / "sealed.json")["choices_sha256"]})
    choices = read(out / "choices.json")
    check_files(out, {"returns.json": choices["returns_sha256"]})
    return report(out, choices["decisions"], args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ffmpeg-dir", type=Path)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("prepare").add_argument("videos", nargs=2, type=Path)
    for stage in ("remember", "choose"):
        stages.add_parser(stage).add_argument("views", nargs=2, choices=(*SINGLE, *FULL, "00", UNKNOWN))
    scoring = stages.add_parser("score")
    scoring.add_argument("--returned", required=True, nargs=2, choices=("BL", "BR", "WL", "WR", "?"))
    for option, count in (("--continuity", 2), ("--same-layout", None)):
        scoring.add_argument(option, required=True, nargs=count, choices=("yes", "no", "?"))
    try:
        return review(parser.parse_args(argv))
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr.decode(errors="replace")[:400] or "视频解码失败")
    except (KeyError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
