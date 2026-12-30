"""Read stored 02-A observations. No device, execution, or resume path."""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

from scene_memory.cup_autonomy import observe_table, proposal, sample_decision, strategy
from scene_memory.cup_outcome import review_outcome
from scene_memory.fixed_sender import projected_line
from scene_memory.fixed_trial import _load, _read, transfer_id
from scene_memory.g1config_dexhand import _CLOSED
from scene_memory.topagent_readonly import validate_saved_capture
from scene_memory.v6_log import _matches, _require


def _pair(folder, scope, after=None):
    _require(folder.resolve() == folder, "redirected_review_path")
    cap, jpeg = _load(folder, "capture.json"), _read(folder, "color.jpg")
    _require(_matches(cap, **scope, after_call_id=after), "different_observation_context")
    depth = []
    validate_saved_capture(folder, cap, jpeg, on_depth=depth.append)
    raw, = depth
    return dict(capture=cap, jpeg=jpeg, depth=raw)


def _project(point):
    # Dummy identifiers only. No original calls are forwarded or reconstructed.
    request = dict(run_id="offline", task_id="review", call_id="unused", observation_id="offline",
                   scene_version=1 if point["action"] == "grasp" else 2, frame=point["web_frame_id"],
                   **{k: point[k] for k in ("action", "hand", "x", "y", "method") if k in point})
    return json.loads(projected_line(request))


def review(window, sample):
    """Derive proposals before inspecting historical dispatch or outcome records."""
    root = Path(window).absolute()
    result = dict(_CLOSED, window=root.name, mode="offline", retry_allowed=False, decision="pause",
                  real_connections=0, device_reads=0, model_requests=0, historical_time_only=True)
    try:
        _require(root.resolve() == root, "redirected_review_path")
        a = result["sample"] = sample_decision(sample, "offline")
        trial, = root.glob("transfer-*")
        run = _load(trial, "run.json")
        scope = dict(run_id=run["run_id"], task_id="fixed")
        _require(_matches(run["parent"], **scope) and transfer_id(run["parent"]) == trial.name,
                 "different_transfer")
        current = None
        result["observations"] = []
        for n in (1, 2):
            current = observe_table(_pair(root / f"view{n}", scope), previous=current)
            result["observations"].append(current)
        plan = result["strategy"] = strategy(a, current)
        if plan["decision"] != "candidate":
            return dict(result, decision=plan["decision"], reason=plan["reason"])
        g = result["grasp"] = proposal(_pair(trial / "view1", scope), sample=a, observed=current)
        _require(g["decision"] == "candidate", g["reason"])
        result["projection"] = [_project(g)]
        if not (trial / "view2/capture.json").exists():
            return dict(result, decision="grasp_only", reason="no_post_grasp_pair")
        call = trial.name + ".grasp"
        p = result["place"] = proposal(_pair(trial / "view2", scope, call), sample=a, observed=current,
                                       grasp=g, after_grasp=call)
        _require(p["decision"] == "candidate", p["reason"])
        result["projection"].append(_project(p))
        result.update(decision="pair_candidate", reason="geometry_only")
        outcome = review_outcome(root, target=a["side"])
        if outcome["decision"] == "consistent" and a["image_sha256"] != outcome["sample_sha256"]:
            outcome = dict(_CLOSED, decision="pause", reason="different_historical_sample")
        result["historical_outcome"] = outcome
        return result
    except (ValueError, KeyError, OSError, TypeError, IndexError, OverflowError) as exc:
        return dict(result, decision="pause", reason=str(exc) or "invalid_review_input")


def comparison_html(window, result):
    """Local visual comparison only. Keep the saved original JPEGs intact."""
    outcome = result.get("historical_outcome", {})
    _require(outcome.get("decision") == "consistent", "consistent_originals_required")
    trial = window / outcome["transfer"]
    panels = []
    for n, label, action in ((1, "抓前 · 杯身侧抓", "grasp"), (2, "持杯后 · 桌面落区", "place"),
                             (3, "原轮次交还后 · 体验者左侧", None)):
        raw = _read(trial / f"view{n}", "color.jpg")
        row = result[action] if action else outcome["after"]
        _require(sha256(raw).hexdigest() == row["image_sha256"], "changed_comparison_frame")
        l, top, r, bottom = row["bbox_xyxy"]
        overlay = f'<rect x="{l}" y="{top}" width="{r-l}" height="{bottom-top}" fill="none" stroke="#38f3bd" stroke-width="2"/>'
        caption = "原终态图，仅说明原操作结果"
        if action:
            old = json.loads(_load(trial, action+"-wire.json")["line"])
            _require(old["frame"] == row["web_frame_id"] and old["action"] == action
                     and all(type(old[k]) is int for k in ("x", "y")), "different_comparison_frame")
            x, y = row["x"], row["y"]
            overlay += f'<circle cx="{x}" cy="{y}" r="5" fill="#ff841d" stroke="#fff" stroke-width="2"/>'
            overlay += f'<circle class="old" cx="{old["x"]}" cy="{old["y"]}" r="7" stroke="#fff" stroke-width="2" fill="none"/>'
            caption = f'建议 ({x}, {y}) · 原点 ({old["x"]}, {old["y"]}) · 建议点深度 {row["depth_m"]:.3f} m'
        img = b64encode(raw).decode("ascii")
        panels.append(f'<section><h2>{label}</h2><svg viewBox="0 0 640 480" xmlns="http://www.w3.org/2000/svg">'
                      f'<image href="data:image/jpeg;base64,{img}" width="640" height="480"/>'
                      f'{overlay}</svg><p>{caption}</p></section>')
    return """<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>02-A 单杯开台 · 原图复核</title><style>
body{background:#10222b;color:#eff8f5;font:16px/1.6 system-ui;margin:4vw}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:2vw}
section{background:#193441;border-radius:12px;padding:14px}h2{font-size:18px}svg{width:100%}
p{color:#c6dbdf}#original:not(:checked)~main .old{display:none}b{color:#ff9945}
</style><h1>02-A 单杯开台 · 同帧对照</h1>
<p>绿框为识别区域，<b>橙点为本次离线建议</b>。仅供查看，未用新点执行或验证可达性。</p>
<input type="checkbox" checked id="original"><label for="original">显示原操作选点（白圈）</label>
<main>""" + "".join(panels) + "</main></html>"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--window", required=True, type=Path)
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--html", type=Path, help="New local comparison file outside the original window")
    opts = parser.parse_args()
    result = review(opts.window, opts.sample.read_bytes())
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    if opts.html:
        _require(opts.html.suffix == ".html" and not opts.html.resolve().is_relative_to(opts.window.resolve()),
                 "use_separate_html_output")
        page = comparison_html(opts.window, result)
        with opts.html.open("x", encoding="utf-8") as stream:
            stream.write(page)


if __name__ == "__main__":
    main()
