"""Run 04 on the original trial videos without reading annotations or predictions."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_memory.cup_memory_trial import COLORS, UNKNOWN, remember, choose
from scene_memory.cup_rgb_trial import observe, consensus
from scene_memory.tabletop_semantics import TabletopDetector, MODEL_SHA
from scripts.review_619_memory_trial import fingerprint, inspect_video, read, run_tool, save, snapshot


def window(clip, phase, folder, detector, out):
    raw = run_tool(folder, "ffprobe", ["-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", clip["path"]])
    times = [float(f["best_effort_timestamp_time"]) for f in json.loads(raw)["frames"]]
    center = clip[phase]["pts_s"]
    samples = []
    thumbnails = []
    for offset in (-1., -.5, 0., .5, 1.):
        index = min(range(len(times)), key=lambda i: abs(times[i] - center - offset))
        image = snapshot(dict(clip, sample={"index": index}), "sample", folder)
        with Image.open(BytesIO(image)) as frame:
            thumbnails.append(np.asarray(frame.resize((160, 90))))
        name = f"{index:06d}"
        obs = observe(detector, image, raw_dir=out/name)
        (out/name/"frame.png").write_bytes(image)
        save(out/name/"review.json", obs)
        samples.append(dict(index=index, pts_s=times[index], view=obs["view"], reason=obs["reason"],
                            image_sha256=obs["pair"]["image_sha256"], pair_status=obs["pair"]["status"]))
    return dict(samples=samples, view=consensus(samples, thumbnails))


def probe_host(plan, row, phase):
    """Feed a single original-table observation, never a claim about a second table."""
    from sgtp.v6.long_task.host import TaskRun
    from scene_memory.v6_joint import EvidenceTaskRun

    if plan.get("execution_authorized") is not False or plan["contract"].get("search") != "borrowed_cup":
        raise ValueError("expected offline 04 plan")
    window_data = row[phase]
    view = window_data["view"]
    # Cite a frame that independently returned this reading. The window
    # rejects motion/conflicts; it never fills in a field missing in this frame.
    if view == UNKNOWN:
        return {"status": "no_complete_view"}
    sample = next(s for s in reversed(window_data["samples"]) if s["view"] == view)
    facts = {"home_cups": [COLORS[c] for c in view if c != "0"]}
    results = {}
    for name, cls in (("native", TaskRun), ("guarded", EvidenceTaskRun)):
        run = cls(plan, plan["task_id"])
        req = run.next()
        if req["kind"] != "observe" or "home_cups" not in req["fields"]:
            raise ValueError("expected initial cup query")
        reply = {k: req[k] for k in ("task_id", "subgoal_id", "call_id", "scene_version", "after_call")}
        reply.update(session=row["video_sha256"], frame_id=sample["image_sha256"],
                     frame_seq=sample["index"], usable=True, facts=facts)
        try:
            run.accept(reply)
        except ValueError as exc:
            if cls is not EvidenceTaskRun or str(exc) != "synthetic observations only":
                raise
            results[name] = dict(status="refused", reason=str(exc), pending=run.state["pending"])
            continue
        pending = run.next()
        restored = cls.resume(plan, json.loads(json.dumps(run.snapshot())))
        resumed = restored.next()
        if (restored.state["pending"] != run.state["pending"] or resumed != run.next()
                or restored.state["memory"] != run.state["memory"]):
            raise ValueError("request or roles changed on resume")
        results[name] = dict(status="resumed", memory=restored.state["memory"], next=pending, resumed=resumed)
    return dict(frame=sample, facts=facts, **results)


def replay(sources, model, folder, out, v6_plan=None):
    # The only input from the assisted trial is its two pinned video references.
    clips = read(sources)["clips"]
    if len(clips) != 2 or len({c["sha256"] for c in clips}) != 2:
        raise ValueError("need two distinct recordings")
    for c in clips:
        if inspect_video(Path(c["path"]), folder) != c:
            raise ValueError("video or timestamp selection changed")
    detector = TabletopDetector(model)
    out.mkdir(parents=True, exist_ok=False)
    rows = {}
    for label, clip in zip("AB", clips):
        first = window(clip, "start", folder, detector, out/label)
        rows[label] = dict(video_sha256=clip["sha256"], departure=first, memory=remember(first["view"]))
    save(out/"departures.json", rows)
    rows = read(out/"departures.json")
    for label, clip in zip("AB", clips):
        final = window(clip, "end", folder, detector, out/label)
        if fingerprint(Path(clip["path"])) != clip["sha256"]:
            raise ValueError("video changed during review")
        row = rows[label]
        row.update(final=final, choice=choose(row["memory"], final["view"]),
                   without_memory=choose(None, final["view"]))
        print(label, row["departure"]["view"], final["view"], row["choice"])
    save(out/"observations.json", dict(scope="offline_fixed_04_phone_rgb", model_sha256=MODEL_SHA,
         source_sha256=fingerprint(sources), trials=rows, facts={}, execution_authorized=False,
         physical_result_verified=False))
    if v6_plan:
        from scripts.replay_619_v6_host import checkout
        checkout()
        plan = read(v6_plan)
        # Independent runs. A later home view cannot answer a pending long-table query.
        save(out/"host.json", dict(plan_sha256=fingerprint(v6_plan), execution_authorized=False,
             trials={label: dict(departure=probe_host(plan, row, "departure"),
                                 final_only=probe_host(plan, row, "final")) for label, row in rows.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ffmpeg-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--v6-plan", type=Path, help="Optional public offline 04 plan")
    args = parser.parse_args()
    replay(args.sources, args.model, args.ffmpeg_dir, args.out, args.v6_plan)
