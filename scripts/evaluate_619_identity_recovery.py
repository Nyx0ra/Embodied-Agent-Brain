"""CPU-only replay of pinned detections. No detector, host or robot calls."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

from scene_memory.bowl_appearance import _chroma, _rgb
from scene_memory.identity_recovery import Reading, Recovery, Reference
from scene_memory.tabletop_semantics import _iou
from scripts.evaluate_619_local_recheck import REPORT, load_profile, score
from scripts.evaluate_619_recognition_history import REVIEW, frozen, save, verified
from scripts.evaluate_619_window_consensus import PREVIOUS, sources

NESTED = "6161c12b619af57e97148515a90329216f7c0a271d8ea9f350020e9c72523069"
ACCEPT = {"map_candidate", "visual_review"}


def replay(ref, half, inputs):
    # Identical input stream and upstream exclusions. The long half-life
    # effectively disables time decay, preserving all other gates.
    reducers = {k: Recovery(ref, h) for k, h in
                (("half", half/2), ("recovery", half), ("double", half*2), ("no_decay", 1e12))}
    transient = Recovery(ref, half)
    rows = []
    votes = consecutive = 0
    for data in inputs:
        item = Reading(ref, data["time"], data["digest"], data["cue"],
                       tuple(data.get("box", ())), frozenset(data.get("points", ())))
        decisions = {k: m.step(item) for k, m in reducers.items()}
        control = Reading(ref, item.stamp, item.digest, "ambiguous") if item.cue == "lookalike" else item
        decisions["transient"] = transient.step(control)
        match = item.cue == "match"
        votes += int(match)
        consecutive = consecutive + 1 if match else 0
        anchor_ok = match and (not ref.anchors or len(ref.anchors & item.points) >= 3)
        accept = dict(instant=match, anchor_only=anchor_ok, ever=match and votes >= 2,
                      consecutive=consecutive >= 2,
                      **{k: v["state"] in ACCEPT for k, v in decisions.items()})
        # Read the evaluation marks only after all methods have decided.
        outcomes = {k: data["grade"] if active else "abstain" for k, active in accept.items()}
        if "raw" in data:
            outcomes["raw"] = data["raw"]
        rows.append(dict(**data, decisions=decisions, outcomes=outcomes))
    counts = {k: Counter(r["outcomes"][k] for r in rows) for k in rows[0]["outcomes"]}
    return dict(stream=ref.stream, unit=ref.unit, template=ref.template, anchors=sorted(ref.anchors),
                half_life=half, rows=rows, counts=counts)


def colour_observation(rgb, direction, methods):
    proposals = []
    for name in ("peak2", "full", "single"):
        result = methods[name]
        if result["status"] != "candidate":
            continue
        boxes = result["boxes"]
        ratios = []
        for x, y, r, b in boxes:
            hue, strength = _chroma(rgb[y:b, x:r])
            cosine = hue @ direction
            ratios.append((float(np.mean((cosine >= .87) & (strength >= 30))),
                           float(np.mean((cosine <= -.5) & (strength >= 12)))))
        if len(ratios) != 2:
            raise ValueError("expected mirrored pair")
        pink, opposite = map(min, zip(*ratios))
        proposals.append(dict(source=name, boxes=boxes, pink=pink, opposite=opposite))
    hits = [p for p in proposals if p["pink"] >= .25]
    if hits:
        # Mirror and overlapping windows are never additional observations.
        if any(_iou(a["boxes"][0], b["boxes"][0]) < .5 for a in hits for b in hits):
            return proposals, "lookalike", []
        best = max(hits, key=lambda p: p["pink"])
        return proposals, "match", best["boxes"]
    conflict = proposals and all(p["pink"] < .05 and p["opposite"] >= .25 for p in proposals)
    return proposals, "conflict" if conflict else "missing", []


def bowls(root):
    profile = load_profile(root)
    direction, _ = _chroma(np.asarray(profile.color_rgb))
    report = frozen(root/"2026-12-13_619_liu/review/report.json", REVIEW)
    base = Fraction(report["time_base"])
    groups = defaultdict(list)
    for group, row, image in sources(root):
        idx = row["index"]
        t = idx/600 if group == "retry" else float(base*report["pts_by_index"][idx])
        props, cue, boxes = colour_observation(_rgb(image), direction, row["methods"])

        def grade(pair):
            if not pair:
                return "abstain"
            return score(dict(boxes=pair, status="candidate"), row["reference"])["outcome"]

        data = dict(frame=idx, time=t, digest=row["image"], cue=cue, proposals=props,
                    grade=grade(boxes), raw=grade(props[0]["boxes"] if props else []))
        if boxes:
            data["box"] = boxes[0]
        groups[group].append(data)
    return {g: replay(Reference("pink-bowl", g, profile.profile_id, "seconds"), 1., rows)
            for g, rows in groups.items()}


def chairs(root):
    rows = frozen(root/"2026-12-13_619_nested_history/final.json", NESTED)["observations"]
    groups = {}
    for start, end in ((43, 52), (437, 475)):
        name = f"D3-{start}"
        ref = None
        inputs = []
        for row in rows:
            n = row["frame"]
            if not start <= n <= end:
                continue
            pair = row["selected"]["kind"]
            data = dict(frame=n, time=n, digest=row["digest"], cue="missing",
                        grade=row["scores"].get("kind", "ungraded"),
                        raw=row["scores"].get("iou_only", "ungraded"))
            if pair:
                a, b = [row["sides"][side][index] for side, index in pair]
                ids = frozenset(a["ids"]) & frozenset(b["ids"])
                if ref is None:
                    ref = Reference("chair", name, row["digest"], "frames", ids)
                data.update(cue="match", box=a["box"], points=sorted(ids))
            inputs.append(data)
        # No template before the first upstream nomination. Preserve the
        # abstentions for coverage, without feeding any future seed backwards.
        seed = next(i for i, d in enumerate(inputs) if d["cue"] == "match")
        result = replay(ref, 8, inputs[seed:])
        result["before_seed"] = inputs[:seed]
        result["marked_counts"] = {k: Counter(r["outcomes"][k] for r in result["rows"]
                                               if r["grade"] != "ungraded") for k in result["counts"]}
        for data in inputs[:seed]:
            for k, counts in result["counts"].items():
                value = data["raw"] if k == "raw" else "abstain"
                counts[value] += 1
                if data["grade"] != "ungraded":
                    result["marked_counts"][k][value] += 1
        groups[name] = result
        if start == 437:
            # Intervene on the proposals only. Reuse the previously reviewed
            # rear negatives as the sole surviving same-class boxes. No depth
            # label, frame number rule or paired front box enters the reducer.
            trial = []
            for data in inputs[seed:]:
                n = data["frame"]
                key = {470: (1, 2), 471: (0, 3), 472: (0, 3), 473: (0, 3), 474: (0, 1)}.get(n)
                if key:
                    row = next(r for r in rows if r["frame"] == n)
                    rear = row["sides"][key[0]][key[1]]
                    if tuple(row["labels"]["other"]["b"]) != key:
                        raise ValueError("negative control drift")
                    data = dict(frame=n, time=n, digest=data["digest"], cue="match", box=rear["box"],
                                points=rear["ids"], grade="rear", source=key)
                else:
                    data = {k: v for k, v in data.items() if k != "raw"}
                trial.append(data)
            groups["rear_only"] = replay(ref, 8, trial)
    return groups


def teal(root):
    path = root/"2026-12-12_619_v5/semantic_vision/household"
    rows = frozen(path/"report.json", REPORT)["frames"]
    inputs = []
    for slot, n in ((4, 0), (19, 20), (5, 45), (20, 65), (6, 89)):
        row = rows[slot-1]
        result = row["results"]["bowl"]
        verified(path/row["image"], row["image_sha256"])
        if (row["source_sha256"] != rows[3]["source_sha256"] or row["gif_frame"] != n
                or row["image_sha256"] != result["image_sha256"]):
            raise ValueError("household source drift")
        cue = {"multiple_candidates": "lookalike", "weak_only": "missing",
               "conflicting_category": "conflict"}[result["reason"]]
        inputs.append(dict(frame=n, time=n, digest=row["image_sha256"], cue=cue,
                           reason=result["reason"], grade="ungraded",
                           boxes=[c["bbox_xyxy"] for c in result["candidates"]]))
    ref = Reference("one-bowl", "image81", rows[3]["source_sha256"], "frames")
    groups = {"teal": replay(ref, 8, inputs)}
    # Controlled proposal deletion. Score both possible query roles; they
    # share the same ambiguous appearance, so never pool as independent trials.
    # Image coordinates identify the test strata only. The reducer sees
    # a single surviving candidate and the original warning at frame 0.
    for i, outcome in enumerate(("lower", "upper")):
        trial = [inputs[0]]
        for row in inputs[1:3]:
            trial.append(dict(frame=row["frame"], time=row["time"], digest=row["digest"],
                              cue="match", box=row["boxes"][i], grade=outcome))
        result = replay(ref, 30, trial)
        result["roles"] = {
            role: {method: dict(correct=counts.get(role, 0), wrong=counts.get(other, 0),
                                unknown=counts["abstain"]-1)
                   for method, counts in result["counts"].items()}
            for role, other in (("upper", "lower"), ("lower", "upper"))}
        groups["hide_" + ("upper" if i == 0 else "lower")] = result
    return groups


def controlled():
    """Known latent substitutions, including an observationally identical pair."""
    ref = Reference("bowl", "synthetic", "fixed-colour", "seconds")
    groups = {}
    for case, middle in (("return", "match"), ("clone", "match"), ("jump", "match"),
                         ("different", "conflict"), ("rival", "lookalike")):
        inputs = []
        for n, cue in enumerate(("match", "match", "missing", middle, "match", "match",
                                 "conflict", "match", "match")):
            replacement = case != "return" and 3 <= n <= 5
            # Case jump alternates two visually compatible locations.
            offset = 20 if case == "jump" and n in (3, 5) else 0
            if case == "different" and replacement:
                cue = "conflict"
            row = dict(frame=n, time=n/2, digest=sha256(str((n, cue, offset)).encode()).hexdigest(),
                       cue=cue, grade="other" if replacement else "target")
            if cue == "match":
                row["box"] = [offset, 0, offset+10, 10]
            inputs.append(row)
        groups[case] = replay(ref, 1., inputs)
    return groups


def evaluate(root):
    seats = chairs(root)
    household = teal(root)
    return dict(inputs=dict(nested=NESTED, household=REPORT, detections=PREVIOUS, timestamps=REVIEW),
                natural={**bowls(root), "teal": household.pop("teal"),
                         **{k: v for k, v in seats.items() if k.startswith("D3-")}},
                changed_proposals=dict(**household, rear_only=seats["rear_only"]),
                synthetic=controlled())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = evaluate(Path("artifacts"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    for section in ("natural", "changed_proposals", "synthetic"):
        for key, group in report[section].items():
            counts = group.get("marked_counts", group["counts"])
            print(section, key, dict(counts["instant"]), dict(counts["recovery"]))
