"""Review six unlabelled 619 pairs from pinned RGB reports without model inference."""
import argparse
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from core.structured_output import strict_json
from scene_memory.view_association import review_pair
from scripts.check_619_bowl_geometry import BASE, REPORTS, ROOT, SCENE, _read_report, digest, require
from scripts.check_619_m3_intake import ARCHIVE, SHA256
from scripts.check_619_second_test import ARCHIVE_ROOT, ARCHIVE_SHA, OBSERVE, PICK, field_history, read_field_archive
from scripts.replay_619_bowl_vision import REFERENCE_ARCHIVE
from scripts.replay_tabletop_semantics import _image, _review_attempts


def _first_test():
    """Trace the first pick separately. Neither endpoint has a cached semantic result."""
    archive = ROOT / "artifacts/2026-11-23_619抓碗离线回放/received/619_unitree_bowl_first_test_20261123.zip"
    raw = archive.read_bytes()
    require(digest(raw) == REFERENCE_ARCHIVE, "unexpected first archive")
    with ZipFile(BytesIO(raw)) as z:
        session = strict_json(z.read("agent/session.json"))
        folder = "01_bowl-wtsx4rh4/"
        call = strict_json(z.read(folder + "result.json"))
        require((call["session_id"], call["task_id"]) == (session["id"], session["task_id"]), "wrong pick")
        known = {row["image_sha256"] for row in _read_report("household")}
        frames = []
        for alias, role in (("image_2", "before"), ("image_3", "after")):
            ref = session["image_references"][alias]
            item = session["images"][ref["resource_id"]]
            member = folder + call[role]
            sha = digest(z.read(member))
            require(item["call_id"] == call["call_id"] and item["record_id"] == ref["record_id"]
                    and item["uri"] == "blob:" + sha and sha not in known, "first pick inputs changed")
            frames.append(dict(alias=alias, member=member, journal=item, semantic_result=None))
    return dict(archive=archive.name, zip_sha256=REFERENCE_ARCHIVE, session_id=session["id"],
                frames=frames, truth=None, excluded="no_cached_semantic_results")


def _occlusion_control():
    """Independent third-person clip, never join to a robot session or score as cross-view truth."""
    raw = (ROOT / "unpacked/ppt/media/image81.gif").read_bytes()
    report = _read_report("household")
    controls = []
    for slot, index in ((4, 0), (5, 45), (20, 65), (6, 89)):
        row = report[slot - 1]
        data, _, _ = _image(raw, index)
        require(digest(raw) == row["source_sha256"] and row["gif_frame"] == index
                and digest(data) == row["image_sha256"] == row["results"]["bowl"]["image_sha256"]
                and data == (BASE / "household" / row["image"]).read_bytes(), "GIF provenance mismatch")
        controls.append(dict(index=index, slot=slot, result=row["results"]["bowl"]))
    review = review_pair(controls[1]["result"], controls[3]["result"])
    # Frame-local visual annotation added after the review. Never a tracker input.
    for frame in controls[:2]:
        frame["within_frame_only"] = "two_distinct_visible_bowls"
    return dict(source="image81.gif", source_sha256=digest(raw), frames=controls,
                review_45_to_89=review, truth=None, excluded="unlinked_demo_camera")


def _frame(group, row, label, original, **origin):
    cached = BASE / group / row["image"]
    result = row["results"][label]
    require(row["gif_frame"] is None and original == cached.read_bytes()
            and digest(original) == row["source_sha256"] == row["image_sha256"] == result["image_sha256"]
            and result["target_label"] == label, "RGB input differs from pinned report")
    require(strict_json(cached.with_name("result.json").read_bytes()) == row, "cached detection differs")
    for path, expected in row["raw_sha256"].items():
        require(digest((BASE / group / path).read_bytes()) == expected, "cached tensor differs")
    return dict(source=row["source"], cached_image=row["image"], source_sha256=row["source_sha256"],
                raw_sha256=row["raw_sha256"], result=result, **origin)


def _pair(kind, first, second, **source):
    # The association rule receives only detector outputs, never capture metadata or labels.
    return dict(kind=kind, first=first, second=second, truth=None, calibration_verified=False,
                exposure_sync_verified=False, review=review_pair(first["result"], second["result"]), **source)


def _household():
    intake = ROOT / "artifacts/2026-11-23_619抓碗离线回放/intake.json"
    archive = Path(strict_json(intake.read_bytes())["source"]).with_name(ARCHIVE_ROOT.rstrip("/") + ".zip")
    files = read_field_archive(archive)
    session, _, images, _ = field_history(files)
    report = _read_report("household")
    frames = {}
    for row in report:
        if row["source"].startswith("archive/"):
            alias = Path(row["source"]).stem
            image = images[alias]
            frames[alias] = _frame("household", row, "bowl", files[image["member"]], alias=alias,
                                   journal=image, exposure_time_s=None)

    attempts = _review_attempts(archive, report)
    expected = [("image_2", "image_4"), ("image_5", "image_7")]
    for attempt, (a, b) in zip(attempts, expected, strict=True):
        before, terminal = images[a], images[b]
        require((attempt["before"], attempt["terminal"]) == (a, b)
                and before["source"] == PICK and terminal["source"] == OBSERVE
                and before["call_id"] == attempt["call_id"] != terminal["call_id"]
                and before["recorded_at"] < terminal["recorded_at"]
                and before["metadata"]["camera"] == terminal["metadata"]["camera"] == "head",
                "unexpected attempt or terminal observe")
        yield _pair("same_camera_time", frames[a], frames[b], archive=archive.name, zip_sha256=ARCHIVE_SHA,
                    session_id=session["id"], task_id=session["task_id"], attempt=attempt,
                    camera_pose=None, report_sha256=REPORTS["household"])


def _m3():
    raw = ARCHIVE.read_bytes()
    require(digest(raw) == SHA256, "wrong M3 archive")
    report = _read_report("m3")
    unique = [i for i, row in enumerate(report) if row["results"]["bottle"]["status"] == "unique"]
    require(unique == [20, 27, 75] and all(report[i]["results"]["bottle"]["status"] == "ambiguous"
                                         for i in (22, 50)), "unexpected M3 selection")
    frames = {}
    with ZipFile(BytesIO(raw)) as package:
        def member(name):
            key = SCENE + "/" + name
            data = package.read(key)
            require(data == (ARCHIVE.parent / key).read_bytes(), "M3 extracted member differs: " + key)
            return data

        manifest = strict_json(member("manifest.json"))
        files = manifest["files"]
        pose = np.loadtxt(BytesIO(member(files["poses"]))).reshape(len(report), 4, 4)
        text = member(files["poses_tum"]).decode("utf8").splitlines()
        tum = np.loadtxt(text)
        alignment = manifest["alignment"]
        require(alignment["pose_direction"] == "camera_to_world" and alignment["translation_unit"] == "metre"
                and alignment["world_frame"] == "map" and "SLAM odom" in text[0], "M3 frame convention changed")
        for i in [*unique, 22, 50]:
            record = manifest["frames"][i]
            path = files["rgb"] % i
            require(record["index"] == i and record["record_id"] == f"2026-12-11_193153/{i:06d}"
                    and report[i]["source"] == "M3/" + Path(path).name
                    and abs(record["stamp_color_s"] - tum[i, 0]) <= 1e-6, "M3 image or timestamp mismatch")
            reference = np.eye(4)
            reference[:3, 3] = tum[i, 1:4]
            reference[:3, :3] = Rotation.from_quat(tum[i, 4:]).as_matrix()
            require(np.allclose(pose[i], reference, rtol=0, atol=4e-6), "published pose mismatch")
            frames[i] = _frame("m3", report[i], "bottle", member(path), member=SCENE + "/" + path,
                               record=record, published_c2w=pose[i].tolist())

    for i, j in [*combinations(unique, 2), (22, 50)]:
        a, b = frames[i]["record"], frames[j]["record"]
        require(a["group"] != b["group"] and a["stamp_color_s"] < b["stamp_color_s"], "wrong station order")
        delta = Rotation.from_matrix(pose[i, :3, :3].T @ pose[j, :3, :3])
        yield _pair("cross_station_unique" if i in unique else "cross_station_ambiguous", frames[i], frames[j],
                    archive=ARCHIVE.name, zip_sha256=SHA256, report_sha256=REPORTS["m3"],
                    alignment=alignment, tum_header=text[0], world_frame_conflict=True,
                    delta_color_s=b["stamp_color_s"] - a["stamp_color_s"],
                    published_translation_m=float(np.linalg.norm(pose[j, :3, 3] - pose[i, :3, 3])),
                    published_rotation_rad=float(delta.magnitude()))


def collect_pairs():
    return [*_household(), *_m3()]


def summarize_pairs(rows):
    """Score identity only on labelled one-to-one pairs. Null means no denominator."""
    labelled = [row for row in rows if row["truth"] is not None]
    if any(r["truth"] not in ("same", "different") or r["review"]["candidate_counts"] != [1, 1]
           for r in labelled):
        raise ValueError("identity scoring requires a labelled pair of candidates")
    same = [r for r in labelled if r["truth"] == "same"]
    different = [r for r in labelled if r["truth"] == "different"]
    counts = dict(pairs=len(rows), labelled_pairs=len(labelled), same_pairs=len(same), different_pairs=len(different))
    for method, field in (("single_frame", "single_frame_candidates"), ("pair_review", "grouped_candidates")):
        def merged(row):
            return method == "pair_review" and row["review"]["relation"] == "same"

        sizes = [r["review"][field] for r in rows]
        counts[method] = dict(
            candidate_occurrences=None if None in sizes else sum(sizes),
            unknown_pairs=sum(method == "single_frame" or r["review"]["relation"] == "unknown" for r in rows),
            false_merges=sum(merged(r) for r in different) if different else None,
            duplicate_candidates=sum(not merged(r) for r in same) if same else None,
        )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE.parent / "view_association/pairs.json")
    out = parser.parse_args().out
    rows = collect_pairs()
    summary = summarize_pairs(rows)
    distinct = {r[end]["source_sha256"]: r[end]["result"]["candidate_count"]
                for r in rows for end in ("first", "second")}
    summary.update(distinct_frames=len(distinct), candidates_in_distinct_frames=sum(distinct.values()))
    result = dict(rows=rows, summary=summary, excluded_first_test=_first_test(),
                  separate_occlusion_control=_occlusion_control())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(summary)


if __name__ == "__main__":
    main()
