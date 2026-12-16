"""Regression checks for the offline reader, not capture or demo results."""
import pytest

from scene_memory.cup_memory_trial import choose, remember, score
from scripts import review_619_memory_trial as cli


def test_same_slots_reversed_input_order_and_separate_truth():
    rows = [dict(view="WB", choice=choose(remember(start), "WB"),
                 without_memory=choose(None, "WB")) for start in ("0B", "W0")]
    assert [r["choice"]["selected"] for r in rows] == ["left", "right"]
    assert score(rows, ["WL", "BR"], "yes", ["yes", "yes"])[0] == "supported"
    assert score(rows, ["BR", "WL"], "yes", ["yes", "yes"])[0] == "failed"
    assert score(rows, ["WL", "BR"], "yes", ["?", "yes"])[0] == "inconclusive"
    assert score(rows, ["WL", "BR"], "no", ["yes", "yes"])[0] == "inconclusive"


def test_partial_duplicate_and_displaced():
    for reading in ("?", "00", "BW", "WW", "W?", "C0"):
        assert remember(reading) is None
    for reading in ("?", "00", "BW", "WW", "W0"):
        assert choose(remember("W0"), reading) is None
    assert choose(None, "WB") is None


def test_reader_freezes_before_return_and_checks_integrity(tmp_path, monkeypatch):
    out = tmp_path / "batch"
    videos = [tmp_path / name for name in ("first.mov", "second.mp4")]
    for i, path in enumerate(videos):
        path.write_bytes(bytes([i]))
    def fake_tool(folder, name, args):
        if name == "ffprobe":
            return cli.json.dumps(dict(frames=[dict(best_effort_timestamp_time=i/2)
                                               for i in range(17)])).encode()
        start = not (out / "memory.json").exists()
        assert args[args.index("-vf")+1].endswith(",3)" if start else ",13)")
        return b"\x89PNG\r\n\x1a\n" + str(args).encode()

    monkeypatch.setattr(cli, "run_tool", fake_tool)
    params = ["--out", str(out)]
    cli.main(params + ["prepare", *map(str, videos)])
    assert not (out / "end-A.png").exists()
    cli.main(params + ["remember", "0W", "B0"])
    with pytest.raises(SystemExit):
        cli.main(params + ["remember", "B0", "0W"])
    cli.main(params + ["choose", "BW", "BW"])
    (out / "memory.json").write_text("{}")
    with pytest.raises(SystemExit):
        cli.main(params + ["score", "--returned", "BL", "WR",
                           "--continuity", "yes", "yes", "--same-layout", "yes"])
    assert not (out / "result.json").exists()
