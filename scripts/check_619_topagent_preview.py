"""Compare the 619 shelf previews as archived data only. Never run either request."""
from argparse import ArgumentParser
import json
from pathlib import Path

from scene_memory.topagent_preview import compare_previews


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/topagent"))
    parser.add_argument("--legacy-report", type=Path, help="Original Agent_v1_Task05.html for full HTTP event")
    args = parser.parse_args()
    legacy = None
    if args.legacy_report:
        text = args.legacy_report.read_text(encoding="utf-8-sig")
        legacy, _ = json.JSONDecoder().raw_decode(text.split("const DATA=", 1)[1])
    data = {name: json.loads((args.folder / f"{name}.json").read_bytes())
            for name in ("host", "g1vla", "field", "skills")}
    report = compare_previews(**data, legacy=legacy)
    output = args.folder / "preview.json"
    output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                      encoding="utf-8")
    print(report["legacy"]["checked"], "vs", report["g1vla"]["checked"],
          "same selection, different transports, no dispatch", output)


if __name__ == "__main__":
    main()
