"""Inspect the public V5 text router offline. Never start a console, model or controller."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import subprocess
import sys


V5 = "48426ab96828336ad02ca56121a010f17564fc4c"
CONTROLS = (
    "Navigate to the table (ID 1).",
    "帮我找一个在桌子上的碗",
    "帮我找一个在桌子上的蓝杯",
    "请帮我找回来，用它演示一下倾倒的动作。",
    "请帮我找回来，用它演示一下往碗里倒水的动作。",
)


def block_network(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise RuntimeError("This diagnostic is offline")


def read_instructions(path):
    # Read only the five literal instructions. Do not evaluate the page or pass its example steps.
    source = path.read_text(encoding="utf-8").split("const tasks = [", 1)[1].split("const combined=", 1)[0]
    literals = re.findall(r'^\s*say:\s*("(?:[^"\\]|\\.)*")\s*,', source, re.M)
    if len(literals) != 5:
        raise ValueError("expected five task instructions")
    return [json.loads(x) for x in literals]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="Optional local five-task discussion page")
    options = parser.parse_args()
    sys.addaudithook(block_network)
    from embodied_pipeline.ui import field_backend as files, v5_task_route as route

    root = Path(route.__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if revision != V5 or subprocess.check_output(["git", "-C", root, "status", "--porcelain"]):
        raise RuntimeError(f"Expected clean public V5 checkout at {V5}")
    scene = files.load_scene(files.SAMPLE_SCENE)

    def classify(text):
        try:
            result = route.classify(text, scene)
        except route.RouteRefused as exc:
            return {"route": type(exc).__name__, "reason": str(exc)}
        return {"route": result["route"], "target": result.get("target")}

    instructions = read_instructions(options.html) if options.html else []
    print(json.dumps({
        "scope": "public V5 classify only, synthetic scene, no execution",
        "revision": revision,
        "controls": [dict(text=text, **classify(text)) for text in CONTROLS],
        "tasks": {f"{n:02}": classify(text) for n, text in enumerate(instructions, 1)},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
