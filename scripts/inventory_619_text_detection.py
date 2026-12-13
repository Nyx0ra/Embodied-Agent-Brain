"""Offline inventory of local detector assets. Never load weights or import model code."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "__pycache__", "site-packages", "node_modules"}
WEIGHTS = (".onnx", ".onnx_data", ".safetensors", ".pt", ".pth", ".h5", ".ckpt", ".bin", ".tflite", ".gguf",
           ".weights", ".engine", ".torchscript", ".pb")
TOKENS = {"tokenizer.json", "vocab.txt", "vocab.json", "merges.txt", "sentencepiece.bpe.model", "tokenizer.model"}


def _raise(error):
    raise error


def _scan(root, fixed, reference):
    result = dict(path=str(root), exists=root.is_dir(), candidates=[], grouped_unverified=Counter(), indexes=[])
    if not result["exists"]:
        return result
    for folder, dirs, names in os.walk(root, onerror=_raise):
        dirs[:] = sorted(set(dirs) - SKIP)
        directory = Path(folder)
        for name in sorted(names):
            if not (name.lower().endswith(WEIGHTS + (".index.json",)) or name in TOKENS or directory.name == "blobs"):
                continue
            file = directory / name
            relative = file.relative_to(root).as_posix()
            if file.is_symlink():
                result["grouped_unverified"]["symlinks"] += 1
                continue
            if name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
                index = json.loads(file.read_bytes())
                shards = set(index["weight_map"].values())
                result["indexes"].append(dict(
                    path=relative, expected=len(shards), missing=sorted(shards - set(names)),
                    configs=sorted(set(names) & {"config.json", "tokenizer_config.json", "preprocessor_config.json"}),
                    tokenizer_files=sorted(TOKENS.intersection(names))))
                continue
            if name.endswith(".pt") and ("FIXTURE_ONLY" in relative or re.search(r"scene\d+_\d+_f.*\.pt$", name)):
                result["grouped_unverified"]["frame_or_fixture_pt"] += 1
                continue
            if name.endswith(".bin") and "model" not in name.lower() and file.stat().st_size < 8_000_000:
                result["grouped_unverified"]["small_other_bin"] += 1
                continue
            item = dict(path=relative, bytes=file.stat().st_size, scope="unverified")
            if file == fixed:
                with file.open("rb") as stream:
                    item.update(sha256=hashlib.file_digest(stream, "sha256").hexdigest(), reference=reference)
                if item["sha256"] == reference["MODEL_SHA"]:
                    item["scope"] = "fixed_vocabulary_rtdetr"
            elif name in TOKENS:
                item["scope"] = "tokenizer_asset"
            elif directory == ROOT / "Go2_Vision_Perception_MaskRCNN/weights" and name.endswith(".h5"):
                item["scope"] = "mask_rcnn_by_location_only"
            elif name == "model.safetensors" and root.name == "embedding" and directory == root and "config.json" in names:
                config = json.loads((directory / "config.json").read_bytes())
                item.update(architectures=config.get("architectures"), source=config.get("_name_or_path"))
                if item["architectures"] == ["BertModel"]:
                    item["scope"] = "text_encoder_by_config"
            result["candidates"].append(item)
    return result
