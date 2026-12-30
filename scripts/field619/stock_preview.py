"""An explicitly authorized local preview on the original G1 Web service.

The original operator service and bridge must already be running. This
diagnostic does not start either, execute a skill, or close an open window.
"""
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from scene_memory import fixed_trial as fx
from scene_memory.fixed_bridge import stock_preview_pane
from scene_memory.fixed_transfer import _deadline
from scene_memory.stock_web import StockWeb
from scene_memory.v6_log import _require
from . import fixed_run
from .fixed_service import reviewed_files
from .fixed_window import inspect_latest


class PreviewHTTP:
    """Fixed loopback destination. No forwarding, redirects, retries or execute route."""
    in_memory = False

    def __init__(self, trial):
        self.trial = trial
        self.started = self.returned = None

    def request(self, method, path, headers, body):
        preview = path == "/skills/preview"
        _require((method, path) in (("GET", "/"), ("POST", "/status"), ("POST", "/skills/preview"),
                                    ("POST", "/stop")), "stock_preview_route_denied")
        _require(set(headers) <= {"x-g1", "content-type"}, "stock_preview_header_denied")
        if preview:
            _require(self.started is None, "stock_preview_consumed")
        conn = HTTPConnection("127.0.0.1", 18766, timeout=.85)
        try:
            conn.connect()
            conn.auto_open = False
            if preview:
                conn.sock.settimeout(30)
                self.started = fx.monotonic()
                _deadline(self.trial.views[-1], self.trial.pending[0], self.started, fx.time_ns())
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read(4_194_305)
            if preview:
                self.returned = fx.monotonic()
            _require(len(raw) <= 4_194_304, "stock_preview_oversize")
            return response.status, dict(response.getheaders()), raw
        finally:
            conn.close()


def _show(plan):
    from .fixed_viewer import review
    review(plan.jpeg, title="619 | 原版抓取预览 | 无执行功能",
           notice=f"右手 · {plan.kind} · 帧 {plan.frame} · 橙点为抓点。仅核对路径，不执行。",
           options=[("close", "关闭预览")], cancel=False)


def _once(run, operator_record):
    trial = run.adapter.trial
    _require(trial.require_wire and not getattr(trial, "managed", None)
             and run.stage == "external" and trial.stage == "view1", "stock_preview_new_diagnostic_only")
    port = PreviewHTTP(trial)
    web = StockWeb(run.adapter, port)
    try:
        web.prepare_preview()
        ref = "selection-" + uuid4().hex
        trial.camera.web_preview = True
        inv = run.select(action="grasp", operator_record=operator_record, review_ref=ref)
        inv.check_registration()
        _require(trial.pending[0]["window"].get("stock_preview_only") is True,
                 "stock_preview_standby_unconfirmed")
        plan = web.preview(ref)
        elapsed = (port.returned - trial.views[-1]["capture"]["dexhand"]["stamp"]) * 1000
        record = dict(status="preview_only", parent=trial.parent, call_id=plan.call_id,
                      invocation_ref=inv.call["invocation_ref"], frame=plan.frame, kind=plan.kind,
                      target_mm=plan.target_mm, preview_sha256=sha256(plan.jpeg).hexdigest(),
                      preview_ms=round((port.returned - port.started) * 1000, 3),
                      frame_age_at_preview_return_ms=round(elapsed, 3), execution_authorized=False,
                      action_sent=False, retry_allowed=False, physical_result_verified=False)
        with (trial.folder / "web-preview.jpg").open("xb") as file:
            file.write(plan.jpeg)
        fx._save(trial.folder, "web-preview.json", record)
        run.pause("stock_web_preview_only")
        _show(plan)
        return record
    except BaseException as exc:
        reason = (str(exc) if type(exc) is ValueError and str(exc).isascii() and str(exc).isidentifier()
                  else type(exc).__name__)
        if run.stage == "external":
            run.pause(reason)
        fx._save(trial.folder, "web-preview-failure.json", dict(
            status="hold", reason=reason, preview_start_s=port.started, response_s=port.returned,
            action_sent=False, retry_allowed=False, physical_result_verified=False))
        raise


def main(release, manifest):
    base = Path.home() / "agent/station"
    _require(release.parent == base and manifest["working_tree_changes"] is False
             and sys.platform == "linux" and os.geteuid() > 0 and os.environ.get("DISPLAY")
             and sys.stdin.isatty() and sys.stdout.isatty() and os.tcgetpgrp(0) == os.getpgrp(),
             "stock_preview_console_required")
    os.umask(0o077)
    prior = inspect_latest(base / "operator-windows")
    _require(prior["status"] == "closed" and not prior.get("original", {}).get("query"),
             "stock_preview_prior_unresolved")
    assets = {}
    reviewed_files(Path.home() / "robot", display_audit=assets)
    _require(assets and all(v["observed_sha256"] == v["reviewed_sha256"] for v in assets.values()),
             "stock_preview_assets_changed")
    print("仅在另获许可、原版操作台和待机桥已就绪时使用。会读设备、留存图像、运行本机模型。"
          "预览会替换旧选择并清除网页停止标志。请确认无停止待处理、独占操作、空手站稳、"
          "右侧只有轻质空碗。不会执行、启退桥或交还。")
    op = fixed_run.fixed_probe._assertion(input("确认后输入本人代号 right bowl，其他输入取消 > "))
    _require((op["hand"], op["noun"]) == ("right", "bowl"), "stock_preview_scope")
    with stock_preview_pane():
        run, record = fixed_run._console_trial(base / ("web-preview-" + uuid4().hex), op, web_preview=True)
        if record is None:
            return 2
        print(json.dumps(_once(run, record), ensure_ascii=False))
    return 0
