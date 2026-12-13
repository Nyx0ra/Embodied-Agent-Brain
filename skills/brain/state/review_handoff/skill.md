---
{
  "id": "state.brain.review_handoff",
  "version": "1.4",
  "description": "只读审阅宿主登记的固定起点跨末端适配或导航交接快照；宿主全量扫描同任务日志并按显式快照代次校验当前放行时效，绝不接受调用方自报容差或筛选证据。",
  "tool": {
    "domain": "state",
    "provider": "brain.scene_memory",
    "execution_mode": "sync",
    "timeout": 15.0,
    "required_resources": [],
    "entrypoint": "scene_memory.brain_skills:create_review_handoff_tool",
    "input_schema": {
      "type": "object",
      "required": ["mode"],
      "properties": {
        "mode": {"type": "string", "enum": ["fixed_start_adapter", "navigation_handoff"]},
        "adapter_spec_id": {"type": "string", "minLength": 1},
        "profile_id": {"type": "string", "minLength": 1},
        "navigation_call_id": {"type": "string", "minLength": 1},
        "navigation_goal_id": {"type": "string", "minLength": 1},
        "snapshot_id": {"type": "string", "minLength": 1},
        "purpose": {"type": "string", "enum": ["current_release", "historical_audit"]}
      },
      "additionalProperties": false
    },
    "output_schema": {
      "type": "object",
      "required": ["mode", "purpose", "current_release_eligible", "status", "reason"],
      "properties": {
        "mode": {"type": "string"},
        "purpose": {"type": "string", "enum": ["current_release", "historical_audit"]},
        "current_release_eligible": {"type": "boolean"},
        "status": {"type": "string", "enum": ["supported", "not_met", "unknown"]},
        "reason": {"type": "string"},
        "assistance": {"type": "string"},
        "position_error_m": {"type": ["number", "null"]},
        "yaw_error_rad": {"type": ["number", "null"]},
        "source_refs": {"type": "array", "items": {"type": "string"}},
        "scanned_evidence_record_ids": {"type": "array", "items": {"type": "string"}}
      }
    }
  }
}
---
# 审阅固定起点跨末端适配与导航交接条件（宿主显式代次与全量取证版）

## 能力与适用条件
- `mode="fixed_start_adapter"`：按宿主预先登记的 `adapter_spec_id` 读取跨末端布局要求，并全量扫描本任务不可变 Memory 中的同配置实测记录（仅采信非 Planning 的 `system` / `retrospective_review` 来源）。
- `mode="navigation_handoff"`：按宿主预先登记的 `profile_id` 读取站位容差与末端要求，并由宿主全量扫描同任务不可变 Memory；默认 `purpose="current_release"` 按宿主显式声明的当前有效快照 ID 或递增代次（`handoff_snapshot.generation`）校验放行资格，不以证据到达时间推断快照新旧。

## 信任边界与失败处理
- 当前放行由宿主的 `active_snapshot_provider(session, navigation_call_id)` 返回当前快照 ID，或由宿主写入 `Domain.STATE` 的 `handoff_snapshot` 记录。记录的 `payload.handoff_snapshot` 含正整数 `generation` 和完整 `scope`，其中任务、导航调用、导航目标、配置与快照 ID 须与交接证据对应。两种来源同时存在时须一致。
- 即使只有一份完整观测，缺少当前快照确认或同一快照 ID 对应不同交接范围时，当前放行返回 `unknown` 和 `current_release_eligible=false`。旧快照的迟到证据仍可用于历史审阅。
- 默认 `purpose="current_release"` 下，后续执行、重叠执行、新快照代次或人工介入均使旧放行失效（`status="not_met"`、`current_release_eligible=false`）。
- 在所有支持模式（`fixed_start_adapter` 与 `navigation_handoff`）下，传入 `purpose="historical_audit"` 均恒定返回 `current_release_eligible=false`。
