---
{
  "id": "verification.brain.summarize_attempt",
  "version": "1.4",
  "description": "仅按任务类型与执行调用 ID 由宿主确定性解析唯一绑定配置并全量扫描不可变观测日志，汇总放碗或桌到地搬箱整包物理结果（禁止选配置、自报或漏传反证）。",
  "tool": {
    "domain": "verification",
    "provider": "brain.scene_memory",
    "execution_mode": "sync",
    "timeout": 15.0,
    "required_resources": [],
    "entrypoint": "scene_memory.brain_skills:create_summarize_attempt_tool",
    "input_schema": {
      "type": "object",
      "required": ["task_kind", "execution_call_id"],
      "properties": {
        "task_kind": {"type": "string", "enum": ["tabletop_bowl", "box_to_floor"]},
        "execution_call_id": {"type": "string", "minLength": 1}
      },
      "additionalProperties": false
    },
    "output_schema": {
      "type": "object",
      "required": ["task_kind", "outcome", "conclusion", "checks"],
      "properties": {
        "task_kind": {"type": "string"},
        "outcome": {"type": "string", "enum": ["success", "failed", "unknown"]},
        "conclusion": {"type": "string", "enum": ["success", "failure", "uncertain"]},
        "checks": {"type": "array", "items": {"type": "object"}},
        "scanned_observation_record_ids": {"type": "array", "items": {"type": "string"}},
        "scene_version": {"type": "string"},
        "effect": {
          "type": "object",
          "required": ["predicate", "subject_id", "receptacle_id", "value", "observation_record_ids"],
          "properties": {
            "predicate": {"const": "placed"},
            "subject_id": {"type": "string"},
            "receptacle_id": {"type": "string"},
            "value": {"const": true},
            "observation_record_ids": {"type": "array", "minItems": 4, "uniqueItems": true, "items": {"type": "string"}}
          }
        }
      }
    }
  }
}
---
# 汇总放碗或桌到地搬箱的独立物理结果（宿主绑定配置与全量日志版）

## 能力与适用条件
- `task_kind="tabletop_bowl"`：汇总放碗三项独立检查（`lifted`、`released_upright`、`inside_mark`）。
- `task_kind="box_to_floor"`：汇总桌到地搬箱整包四项独立检查（`off_table`、`both_hands_released_and_withdrawn`、`stable_on_floor`、`inside_floor_zone`）。
- 规划器传 `task_kind` 与 `execution_call_id`。宿主在派发前写入不可变 `attempt_config` 记录，并在同次 `tool_started.payload.attempt_config_record_id` 固定其记录 ID。配置与开始记录同一时刻时，由开始记录上的引用确定顺序。
- 历史运行须能识别同次执行的起止记录。缺开始引用时，先取开始前已绑定此调用的唯一配置，再考虑当时同任务同类型的唯一未绑定配置。结束记录中的配置 ID 仅用于一致性校验。缺少开始证据、无法确定开跑配置或起止引用冲突时返回 `uncertain`。终态汇总读取动作结束后的全部合格观测。

## 信任边界与失败处理
- 绝不接受调用方切换 `attempt_config_record_id`、裁剪观测清单或内联自报真值；Planning 笔记、未注册资源、多份冲突/未消歧配置、跨会话/跨任务/跨调用记录、早于动作结束时间的记录或正反冲突观测均不得认证成功，返回 `uncertain`。
- 独立人工核验记录保留其 `human_review` 来源与原始图像/视频引用；缺目标区标记时不得判成功，但不抹去已证实的掉落或倾倒 `failure`。

## 搬箱结果接入任务账本

需要账本接续时，宿主在开跑配置中填入 `scene_version`、`terminal_predicate="placed"`，并将 `receptacle_id` 绑定为本次 `floor_zone` 的场景对象 ID。整包执行实参中的 `item_id`、`receptacle_id`、`configuration_ref` 须对应同一配置。每条独立观测在外层 payload 保留 `scene_version`、`related_call_id`，在 `attempt_observation` 保留完整单项判据，并关联原始资源。

四项核验均成功后，工具输出带全部采信观测 ID 的 `placed` 命题。TaskAwareAgent 按当前执行、场景、目标、观测和原始资源重新核验，由共同宿主写入 WorkingMemoryLedger。倾倒等有反证的结果保留失败记录并可走已绑定恢复操作；未知或矛盾结果保留未完成状态，等待补观察或人工答复。
