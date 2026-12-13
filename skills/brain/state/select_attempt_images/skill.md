---
{
  "id": "state.brain.select_attempt_images",
  "version": "1.2",
  "description": "仅按 call_id 从绑定宿主完整不可变日志、已登记技能图像契约与会话别名表中锚定动作前图与最新可比终态图，禁止调用方指定或交换前后图角色。",
  "tool": {
    "domain": "state",
    "provider": "brain.scene_memory",
    "execution_mode": "sync",
    "timeout": 15.0,
    "required_resources": [],
    "entrypoint": "scene_memory.brain_skills:create_select_attempt_images_tool",
    "input_schema": {
      "type": "object",
      "required": ["call_id"],
      "properties": {
        "call_id": {"type": "string", "minLength": 1}
      },
      "additionalProperties": false
    },
    "output_schema": {
      "type": "object",
      "required": ["status"],
      "properties": {
        "status": {"type": "string", "enum": ["paired", "unknown"]},
        "reason": {"type": "string"},
        "before": {"type": "object"},
        "terminal": {"type": "object"},
        "visual_change": {"type": "object"}
      }
    }
  }
}
---
# 锚定单次执行的前后对比图像（宿主契约与完整日志版）

## 能力与适用条件
- 规划器仅传 `call_id`。宿主自动从完整同任务不可变日志中定位该次 `Domain.EXECUTION` 完成记录，依据 Provider 显式声明的图像角色或宿主预先登记的技能图像契约解析 `before`/`after` 资源 ID 与 `observe_source`，再从会话图片别名表找回动作前图与同窗口最新可比终态图。
- 离线归档重建请直接调用 `scene_memory.attempt_images.select_attempt_pair`；本现场工具禁止调用方传入 `records`、`image_references`、`before_resource_id`、`after_resource_id` 或 `observe_source`。

## 完成验证与失败处理
- `status="paired"` 仅证明两张图像的同调用、真实前后角色与同相机血缘一致，不代表物理动作成功。
- 宿主为对应技能登记外观参考后会附带 `visual_change`。它只核对画面中候选的二维位置。`uncertain` 表示缺少可比证据，位置变化也不能证明抓起、释放或入区。
- 宿主未登记该执行技能契约、执行记录缺少可验证前后图角色、或多视角图像无明确角色声明，以及窗口内出现人工重试（`user_input`）、其他/重叠执行或相机不匹配时，均返回 `status="unknown"`。
