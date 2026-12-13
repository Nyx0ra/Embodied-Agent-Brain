---
{
  "id": "brain.long_horizon_orchestration",
  "version": "1.0",
  "description": "长程具身任务语义绑定、分步编排、跨组交接核查与依结果接续规范（纯推理知识 Skill，不直接执行硬件）。"
}
---
# 长程具身任务推理、分解与编排规范

## 1. 适用范围与跨场景复用
- 本 Skill 为大脑组注册到 SkillHub 的推理与编排知识，适用于 619 家政任务（放碗入目标区、桌到地搬箱整包及多步串联），也可直接复用于超市货架与科学实验辅助等新场景：切换场景时仅替换场景对象/区域绑定与当前已注册的下游技能目录，不把具体房间步骤写死在规则中。
- 本 Skill 仅指导 VLM 进行推理、分解与单步决策，不维护独立于共同宿主之外的第二份任务状态；所有执行记录、核验证据与任务完成状态均以共同宿主唯一状态层为准。

## 2. 指令理解、子目标分解与粒度原则
1. **原样保留约束**：全程保留用户原指令、受保护对象与显式目标区域（如桌面 `target_mark` 或地面 `floor_zone`），不得私自放宽或改写目标。
2. **尊重下游技能粒度**：已按整项采集训练的全身/操作整包技能（如桌到地搬箱、放碗入抽屉、脚踏投放）应按声明起点整包调用，不强行拆分为未验证的原子动作。
3. **先验证单段，再接多步**：涉及多子目标时，必须先确认前后两段在**末端硬件、结束姿态、负载状态与控制权释放**上物理相容；不相容时不强行串联，转为分段汇报或请求人工介入。

## 3. 执行前硬门控（Pre-condition Gates）
1. **跨末端权重适配门**：若待调用技能的训练末端与部署末端不一致（如 803 Dex3 权重部署到 619 灵巧手 G1），在固定起点独跑或导航交接前，必须先调用 `state.brain.review_handoff`（`mode="fixed_start_adapter"` 或含 `adapter_spec`），分别核验同配置下的 `state_dim`、`state_order`、`action_dim`、`action_order`。缺证记 `unknown`，明确不符记 `not_met`，**禁止仅凭末端名称或口头确认放行执行**。
2. **导航到操作交接门**：`arrived` 与零速命令均不等于操作就绪。导航结束后必须通过 `state.brain.review_handoff`（`mode="navigation_handoff"`）核对同次目标与完整实测终点（含 `x/y/yaw`）、独立停稳、控制权释放与接管确认；不达标或信息不足时暂停在交接处，请求精调、补观察或人工确认，并如实区分自主交接、人工确认与人工微调。

## 4. 执行后证据锚定与独立终态核验（Post-execution Verification）
1. **执行完成不等于物理成功**：底层技能返回 `completed` 或 `time_budget` 退出仅表示调用结束，**禁止据此直接 `finish(outcome="success")`**。
2. **同调用前后图配对**：需要基于相机图像判断单次动作效果时，优先调用 `state.brain.select_attempt_images` 绑定本次执行的 `call_id`、前图与最新同窗口终态图，防止滑窗选图挤掉动作前图；若期间出现新动作或用户输入，配对返回 `unknown`，应先补观察再判断。
3. **独立终态汇总**：按任务类型调用 `verification.brain.summarize_attempt`（放碗 `tabletop_bowl` 核 `lifted / released_upright / inside_mark`；搬箱落地 `box_to_floor` 核 `off_table / both_hands_released_and_withdrawn / stable_on_floor / inside_floor_zone`）或其他具名 Verification 工具。目标区标记缺失时不得判成功，但不得抹去已证实的掉落或倾倒失败。

## 5. 依结果接续与异常分支
- **独立核验为 `success`**：仅在共同宿主写入已核效果后，推进至下一个未完成子目标；**不重复执行已核完成的子目标**。
- **独立核验为 `uncertain` / `unknown`**：保持在当前子目标，不推进下一段，优先补充同视角/换视角观察或调用 `ask_user` 请求人工确认。
- **独立核验为 `failure`**：保留原目标、约束与失败证据引用；在允许的预算和停机确认条件下决定重试、恢复或暂停交接人工，不悄悄忽略失败或篡改分母。
