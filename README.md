# Embodied Agent Brain

面向多阶段任务的场景理解、对象绑定、任务记忆和动作结果核验组件。规划器可以读取当前目标和证据，在动作后保留已核实的进度，并在观测不足时暂停或请求补看。

本仓提供离线开发版本。测试使用合成对象、受控规划回复和本地工具替身。代码不包含现场地图、设备配置、相机数据、真实模型响应或机器人执行服务。

## 固定桌单杯与导航交接

[离线示例与接口](OFFLINE.md#fixed-cup-review)从样板和当前 RGB-D 判断是否需要换位。抓取和放置各自在新帧上产生候选点，原始回执及交还后的终态单独检查。导航分支复核到达、停稳和交接。公开示例使用替代设备标识、路径和合成输入。候选点没有执行权限，不能据此认定机械臂可达或任务成功。

## 五条长程任务

[运行五链离线回放与 V6 接口测试](OFFLINE.md)。用 [五链会话](scene_memory/topagent_integration.py) 连接对象绑定、[同帧证据](scene_memory/topagent_evidence.py)、导航交接、暂停恢复和效果核验。可从 34 个合成案例开始，无需任何现场归档。V6 宿主作为可选的独立检出使用。

## 从一次放置任务开始

| 环节 | 代码 | 要检查的问题 |
| --- | --- | --- |
| 寻物 | [桌面搜索](scene_memory/table_search.py) · [V5 适配](scene_memory/v5_table_search.py) | 观察范围是否足够，目标是否出现，哪些区域仍未知 |
| 交接 | [搜索转操作](scene_memory/search_handoff.py) · [站位检查](scene_memory/handoff_review.py) | 搜索记录和这次操作是否对应同一目标，停稳、视角和控制交接证据是否齐全 |
| 执行记录 | [宿主接入](scene_memory/host_bridge.py) · [工作记忆](scene_memory/working_memory.py) | 哪次调用改变了状态，原目标、约束和保护对象是否仍然有效 |
| 效果核验 | [层架放置](scene_memory/shelf_placement.py) · [搬箱](scene_memory/box_outcome.py) | 当前证据支持成功、失败还是未知 |
| 接续 | [首链](scene_memory/household_first_chain.py) · [接续测试](tests/test_search_handoff.py) | 中断或重连后是否需要重新核实目标，重复请求会不会触发再次执行 |

首链适配器绑定单桌、单物和单目标区。这里的搜索结果、动作结束和任务完成分别记录。独立的上层规划器仍需管理多物体、多目的地和跨技能的顺序与分支。

## 运行离线测试

在本仓根目录使用 Python 3.11 和 Git。示例使用 PowerShell，依赖下载后可离线测试。上游 [HumanoidAgent](https://github.com/qianyuhang16/HumanoidAgent/tree/8c567983bd218deef01360ee15adefea8735e398) 提供 primitive_vla，保持独立检出。无需模型密钥、权重或机器人。

```powershell
python -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install -r requirements.txt
git clone https://github.com/qianyuhang16/HumanoidAgent.git ../brain-host
git -C ../brain-host checkout --detach 8c567983bd218deef01360ee15adefea8735e398
$env:PYTHONPATH = (Resolve-Path ../brain-host/src).Path
& $py -B scripts/run_fast_tests.py tests/test_search_handoff.py tests/test_household_first_chain.py
& $py -B scripts/run_fast_tests.py -rs
```

Linux 下使用 `.venv/bin/python`，将相邻宿主的 `src` 目录加入 `PYTHONPATH`。依赖归档、配对报告或特定宿主检出的测试在缺少相应输入时会跳过。用 -rs 查看原因。V5 与 V6 有同名包，运行下方 V5 路由诊断时只使用 V5 和基础宿主路径。

## 可选的 V5 接口检查

[上游 V5](https://github.com/StarCo-Lewis/Humanoid-agent-G1/tree/48426ab96828336ad02ca56121a010f17564fc4c) 提供任务路由。使用干净的指定提交。先运行上面的宿主环境设置，再运行以下命令。

```powershell
git clone https://github.com/StarCo-Lewis/Humanoid-agent-G1.git ../brain-v5
git -C ../brain-v5 checkout --detach 48426ab96828336ad02ca56121a010f17564fc4c
$env:V5_619_CHECKOUT = (Resolve-Path ../brain-v5).Path
& $py -B scripts/run_fast_tests.py tests/test_619_v5_replay.py -rs
$env:PYTHONPATH = $env:PYTHONPATH + [IO.Path]::PathSeparator + $env:V5_619_CHECKOUT
& $py -B scripts/check_619_demo_routes.py
```

路由诊断使用公开示例场景，输出已知导航、寻物和含多种物体的文本分别进入哪个分支。只检查入口，不调用模型或执行技能。应用若另有顶层任务规划器，应在其实际入口独立验证目标分解和反馈消费。

## 发布范围

- `scene_memory/`、`core/`、`geometry/`、`reconstruction/`、`perception_io/` 为研发组件。`Go2_Embodied_Navigation/` 只提供导航回执校验函数。
- `skills/brain/` 是宿主使用的技能描述。`scripts/` 中部分回放和数据评估工具需要另行提供匹配的数据、检测模型或外部软件。快速测试不要求这些资源。
- 本版不分发第三方框架、旧版 T05 入盒判别及其场景修订扩展、历史视觉前端、现场安装包或实机配置。需要这些组件的特定入口未启用，不能据此宣称已自动核实物理结果。
- 发布测试使用合成几何，保留无效回执、错误绑定、重复操作、旧帧和证据不足等负例。通过离线测试不代表真实规划成功率或整机性能。
