"""
core/contracts.py -- 全局强类型数据协议与跨模块契约
依据系统架构师工程实施规格书 (NAIG-SPEC-PERCEPTION-2026-T01) 与架构裁令 (NAIG-ORDER-PERCEPTION-2026-A01)
严格使用 Pydantic v2 约束跨模块交互，禁止传递裸 dict 与未校验数据。
"""
from typing import List, Tuple, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator


class SensorFramePacket(BaseModel):
    """上游传感器流输入协议 (RGB-D + 内参 + SE(3) 外参)"""
    timestamp_ns: int = Field(..., description="UNIX 纳秒时间戳，用于时间软同步")
    rgb_shape: Tuple[int, int, int] = Field(..., description="图像尺寸 [H, W, C]")
    depth_scale: float = Field(default=0.001, description="深度转公制米的乘数")
    intrinsics_k: List[float] = Field(
        ..., min_length=9, max_length=9,
        description="相机内参 [fx, 0, cx, 0, fy, cy, 0, 0, 1] (平展为 9 维)"
    )
    t_world_camera: List[float] = Field(
        ..., min_length=16, max_length=16,
        description="4x4 SE(3) 位姿变换矩阵 (平展为一维 16 维)"
    )


class SceneObjectNode(BaseModel):
    """严格遵循《ConceptGraphs》规范的 3D 实体节点"""
    id: int = Field(..., ge=0, description="唯一实例追踪 ID")
    bbox_extent: List[float] = Field(
        ..., min_length=3, max_length=3,
        description="物体长宽高全尺寸 [l, w, h]，单位：公制米 (e = p_hi - p_lo)"
    )
    bbox_center: List[float] = Field(
        ..., min_length=3, max_length=3,
        description="世界系包围盒中心 [x, y, z]"
    )
    object_tag: str = Field(..., min_length=1, description="短语义类别标签 (如 coke can, desk)")
    caption: str = Field(..., description="细粒度物理属性与外观描述")
    confidence: float = Field(..., ge=0.0, le=1.0, description="实例检测与分割综合置信度")
    voxel_points_count: int = Field(..., ge=10, description="反投影有效支撑点云数量")

    @field_validator("bbox_extent")
    @classmethod
    def check_non_zero_and_metric(cls, v: List[float]) -> List[float]:
        for dim in v:
            if dim < 0.02 or dim > 10.0:
                raise ValueError(f"包围盒全尺寸 {dim}m 超出合理物理世界范围 [0.02m, 10.0m]")
        return v


class SceneGraphDelivery(BaseModel):
    """交付下游 (SPAV / prompt_builder.py) 的全局场景图协议 (支持非破坏性增量叠加)"""
    frame_id: int = Field(..., description="连续帧 ID")
    timestamp_ns: int = Field(..., description="当前帧时间戳 (纳秒)")
    world_frame_id: str = Field(default="world", description="坐标参考系")
    objects: List[SceneObjectNode] = Field(default_factory=list, description="检测到的 3D 物体实例节点")
    room_bounds: Optional[Dict[str, float]] = Field(
        default=None,
        description="房间 AABB 边界 [x_min, x_max, y_min, y_max]"
    )
    safe_corridor_waypoints: Optional[List[Dict[str, Any]]] = Field(
        default_factory=list,
        description="拓扑安全走廊候选路标 (W1~W5，用于动态避障自愈)"
    )


class SPAVStepPlanResult(BaseModel):
    """SPAV 单步规划强类型输出，包含安全外退判定与动作原语序列"""
    status: str = Field(..., description="规划状态: SUCCESS / BLOCKED / REPLAN_REQUIRED")
    standoff_distance: float = Field(..., description="最终落焦的安全外退距离 (米)")
    actions: List[Dict[str, Any]] = Field(default_factory=list, description="生成的原子动作序列")
    selected_corridor_waypoint: Optional[str] = Field(
        default=None,
        description="命中的安全走廊路标 (如 W1~W5)"
    )
    message: str = Field(default="", description="状态解释或阻挡警告信息")
