"""Protocol declarations kept importable without bpy by the standalone MCP adapter."""

TOOL = "motion_adjust_animation_window"
# Only modes for which a native release gate has been demonstrated belong here.
MODES = ["FIT_SOURCE"]
TOOLS = {
    TOOL: (
        "按原片自动修整同镜人物。省略 joint 时优先检查整体站位，再选择有观测的肘膝反折或手脚偏差。自动留出邻帧，验证其他关节和真实蒙皮穿插，以 animation 采用或取消。",
        {
            "shot_id": {"type": "string"},
            "actor": {"type": "string"},
            "first": {"type": "integer", "minimum": 1},
            "last": {"type": "integer", "minimum": 1},
            "joint": {"type": "string", "enum": ["AUTO", "left_hand", "right_hand", "left_foot", "right_foot"]},
            "mode": {"type": "string", "enum": MODES},
            "holdout_frames": {
                "type": "array",
                "minItems": 2,
                "uniqueItems": True,
                "items": {"type": "integer", "minimum": 1},
            },
        },
    )
}
REQUIRED = {TOOL: ["shot_id", "actor", "first", "last"]}


def dispatch(name, context, shot, data, args):
    if name != TOOL:
        raise ValueError("未知动作时间窗工具")
    from . import agent_restore_animation

    return agent_restore_animation.preview(context, shot, data, args)
