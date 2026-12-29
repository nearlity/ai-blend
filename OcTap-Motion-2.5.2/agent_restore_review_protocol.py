"""MCP contracts for comparing real source observations with the editable take."""
def array(item, minimum, maximum):
    return dict(type='array', items=item, minItems=minimum, maxItems=maximum)


frame = {'type': 'integer', 'minimum': 1}
name = {'type': 'string', 'minLength': 1}
xy = array({'type': 'number'}, 2, 2)
ring = array(xy, 3, 128)
probe = dict(type='object', additionalProperties=False, required=['frame', 'xy'],
             properties=dict(frame=frame, xy=xy, a_visible=ring, b_visible=ring,
                             a_continuation=ring, b_continuation=ring))

TOOLS = {
    'motion_measure_depth_order': (
        '在原片指定遮挡交界核对两个实体。实体可用插件骨架名或网格名。a_visible 与 b_visible 是原片可见分割轮廓。用受相邻曝光支持的 a_continuation 或 b_continuation 表示被挡实体在交界后的延伸。缺证、半透明材质及第三方遮挡返回无法判断。',
        dict(shot_id=name, a=name, b=name, probes=array(probe, 1, 24))),
    'motion_measure_animation_window': (
        '按连续时间窗复核真实绑定骨架与原片可信关节，返回偏差、非原片支持的往返及有效覆盖。没有原片证据的帧与关节保留缺测状态。',
        dict(shot_id=name, actor=name, first=frame, last=frame, joints=array(name, 1, 20))),
}
REQUIRED = {
    'motion_measure_depth_order': ['shot_id', 'a', 'b', 'probes'],
    'motion_measure_animation_window': ['shot_id', 'actor', 'first', 'last'],
}


def dispatch(tool, context, shot, data, args):
    from . import agent_restore_review
    if tool == 'motion_measure_depth_order':
        return agent_restore_review.depth_order(context, shot, data, args)
    if tool == 'motion_measure_animation_window':
        return agent_restore_review.animation_window(context, shot, data, args)
    raise ValueError('未知的原片度量工具')
