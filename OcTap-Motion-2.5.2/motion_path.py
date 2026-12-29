"""Reversible path edits of an applied character Action, using existing previews."""
import json
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty
from . import motion, motion_asset, motion_path_math, text_controls, text_authoring, ui_state


class OM_MotionPathSettings(bpy.types.PropertyGroup):
    expanded: BoolProperty(name='沿曲线路径')
    curve: PointerProperty(name='路径', type=bpy.types.Object, poll=lambda self, obj: obj.type == 'CURVE')
    follow: BoolProperty(name='跟随路径转向', default=True)
    offset: FloatProperty(name='转向偏移', subtype='ANGLE', default=0.)
    progress: EnumProperty(name='移动节奏', items=[('MOTION', '按原位移', '保留停顿；原地动作使用匀速'),
                                                 ('TIME', '匀速', '按动作总时长走完整条路径')], default='MOTION')


def signature(context):
    value = context.scene.octap_motion_path
    try:
        points = text_controls.curve_points(value.curve).tolist() if value.curve else None
    except (ValueError, ReferenceError):
        points = 'invalid'
    target = context.scene.octap_motion.target
    placement = [list(row) for row in target.matrix_world] if target else None
    return {'motion_path': text_authoring.digest({'points': points, 'placement': placement, 'follow': value.follow,
            'offset': value.offset, 'progress': value.progress})}


def preview(context):
    from .licensing import require_authorized
    from . import character_actions, jobs, motion_export, motion_asset_blender
    from .operators import _target, _bump_preview_revision
    require_authorized()
    character_actions.ensure_replace_allowed(context, replace_stale=True)
    if any(t.get('lane') in ('foreground', 'library') for t in jobs._running.values()):
        raise ValueError('任务处理中，请稍后调整路径')
    scene = context.scene; state = scene.octap_motion; value = scene.octap_motion_path
    target = _target(context)
    points = text_controls.curve_points(value.curve)
    if value.curve.name not in scene.objects:
        raise ValueError('路径不在当前场景')
    recipe = ui_state._recipe(context)
    existing = motion._preview_state(context)
    if existing:
        if recipe.get('kind') != 'PATH' or existing['target'] != target:
            raise ValueError('请先应用或取消当前预览，再调整路径')
        if recipe.get('placement') != [list(row) for row in target.matrix_world]:
            raise ValueError('角色位置已改变，请取消路径预览后重试')
        source_path = recipe['path_source']
        metadata, arrays = motion_asset.read_asset(source_path)
        source_name = recipe['source_name']
    else:
        action = getattr(getattr(target, 'animation_data', None), 'action', None)
        if action is None:
            raise ValueError('请先为角色应用一个动作')
        if action.frame_range.y-action.frame_range.x > 1799:
            raise ValueError('路径调整最多1800帧，请先截取片段')
        metadata, arrays = motion_export.export_action_asset(context, target, action)
        source_name = action.name
        folder = jobs.new_job('path_source', {'source_action': action.name, 'target': target.name})
        source_path = str(motion_asset.write_asset(folder/'motion', metadata, arrays))
    adjusted, warped = motion_path_math.warp(metadata, arrays, points, follow=value.follow,
                                            offset=value.offset if value.follow else 0., progress=value.progress)
    start = metadata['source']['frame_range'][0]
    fps = metadata['timing']['source_fps']
    action = motion_asset_blender.apply_asset(context, target, adjusted, warped,
        name=source_name+' · 路径', start_frame=start, target_fps=fps,
        root_policy='PRESERVE', settings={'smooth': 0., 'foot_lock': False, 'grounding': False})
    action['octap_motion_path'] = json.dumps(adjusted['processing']['motion_path'])
    # Original source, previous preview, reference and materials survive errors.
    try:
        motion.begin_preview(context, target, action)
    except Exception:
        if action.users == int(action.use_fake_user): bpy.data.actions.remove(action)
        raise
    state.preview_active = True; state.action_name = action.name
    state.preview_recipe_json = json.dumps({'kind': 'PATH', 'target': target.name,
        'action': action.name, 'path_source': source_path, 'source_name': source_name,
        'placement': [list(row) for row in target.matrix_world],
        'parameters': signature(context)}, ensure_ascii=False)
    _bump_preview_revision(context)
    ui_state.set_status(context, '路径预览已更新')
    return action


class OM_OT_MotionPath(bpy.types.Operator):
    bl_idname = 'octap_motion.motion_path'
    bl_label = '预览路径'
    bl_options = {'UNDO'}
    def execute(self, context):
        try:
            preview(context)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


def draw(layout, context):
    state = context.scene.octap_motion
    value = context.scene.octap_motion_path
    layout.prop(value, 'expanded', emboss=False, icon='TRIA_DOWN' if value.expanded else 'TRIA_RIGHT')
    if not value.expanded: return
    column = layout.column(align=True); column.enabled = not state.busy
    column.prop(value, 'curve'); column.prop(value, 'progress'); column.prop(value, 'follow')
    if value.follow: column.prop(value, 'offset')
    editing = motion.preview_active(context) and ui_state._recipe(context).get('kind') == 'PATH'
    column.operator('octap_motion.motion_path', text='更新路径预览' if editing else '预览路径', icon='CURVE_PATH')
    if not getattr(getattr(state.target, 'animation_data', None), 'action', None):
        column.label(text='先应用动作，再选择路径', icon='INFO')


CLASSES = (OM_MotionPathSettings, OM_OT_MotionPath)
def register():
    for cls in CLASSES: bpy.utils.register_class(cls)
    bpy.types.Scene.octap_motion_path = PointerProperty(type=OM_MotionPathSettings)


def unregister():
    del bpy.types.Scene.octap_motion_path
    for cls in reversed(CLASSES): bpy.utils.unregister_class(cls)
