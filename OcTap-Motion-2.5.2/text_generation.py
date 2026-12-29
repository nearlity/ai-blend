"""Text input/result UI on the formal task, preview and asset workflows."""
import json
from pathlib import Path
import textwrap

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty, StringProperty, CollectionProperty, EnumProperty
from . import jobs, text_runtime, text_motion, text_controls
from .storage import data_root, read_json

EXAMPLES = (
    ('行走', 'A person walks forward slowly with relaxed arms.'),
    ('挥手', 'A person stands in place and waves with their right hand.'),
    ('下蹲', 'A person bends their knees into a squat and then stands up.'),
)


def settings(context):
    return context.scene.octap_motion_text


def inputs_changed(value):
    if getattr(value, 'result_input_key', ''):
        return text_controls.input_key(value) != value.result_input_key
    return bool(value.result_path and (value.prompt.strip() != value.result_prompt
                or abs(value.duration - value.result_duration) > .0001
                or value.seed != value.result_seed))


def _same_path(left, right):
    return bool(left and right and Path(left).resolve() == Path(right).resolve())


def owns_preview(context):
    from . import motion, ui_state
    return motion.preview_active(context) and _same_path(
        ui_state._recipe(context).get('motion_path'), settings(context).result_path)


def can_save(context):
    from .target_sync import resolve_target
    from . import motion
    target = resolve_target(context)
    action = getattr(getattr(target, 'animation_data', None), 'action', None)
    value = settings(context)
    if action is None or not value.result_id:
        return False
    preview = motion._preview_state(context)
    if preview and (preview['target'] != target or preview['action'] != action or not owns_preview(context)):
        return False
    info = text_motion.action_origin(action)
    return info.get('result_id') == value.result_id


def result_data(context):
    from .motion_asset import read_asset
    value = settings(context)
    if not value.result_path:
        raise ValueError('请先生成动作')
    directory = Path(value.result_path)
    metadata, _arrays = read_asset(directory)
    info = text_motion.origin(metadata)
    if not info or info['result_id'] != value.result_id:
        raise ValueError('文字结果来源不一致，请重新生成')
    return directory, {'title': value.result_prompt[:60] or '文字动作', 'source': 'text', **info}


def accept_result(scene, result, folder):
    """No preview or character mutation, including on file recovery."""
    value = scene.octap_motion_text
    if value.job_id != Path(folder).name:
        return
    state = result.get('state', 'failed')
    if result.get('ok') is not True or state != 'complete':
        value.state = 'cancelled' if state == 'cancelled' else 'error'
        value.message = result.get('message') or '生成失败，请查看日志'
        return
    from .motion_asset import read_asset
    directory = Path(result.get('motion_path', '')).resolve()
    if not directory.is_relative_to(Path(folder).resolve()) or directory == Path(folder).resolve():
        raise ValueError('结果路径不在本次任务目录')
    metadata, arrays = read_asset(directory)
    info = text_motion.origin(metadata)
    if not info:
        raise ValueError('结果不是受支持的文字动作')
    # Validate everything before replacing the previous successful snapshot.
    prompt = str(result['prompt'])
    duration = float(result['duration'])
    seed = int(result['seed'])
    value.result_path = str(directory)
    value.result_id = info['result_id']
    value.result_prompt, value.result_duration, value.result_seed = prompt, duration, seed
    value.result_frames = len(arrays['timestamps_s'])
    value.result_input_key = result.get('input_key', '')
    value.state, value.message = 'done', '已生成，点击预览'


def restore_scene(scene):
    value = scene.octap_motion_text
    if not value.migrated:
        old = scene.get('octap_motion_text_test')
        if old and old.get('root'):
            from .preferences import settings as preferences
            prefs = preferences()
            if not prefs.text_root:
                try:
                    directory = bpy.path.abspath(old['root'])
                    text_runtime.inspect(directory)
                    prefs.text_root = directory
                except (OSError, ValueError, TypeError):
                    pass
        if old and not value.result_path:
            for name in ('prompt', 'duration', 'seed'):
                if name in old:
                    setattr(value, name, old[name])
            path = old.get('motion_path', '')
            if path:
                try:
                    from .motion_asset import read_asset
                    metadata, arrays = read_asset(path)
                    info = text_motion.origin(metadata)
                    if info:
                        value.result_path, value.result_id = str(path), info['result_id']
                        value.result_prompt = info['prompt']
                        value.result_seed = info['seed']
                        value.result_duration = len(arrays['timestamps_s']) / 30.
                        value.result_frames = len(arrays['timestamps_s'])
                        value.message, value.state = '已保留测试版结果，点击预览', 'done'
                except (OSError, ValueError, KeyError):
                    value.message = '旧结果不可用，请重新生成'
        # Upgrade the old applied-Action tag once, using its own source rather
        # than the scene's latest result. Never replace curves or reapply motion.
        from . import characters
        for target in scene.objects:
            action = getattr(getattr(target, 'animation_data', None), 'action', None)
            path = action.get('octap_text_test_motion_path', '') if action else ''
            if not path or action.library or text_motion.action_origin(action) or target.type != 'ARMATURE':
                continue
            try:
                from .motion_asset import read_asset
                metadata, _arrays = read_asset(bpy.path.abspath(path))
                info = text_motion.origin(metadata)
                if (info and action.get('octap_motion_reference_hash') == metadata['reference_hash']
                        and action.get('octap_target_fingerprint') == characters.rest_fingerprint(target)):
                    action['octap_text_origin'] = json.dumps(info, ensure_ascii=False)
            except (OSError, ValueError, KeyError, TypeError):
                # An unavailable old source still leaves an ordinary saveable Action.
                pass
        value.migrated = True
    identity = value.job_id
    if not identity or identity in jobs._running:
        return
    if Path(identity).name != identity or any(char in identity for char in ('/', '\\', ':')):
        value.state, value.message = 'error', '上次任务标识无效'
        return
    folder = data_root() / 'jobs' / identity
    result = read_json(folder / 'result.json', {})
    if result:
        try:
            accept_result(scene, result, folder)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            value.state, value.message = 'error', '结果不可用，请查看日志'
    elif value.state in ('running', 'cancelling'):
        value.state, value.message = 'error', '后台任务未接管，请查看日志'


def generate(context):
    from . import licensing, motion, runtime
    from .operators import _require_task_slot, _launch
    from .text_worker import input_values
    licensing.require_authorized()
    _require_task_slot(context)
    if motion.preview_active(context):
        raise ValueError('请先应用或取消当前预览')
    value = settings(context)
    request = text_controls.snapshot(context)
    if 'authoring' not in request:
        input_values(request)
    from .preferences import settings as preferences
    directory = text_runtime.root(preferences(context).text_root)
    config, _paths = text_runtime.inspect(directory)
    if 'authoring' in request:
        text_runtime.authoring_executable(directory, config)
    python = text_runtime.python_executable()
    folder = jobs.new_job('text', dict(request, text_root=str(directory), runtime_root=str(runtime.runtime_root())))
    scene = context.scene
    def done(result, job_folder):
        try:
            if any(item == scene for item in bpy.data.scenes):
                accept_result(scene, result, job_folder)
        except ReferenceError:
            pass
        except Exception:
            value.state, value.message = 'error', '结果不可用，请查看日志'
            raise
    _launch(context, folder, [python, '-E', '-s', '-B', '-X', 'utf8',
            Path(__file__).with_name('text_worker.py'), '--root', directory,
            '--request', folder / 'job.json', '--output', folder], done)
    jobs._running[folder.name]['owner_scene'] = scene
    value.job_id = folder.name
    value.state, value.message, value.elapsed = 'running', '正在启动…', 0
    value.progress_known = False


def _check_preview(context):
    from . import motion
    if motion.preview_active(context) and not owns_preview(context):
        raise ValueError('请先应用或取消其他来源的预览')


def apply_result(context, multi=False):
    from . import character_actions, licensing
    licensing.require_authorized()
    character_actions.ensure_replace_allowed(context)
    _check_preview(context)
    directory, metadata = result_data(context)
    if owns_preview(context) and not multi:
        action = character_actions.commit_preview(context, metadata['title'])
        action['octap_text_motion_path'] = str(directory)
        return
    targets = character_actions.selected_targets(context) if multi else None
    result = character_actions.apply_generated(context, str(directory), metadata, targets=targets)
    if not result['applied']:
        raise ValueError('；'.join(row['reason'] for row in result['skipped']) or '请选择角色骨架')
    for row in result['applied']:
        target = context.scene.objects.get(row['target'])
        action = getattr(getattr(target, 'animation_data', None), 'action', None)
        if action and action.name == row['action']:
            action['octap_text_motion_path'] = str(directory)


def _mode_changed(value, context):
    if value.mode == 'SEQUENCE' and not value.segments:
        row = value.segments.add()
        row.prompt, row.duration = value.prompt, value.duration


class OM_TextSettings(bpy.types.PropertyGroup):
    mode: EnumProperty(name='方式', items=[('SINGLE','单段',''),('SEQUENCE','分段','')], default='SINGLE', update=_mode_changed)
    segments: CollectionProperty(type=text_controls.OM_TextSegment)
    segment_index: IntProperty(default=0)
    continue_previous: BoolProperty(name='延续', description='保留上次 Kimodo 结果的前段，生成后续动作')
    transition: FloatProperty(name='过渡（秒）', default=.4, min=.1, max=.8, precision=2)
    controls_expanded: BoolProperty(name='路径与关键姿态')
    path_mode: EnumProperty(name='路径', items=[('NONE','自由生成',''),('CURVE','沿曲线',''),('WAYPOINTS','按路点','')], default='NONE')
    path_curve: PointerProperty(type=bpy.types.Object, poll=lambda self,obj: obj.type=='CURVE')
    waypoints: CollectionProperty(type=text_controls.OM_TextWaypoint)
    poses: CollectionProperty(type=text_controls.OM_TextPose)
    pose_time: FloatProperty(name='时间（秒）', min=0, max=60, precision=2)
    pose_kind: EnumProperty(name='姿态类型', items=text_controls.POSE_TYPES)
    pose_index: IntProperty(default=0,min=0)
    pose_display: EnumProperty(name='显示标记',items=[('HUMAN','角色轮廓',''),('BONES','骨架',''),('HIDDEN','隐藏','')],default='HUMAN')
    pose_marker_error: StringProperty(options={'HIDDEN','SKIP_SAVE'})
    pose_marker_collection: PointerProperty(type=bpy.types.Collection,options={'HIDDEN'})
    prompt: StringProperty(name='Prompt', default='A person walks forward slowly.', maxlen=2001)
    duration: FloatProperty(name='时长（秒）', default=4., min=1., max=10., precision=1)
    seed: IntProperty(name='种子', default=42, min=0, max=2147483647)
    advanced: BoolProperty(name='高级')
    expand_prompt: BoolProperty(name='Prompt', default=True)
    result_details: BoolProperty(name='结果详情', default=False, options={'SKIP_SAVE'})
    migrated: BoolProperty(default=False, options={'HIDDEN'})
    result_path: StringProperty(subtype='DIR_PATH')
    result_id: StringProperty()
    result_prompt: StringProperty()
    result_duration: FloatProperty()
    result_seed: IntProperty()
    result_frames: IntProperty()
    result_input_key: StringProperty()
    job_id: StringProperty()
    state: StringProperty(default='idle')
    message: StringProperty(default='输入动作描述，点击生成')
    elapsed: IntProperty(default=0, options={'SKIP_SAVE'})
    progress_known: BoolProperty(default=False, options={'SKIP_SAVE'})


class OM_OT_Text(bpy.types.Operator):
    bl_idname = 'octap_motion.text'
    bl_label = '文字动作'
    bl_options = {'UNDO'}
    action: StringProperty()
    example: IntProperty(default=0)

    def execute(self, context):
        value = settings(context)
        try:
            if self.action == 'GENERATE':
                generate(context)
            elif self.action == 'PREVIEW':
                from . import character_actions, library_actions
                character_actions.ensure_replace_allowed(context)
                _check_preview(context)
                directory, metadata = result_data(context)
                library_actions.preview_motion(context, directory, metadata)
            elif self.action in ('APPLY', 'MULTI'):
                apply_result(context, self.action == 'MULTI')
            elif self.action == 'EXAMPLE':
                if any(task.get('kind') == 'text' for task in jobs._running.values()):
                    raise ValueError('生成中，请稍后修改描述')
                target = (value.segments[value.segment_index] if value.mode == 'SEQUENCE'
                          and 0 <= value.segment_index < len(value.segments) else value)
                target.prompt = EXAMPLES[self.example][1]
            elif self.action == 'CHECK':
                from .preferences import settings as preferences
                result = text_runtime.refresh(preferences(context).text_root)
                self.report({'INFO'} if result['ready'] else {'WARNING'}, result['message'])
            elif self.action in ('LOG', 'ROOT'):
                if self.action == 'LOG':
                    identity = value.job_id
                    if not identity or Path(identity).name != identity or any(c in identity for c in ('/', '\\', ':')):
                        raise ValueError('尚无任务日志')
                    directory = data_root() / 'jobs' / identity
                else:
                    from .preferences import settings as preferences
                    directory = text_runtime.root(preferences(context).text_root)
                if not directory.is_dir():
                    raise ValueError('目录不存在')
                bpy.ops.wm.path_open(filepath=str(directory))
            return {'FINISHED'}
        except Exception as exc:
            if self.action == 'GENERATE':
                value.state, value.message = 'blocked', str(exc)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class OM_MT_TextExamples(bpy.types.Menu):
    bl_label = '示例描述'
    def draw(self, context):
        for index, (label, _prompt) in enumerate(EXAMPLES):
            op = self.layout.operator('octap_motion.text', text=label)
            op.action, op.example = 'EXAMPLE', index


def button(layout, label, action, icon='NONE'):
    op = layout.operator('octap_motion.text', text=label, icon=icon)
    op.action = action


def draw_prompt(layout, context):
    value = settings(context)
    state = context.scene.octap_motion
    busy = context.scene.octap_motion.busy or any(task.get('lane') in ('foreground', 'library') for task in jobs._running.values())
    column = layout.column()
    column.enabled = not busy
    prompt_target = (value.segments[value.segment_index] if value.mode == 'SEQUENCE'
                     and 0 <= value.segment_index < len(value.segments) else value)
    multiline = hasattr(column, 'textbox')
    prompt_label = f'Prompt · 第 {value.segment_index+1} 段' if value.mode == 'SEQUENCE' else 'Prompt'
    row = column.row(align=True)
    row.label(text=prompt_label, translate=False)
    row.emboss='NONE'
    row.menu('OM_MT_TextExamples', text='', icon='DOWNARROW_HLT')
    if multiline:
        column.textbox(prompt_target, 'prompt', initial_visible_lines=6,
                       placeholder='描述动作 · Shift+Enter 换行', translate=False)
    else:
        column.prop(prompt_target, 'prompt', text='')
def draw_action_inputs(layout, context):
    from .ui import draw_primary
    busy=context.scene.octap_motion.busy or any(task.get('lane') in ('foreground','library') for task in jobs._running.values())
    draw_primary(layout,context,'生成动作','GENERATE',text=True,enabled=not busy)
    column=layout.column();column.enabled=not busy
    text_controls.draw_inputs(column, context)


def draw(layout, context):
    from . import motion
    value=settings(context)
    busy=context.scene.octap_motion.busy or any(task.get('lane') in ('foreground','library') for task in jobs._running.values())
    column=layout.column();column.enabled=not busy
    text_controls.draw_conditions(column, context)
    column.prop(value, 'advanced', emboss=False, icon='TRIA_DOWN' if value.advanced else 'TRIA_RIGHT')
    if value.advanced:
        column.prop(value, 'seed')
        if value.mode == 'SEQUENCE' or value.continue_previous:
            column.prop(value, 'transition')
    if value.result_path:
        box = layout.box()
        row = box.row(align=True)
        row.prop(value, 'result_details', emboss=False,
                 icon='TRIA_DOWN' if value.result_details else 'TRIA_RIGHT', text=f'结果 · {value.result_duration:g} 秒')
        if inputs_changed(value):row.label(text='输入已改', icon='INFO')
        if value.result_details:
            width = max(18, min(72, int((context.region.width - 38) / 7)))
            for line in textwrap.wrap(value.result_prompt, width=width):box.label(text=line)
            box.label(text=f'{value.result_frames} 帧 · 种子 {value.result_seed}')
        row = box.row(align=True)
        row.enabled = not busy and bool(context.scene.octap_motion.target)
        if not owns_preview(context):
            button(row, '预览', 'PREVIEW', 'PLAY')
            button(row, '应用', 'APPLY', 'CHECKMARK')
        button(row, '多角色', 'MULTI')
        save = box.row()
        save.enabled = not busy and can_save(context)
        save.operator('octap_motion.save_asset', text='存入动作库…', icon='ASSET_MANAGER')
        if not context.scene.octap_motion.target:
            box.label(text='选择角色后预览或应用', icon='INFO')
    if value.state not in ('running', 'cancelling', 'done', 'idle'):
        message = value.message if value.state != 'error' else '生成失败，查看日志'
        if value.state == 'done' and owns_preview(context):
            message = '正在预览，可调整后应用'
        elif value.state == 'done' and can_save(context):
            message = '已应用，可存入动作库'
        for line in textwrap.wrap(message, width=26)[:3]:
            layout.label(text=line, icon='ERROR' if value.state in ('error', 'blocked') else 'INFO')
        if value.state == 'error' and value.job_id:
            button(layout, '查看日志', 'LOG', 'TEXT')
    if not text_runtime.snapshot()['ready']:
        row = layout.row(align=True)
        row.label(text='文字环境待检查', icon='INFO')



CLASSES = (*text_controls.CLASSES, OM_TextSettings, OM_OT_Text, OM_MT_TextExamples)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.octap_motion_text = PointerProperty(type=OM_TextSettings)
    from . import pose_markers
    pose_markers.register()


def unregister():
    from . import pose_markers
    pose_markers.unregister()
    del bpy.types.Scene.octap_motion_text
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
