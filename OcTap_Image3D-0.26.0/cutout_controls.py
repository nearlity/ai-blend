"""Local controls for the image tool; no global drawing shortcuts or scene data."""
import math

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty

# Preserve stored enum IDs while matching the numeric shortcut order.
DRAWING_ITEMS = [('LASSO', '套索', '', 0), ('RECTANGLE', '矩形', '', 2),
                 ('POLYLINE', '折线', '', 1), ('CIRCLE', '圆', '', 3), ('ELLIPSE', '椭圆', '', 4)]
OUTPUT_ITEMS = [('FLAT', '平面', ''), ('SOLID', '加厚', ''), ('BALLOON', '鼓起', ''),
                ('DEPTH_SOLID', '深度加厚', ''), ('DEPTH_SYMMETRIC', '深度对称', '')]
DEPTH_PRESETS = [('FREE', '极快', None), ('FAST', 'Fast', 512),
                 ('HIGH', 'Basic', 1024), ('PRO', 'Pro', 2048)]
_quality_notice = None
BODY_ITEMS = [('FREE','基础形状','沿用 D 手动选择的基础效果；与生成档位独立',0),
              ('AUTO','自动','根据轮廓和可用深度选择体块、起伏表面或有机鼓起',1),
              ('CYLINDER','柱体','保留原图边界的柱体；模型修正可规则化',7),
              ('CONE','锥体','沿轴线均匀收放的锥体或圆台',8),
              ('ROUND','罐体','沿轮廓形成瓶、罐、碗',2),
              ('SPHERE','球','球和椭球',3),
              ('SQUARE','方柱','长方柱和梯形台',4),
              ('PRISM','多棱柱','滚轮调整截面边数',9),
              ('HOUSE','房屋','方盒和屋顶',5),
              ('GENERATE','完整生成','生成整物体，背面为推测',6)]


def automatic_drawing(context):
    """New strokes use AUTO; stored object recipes remain independently editable."""
    state = settings(context)
    state.body_kind = 'AUTO'
    state.last_body_kind = 'AUTO'
    return state


def body_label(context):
    state=settings(context)
    kind=getattr(state,'body_kind','FREE')
    label=next(label for key,label,_description,_id in BODY_ITEMS if key==kind)
    return f'{label} · {state.sides} 边' if kind == 'PRISM' else label


def mode_label(context):
    state = settings(context)
    if getattr(state, 'perspective', False):
        return '单面透视'
    if getattr(state, 'body_kind', 'AUTO') == 'AUTO':
        return '自动'
    if getattr(state, 'body_kind', 'FREE') != 'FREE':
        return '体块'
    return next(label for key, label, _description in OUTPUT_ITEMS if key == state.shape_mode)


def shape_label(context):
    state = settings(context)
    if getattr(state, 'body_kind', 'FREE') != 'FREE':
        return body_label(context)
    return ''


def available_body_kinds():
    return [item[0] for item in BODY_ITEMS if item[0] != 'FREE']


def selectable_body_kinds():
    # Keyboard cycling keeps usable choices; the menu always exposes setup.
    from .generation_ops import ready
    return [kind for kind in available_body_kinds() if kind != 'GENERATE' or ready()]


def available_depth_presets(prefs, base, pro):
    """Use cached readiness only; a control must never probe or start a backend."""
    from .runtime_actions import depth_availability
    available, reason = depth_availability(prefs.ai_use_gpu, base, pro)
    return dict(available, FREE=True), reason


def next_depth_preset(current, available):
    from .runtime_actions import selected_depth_preset
    current = selected_depth_preset(current, available.get('HIGH', False))
    keys = [item[0] for item in DEPTH_PRESETS]
    start = (keys.index(current) + 1) % len(keys) if current in keys else 0
    return next((item for item in DEPTH_PRESETS[start:] + DEPTH_PRESETS[:start]
                 if available.get(item[0], False)), None)


def depth_quality_label():
    from . import ai_jobs, runtime_status
    from .runtime_actions import drawing_quality_label
    prefs = ai_jobs.preferences()
    return drawing_quality_label(getattr(prefs, 'ai_depth_quality', 'AUTO'),
        runtime_status.get_status(bpy.path.abspath(prefs.runtime_root)))


def quality_choices():
    from . import ai_jobs, runtime_status
    from .ai_ops import effective_pro_root
    prefs = ai_jobs.preferences()
    available, reason = available_depth_presets(prefs,
        runtime_status.get_status(bpy.path.abspath(prefs.runtime_root)),
        runtime_status.get_pro_status(effective_pro_root(prefs)))
    return prefs, available, reason


def normalize_drawing_quality():
    """Migrate a legacy drawing choice at entry, never while an old task applies."""
    from . import ai_jobs
    from .runtime_actions import selected_depth_preset
    prefs = ai_jobs.preferences()
    if prefs.ai_depth_quality not in {'AUTO', 'STANDARD'}:
        return False
    if any(job.get('auto_request') and job.get('status') not in ai_jobs.TERMINAL
           for job in ai_jobs.JOBS):
        raise ValueError('已有 AI 任务正在处理；任务完成或取消后再切换 Fast')
    _prefs, available, _reason = quality_choices()
    selected = selected_depth_preset(prefs.ai_depth_quality, available.get('HIGH', False))
    apply_quality(prefs, next(item for item in DEPTH_PRESETS if item[0] == selected))
    return True


def apply_quality(prefs, chosen):
    key, _label, size = chosen
    prefs.ai_depth_quality = key
    if key != 'FREE':
        prefs.ai_max_side = size
        prefs.ai_num_tokens = 1200 if key == 'FAST' else 0


class ISB_OT_cutout_cycle_quality(bpy.types.Operator):
    bl_idname = 'isb.cutout_cycle_quality'
    bl_label = '切换生成档位'
    bl_description = '极快 / Fast / Basic / Pro（J）；极快按本地轮廓生成，其余需模型就绪'

    @classmethod
    def poll(cls, context):
        from .cutout_tool import tool_active, _editors
        return (context.mode == 'OBJECT' and context.area and context.area.type == 'VIEW_3D'
                and tool_active(context) and not _editors)

    def execute(self, context):
        global _quality_notice
        from .ai_ops import effective_pro_root
        prefs, available, reason = quality_choices()
        chosen = next_depth_preset(getattr(prefs, 'ai_depth_quality', 'AUTO'), available)
        notice = (prefs.runtime_root, effective_pro_root(prefs), reason)
        if reason and notice != _quality_notice:
            from .feedback import publish
            publish(('已跳过不可用档位：' if chosen else '') + reason)
        _quality_notice = notice if reason else None
        if chosen is None:
            redraw(context)
            return {'CANCELLED'}
        apply_quality(prefs, chosen)
        redraw(context)
        return {'FINISHED'}


class ISB_PG_cutout_settings(bpy.types.PropertyGroup):
    drawing_mode: EnumProperty(name='绘制', items=DRAWING_ITEMS, default='RECTANGLE')
    shape_mode: EnumProperty(name='形状', items=OUTPUT_ITEMS, default='BALLOON')
    show_help: BoolProperty(name='简短提示', default=True)
    perspective: BoolProperty(name='单面透视校正', description='校正圈选的平面；边界不清时用四点折线指定四角', default=False, options=set())
    closure: BoolProperty(name='补面', description='生成时补齐背面与侧壁，复用可见纹理并保留孔洞', default=False, options=set())
    thickness: FloatProperty(name='厚度', default=.06, min=0., max=100., precision=3)
    body_depth_ratio: FloatProperty(name='体块厚度', default=1., min=.05, max=10., precision=3)
    sides: IntProperty(name='多棱柱边数', default=6, min=3, max=64)
    body_kind: EnumProperty(name='形状',items=BODY_ITEMS,default='AUTO',options=set())
    last_body_kind: EnumProperty(name='上次体块形状', items=BODY_ITEMS[1:], default='AUTO', options=set())


def settings(context):
    return context.window_manager.isb_cutout_settings


def redraw(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


class _ToolControl:
    @classmethod
    def poll(cls, context):
        from .cutout_tool import tool_active, _editors
        return (context.mode == 'OBJECT' and context.area and context.area.type == 'VIEW_3D'
                and tool_active(context) and not _editors)


class ISB_OT_cutout_perspective(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_perspective'
    bl_label = '单面透视校正'
    bl_description = 'P 开关：仅校正下一笔圈选的一个平面；复杂边界请用四点折线'

    def execute(self, context):
        state = settings(context)
        state.perspective = not state.perspective
        redraw(context)
        return {'FINISHED'}


class ISB_OT_cutout_quality(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_quality'
    bl_label = '选择生成档位'
    bl_description = '极快按本地轮廓生成，不调用 AI；Fast 使用 S，Basic 使用 B，Pro 使用 L'
    quality: EnumProperty(items=[(key, label, '本地轮廓生成，不调用 AI' if key == 'FREE' else '')
        for key, label, _size in DEPTH_PRESETS], options={'SKIP_SAVE'})

    def execute(self, context):
        prefs, available, reason = quality_choices()
        chosen = next((item for item in DEPTH_PRESETS if item[0] == self.quality), None)
        if chosen is None or not available.get(self.quality, False):
            from .feedback import publish
            publish(reason or '该模型当前未就绪，请在设置中检查', outcome='rejected')
            return {'CANCELLED'}
        apply_quality(prefs, chosen)
        redraw(context)
        return {'FINISHED'}


class ISB_MT_cutout_quality(bpy.types.Menu):
    bl_label = '生成档位'

    def draw(self, context):
        prefs, available, _reason = quality_choices()
        from .runtime_actions import selected_depth_preset
        current = selected_depth_preset(prefs.ai_depth_quality, available.get('HIGH', False))
        pie = self.layout.menu_pie()
        for key, label, _size in DEPTH_PRESETS:
            enabled = available.get(key, False)
            row = pie if enabled else pie.row()
            if not enabled:
                row.enabled = False
            selected = current == key
            row.operator('isb.cutout_quality', text=label, icon='CHECKMARK' if selected else 'NONE',
                         depress=selected).quality = key


class ISB_OT_cutout_quality_menu(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_quality_menu'
    bl_label = '生成档位菜单'
    bl_description = '打开 J 档位的饼菜单（Ctrl+F）'

    def invoke(self, context, event):
        return bpy.ops.wm.call_menu_pie(name='ISB_MT_cutout_quality')


class ISB_OT_cutout_image_menu(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_image_menu'
    bl_label = 'OcTap Image3D 菜单'
    bl_description = '打开当前选中对象的图片操作（Ctrl+D）'

    def invoke(self, context, event):
        return bpy.ops.wm.call_menu_pie(name='ISB_MT_image_pie')


class ISB_OT_cutout_drawing(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_drawing'
    bl_label = '绘制方式'
    bl_description = '选择套索、矩形、折线、圆或椭圆'
    mode: EnumProperty(items=DRAWING_ITEMS, options={'SKIP_SAVE'})

    def execute(self, context):
        settings(context).drawing_mode = self.mode
        redraw(context)
        return {'FINISHED'}


class ISB_OT_cutout_cycle_drawing(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_cycle_drawing'
    bl_label = '切换绘制'
    bl_description = '依次切换套索、矩形、折线、圆、椭圆（Shift+Q）'

    def execute(self, context):
        state = settings(context)
        modes = [item[0] for item in DRAWING_ITEMS]
        state.drawing_mode = modes[(modes.index(state.drawing_mode) + 1) % len(modes)]
        redraw(context)
        return {'FINISHED'}


class ISB_OT_cutout_cycle_body(_ToolControl,bpy.types.Operator):
    bl_idname='isb.cutout_cycle_body'
    bl_label='切换形状'
    bl_description='在体块模式中循环自动、柱体、锥体、罐体、球、方柱、多棱柱、房屋（O）'

    @classmethod
    def poll(cls,context):
        from .cutout_tool import _editors
        return (_ToolControl.poll(context) and not _editors
                and getattr(settings(context), 'body_kind', 'FREE') != 'FREE')

    def execute(self,context):
        state=settings(context)
        if state.body_kind == 'FREE':
            return {'CANCELLED'}
        choices=selectable_body_kinds()
        index=choices.index(state.body_kind) if state.body_kind in choices else -1
        state.body_kind=choices[(index+1)%len(choices)]
        state.last_body_kind=state.body_kind
        redraw(context)
        return {'FINISHED'}


class ISB_OT_cutout_body_mode(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_body_mode'
    bl_label = '体块'
    bl_description = '进入体块模式并恢复上次形状，默认自动；O 切换体块形状'

    def execute(self, context):
        state = settings(context)
        choices = selectable_body_kinds()
        previous = (state.body_kind if state.body_kind != 'FREE'
                    else getattr(state, 'last_body_kind', 'AUTO'))
        state.body_kind = previous if previous in choices else 'AUTO'
        state.last_body_kind = state.body_kind
        redraw(context)
        return {'FINISHED'}


class ISB_OT_cutout_body_shape(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_body_shape'
    bl_label = '选择体块形状'
    bl_description = '自动选择生成方式，或手动指定下一笔形态；草稿完成前不能切换'
    kind: EnumProperty(items=BODY_ITEMS[1:], options={'SKIP_SAVE'})

    def execute(self, context):
        if self.kind == 'GENERATE':
            from .cutout_tool import cancel_editors
            cancel_editors()
            bpy.ops.wm.tool_set_by_id(name='builtin.select_box')
            return bpy.ops.isb.open_generation('EXEC_DEFAULT')
        if self.kind not in available_body_kinds():
            self.report({'INFO'}, '该形状当前不可用，请检查对应模型和 GPU 设置')
            return {'CANCELLED'}
        state = settings(context)
        state.body_kind = self.kind
        state.last_body_kind = self.kind
        redraw(context)
        return {'FINISHED'}


class ISB_MT_cutout_body_shapes(bpy.types.Menu):
    bl_label = '体块'

    def draw(self, context):
        pie = self.layout.menu_pie()
        choices = available_body_kinds()
        icons = {'AUTO': 'VIEWZOOM', 'ROUND': 'MESH_CYLINDER', 'SPHERE': 'MESH_UVSPHERE',
                 'SQUARE': 'MESH_CUBE', 'HOUSE': 'HOME', 'CYLINDER': 'MESH_CYLINDER',
                 'CONE': 'MESH_CONE', 'PRISM': 'MESH_CYLINDER', 'GENERATE': 'OUTLINER_OB_MESH'}
        current = settings(context).body_kind
        for kind, label, _description, _id in BODY_ITEMS[1:]:
            if kind in choices and kind != 'GENERATE':
                # A pie has eight directions. Keep the optional ninth action
                # in the eighth direction instead of silently dropping it.
                slot = pie.column() if kind == 'HOUSE' and 'GENERATE' in choices else pie
                slot.operator('isb.cutout_body_shape', text=label, icon=icons[kind],
                              depress=current == kind).kind = kind
                if kind == 'HOUSE' and 'GENERATE' in choices:
                    slot.operator('isb.cutout_body_shape', text='完整生成', icon=icons['GENERATE'],
                                  depress=current == 'GENERATE').kind = 'GENERATE'


class ISB_OT_cutout_sides(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_sides'
    bl_label = '调整多棱柱边数'
    bl_description = '滚轮调整下一笔多棱柱边数（3–64），绘制时仍可调整'
    delta: IntProperty(default=1, min=-1, max=1, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return _ToolControl.poll(context) and settings(context).body_kind == 'PRISM'

    def execute(self, context):
        state = settings(context)
        state.sides = max(3, min(64, state.sides + self.delta))
        redraw(context)
        return {'FINISHED'}


class ISB_OT_cutout_shape_menu(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_shape_menu'
    bl_label = '形状菜单'
    bl_description = '打开形态菜单（C）；自动为默认，也可指定形状，O 循环切换'

    def invoke(self, context, event):
        return bpy.ops.wm.call_menu_pie(name='ISB_MT_cutout_body_shapes')


class ISB_OT_cutout_output(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_output'
    bl_label = '剪出形状'
    bl_description = '选择下一笔基础模式；草稿完成前不能切换'
    shape: EnumProperty(items=OUTPUT_ITEMS, options={'SKIP_SAVE'})

    def execute(self, context):
        state = settings(context)
        state.shape_mode = self.shape
        if state.body_kind != 'FREE':
            state.last_body_kind = state.body_kind
        state.body_kind = 'FREE'
        redraw(context)
        return {'FINISHED'}


class ISB_OT_cutout_cycle_output(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_cycle_output'
    bl_label = '切换模式'
    bl_description = '自动 / 平面 / 加厚 / 鼓起 / 深度加厚 / 深度对称（Shift+F）'

    def execute(self, context):
        state = settings(context)
        if state.body_kind != 'FREE':
            state.last_body_kind = state.body_kind
            state.body_kind = 'FREE'
            state.shape_mode = 'FLAT'
        else:
            modes = [item[0] for item in OUTPUT_ITEMS]
            index = modes.index(state.shape_mode)
            if index + 1 < len(modes):
                state.shape_mode = modes[index + 1]
            else:
                state.body_kind = 'AUTO'
        redraw(context)
        return {'FINISHED'}


class ISB_MT_cutout_defaults(bpy.types.Menu):
    bl_label = '剪出形状'

    def draw(self, context):
        pie = self.layout.menu_pie()
        for mode, label, icon in [('FLAT', '平面', 'MESH_PLANE'), ('SOLID', '加厚', 'MOD_SOLIDIFY'),
                                 ('DEPTH_SYMMETRIC', '深度对称', 'MOD_DISPLACE'),
                                 ('DEPTH_SOLID', '深度加厚', 'MOD_DISPLACE'), ('BALLOON', '鼓起', 'SPHERE')]:
            pie.operator('isb.cutout_output', text=label, icon=icon).shape = mode
        pie.operator('isb.cutout_body_shape', text='自动', icon='VIEWZOOM').kind = 'AUTO'


class ISB_OT_cutout_action(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_action'
    bl_label = '图片操作'
    bl_description = '处理当前参考图，完成后可以继续剪出'
    bl_options = {'UNDO'}
    action: EnumProperty(items=[('CUT', '剪出', ''), ('PLANE', '转换为平面', ''),
                                ('DEPTH', '深度平面', ''), ('BACKGROUND', '去背景', ''), ('TERRAIN', '地形', '')], options={'SKIP_SAVE'})

    def execute(self, context):
        from .cutout_tool import target
        ref = target(context)
        if ref is None:
            self.report({'WARNING'}, '请先选中图片参考')
            return {'CANCELLED'}
        if self.action == 'CUT':
            return {'CANCELLED'}
        if self.action == 'TERRAIN':
            bpy.ops.isb.terrain('EXEC_DEFAULT',reference_name=ref.name)
            return {'CANCELLED'}
        if self.action == 'PLANE':
            # The existing operator owns mesh creation and its single undo step.
            for obj in context.selected_objects:
                obj.select_set(False)
            ref.select_set(True)
            context.view_layer.objects.active = ref
            return bpy.ops.isb.use_reference('EXEC_DEFAULT', hide_reference=False)
        bpy.ops.isb.reference_ai('EXEC_DEFAULT', reference_name=ref.name, path_uv='[]',
            operation='background' if self.action == 'BACKGROUND' else 'depth', shape='FLAT',
            thickness=settings(context).thickness)
        # Only the plane branch changes geometry here. AI commits its own undo
        # after inference; do not insert an empty step while queuing a request.
        return {'CANCELLED'}


class ISB_OT_cutout_reset(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_reset'
    bl_label = '恢复默认'
    bl_description = '恢复矩形、自动生成、默认厚度与边长 0.025（K）；保留 AI 档位'

    def execute(self, context):
        state = settings(context)
        state.drawing_mode = 'RECTANGLE'
        state.shape_mode = 'BALLOON'
        state.body_kind = 'AUTO'
        state.last_body_kind = 'AUTO'
        state.thickness = .06
        state.body_depth_ratio = 1.
        state.sides = 6
        state.perspective = False
        state.closure = False
        from . import ai_jobs
        ai_jobs.preferences().edge_length = .025
        redraw(context)
        return {'FINISHED'}


class ISB_OT_cutout_help(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_help'
    bl_label = '快捷键提示'
    bl_description = '展开或收起视口快捷键提示（H）'

    def execute(self, context):
        state = settings(context)
        state.show_help = not state.show_help
        redraw(context)
        return {'FINISHED'}


class ISB_OT_cutout_view(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_view'
    bl_label = '正对图片'
    bl_description = '让视图正对图片并摆正、居中，图片的原始变换保持不变（W）'

    def execute(self, context):
        from .cutout_tool import target
        from .reference_view import frame
        from .error_reporting import report_error
        try:
            frame(context, target(context))
            redraw(context)
        except Exception as exc:
            report_error(self, exc)
            return {'CANCELLED'}
        return {'FINISHED'}


def thickness_control(context):
    """Describe F's live parameter without changing a mesh or starting work."""
    from .nodes_builder import shape_modifiers, get_shape_input
    state, obj = settings(context), context.active_object
    if obj is not None and obj.type == 'MESH' and obj.isb.managed:
        if obj.library or obj.override_library or obj.data.library:
            raise ValueError('请先将对象转为本地')
        kind = obj.isb.geometry_type
        if kind == 'BODY':
            from .body_ops import parameters
            return dict(domain='BODY', key='depth_ratio', value=parameters(obj)['depth_ratio'],
                        low=.05, high=10., label='体块厚度', obj=obj, modifier=None)
        if kind == 'PERSPECTIVE':
            from .perspective_ops import thickness_modifier
            modifier = thickness_modifier(obj)
            return dict(domain='PERSPECTIVE', key='thickness', value=modifier.thickness,
                        low=0., high=max(100., modifier.thickness), label='单面厚度', obj=obj, modifier=modifier)
        if kind == 'GENERATED':
            if abs(obj.scale.z) < 1e-8 or obj.lock_scale[2]:
                raise ValueError('请先解除深度缩放锁定，并将局部 Z 缩放恢复为非零')
            return dict(domain='GENERATED', key='scale_z', value=abs(obj.scale.z),
                        low=.001, high=max(100., abs(obj.scale.z)), label='局部深度缩放', obj=obj, modifier=None)
        if kind == 'SHAPE':
            modifiers = shape_modifiers(obj)
            if len(modifiers) != 1:
                raise ValueError('请保留一个未修改的形状修改器')
            modifier = modifiers[0]
            mode = get_shape_input(modifier, 'mode')
            paired = None
            high = 100.
            if mode == 2:
                paired = {key: get_shape_input(modifier, key) for key in ('inflate', 'depth_strength')}
                key = ('depth_strength' if obj.get('isb_has_depth') and paired['depth_strength'] > 0 else
                       'inflate' if paired['inflate'] > 0 else
                       'depth_strength' if obj.get('isb_has_depth') else 'inflate')
                if paired[key] > 0:
                    high = min(100., paired[key] * min(100. / value for value in paired.values() if value > 0))
            else:
                key = 'thickness'
            label = '对称厚度' if mode == 2 and obj.get('isb_has_depth') else {'thickness':'厚度', 'inflate':'鼓起厚度', 'depth_strength':'深度厚度'}[key]
            return dict(domain='SHAPE', key=key, value=get_shape_input(modifier, key),
                        low=0., high=high, label=label, obj=obj, modifier=modifier, mode=mode,
                        paired=paired)
    key = 'body_depth_ratio' if state.body_kind != 'FREE' and not getattr(state, 'perspective', False) else 'thickness'
    return dict(domain='NEXT', key=key, value=getattr(state, key),
                low=.05 if key == 'body_depth_ratio' else 0., high=10. if key == 'body_depth_ratio' else 100.,
                label=('下次自动厚度' if state.body_kind == 'AUTO' else '下次体块厚度')
                    if key == 'body_depth_ratio' else '下次厚度', obj=None, modifier=None,
                shape_mode=getattr(state, 'shape_mode', 'BALLOON'))


class ISB_OT_cutout_thickness(_ToolControl, bpy.types.Operator):
    bl_idname = 'isb.cutout_thickness'
    bl_label = '调整厚度'
    bl_description = '左右移动调整厚度，单击确认，Esc 取消；Shift 精调（F）'
    bl_options = {'UNDO', 'BLOCKING'}

    def invoke(self, context, event):
        try:
            self.control = thickness_control(context)
            self.obj, self.modifier = self.control['obj'], self.control['modifier']
            if self.control['domain'] == 'BODY':
                from .body_ops import _editable, edit_pending, parameters
                _editable(self.obj)
                if edit_pending(self.obj.session_uid):
                    raise ValueError('体块参数正在应用，请完成后再调厚度')
                self.body_parameters = parameters(self.obj)
            self.original_scale = self.obj.scale.copy() if self.obj is not None else None
            self.object_uid = self.obj.session_uid if self.obj is not None else None
            self.scene = context.scene
        except (AttributeError, ReferenceError, RuntimeError, ValueError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.original = self.control['value']
        self.value = self.original
        self.previous_x = event.mouse_x
        self.area = context.area
        self.region = context.region
        self.window = context.window
        self.scale = min(4., max(.5, float(context.preferences.system.ui_scale)))
        margin = min(80 * self.scale, self.region.width / 3, self.region.height / 3)
        self.center = (max(margin, min(self.region.width - margin, event.mouse_x - self.region.x)),
                       max(margin, min(self.region.height - margin, event.mouse_y - self.region.y)))
        self.workspace = context.workspace
        self.finished = False
        self.handler = bpy.types.SpaceView3D.draw_handler_add(self.draw_overlay, (), 'WINDOW', 'POST_PIXEL')
        from .cutout_tool import _editors
        _editors.append(self)
        context.window_manager.modal_handler_add(self)
        self._status()
        self.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def overlay_state(self):
        """A screen-space magnitude cue, not a world-space thickness measurement."""
        x, y = self.center
        limit = max(2., min(self.region.width * .3, self.region.height * .3,
                           x - 8, self.region.width - x - 8, y - 34 * self.scale,
                           self.region.height - y - 8))
        radius = min(limit, max(2 * self.scale, self.value * 800 * self.scale))
        label = self.control['label'] + f' {self.value:.3f}'
        return {'value': self.value, 'radius': radius, 'center': self.center, 'label': label}

    def draw_overlay(self):
        if (self.finished or bpy.context.window != self.window or bpy.context.area != self.area
                or bpy.context.region != self.region):
            return
        import blf
        import gpu
        from gpu_extras.batch import batch_for_shader
        state = self.overlay_state()
        x, y = state['center']
        radius = state['radius']
        points = [(x + math.cos(i * math.tau / 96) * radius,
                   y + math.sin(i * math.tau / 96) * radius) for i in range(97)]
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        circle = batch_for_shader(shader, 'LINE_STRIP', {'pos': points})
        try:
            gpu.state.blend_set('ALPHA')
            shader.bind()
            gpu.state.line_width_set(4.)
            shader.uniform_float('color', (0., 0., 0., .55))
            circle.draw(shader)
            gpu.state.line_width_set(2.)
            shader.uniform_float('color', (.32, .87, .92, 1.))
            circle.draw(shader)
        finally:
            gpu.state.line_width_set(1.)
            gpu.state.blend_set('NONE')
        blf.size(0, 14 * self.scale)
        width, _height = blf.dimensions(0, state['label'])
        text_x = max(8., min(self.region.width - width - 8., x - width / 2))
        blf.enable(0, blf.SHADOW)
        try:
            blf.shadow(0, 3, 0., 0., 0., .8)
            blf.shadow_offset(0, 1, -1)
            blf.color(0, .32, .87, .92, 1.)
            blf.position(0, text_x, max(8., y - radius - 24 * self.scale), 0)
            blf.draw(0, state['label'])
        finally:
            blf.disable(0, blf.SHADOW)

    def _status(self):
        self.workspace.status_text_set(f"{self.control['label']} {self.value:.3f} · 左右调整 · Shift 精调 · 单击确认 · Esc 取消")

    def _apply(self, context, value):
        from .nodes_builder import set_shape_inputs
        domain, key = self.control['domain'], self.control['key']
        if domain == 'SHAPE':
            values = {key: value}
            if self.control.get('paired') is not None:
                values = ({name: original * value / self.original
                           for name, original in self.control['paired'].items()} if self.original > 0
                          else dict(self.control['paired'], **values))
            if self.control['mode'] == 0:
                # A flat surface gains a back plate only while increasing F.
                # Esc restores both the original flat mode and its parameter.
                values['mode'] = 1 if value > 0 else 0
            set_shape_inputs(self.modifier, **values)
            self.obj.update_tag()
        elif domain == 'BODY':
            # Constant-time preview, independent of mesh density. Geometry is
            # rebuilt once on confirmation, preserving native body parameters.
            self.obj.scale.z = self.original_scale.z * value / self.original
        elif domain == 'PERSPECTIVE':
            self.modifier.thickness = value
            self.obj.update_tag()
        elif domain == 'GENERATED':
            self.obj.scale.z = math.copysign(value, self.original_scale.z)
        else:
            state = settings(context)
            setattr(state, key, value)
            if key == 'thickness' and self.control['shape_mode'] == 'FLAT':
                state.shape_mode = 'SOLID' if value > 0 else 'FLAT'
        self.area.tag_redraw()

    def _restore(self, context):
        if self.control['domain'] in {'BODY', 'GENERATED'}:
            self.obj.scale = self.original_scale
        else:
            self._apply(context, self.original)
            if self.control['domain'] == 'SHAPE':
                from .nodes_builder import set_shape_inputs
                set_shape_inputs(self.modifier, mode=self.control['mode'])
            elif self.control['domain'] == 'NEXT':
                settings(context).shape_mode = self.control['shape_mode']

    def _commit(self, context):
        if self.value == self.original:
            self._restore(context)
            return
        if self.control['domain'] == 'BODY':
            from .body_ops import rebuild_body
            self.obj.scale = self.original_scale
            if self.value != self.original:
                rebuild_body(self.obj, dict(self.body_parameters, depth_ratio=self.value))

    def finish(self):
        if self.finished:
            return
        self.finished = True
        if self.handler is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self.handler, 'WINDOW')
            except (ReferenceError, RuntimeError, ValueError):
                pass
            self.handler = None
        from .cutout_tool import _editors
        if self in _editors:
            _editors.remove(self)
        try:
            self.workspace.status_text_set(None)
            self.area.tag_redraw()
        except (ReferenceError, RuntimeError):
            pass

    def cancel(self, context):
        if not self.finished:
            try:
                self._restore(context)
            finally:
                self.finish()

    def modal(self, context, event):
        if self.finished:
            return {'CANCELLED'}
        try:
            from .cutout_tool import tool_active
            if (event.type == 'WINDOW_DEACTIVATE' or context.window != self.window
                    or context.scene != self.scene or context.mode != 'OBJECT'
                    or self.area.type != 'VIEW_3D' or not tool_active(context)
                    or (self.obj is not None and (context.active_object != self.obj
                        or self.obj.session_uid != self.object_uid))):
                self.cancel(context)
                return {'CANCELLED'}
            if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
                self.cancel(context)
                return {'CANCELLED'}
            if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
                self._commit(context)
                self.finish()
                return {'FINISHED'} if self.value != self.original else {'CANCELLED'}
            if event.type == 'MOUSEMOVE':
                step = (.0001 if event.shift else .001) * (10 if self.control['key'] in
                    {'depth_ratio', 'body_depth_ratio', 'scale_z', 'inflate', 'depth_strength'} else 1)
                self.value = max(self.control['low'], min(self.control['high'],
                    self.value + (event.mouse_x - self.previous_x) * step))
                self.previous_x = event.mouse_x
                self._apply(context, self.value)
                self._status()
            return {'RUNNING_MODAL'}
        except (ReferenceError, RuntimeError, ValueError) as exc:
            self.report({'WARNING'}, str(exc))
            try:
                self._restore(context)
            except (ReferenceError, RuntimeError, ValueError):
                pass
            finally:
                self.finish()
            return {'CANCELLED'}


def register_settings():
    bpy.types.WindowManager.isb_cutout_settings = PointerProperty(type=ISB_PG_cutout_settings)


def unregister_settings():
    if hasattr(bpy.types.WindowManager, 'isb_cutout_settings'):
        del bpy.types.WindowManager.isb_cutout_settings


CLASSES = (ISB_PG_cutout_settings, ISB_OT_cutout_perspective, ISB_OT_cutout_cycle_quality, ISB_OT_cutout_drawing, ISB_OT_cutout_cycle_drawing, ISB_OT_cutout_output,
           ISB_OT_cutout_quality, ISB_MT_cutout_quality, ISB_OT_cutout_quality_menu, ISB_OT_cutout_image_menu,
           ISB_OT_cutout_cycle_output, ISB_OT_cutout_cycle_body, ISB_OT_cutout_body_mode,
           ISB_OT_cutout_body_shape, ISB_MT_cutout_body_shapes, ISB_OT_cutout_shape_menu, ISB_OT_cutout_sides,
           ISB_MT_cutout_defaults, ISB_OT_cutout_action, ISB_OT_cutout_reset,
           ISB_OT_cutout_help, ISB_OT_cutout_view, ISB_OT_cutout_thickness)
