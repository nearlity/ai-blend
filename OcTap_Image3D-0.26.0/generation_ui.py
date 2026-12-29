"""Direct image generation, independent of cutout selection and scene objects."""
from pathlib import Path
import time
import uuid

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from . import generation_draft as drafts
from .runtime.multiview_inputs import VIEWS

LABELS = dict(front='主图', back='背面', left='左侧', right='右侧')


def engine_changed(draft, context):
    draft.texture_method = 'SOURCE' if draft.engine in {'PIXAL','TRELLIS2'} else 'PAINT'
    drafts.changed(draft, context)


def paint_engine_changed(draft, context):
    if draft.paint_engine in {'HUNYUAN20', 'HUNYUAN21'}:
        draft['_hunyuan_paint_engine'] = draft.paint_engine
    drafts.changed(draft, context)


def set_paint_family(draft, value):
    # Keep the old serialized engine IDs and remember the chosen Hunyuan tier.
    if draft.paint_engine in {'HUNYUAN20', 'HUNYUAN21'}:
        draft['_hunyuan_paint_engine'] = draft.paint_engine
    previous = draft.get('_hunyuan_paint_engine', 'HUNYUAN21')
    draft.paint_engine = ('PIXAL' if value == 1 else
                          previous if previous in {'HUNYUAN20', 'HUNYUAN21'} else 'HUNYUAN21')


def refine_target(draft,obj):
    if not obj or obj.type!='MESH':return draft.refine_faces
    if draft.refine_resize and draft.refine_target_uuid==obj.isb.object_uuid:
        return draft.refine_faces
    return len(obj.data.polygons)


def set_refine_target(draft,obj,value):
    if not obj or obj.type!='MESH':return
    value=max(1000,min(2000000,int(value)))
    draft.refine_target_uuid=obj.isb.object_uuid
    draft.refine_faces=value
    draft.refine_resize=value!=len(obj.data.polygons)


class ISB_generation_draft(bpy.types.PropertyGroup):
    sidebar_mode: EnumProperty(items=[('GENERATE','Generate 3D','从图片生成完整模型'),('CUTOUT','Cutout 3D','从图片圈出对象并调整厚度')], default='GENERATE')
    show_local_ai: BoolProperty(default=False)
    show_images: BoolProperty(default=True)
    show_settings: BoolProperty(default=True)
    show_refine: BoolProperty(name='模型细化', default=False, description='显示模型细化参数；点击细化模型才执行')
    show_enhance: BoolProperty(name='细节处理', default=True)
    enhance_model: BoolProperty(name='自动细化模型', default=False,
        description='生成后用 Hi3D 细化真实几何，再按贴图设置绘制；会改变网格与 UV，可恢复原模型')
    enhance_texture: BoolProperty(name='自动绘制贴图', description='生成或模型细化后用所选 Hunyuan / Pixal3D 绘制贴图；关闭时保留原生贴图或投射原图',
        get=lambda self:self.texture_method=='PAINT',
        set=lambda self,value:setattr(self,'texture_method','PAINT' if value else 'SOURCE'))
    show_texture_tools: BoolProperty(name='增强贴图', default=False, description='显示已有贴图的细节增强；点击增强贴图才执行')
    flux_quality: EnumProperty(name='贴图增强质量',items=[('FAST','快速','六视角增强'),('HIGH','高','每视角重叠分块增强')],default='FAST')
    refine_quality: EnumProperty(name='增强质量', items=[('512','快速',''),('1024','高',''),('1536','超高','')], default='1024')
    refine_repaint: BoolProperty(name='增强后重绘贴图', default=False)
    refine_advanced: BoolProperty(name='增强设置',default=False)
    refine_mode: EnumProperty(name='细化方式',items=[('SHAPE','仅模型','Hi3D 细化几何，输出白模；可随后绘制贴图'),
        ('REPAINT','同时重绘贴图','Hi3D 细化几何后，用所选贴图引擎重新绘制')],
        get=lambda self:1 if self.refine_repaint else 0,
        set=lambda self,value:setattr(self,'refine_repaint',value==1))
    refine_resize: BoolProperty(name='调整面数',default=False)
    refine_budget: EnumProperty(name='增强面数',items=[('500000','50万',''),('1000000','100万',''),('CUSTOM','自定义','')],default='500000')
    refine_faces: IntProperty(name='增强目标面数',default=500000,min=1000,max=2000000,
        description='增强输出面数上限，不改生成设置；源细节不足时不额外细分')
    refine_target_uuid: StringProperty(default='',options={'HIDDEN','SKIP_SAVE'})
    refine_display_faces: IntProperty(name='增强面数',min=1000,max=2000000,
        get=lambda self:refine_target(self,bpy.context.active_object),
        set=lambda self,value:set_refine_target(self,bpy.context.active_object,value))
    refine_face_input: StringProperty(default='',options={'HIDDEN','SKIP_SAVE'})
    show_cutout_images: BoolProperty(default=True)
    show_cutout_settings: BoolProperty(default=True)
    draft_id: StringProperty(options={'HIDDEN'})
    revision: IntProperty(default=1, min=1, options={'HIDDEN'})
    intent_id: StringProperty(options={'HIDDEN'})
    job_id: StringProperty(options={'HIDDEN'})
    detail: StringProperty(options={'HIDDEN'})
    actual_engine: StringProperty(options={'HIDDEN'})
    started: FloatProperty(options={'HIDDEN'})
    front: StringProperty(subtype='FILE_PATH', update=drafts.changed)
    back: StringProperty(subtype='FILE_PATH', update=drafts.changed)
    left: StringProperty(subtype='FILE_PATH', update=drafts.changed,
        description='从主图画面左边观察同一物体：左侧 ← 物体 → 右侧；竖直方向不变')
    right: StringProperty(subtype='FILE_PATH', update=drafts.changed,
        description='从主图画面右边观察同一物体：左侧 ← 物体 → 右侧；竖直方向不变')
    front_preview: PointerProperty(type=bpy.types.Image)
    back_preview: PointerProperty(type=bpy.types.Image)
    left_preview: PointerProperty(type=bpy.types.Image)
    right_preview: PointerProperty(type=bpy.types.Image)
    engine: EnumProperty(name='引擎', items=[('TRIPOSR','TripoSR','快速形状，仅主图',1),
        ('HUNYUAN','Hunyuan','支持 1–4 张图；开启贴图后接续所选 Paint 引擎',2),
        ('PIXAL','Pixal3D','形状与原生 PBR 贴图；主图或完整四图',3),
        ('TRELLIS2','TRELLIS.2','快速完整模型与原生 PBR；仅主图',4)], default='HUNYUAN', update=engine_changed)
    quality: EnumProperty(name='质量', items=[('FAST','快速',''),('HIGH','高',''),('ULTRA','超高','')],
        default='HIGH', update=drafts.changed)
    view_policy: EnumProperty(name='建模输入',items=[('ALL','全部视图','使用主图和补充视图'),
        ('FRONT','仅用主图','本次只用主图生成形状和初始贴图，补图仍保留在面板；适合视图姿态冲突、出现重复结构时重试')],
        default='ALL',update=drafts.changed)
    max_faces: IntProperty(name='目标面数', default=100000, min=1000, max=2000000, update=drafts.changed,
        description='超过源网格实际面数时保留原始面数，不额外细分')
    shape_kind: EnumProperty(name='形状',items=[('AUTO','自动','仅修正可靠的规则主体'),
        ('SPHERE','球体','保留切口与孔洞，修正球体厚度'),('CYLINDER','柱体','稳定中轴与圆截面'),
        ('ROUND','罐体','保留口沿、肩腹与附件'),('OFF','保持原始','保留模型原始形状')],default='AUTO',update=drafts.changed)
    shape_strength: FloatProperty(name='修正强度',default=1.,min=0.,max=1.,update=drafts.changed)
    texture: BoolProperty(name='贴图', default=True, update=drafts.changed)
    texture_mode: EnumProperty(name='Texture',items=[('ON','On','生成颜色贴图和受光材质'),('OFF','Off','只生成几何')],
        get=lambda self:0 if self.texture else 1,set=lambda self,value:setattr(self,'texture',value==0))
    texture_method: EnumProperty(items=[('SOURCE','原图','投射原图颜色'),('PAINT','Paint','自动重绘侧背颜色，保持模型形状')],
        default='PAINT',update=drafts.changed)
    paint_engine: EnumProperty(name='Paint 引擎',items=[
        ('HUNYUAN20','2.0','Hunyuan Paint 2.0 Turbo：最快，仅颜色',1),
        ('HUNYUAN21','2.1 PBR','Hunyuan Paint 2.1：补全侧背，含金属度/粗糙度',2),
        ('PIXAL','Pixal3D','像素对齐上色，含金属度/粗糙度',3)],
        default='HUNYUAN21',update=paint_engine_changed)
    paint_family: EnumProperty(name='贴图绘制',items=[('HUNYUAN','Hunyuan','快速使用 2.0 Turbo，高使用 2.1 PBR'),
        ('PIXAL','Pixal3D','使用 Pixal3D 的贴图生成流程')],
        get=lambda self:1 if self.paint_engine=='PIXAL' else 0,
        set=lambda self,value:set_paint_family(self,value))
    texturing: EnumProperty(name='贴图',items=[('ON','原图','生成模型和原图贴图'),
        ('PAINT','Paint','生成模型后自动完成 Paint，侧背为 AI 推测'),('OFF','关闭','只生成模型')],
        get=lambda self:2 if not self.texture else (1 if self.texture_method=='PAINT' else 0),
        set=lambda self,value:_set_texturing(self,value))
    seed: IntProperty(name='种子', default=12345, min=0, update=drafts.changed)
    advanced: BoolProperty(name='高级', default=False)
    show_history: BoolProperty(name='历史结果', default=False)
    show_material: BoolProperty(name='MATERIAL', default=True)
    show_empty_views: BoolProperty(name='补充视图', default=False)
    texture_resolution: EnumProperty(name='贴图分辨率', items=[('1024','1K',''),('2048','2K',''),('4096','4K','')], default='2048', update=drafts.changed)
    remove_background: BoolProperty(name='自动去背景', default=True, update=drafts.changed)
    align_pose: BoolProperty(name='微调单图姿态', default=False, update=drafts.changed,
        description='仅 TripoSR：最多 15° 轮廓拟合；默认保持竖直')


def _set_texturing(draft,value):
    draft.texture=value!=2
    if value!=2:draft.texture_method='PAINT' if value==1 else 'SOURCE'


def texture_label(draft):
    if draft.texture_method == 'SOURCE':
        return (('TRELLIS.2' if draft.engine=='TRELLIS2' else 'Pixal3D')+' 原生 PBR') if draft.engine in {'PIXAL','TRELLIS2'} else '仅原图投射，不补全背面'
    return '补全贴图 · '+{'HUNYUAN20':'2.0','HUNYUAN21':'2.1 PBR','PIXAL':'Pixal3D'}[draft.paint_engine]


class ISB_OT_generation_image(bpy.types.Operator):
    bl_idname = 'isb.generation_image'
    bl_label = '添加图片'
    bl_options = {'REGISTER', 'UNDO'}
    view: EnumProperty(items=[(v,LABELS[v],'') for v in VIEWS], default='front')
    action: EnumProperty(items=[('FILE','添加',''),('REMOVE','移除',''),('PASTE','从剪贴板','')], default='FILE')
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default='*.png;*.jpg;*.jpeg', options={'HIDDEN'})

    @classmethod
    def description(cls, context, properties):
        if properties.action == 'PASTE':return '从剪贴板读取图片'
        if properties.view in ('left','right'):
            return ('从主图画面左侧观察物体' if properties.view=='left' else '从主图画面右侧观察物体') + '；保持竖直方向'
        return '选择同一物体的' + LABELS[properties.view]

    def invoke(self, context, event):
        if self.action != 'FILE':
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            draft = context.scene.isb_generation
            if self.action == 'REMOVE':
                setattr(draft, self.view, '')
                setattr(draft, self.view+'_preview', None)
            elif self.action == 'PASTE':
                from .adapters import clipboard
                from .runtime.data_paths import subdirectory
                payload = clipboard.read_image()
                if not payload:
                    raise ValueError('剪贴板没有图片')
                if payload['kind'] == 'file':
                    drafts.select_image(context.scene, self.view, payload['path'])
                else:
                    directory = subdirectory('inputs') / uuid.uuid4().hex
                    directory.mkdir()
                    path = directory / 'clipboard.png'
                    path.write_bytes(clipboard.validate_png(payload['data']))
                    setattr(draft, self.view, str(path))
                    drafts.refresh_preview(draft, self.view, path)
            else:
                drafts.select_image(context.scene, self.view, bpy.path.abspath(self.filepath))
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_generate_images(bpy.types.Operator):
    bl_idname = 'isb.generate_images'
    bl_label = 'Generate 3D'
    bl_description = '使用主图和已添加的补充视图生成完整物体'

    def execute(self, context):
        try:
            drafts.start(context)
        except Exception as exc:
            context.scene.isb_generation.detail = str(exc)
            if str(exc).startswith('请先安装') and context.area and context.area.type=='VIEW_3D':
                from . import settings_page
                settings_page.navigate(context,'install')
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_cancel_generation(bpy.types.Operator):
    bl_idname = 'isb.cancel_generation'
    bl_label = '取消'

    def execute(self, context):
        drafts.cancel_current(context.scene.isb_generation)
        return {'FINISHED'}


class ISB_OT_open_generation(bpy.types.Operator):
    bl_idname = 'isb.open_generation'
    bl_label = 'Image to 3D'

    def execute(self, context):
        context.scene.isb_generation.sidebar_mode='GENERATE'
        candidates = [(window, area) for window in context.window_manager.windows
                      for area in window.screen.areas if area.type == 'VIEW_3D']
        if context.area and context.area.type == 'VIEW_3D':
            candidates.insert(0, (context.window, context.area))
        if candidates:
            window, area = candidates[0]
            area.spaces.active.show_region_ui = True
            area.tag_redraw()
            attempts = [0]
            def select_panel():
                try:
                    if area not in list(window.screen.areas) or area.type != 'VIEW_3D':return None
                    region = next((r for r in area.regions if r.type == 'UI'), None)
                    if region:
                        region.active_panel_category = 'OcTap Image3D'
                        area.tag_redraw()
                        return None
                except (AttributeError, TypeError):
                    pass
                except ReferenceError:
                    return None
                attempts[0] += 1
                return .1 if attempts[0]<10 else None
            # Blender creates the category list only after the first sidebar draw.
            bpy.app.timers.register(select_panel, first_interval=.1)
        else:
            self.report({'INFO'}, '按 N → OcTap Image3D → Generate 3D')
        return {'FINISHED'}


def _slot(layout, draft, view, large=False):
    from .generation_style import icon
    box = layout.column(align=True)
    label = box.row()
    label.alignment = 'CENTER'
    label.label(text=LABELS[view])
    image = getattr(draft, view+'_preview') if getattr(draft,view) else None
    preview=box.row();preview.alignment='CENTER'
    if image and image.preview:
        preview.template_icon(icon_value=image.preview.icon_id, scale=8 if large else 3.2)
    else:
        preview.template_icon(icon_value=icon(view),scale=8 if large else 3.2)
    row = box.row(align=True)
    row.scale_y=1.15
    op = row.operator('isb.generation_image', text='更换' if getattr(draft,view) else '添加',
                      icon='FILE_FOLDER' if getattr(draft,view) or large else 'ADD')
    op.view = view
    if large:
        op = row.operator('isb.generation_image', text='', icon='PASTEDOWN')
        op.view, op.action = view, 'PASTE'
    if getattr(draft,view):
        op = row.operator('isb.generation_image', text='', icon='X')
        op.view, op.action = view, 'REMOVE'


def availability(draft):
    from . import ai_jobs,ai_ops,runtime_status
    prefs=ai_jobs.preferences()
    state=runtime_status.get_hunyuan_status(ai_ops.effective_hunyuan_root(prefs))
    gen=runtime_status.get_gen_status(ai_ops.effective_gen_root(prefs))
    if state.get('scanned_at') is None:state=runtime_status.get_hunyuan_status(ai_ops.effective_hunyuan_root(prefs),refresh=True)
    if gen.get('scanned_at') is None:gen=runtime_status.get_gen_status(ai_ops.effective_gen_root(prefs),refresh=True)
    if draft.engine=='TRELLIS2':
        state=runtime_status.get_trellis2_status(prefs.trellis2_runtime_root.strip() or 'unset')
        return ('' if state['depth']['installed'] else '连接 TRELLIS.2 资源'),not prefs.ai_use_gpu
    if draft.engine=='PIXAL':
        pixal=runtime_status.get_pixal_status(prefs.pixal_runtime_root.strip() or 'unset')
        if pixal.get('scanned_at') is None:pixal=runtime_status.get_pixal_status(prefs.pixal_runtime_root.strip() or 'unset',refresh=True)
        ready=bool(prefs.pixal_runtime_root.strip()) and pixal['depth']['installed']
        return ('' if ready else '检查模型' if pixal['depth'].get('state')=='invalid' else '安装模型'),not prefs.ai_use_gpu
    multi=draft.engine=='HUNYUAN' or any(getattr(draft,v) for v in ('back','left','right'))
    ready=(gen['depth']['installed'] if draft.engine=='TRIPOSR' else state['depth']['installed'] if multi
           else gen['depth']['installed'] or state['depth']['installed'])
    selected=gen if draft.engine=='TRIPOSR' else state if multi else gen
    return ('' if ready else '检查模型' if selected['depth'].get('state')=='invalid' else '安装模型'),not prefs.ai_use_gpu


class ISB_PT_direct_generation(bpy.types.Panel):
    bl_label = 'Image to 3D'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'OcTap Image3D'
    bl_order = 0
    bl_options = {'HIDE_HEADER'}

    @classmethod
    def poll(cls, context):
        return False  # The shared 0.25 card owns all three tabs.

    def draw(self, context):
        from . import generation_canvas,ai_jobs,asset_ops,appearance_ui
        draft=context.scene.isb_generation
        if not bpy.app.background and isinstance(self.layout,bpy.types.UILayout):
            # The canvas owns its rounded background. A native box beneath the
            # scroll reservation leaves a second grey tail below the canvas.
            if generation_canvas.reserve(self.layout,context):
                return
        ISB_PT_direct_generation.draw_native(self,context)

    def draw_native(self, context):
        from . import settings_page
        if settings_page.active(context):
            settings_page.draw_native(self.layout,context);return
        from . import ai_jobs, ai_ops, runtime_status, asset_ops
        draft, layout = context.scene.isb_generation, self.layout
        _, live = drafts.current(context.scene)
        running = bool(live)
        layout=layout.box()
        inputs = layout.column(align=True)
        inputs.enabled = not running
        inputs.label(text='IMAGE',icon='IMAGE_DATA',translate=False)
        _slot(inputs, draft, 'front', True)
        optional = () if draft.engine in {'TRIPOSR','TRELLIS2'} else ('left','right','back')
        visible = [view for view in optional if draft.show_empty_views or getattr(draft,view)]
        if visible:
            row = inputs.row(align=True)
            for view in visible:
                _slot(row, draft, view)
        if any(not getattr(draft,view) for view in optional) and not draft.show_empty_views:
            inputs.prop(draft,'show_empty_views',text='补充视图',emboss=False,
                        icon='TRIA_DOWN' if draft.show_empty_views else 'TRIA_RIGHT')
        if draft.engine == 'TRIPOSR' and any(getattr(draft,v) for v in ('back','left','right')):
            layout.label(text='多图请选 Hunyuan / Pixal3D', icon='INFO')
        prefs = ai_jobs.preferences()
        state = runtime_status.get_hunyuan_status(ai_ops.effective_hunyuan_root(prefs))
        gen = runtime_status.get_gen_status(ai_ops.effective_gen_root(prefs))
        if state.get('scanned_at') is None:
            state = runtime_status.get_hunyuan_status(ai_ops.effective_hunyuan_root(prefs), refresh=True)
        if gen.get('scanned_at') is None:
            gen = runtime_status.get_gen_status(ai_ops.effective_gen_root(prefs), refresh=True)
        need_multi = draft.engine == 'HUNYUAN' or any(getattr(draft,v) for v in ('back','left','right'))
        ready = (gen['depth']['installed'] if draft.engine == 'TRIPOSR' else
                 state['depth']['installed'] if need_multi else gen['depth']['installed'] or state['depth']['installed'])
        if draft.engine in {'PIXAL','TRELLIS2'}:
            ready = not availability(draft)[0]
        if not ready:
            selected = gen if draft.engine == 'TRIPOSR' else state if need_multi else gen
            label = '检查模型' if selected['depth'].get('state') == 'invalid' else '安装模型'
            layout.operator('isb.ai_install_wizard', text=label, icon='IMPORT')
        if not prefs.ai_use_gpu:
            layout.prop(prefs, 'ai_use_gpu', text='开启 GPU')
        if running:
            action = layout.row()
            action.scale_y = 1.7
            action.alert=True
            action.operator('isb.cancel_generation', text='取消', icon='CANCEL')
            job = ai_jobs.find_job(live['job_id'])
            from .generation_progress import fraction
            state = live
            elapsed = '%d:%02d' % divmod(int(max(0,time.time()-state['started'])),60)
            detail = (job or {}).get('progress',{}).get('metadata',{}).get('detail') or (job or {}).get('detail','准备输入')
            layout.progress(factor=fraction(state,job or {}),text=detail+' · '+elapsed)
        else:
            action = layout.row()
            action.scale_y = 1.7
            from .generation_style import icon
            action.operator('isb.generate_images', text='Generate 3D', icon_value=icon('generate'), depress=True, translate=False)
            if draft.detail:
                layout.label(text=draft.detail)
        layout.prop(draft,'show_refine')
        layout.prop(draft,'show_texture_tools')
        layout.separator(factor=.7)
        controls = layout.column()
        controls.enabled = not running
        controls.label(text='生成设置',icon='PREFERENCES')
        controls.label(text='引擎')
        engines=controls.row(align=True)
        engines.prop_enum(draft,'engine','TRELLIS2',text='TRELLIS.2')
        engines.prop_enum(draft,'engine','HUNYUAN',text='Hunyuan')
        engines.prop_enum(draft,'engine','PIXAL',text='Pixal3D')
        controls.label(text='质量')
        controls.row(align=True).prop(draft, 'quality', expand=True)
        controls.prop(draft, 'max_faces', slider=True)
        controls.prop(draft,'texture',text='贴图')
        if draft.texture:
            controls.row(align=True).prop(draft,'texture_resolution',expand=True)
        controls.label(text='贴图绘制')
        controls.row(align=True).prop(draft,'paint_family',expand=True)
        if draft.paint_family=='HUNYUAN':
            tier=controls.row(align=True)
            tier.prop_enum(draft,'paint_engine','HUNYUAN20',text='快速')
            tier.prop_enum(draft,'paint_engine','HUNYUAN21',text='高')
        controls.prop(draft,'seed')
        layout.separator(factor=.7)
        actions=layout.column();actions.enabled=not running
        if context.active_object and context.active_object.get('isb_generated_version')==2:
            actions.operator('isb.generate_texture',text='重新绘制贴图')
        if draft.show_texture_tools:
            actions.label(text='增强贴图')
            actions.row(align=True).prop(draft,'flux_quality',expand=True)
            actions.operator('isb.enhance_flux',text='增强贴图')
        if draft.show_refine:
            actions.label(text='模型细化 · Hi3D')
            actions.row(align=True).prop(draft,'refine_mode',expand=True)
            actions.row(align=True).prop(draft,'refine_quality',expand=True)
            actions.operator('isb.refine_detail',text='细化模型')
        obj=context.active_object
        for prefix,label in [('Paint','恢复上一贴图'),('FLUX','恢复上一贴图'),('Hi3D','恢复上一模型')]:
            undo=generation_canvas._undo(obj,prefix)
            visible=True if prefix=='Paint' else draft.show_texture_tools if prefix=='FLUX' else draft.show_refine
            if undo and visible:actions.operator('isb.restore_texture',text=label).revision=undo
        count = sum(asset_ops.recoverable(j) for j in ai_jobs.JOBS)
        if count:
            layout.prop(draft, 'show_history', text='历史结果 · 最近 %d 条' % min(count, 5),
                        emboss=False, icon='TRIA_DOWN' if draft.show_history else 'TRIA_RIGHT')
        asset_ops.draw_history(layout, ai_jobs.JOBS, show_results=draft.show_history)
        from . import appearance_ui
        layout.operator('isb.open_settings',text='设置',icon='PREFERENCES')
        if appearance_ui.ISB_PT_generated_material.poll(context):
            layout.separator(factor=.7)
            appearance_ui.draw_generated(layout.column(),context)


@bpy.app.handlers.persistent
def migrate_engine_choices(_=None):
    # Saved .blend enums use numeric IDs. Keep 1/2/3 stable; replace removed Auto (0).
    addon=bpy.context.preferences.addons.get(__package__)
    prefs=addon.preferences if addon else None
    paint='HUNYUAN21' if getattr(prefs,'paint21_runtime_root','').strip() else 'HUNYUAN20'
    for scene in bpy.data.scenes:
        saved=scene.get('isb_generation')
        draft=scene.isb_generation
        # Blender 5.2 can retain the pre-5.x custom group beside the live RNA data.
        # Never use that stale group to overwrite a migrated live draft.
        legacy=(saved is not None and draft.get('_engine_choices_version') is None and
                (bpy.data.is_saved or any(k in saved for k in ('draft_id','front','engine','paint_engine','texture_method'))))
        if legacy:
            # Unedited defaults were not serialized by Blender before 0.24.22.
            for key,value in dict(engine=0,paint_engine=0,texture_method=0,quality=0,max_faces=100000).items():
                if key not in draft:draft[key]=value
        if draft.get('engine') in (0,'AUTO'):draft['engine']=2
        if draft.get('paint_engine') in (0,'AUTO'):draft['paint_engine']=2 if paint=='HUNYUAN21' else 1
        draft['_engine_choices_version']=22


@bpy.app.handlers.persistent
def mark_current_choices(_=None):
    for scene in bpy.data.scenes:
        scene.isb_generation['_engine_choices_version']=22


def register_properties():
    bpy.types.Scene.isb_generation = PointerProperty(type=ISB_generation_draft)
    bpy.app.timers.register(migrate_engine_choices,first_interval=0.)
    bpy.app.handlers.load_post.append(migrate_engine_choices)
    bpy.app.handlers.save_pre.append(mark_current_choices)


def unregister_properties():
    from .generation_style import close
    from . import generation_canvas
    generation_canvas.close()
    close()
    drafts.ACTIVE.clear()
    if bpy.app.timers.is_registered(migrate_engine_choices):bpy.app.timers.unregister(migrate_engine_choices)
    if migrate_engine_choices in bpy.app.handlers.load_post:bpy.app.handlers.load_post.remove(migrate_engine_choices)
    if mark_current_choices in bpy.app.handlers.save_pre:bpy.app.handlers.save_pre.remove(mark_current_choices)
    if hasattr(bpy.types.Scene, 'isb_generation'):
        del bpy.types.Scene.isb_generation


class ISB_OT_enhance_flux(bpy.types.Operator):
    bl_idname='isb.enhance_flux'
    bl_label='增强贴图'
    bl_options={'REGISTER'}
    def execute(self,context):
        try:
            from . import licensing
            licensing.require_active()
            drafts.start_flux(context)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}

from . import generation_canvas
CLASSES = generation_canvas.CLASSES + (ISB_generation_draft, ISB_OT_generation_image, ISB_OT_generate_images,
           ISB_OT_enhance_flux, ISB_OT_cancel_generation, ISB_OT_open_generation, ISB_PT_direct_generation)
