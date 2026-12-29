import bpy


def native_sidebar(context):
    from .sidebar_sections import unified
    return not unified(context)


def draw_runtime_status(layout, root, *, show_settings=True):
    """Cached readiness and a shortcut to the add-on's Preferences page."""
    from . import runtime_status, ai_jobs
    from .runtime_actions import readiness_label
    status = runtime_status.get_status(bpy.path.abspath(root))
    prefs = ai_jobs.preferences()
    from .ai_ops import effective_pro_root
    pro = runtime_status.get_pro_status(effective_pro_root(prefs))
    row = layout.row(align=True)
    text, icon = readiness_label(status, prefs.ai_use_gpu, prefs.ai_depth_quality, pro)
    row.label(text=text, icon=icon)
    row.operator("isb.refresh_runtime_status", text="", icon="FILE_REFRESH")
    if show_settings:
        row = layout.row(align=True)
        row.operator("isb.open_settings", text="打开设置", icon="PREFERENCES")


class ISB_PT_legacy(bpy.types.Panel):
    bl_label = "高级 / 旧版对象参数"
    bl_idname = "ISB_PT_legacy"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "OcTap Image3D"

    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        if not native_sidebar(context):return False
        obj = context.active_object
        return bool(obj and obj.type == "MESH" and obj.isb.managed and obj.isb.geometry_type not in {"SHAPE","BODY","GENERATED","PERSPECTIVE"})

    def draw(self, context):
        layout = self.layout
        from .licensing import is_active
        if is_active():
            layout.operator("isb.paste_image", text="粘贴图片  Ctrl+Shift+V", icon="PASTEDOWN")
            layout.operator("isb.import_image", text="从文件导入图片", icon="IMAGE_DATA")
        obj = context.active_object
        from .clipboard_ops import image_reference
        if is_active() and image_reference(context) is not None:
            box = layout.box()
            box.operator("isb.use_reference", icon="MESH_PLANE")
        if obj and obj.isb.managed:
            p = obj.isb
            box = layout.box()
            box.label(text=obj.name, icon="MESH_PLANE")
            box.label(text=f"{p.image_width} × {p.image_height} 像素")
            box.prop(p, "height", text="高度")
            box.prop(p, "shader_mode", text="材质")
            if p.geometry_type == "PLANE":
                box.operator("isb.update_plane", text="应用尺寸与材质", icon="FILE_REFRESH")
            if p.height != p.applied_height or p.shader_mode != p.applied_shader_mode:
                box.label(text="参数已修改，点击应用", icon="INFO")
            if p.geometry_type == "PLANE":
                box.operator("isb.replace_image", text="替换图片", icon="FILEBROWSER")
            box.operator("isb.pack_images", text="打包当前图片", icon="PACKAGE")
            if p.original_image:
                box.operator("isb.restore_original", icon="LOOP_BACK")
            image = p.source_image
            box.label(text="图片已打包" if image and image.packed_file else "图片未打包",
                      icon="CHECKMARK" if image and image.packed_file else "ERROR")
            depth = layout.box()
            depth.label(text="相对深度浮雕", icon="MOD_DISPLACE")
            action = depth.row()
            action.enabled = is_active() or p.geometry_type in {'DEPTH', 'CONTOUR'}
            action.operator("isb.import_depth", icon="FILEBROWSER")
            depth.prop(p, "depth_strength")
            depth.prop(p, "depth_offset")
            depth.prop(p, "depth_invert")
            depth.prop(p, "depth_resolution")
            depth.prop(p, "depth_jump_threshold")
            depth.prop(p, "depth_aspect_policy")
            if p.has_depth:
                if p.geometry_type != "CONTOUR":
                    depth.operator("isb.rebuild_depth", icon="FILE_REFRESH")
                from .depth_ops import depth_parameters
                if depth_parameters(p) != p.applied_depth_parameters:
                    depth.label(text="参数已修改，点击重建", icon="INFO")
                depth.prop(p, "depth_manifest", text="深度资产")
            contour = layout.box()
            contour.label(text="单一无孔轮廓", icon="MOD_SOLIDIFY")
            action = contour.row()
            action.enabled = is_active() or p.geometry_type == 'CONTOUR'
            action.operator("isb.edit_contour", icon="GREASEPENCIL")
            contour.prop(p, "contour_resolution")
            contour.prop(p, "contour_thickness")
            if p.geometry_type == "CONTOUR":
                contour.operator("isb.rebuild_contour", icon="FILE_REFRESH")
                from .contour_ops import contour_parameters
                if contour_parameters(p) != p.applied_contour_parameters:
                    contour.label(text="参数已修改，点击重建", icon="INFO")
                contour.label(text=f"实际顶点：{len(obj.data.vertices):,} / 65,536")
            layout.operator("isb.bake", text="固化为独立普通模型", icon="OUTLINER_OB_MESH")
        op = layout.operator("wm.context_set_enum", text="切换材质预览", icon="SHADING_TEXTURE")
        op.data_path = "space_data.shading.type"
        op.value = "MATERIAL"


STATES = {"QUEUED": "排队", "PREPARING": "准备", "RUNNING": "运行中", "VALIDATING": "校验",
          "READY_TO_IMPORT": "待应用", "SUCCEEDED": "完成", "CANCELLING": "取消中",
          "CANCELLED": "已取消", "STALE": "已过期", "FAILED": "失败"}
TITLES = {"prepare_runtime": "准备 AI", "prepare_background": "准备去背景", "depth": "AI 深度", "background": "去背景", "upscale": "高清放大", "generate": "完整生成", "asset_appearance": "处理贴图"}
TITLES['asset_structure']='修正形状'
TITLES['asset_refine']='增强细节'


class ISB_PT_ai(bpy.types.Panel):
    bl_label = "本地 AI"
    bl_idname = "ISB_PT_ai"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "OcTap Image3D"
    bl_order = 4
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        if not native_sidebar(context):return False
        from . import ai_jobs, licensing
        return licensing.is_active() or any(
            job['status'] not in ai_jobs.TERMINAL and not job.get('hidden') and not job.get('speculative')
            for job in ai_jobs.JOBS)

    def draw(self, context):
        from . import ai_jobs, licensing
        layout = self.layout
        draw_runtime_status(layout, ai_jobs.preferences().runtime_root)
        visible = [j for j in ai_jobs.JOBS if not j.get("hidden") and not j.get("speculative")]
        pending = [j for j in visible if j["status"] not in ai_jobs.TERMINAL]
        for job in (pending[:1] or visible[-1:]):
            box = layout.box()
            row = box.row(align=True)
            text = TITLES.get(job["operation"], job["operation"]) + " · " + STATES[job["status"]]
            if job["provider"] in ai_jobs.PROVIDERS:
                text += " · " + ai_jobs.PROVIDERS[job["provider"]][0].upper()
            row.label(text=text)
            if job["status"] not in ai_jobs.TERMINAL | {"CANCELLING"}:
                row.operator("isb.cancel_job", text="", icon="CANCEL").job_id = job["job_id"]
            if job["status"] in {"FAILED", "STALE"}:
                box.label(text=job["detail"][:40], icon="ERROR")
            if job["status"] == "READY_TO_IMPORT" and not job.get('auto_request'):
                action = box.row()
                action.enabled = licensing.is_active()
                op = action.operator({'background': 'isb.apply_background', 'generate': 'isb.import_generated',
                    'asset_appearance': 'isb.apply_appearance','asset_structure':'isb.apply_structure','asset_refine':'isb.apply_refine'}.get(job['operation'], 'isb.apply_ai_depth'), icon='CHECKMARK')
                op.job_id = job["job_id"]
            if job["operation"] == "background" and job["status"] in {"READY_TO_IMPORT", "SUCCEEDED"} and not job.get('auto_request'):
                row = box.row(align=True)
                for key, label in (("white", "白底"), ("black", "黑底"), ("checker", "棋盘格")):
                    op = row.operator("isb.preview_background", text=label)
                    op.job_id, op.background = job["job_id"], key
            if job["status"] in {"FAILED", "STALE", "CANCELLED"} and not job.get('auto_request') and job['operation'] not in {'asset_appearance','asset_structure','asset_refine'}:
                action = box.row()
                action.enabled = licensing.is_active() or job['operation'] in ai_jobs.PREPARATION
                action.operator("isb.retry_job", icon="FILE_REFRESH").job_id = job["job_id"]
        from .asset_ops import draw_history
        draw_history(layout, visible)


class ISB_PT_main(bpy.types.Panel):
    bl_label = "Cutout 3D"
    bl_idname = "ISB_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "OcTap Image3D"
    bl_order = 3

    @classmethod
    def poll(cls,context):
        return native_sidebar(context)

    def draw(self, context):
        from . import ai_jobs, licensing
        layout = self.layout
        active = licensing.is_active()
        if active:
            self.draw_creation(context, layout, ai_jobs.preferences())
        else:
            layout.operator('isb.open_settings', text='激活', icon='KEYINGSET')

    def draw_creation(self, context, layout, prefs):
        row = layout.row(align=True)
        row.operator("isb.paste_image", text="粘贴图片", icon="PASTEDOWN")
        row.operator("isb.import_image", text="", icon="FILEBROWSER")
        layout.prop(prefs, "paste_mode", text="")
        layout.prop(prefs, "edge_length", slider=True)
        row = layout.row(align=True)
        row.operator('isb.self_check', text='自检', icon='CHECKMARK')
        row.operator('isb.export_diagnostic', text='诊断', icon='EXPORT')
        row.operator('isb.clean_plugin_data', text='清理', icon='TRASH')
        from .perspective_retry import available
        if available(context):
            layout.operator('isb.retry_perspective_depth', text='补算深度后重试', icon='FILE_REFRESH')
        from .clipboard_ops import image_reference
        ref = image_reference(context)
        if ref is not None:
            row = layout.row(align=True)
            row.operator('isb.start_cutout', text='剪出 · Shift+E', icon='SCULPTMODE_HLT')
            terrain = row.row(align=True)
            terrain.enabled = prefs.ai_depth_quality != 'FREE'
            terrain.operator('isb.terrain', text='地形', icon='RNDCURVE').reference_name = ref.name
            row = layout.row(align=True)
            row.enabled = prefs.ai_depth_quality != 'FREE'
            for scale in (2, 4):
                op = row.operator('isb.reference_ai', text=f'高清 {scale}×', icon='IMAGE_DATA')
                op.operation = 'upscale'
                op.upscale_scale = scale
                op.reference_name = ref.name
                op.path_uv = '[]'
            if prefs.ai_depth_quality == 'FREE':
                layout.label(text='极快', icon='INFO')
                layout.label(text='Ctrl+F 切换 AI 档后可用地形 / 高清')
            if ref.get('isb_original_image'):
                layout.operator('isb.restore_reference', text='恢复原图', icon='LOOP_BACK')


SHAPE_LABELS = {"thickness": "厚度", "inflate": "鼓起", "depth_strength": "深度",
                "depth_offset": "深度偏移", "depth_split": "断开", "depth_floor": "远景压平",
                "mirror_direction": "镜像方向", "mirror_offset": "镜像偏移", "smooth": "平滑"}


class ISB_OT_set_shape_mode(bpy.types.Operator):
    bl_idname = "isb.set_shape_mode"
    bl_label = "形状模式"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    mode: bpy.props.EnumProperty(items=[("FLAT", "平面", ""), ("SOLID", "加厚", ""), ("SYMMETRIC", "对称", "")])

    def execute(self, context):
        from . import nodes_builder
        obj = context.active_object
        modifiers = nodes_builder.shape_modifiers(obj) if obj else []
        if len(modifiers) != 1:
            return {"CANCELLED"}
        nodes_builder.set_shape_inputs(modifiers[0], mode=self.mode)
        return {"FINISHED"}


def draw_shape_material(layout,obj):
    if obj.isb.geometry_type in {'SHAPE', 'PERSPECTIVE'}:
        from .closure_ops import texture_mode
        row = layout.row(align=True)
        row.label(text='L 侧壁')
        for mode, label in (('EDGE', '边缘延展'), ('TILE', '自动填充')):
            row.operator('isb.closure_texture', text=label,
                         depress=texture_mode(obj) == mode).mode = mode
    from .adapters.materials import shape_material_controls, shape_material_out_of_range
    material = obj.material_slots[0].material if obj.material_slots else None
    preserve, normal, bsdf = shape_material_controls(material)
    if preserve is not None:
        box = layout.column(align=True)
        box.enabled = not obj.library and not obj.override_library
        row = box.row(align=True)
        row.operator('isb.shape_material_mode', text='原色').mode = 'ORIGINAL'
        row.operator('isb.shape_material_mode', text='受光').mode = 'LIT'
        box.prop(obj.isb, "shape_preserve_color", text="保留原色", slider=True)
        box.prop(obj.isb, "shape_color_tint", text="颜色")
        if normal is not None:
            box.prop(obj.isb, "shape_normal_strength", text="法线", slider=True)
        if bsdf is not None:
            box.prop(obj.isb, "shape_roughness", text="粗糙度", slider=True)
            box.prop(obj.isb, "shape_metallic", text="金属度", slider=True)
        if obj.isb.shape_preserve_color >= .999:
            box.label(text='原色模式下，粗糙度与法线不影响外观', icon='INFO')
        if shape_material_out_of_range(material):
            box.label(text='参数超出范围', icon='INFO')
        if obj.get('isb_generated_version') == 2:
            from .appearance_ui import draw
            draw(layout, obj)
        from .texture_history import draw as draw_versions
        draw_versions(layout, obj)
        box.operator('isb.shape_material_mode', text='重置材质').mode = 'RESET'


def draw_auto_strategy(layout, obj):
    """Explain the completed automatic choice in the existing object panel."""
    strategy = obj.get('isb_auto_strategy')
    labels = {'PROFILE': '轮廓体块', 'SURFACE': '起伏表面', 'ORGANIC': '有机鼓起'}
    if strategy not in labels:
        return
    layout.label(text='自动采用：' + labels[strategy], icon='INFO')
    reason = obj.get('isb_auto_reason', '')
    if isinstance(reason, str) and reason:
        layout.label(text=reason[:52])
    layout.label(text='下一笔可用 C / D 手动指定形态')


class ISB_PT_shape(bpy.types.Panel):
    bl_label = "剪出形状"
    bl_idname = "ISB_PT_shape"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "OcTap Image3D"

    @classmethod
    def poll(cls, context):
        if not native_sidebar(context):return False
        obj = context.active_object
        return bool(obj and obj.type == "MESH" and obj.isb.managed and obj.isb.geometry_type == "SHAPE")

    def draw(self, context):
        from . import nodes_builder
        from .adapters.materials import shape_material_controls, shape_material_out_of_range
        layout = self.layout
        obj = context.active_object
        draw_auto_strategy(layout, obj)
        fallback = obj.get('isb_body_fallback')
        if isinstance(fallback, str) and fallback:
            layout.label(text=str(fallback)[:52], icon='INFO')
        modifiers = nodes_builder.shape_modifiers(obj)
        if len(modifiers) != 1:
            layout.label(text="形状修改器缺失或已被修改", icon="ERROR")
        else:
            modifier = modifiers[0]
            identifiers = nodes_builder.input_identifiers(modifier)
            mode = nodes_builder.get_shape_input(modifier, "mode")
            row = layout.row(align=True)
            for key, label, value in (("FLAT", "平面", 0), ("SOLID", "加厚", 1), ("SYMMETRIC", "对称", 2)):
                row.operator("isb.set_shape_mode", text=label, depress=mode == value).mode = key
            column = layout.column(align=True)
            for key in ("thickness", "inflate", "smooth"):
                if key in identifiers:
                    column.prop(*nodes_builder.shape_input_binding(modifier, key), text=SHAPE_LABELS[key])
            if nodes_builder.modifier_schema(modifier) in (2, 3, 4, 5, 6, 7, 8, 9, 10):
                limit = column.row()
                limit.enabled = not obj.library and not obj.override_library
                limit.prop(obj.isb, "shape_depth_limit", text="深度限制")
            if obj.get("isb_has_depth", True):
                depth = layout.column(align=True)
                for key in ("depth_strength", "depth_offset", "depth_split", "depth_floor"):
                    if key in identifiers:
                        depth.prop(*nodes_builder.shape_input_binding(modifier, key), text=SHAPE_LABELS[key])
            if mode == 2 and "mirror_direction" in identifiers:
                mirror = layout.column(align=True)
                mirror.prop(*nodes_builder.shape_input_binding(modifier, "mirror_direction"), text="")
                mirror.prop(*nodes_builder.shape_input_binding(modifier, "mirror_offset"), text=SHAPE_LABELS["mirror_offset"])
        draw_shape_material(layout,obj)
        row = layout.row(align=True)
        from .ui_menus import ai_actions_enabled
        depth = row.row(align=True)
        depth.enabled = ai_actions_enabled()
        depth.operator("isb.reference_ai", text="重新取深度", icon="MOD_DISPLACE").operation = "depth"
        row.operator("isb.bake", text="固化", icon="OUTLINER_OB_MESH")
        if obj.get('isb_has_depth'):
            layout.operator('isb.align_ground',icon='ORIENTATION_GLOBAL')


class ISB_PT_body(bpy.types.Panel):
    bl_label='体块'
    bl_idname='ISB_PT_body'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='OcTap Image3D'

    @classmethod
    def poll(cls,context):
        if not native_sidebar(context):return False
        obj=context.active_object
        return bool(obj and obj.type=='MESH' and obj.isb.managed and obj.isb.geometry_type=='BODY')

    def draw(self,context):
        from .cutout_controls import BODY_ITEMS
        from .body_ops import edit_settings
        obj=context.active_object
        params=edit_settings(context,obj)
        layout=self.layout
        layout.enabled=context.mode=='OBJECT' and not obj.library and not obj.override_library
        draw_auto_strategy(layout, obj)
        labels={item[0]:item[1] for item in BODY_ITEMS}
        kind=obj.get('isb_body_resolved_kind',params.kind)
        row=layout.row(align=True)
        row.label(text=labels.get(kind,kind))
        row.operator('isb.body_reidentify',text='重新识别',icon='FILE_REFRESH')
        texture = layout.row(align=True)
        texture.label(text='贴图：精细' if params.texture_full else '贴图：快速预览')
        texture.operator('isb.refine_body_texture', text='精细贴图', icon='IMAGE_DATA')
        column=layout.column(align=True)
        column.prop(params,'model_correction',text='模型修正')
        if kind in {'ROUND','SQUARE','CYLINDER','CONE','PRISM'}:
            column.prop(params,'sides' if kind == 'PRISM' else 'segments',text='截面边数')
            column.prop(params,'rotation',text='旋转')
            column.prop(params,'open_top',text='罐口内凹 / 开口')
            if params.open_top:column.prop(params,'wall_thickness',text='壁厚',slider=True)
        column.prop(params,'depth_ratio',text='拉伸',slider=True)
        if params.model_correction and kind in {'ROUND','SQUARE'}:
            column.prop(params,'taper_ratio',text='梯形化',slider=True)
        if kind=='HOUSE':
            column.prop(params,'roof',text='屋顶')
            column.prop(params,'roof_height',text='屋顶高度',slider=True)
            column.prop(params,'eaves',text='出檐',slider=True)
        column.prop(params,'back_mode',text='背面')
        column.prop(params,'depth_assist',text='深度辅助')
        column.prop(params,'depth_detail',text='深度细节',slider=True)
        column.prop(params,'edge_length',text='边长',slider=True)
        import json
        try:
            fit = json.loads(obj.get('isb_body_depth_fit', '{}'))
        except (TypeError, ValueError):
            fit = {}
        if params.model_correction:
            layout.label(text='模型修正已采用' if fit.get('correction_applied') else '修正未采用 · 保留原结果',
                         icon='CHECKMARK' if fit.get('correction_applied') else 'INFO')
        elif obj.get('isb_has_depth'):
            layout.label(text='深度辅助已采用' if fit.get('applied') else '深度辅助未采用',
                         icon='CHECKMARK' if fit.get('applied') else 'INFO')
        warning = obj.get('isb_body_warnings', '')
        if warning:
            for line in warning.split('；')[:3]:
                layout.label(text=line[:52],icon='INFO')
        draw_shape_material(layout,obj)
        from .ui_menus import ai_actions_enabled
        depth = layout.row()
        depth.enabled = ai_actions_enabled()
        depth.operator('isb.reference_ai',text='重新取深度',icon='MOD_DISPLACE').operation='depth'
        layout.operator('isb.bake',text='固化',icon='OUTLINER_OB_MESH')


class ISB_OT_shape_material_mode(bpy.types.Operator):
    bl_idname = 'isb.shape_material_mode'
    bl_label = '形状材质'
    bl_description = '调整当前形状材质并显示材质预览'
    bl_options = {'UNDO', 'INTERNAL'}
    mode: bpy.props.EnumProperty(items=[('ORIGINAL','原色',''), ('LIT','受光',''), ('RESET','重置材质','')],
                                 options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        from .adapters.materials import shape_material, shape_material_controls
        obj = context.active_object
        return bool(obj and not obj.library and not obj.override_library
                    and shape_material_controls(shape_material(obj))[0] is not None)

    def execute(self, context):
        from .adapters.materials import set_shape_material_mode
        from .error_reporting import report_error
        try:
            set_shape_material_mode(context.active_object, self.mode)
            if context.area and context.area.type == 'VIEW_3D':
                space = context.area.spaces.active
                if space.shading.type == 'SOLID' and context.scene.render.engine!='BLENDER_WORKBENCH':
                    space.shading.type = 'MATERIAL'
                context.area.tag_redraw()
        except Exception as exc:
            report_error(self, exc)
            return {'CANCELLED'}
        return {'FINISHED'}


CLASSES = (ISB_OT_set_shape_mode, ISB_OT_shape_material_mode, ISB_PT_main, ISB_PT_shape, ISB_PT_body, ISB_PT_ai, ISB_PT_legacy)
