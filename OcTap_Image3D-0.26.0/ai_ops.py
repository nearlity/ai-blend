"""Explicit environment preparation, queueing, cancellation and result application."""
from pathlib import Path
import math

import bpy
from .error_reporting import report_error as _report_error
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import ai_jobs
from .depth_ops import check_geometry
from .image_ops import _active
from .runtime_actions import missing_models_plan, model_rows
from .gpu_policy import manual_change


def default_root():
    from .runtime_status import default_runtime_root
    return default_runtime_root()


def default_bootstrap_python():
    version = f"{bpy.app.version[0]}.{bpy.app.version[1]}"
    return str(Path(bpy.app.binary_path).parent / version / "python" / "bin" / "python.exe")


def effective_bootstrap_python(prefs):
    return bpy.path.abspath(prefs.bootstrap_python.strip()) if prefs.bootstrap_python.strip() else default_bootstrap_python()


def effective_pro_root(prefs):
    """Pro has its own interpreter; never install Torch into the ONNX environment."""
    import os
    from .runtime_status import default_pro_runtime_root
    configured = getattr(prefs, "pro_runtime_root", "").strip()
    selected = bpy.path.abspath(configured) if configured else default_pro_runtime_root(bpy.path.abspath(prefs.runtime_root))
    # Also used by draw callbacks: normalize lexically without resolving links.
    return os.path.abspath(os.path.expanduser(selected))


def effective_gen_root(prefs):
    import os
    configured = getattr(prefs, 'gen_runtime_root', '').strip()
    base = Path(bpy.path.abspath(prefs.runtime_root))
    selected = bpy.path.abspath(configured) if configured else str(base.parent / (base.name + '-gen'))
    return os.path.abspath(os.path.expanduser(selected))


def new_root_profile(root):
    """New Windows environments are created with the DirectML package (CPU included)."""
    import os
    if os.name == "nt" and not (Path(root) / ".isb-runtime.json").is_file():
        return "directml"
    return None


def preparation_plan(prefs, root=None, profile=None):
    """Read small local metadata once when opening/confirming, never during draw."""
    from .runtime.prepare import catalog_for_root, _base_python_module
    from .runtime_status import refresh_status
    root = Path(bpy.path.abspath(root or prefs.runtime_root)).resolve()
    profile = profile or new_root_profile(root)
    catalog, _, _ = catalog_for_root(root, default_python_minor=11, profile=profile)
    state = refresh_status(root)
    return {"root": str(root), "python_minor": catalog["python"]["minor"],
            "owned": (root / ".isb-runtime.json").is_file(), "profile": profile,
            "gpu": catalog.get("provider") == "DmlExecutionProvider",
            "dependencies_bytes": sum(item["size"] for item in catalog["dependencies"])
                + (_base_python_module().specification()["size"] if catalog["python"]["minor"] == 11 else 0),
            "depth_bytes": catalog["model"]["size"],
            "background_bytes": catalog["background_model"]["size"],
            "depth_installed": state["depth"]["installed"],
            "background_installed": state["background"]["installed"]}


def validate_preparation_bootstrap(prefs, plan, *, force_prepare=False, include_background=False):
    selected_installed = plan["background_installed" if include_background else "depth_installed"]
    if selected_installed and not force_prepare:
        return  # enqueue still validates the external bootstrap for offline checks.
    bootstrap = Path(effective_bootstrap_python(prefs)).resolve()
    # This Python runs the small preparer, not the pinned AI dependencies.
    # Base/Pro/Gen obtain their own interpreter when a new environment is built.
    if not bootstrap.is_file():
        raise ValueError("未找到用于准备环境的 Python：" + str(bootstrap) + "。请检查 Blender 安装或首选项高级设置")


def _runtime_path_changed(self, context):
    from . import runtime_locations
    runtime_locations.changed(self, 'base')
    from . import runtime_status
    runtime_status.refresh_status(bpy.path.abspath(self.runtime_root))
    runtime_status.refresh_pro_root_selection(bpy.path.abspath(self.runtime_root))
    runtime_status.refresh_pro_status(effective_pro_root(self))
    from .runtime.gen_feature import ENABLED
    if ENABLED:
        runtime_status.get_gen_status(effective_gen_root(self), refresh=True)


def _pro_runtime_path_changed(self, context):
    from . import runtime_locations
    runtime_locations.changed(self, 'pro')
    from . import runtime_status
    runtime_status.refresh_pro_status(effective_pro_root(self))


def _gen_runtime_path_changed(self, context):
    from . import runtime_locations
    runtime_locations.changed(self, 'triposr')
    from .runtime_status import get_gen_status
    get_gen_status(effective_gen_root(self), refresh=True)


def effective_hunyuan_root(prefs):
    base = Path(bpy.path.abspath(prefs.runtime_root))
    return bpy.path.abspath(prefs.hunyuan_runtime_root) if prefs.hunyuan_runtime_root.strip() else str(base.parent / (base.name + '-hunyuan'))


def _hunyuan_runtime_path_changed(self, context):
    from . import runtime_locations
    runtime_locations.changed(self, 'hunyuan')
    from .runtime_status import get_hunyuan_status
    get_hunyuan_status(effective_hunyuan_root(self), refresh=True)


class ISB_preferences(bpy.types.AddonPreferences):
    # Shared native-engine root: one model store, not one copy per operation.
    engine_dir: StringProperty(name="Generate 3D Resources", subtype="DIR_PATH", default="")
    classic_panel: BoolProperty(default=False)
    accent_hue: FloatProperty(default=.0901, min=0., max=1.)
    accent_sat: FloatProperty(default=.922, min=0., max=1.)
    corner: FloatProperty(default=12., min=0., max=16.)
    ui_sections: StringProperty(default='image,settings,cut_image,cut_settings,cut_tools,account,folder')
    ui_font: IntProperty(name='字号', default=12, min=12, max=17)
    ui_density: EnumProperty(name='间距', items=[('STANDARD','标准',''),('COMPACT','紧凑','')], default='STANDARD')
    ui_accent: EnumProperty(name='强调色', items=[('GOLD','金橙',''),('BLUE','浅蓝',''),('GREEN','青绿',''),('PURPLE','淡紫','')], default='GOLD')
    ui_bright: FloatProperty(default=1., min=.4, max=2.)
    welcomed: BoolProperty(default=True)
    bl_idname = __package__
    paste_mode: EnumProperty(name="粘贴为", items=[("REFERENCE", "粘贴为参考图", ""),
                                                  ("PLANE", "粘贴为图片平面", "")], default="REFERENCE")
    edge_length: FloatProperty(name="边长", description="网格间距，相对剪出范围", default=.025, min=.005, max=.2, soft_min=.005, soft_max=.05)
    fine_outline: BoolProperty(name="精细轮廓", description="保留孔洞和小块区域", default=True)
    terrain_density: FloatProperty(name="地形间距", description="相对地形长边；越小越细", default=1./128., min=.0001, max=.2, soft_min=.002, soft_max=.02, precision=4)
    body_depth_assist: EnumProperty(name='体块深度',items=[('AUTO','自动','已就绪时使用当前 J 档',0),('OFF','关','仅按轮廓生成',1)],default='AUTO')
    alpha_threshold: FloatProperty(name="Alpha 阈值", description="剪出轮廓的透明度门槛；V 调整去背景结果", default=.1, min=0, max=.99)
    preserve_image_colors: BoolProperty(name="新物体不受光（保留照片原色）", default=False,
        description="默认使用正常受光材质；开启后新物体保留照片原貌。已有物体在面板单独切换")
    runtime_root: StringProperty(name="独立 AI 环境目录", subtype="DIR_PATH", default=default_root(), update=_runtime_path_changed)
    pro_runtime_root: StringProperty(name="Pro 环境目录", subtype="DIR_PATH", default="", update=_pro_runtime_path_changed,
        description="MoGe-3 独立环境；留空使用 AI 环境同级的 -pro 目录，需足够磁盘空间")
    gen_runtime_root: StringProperty(name='生成环境目录', subtype='DIR_PATH', default='', update=_gen_runtime_path_changed,
        description='TripoSR 独立环境；留空使用基础环境同级的 -gen 目录')
    hunyuan_runtime_root: StringProperty(name='Hunyuan 目录', subtype='DIR_PATH', default='', update=_hunyuan_runtime_path_changed,
        description='多图生成独立环境；建议放在空间充足的本地磁盘')
    bootstrap_python: StringProperty(name="外部 Python（可留空）", subtype="FILE_PATH", default="")
    paint_runtime_root: StringProperty(name='Paint 模型目录',subtype='DIR_PATH',default='',
        description='可选本地 Hunyuan Paint 与去光照模型；和形状模型分开')
    paint21_runtime_root: StringProperty(name='Paint 2.1 模型目录',subtype='DIR_PATH',default='',
        description='可选 Hunyuan Paint 2.1 PBR 与 DINOv2 模型；复用 Hunyuan Python，连接后 Auto 使用 2.1')
    trellis2_runtime_root: StringProperty(name='TRELLIS.2 资源目录',subtype='DIR_PATH',default='')
    flux_runtime_root: StringProperty(name='贴图增强资源目录',subtype='DIR_PATH',default='')
    pixal_runtime_root: StringProperty(name='Pixal3D 环境目录',subtype='DIR_PATH',default='',
        description='可选 Pixal3D 独立环境（含 venv 与纹理模型），用于 Pixal3D 像素对齐上色')
    pixal_encoder_root: StringProperty(name='TRELLIS.2 编码器目录',subtype='DIR_PATH',default='',
        description='Pixal3D 上色读取现有模型所需的 TRELLIS.2 形状编码器')
    hi3d_runtime_root: StringProperty(name='Hi3D 目录',subtype='DIR_PATH',default='',
        description='可选 Hi3D 1.0 独立环境（含 venv 与模型），用于「增强细节」')
    show_ai_advanced: BoolProperty(name="AI 高级设置", default=False)
    show_ai_installer: BoolProperty(name='AI 安装向导',default=False)
    ai_install_location: StringProperty(name='安装位置',subtype='DIR_PATH',default='',
        description='新安装使用此总目录，子环境自动管理；已有环境不移动，迁移请展开安装选项',
        update=lambda self,context:__import__(__package__+'.install_wizard',fromlist=['paths_changed']).paths_changed(self,context))
    ai_bundle_folder: StringProperty(name='离线包文件夹',subtype='DIR_PATH',default='',
        update=lambda self,context:__import__(__package__+'.install_wizard',fromlist=['paths_changed']).paths_changed(self,context))
    ai_install_migrate: BoolProperty(name='迁移现有 AI',default=False,
        description='使用所选离线包重建目标环境；全部校验成功后切换，旧目录保留')
    install_base: BoolProperty(default=True)
    install_pro: BoolProperty(default=False)
    install_generate: BoolProperty(default=False)
    install_triposr: BoolProperty(default=False)
    install_hunyuan: BoolProperty(default=False)
    install_paint: BoolProperty(default=False)
    ai_use_gpu: BoolProperty(name="GPU 加速", default=True, update=manual_change,
                            description="默认开启；无硬件显卡时自动改用 CPU，手动选择后保持")
    gpu_policy_version: IntProperty(default=0, options={"HIDDEN"})
    gpu_auto_disabled: BoolProperty(default=False, options={"HIDDEN"})
    ai_preload: BoolProperty(name="预加载", default=True, description="提前在后台加载模型")
    gpu_migrated: BoolProperty(default=False, options={"HIDDEN"})
    # Blender persists enum integers. Keep the pre-0.16 AUTO/STANDARD/HIGH IDs
    # regardless of the display order when adding FAST and PRO.
    ai_depth_quality: EnumProperty(name="生成档位", items=[("AUTO", "自动", "已安装高质量模型时使用", 0),
        ("FREE", "极快", "本地轮廓生成，不调用 AI；使用已有 Alpha 和选区，不自动去背景", 5),
        ("FAST", "Fast", "MoGe-2 ViT-S；J Fast档输入512，模型未就绪时不生成", 4),
        ("HIGH", "Basic", "MoGe-2 ViT-B；J Basic档输入1024", 2),
        ("PRO", "Pro", "MoGe-3 ViT-L；独立 CUDA 环境，需要 NVIDIA GPU", 3),
        ("STANDARD", "Fast · S（兼容设置）", "保留旧版 S 模型设置，不自动升级模型", 1)], default="FAST")
    ai_max_side: IntProperty(name="推理最长边", default=512, min=128, max=2048)
    ai_num_tokens: IntProperty(name="深度细节", description="0 = 自动",
                               default=1200, min=0, max=3600)

    def draw(self, context):
        layout = self.layout
        from . import settings_page
        settings_page.draw_preferences(layout,context,self)



class ISB_OT_open_settings(bpy.types.Operator):
    bl_idname = "isb.open_settings"
    bl_label = "打开设置"
    bl_description = "在侧栏打开资源设置；也可进入 Blender 插件管理"
    bl_options = {'INTERNAL'}
    native: BoolProperty(default=False, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.window is not None and context.screen is not None

    def execute(self, context):
        if not getattr(self,'native',False) and getattr(context,'area',None) and context.area.type=='VIEW_3D':
            from .generate_0250.host_ui import show_resources
            show_resources(context)
            return {'FINISHED'}
        preferences = context.preferences
        enabled_only = preferences.view.show_addons_enabled_only
        dirty = preferences.is_dirty
        try:
            return bpy.ops.preferences.addon_show('EXEC_DEFAULT', module=__package__)
        except Exception as exc:
            _report_error(self, exc)
            return {'CANCELLED'}
        finally:
            # The native navigator changes this persisted filter. Showing an
            # enabled add-on needs only its search/expanded UI state, not a
            # saved preference change or an automatic preference save.
            if preferences.view.show_addons_enabled_only != enabled_only:
                preferences.view.show_addons_enabled_only = enabled_only
            preferences.is_dirty = dirty


class ISB_OT_repair_runtime(bpy.types.Operator):
    bl_idname = "isb.repair_runtime"
    bl_label = "修复依赖环境（需联网）"
    bl_description = "重新安装依赖（需联网）"

    def invoke(self, context, event):
        from . import runtime_status
        try:
            state = runtime_status.refresh_status(bpy.path.abspath(ai_jobs.preferences().runtime_root))
            return bpy.ops.isb.prepare_runtime("INVOKE_DEFAULT", force_prepare=True,
                                              include_background=state["background"]["installed"])
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}

    def execute(self, context):
        from . import runtime_status
        try:
            state = runtime_status.refresh_status(bpy.path.abspath(ai_jobs.preferences().runtime_root))
            return bpy.ops.isb.prepare_runtime("EXEC_DEFAULT", force_prepare=True,
                                              include_background=state["background"]["installed"])
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}


class ISB_OT_check_runtime(bpy.types.Operator):
    bl_idname = "isb.check_runtime"
    bl_label = "检查本地环境"
    bl_description = "完整校验本地 AI 文件，不联网"

    def execute(self, context):
        from . import runtime_status
        try:
            state = runtime_status.refresh_status(bpy.path.abspath(ai_jobs.preferences().runtime_root))
            operation = "prepare_background" if state["background"]["installed"] else "prepare_runtime"
            options = {"verify_only": True}
            if state.get("upscale", {}).get("installed"):
                options["upscale"] = True
            ai_jobs.enqueue(operation, **options)
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "本地校验已加入任务，不会下载文件")
        return {"FINISHED"}


class ISB_OT_refresh_runtime_status(bpy.types.Operator):
    bl_idname = "isb.refresh_runtime_status"
    bl_label = "刷新安装状态"
    bl_description = "重新读取安装状态"

    def execute(self, context):
        from . import runtime_status
        runtime_status.refresh_status(bpy.path.abspath(ai_jobs.preferences().runtime_root))
        runtime_status.refresh_pro_status(effective_pro_root(ai_jobs.preferences()))
        from .runtime.gen_feature import ENABLED
        if ENABLED:
            runtime_status.get_gen_status(effective_gen_root(ai_jobs.preferences()), refresh=True)
        return {"FINISHED"}


class ISB_OT_prepare_pro(bpy.types.Operator):
    bl_idname = "isb.prepare_pro"
    bl_label = "下载 Pro 模型"
    bl_description = "准备 MoGe-3 ViT-L 独立环境；需 NVIDIA Ampere 或更新架构（RTX 30 系列起），图片不上传"
    verify_only: BoolProperty(default=False, options={"SKIP_SAVE"})
    directory: StringProperty(name="安装目录", subtype="DIR_PATH", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        if self.verify_only:
            return self.execute(context)
        try:
            from .runtime.moge3_prepare import catalog_for_root
            self.directory = effective_pro_root(ai_jobs.preferences())
            catalog, _, _ = catalog_for_root(self.directory)
            self._download_bytes = (catalog["model"]["size"]
                + catalog["python_runtime"]["size"]
                + sum(item["size"] for item in catalog["dependencies"])
                + sum(item["size"] for item in catalog.get("sources", [])))
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=480,
            title="准备 Pro", confirm_text="开始下载")

    def draw(self, context):
        layout = self.layout
        layout.label(text="MoGe-3 L · NVIDIA RTX 30+", icon="MEMORY")
        size = getattr(self, "_download_bytes", 0) / 1_000_000_000
        layout.label(text=f"最多下载 {size:.2f} GB，预留 {math.ceil(size * 30) / 10:.1f} GB 空间")
        layout.prop(self, "directory")
        if not bpy.app.online_access:
            layout.label(text="需允许 Blender 联网，或使用 Pro 离线包", icon="INFO")

    def execute(self, context):
        try:
            prefs = ai_jobs.preferences()
            previous_root = effective_pro_root(prefs)
            root = bpy.path.abspath(self.directory) if self.directory else previous_root
            if any(job["operation"] in ai_jobs.PREPARATION and job["status"] not in ai_jobs.TERMINAL
                   and job["runtime_root"] == root for job in ai_jobs.JOBS):
                self.report({"INFO"}, "Pro 准备已在任务中")
                return {"FINISHED"}
            ai_jobs.enqueue("prepare_runtime", moge3=True, runtime_root=root, verify_only=self.verify_only,
                            switch_root=not self.verify_only and root != previous_root)
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "Pro 校验已加入任务" if self.verify_only else "Pro 准备已加入任务")
        return {"FINISHED"}


class ISB_OT_prepare_gen(bpy.types.Operator):
    bl_idname = 'isb.prepare_gen'
    bl_label = '准备生成模型'
    bl_description = 'TripoSR 实验环境；需要 NVIDIA CUDA，图片不上传'
    verify_only: BoolProperty(default=False, options={'SKIP_SAVE'})
    force_prepare: BoolProperty(default=False, options={'SKIP_SAVE'})
    directory: StringProperty(name='安装目录', subtype='DIR_PATH', options={'SKIP_SAVE'})

    def invoke(self, context, event):
        if self.verify_only:return self.execute(context)
        try:
            from .runtime.gen_prepare import artifacts, catalog_for_root
            self.directory = effective_gen_root(ai_jobs.preferences())
            catalog, _, _ = catalog_for_root()
            self._download_bytes = sum(item['size'] for _, item in artifacts(catalog))
        except Exception as exc:
            _report_error(self, exc);return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, width=440, title='准备生成模型', confirm_text='开始下载')

    def draw(self, context):
        size = getattr(self, '_download_bytes', 0)/1_000_000_000
        self.layout.label(text='TripoSR · 实验 · NVIDIA CUDA', icon='MEMORY')
        self.layout.label(text=f'下载约 {size:.2f} GB，预留 {math.ceil(size*30)/10:.1f} GB')
        self.layout.prop(self, 'directory')

    def execute(self, context):
        try:
            from .runtime.gen_feature import ENABLED
            if not ENABLED:raise ValueError('生成实验尚未开放')
            previous = effective_gen_root(ai_jobs.preferences())
            root = bpy.path.abspath(self.directory) if self.directory else previous
            ai_jobs.enqueue('prepare_runtime', triposr=True, runtime_root=root,
                verify_only=self.verify_only, force_prepare=self.force_prepare,
                switch_root=not self.verify_only and root != previous)
        except Exception as exc:
            _report_error(self, exc);return {'CANCELLED'}
        self.report({'INFO'}, '生成环境已加入任务')
        return {'FINISHED'}


class ISB_OT_prepare_hunyuan(bpy.types.Operator):
    bl_idname = 'isb.prepare_hunyuan'
    bl_label = '准备 Hunyuan'
    bl_description = '安装或检查本地多图生成模型'
    verify_only: BoolProperty(default=False, options={'SKIP_SAVE'})
    directory: StringProperty(name='安装目录', subtype='DIR_PATH', options={'SKIP_SAVE'})

    def invoke(self, context, event):
        if self.verify_only:
            return self.execute(context)
        self.directory = effective_hunyuan_root(ai_jobs.preferences())
        return context.window_manager.invoke_props_dialog(self, width=420, confirm_text='准备')

    def draw(self, context):
        self.layout.label(text='Hunyuan · 1–4 张图 · NVIDIA CUDA')
        self.layout.prop(self, 'directory')

    def execute(self, context):
        try:
            previous = effective_hunyuan_root(ai_jobs.preferences())
            root = bpy.path.abspath(self.directory) if self.directory else previous
            ai_jobs.enqueue('prepare_runtime', hunyuan=True, runtime_root=root, verify_only=self.verify_only,
                force_prepare=not self.verify_only, switch_root=not self.verify_only and root != previous)
        except Exception as exc:
            _report_error(self, exc)
            return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_prepare_runtime(bpy.types.Operator):
    bl_idname = "isb.prepare_runtime"
    bl_label = "准备本地 AI 环境"
    bl_description = "下载本地 AI 所需文件，图片不上传"
    include_background: BoolProperty(name="包含去背景", default=False)
    force_prepare: BoolProperty(default=False, options={"HIDDEN"})

    def invoke(self, context, event):
        try:
            self._plan = preparation_plan(ai_jobs.preferences())
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=620,
            title="修复本地 AI 依赖" if self.force_prepare else "准备本地 AI 环境",
            confirm_text="确认准备")

    def draw(self, context):
        layout = self.layout
        plan = getattr(self, "_plan", None)
        if plan is None:
            layout.label(text="请关闭后重新打开准备对话框")
            return
        total = plan["dependencies_bytes"] + plan["depth_bytes"] + (plan["background_bytes"] if self.include_background else 0)
        layout.label(text=f"本机运行，图片不上传。最多下载 {total / 1_000_000:.0f} MB" +
                     ("（GPU 加速）" if plan.get("gpu") else ""), icon="LOCKED")
        layout.prop(self, "include_background")
        if not bpy.app.online_access:
            layout.label(text="需先在 首选项 > 系统 允许联网", icon="ERROR")

    def execute(self, context):
        try:
            prefs = ai_jobs.preferences()
            plan = preparation_plan(prefs)
            validate_preparation_bootstrap(prefs, plan, force_prepare=self.force_prepare,
                                           include_background=self.include_background)
            operation = "prepare_background" if self.include_background else "prepare_runtime"
            ai_jobs.enqueue(operation, force_prepare=self.force_prepare, profile=plan["profile"])
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "环境准备已加入本地任务")
        return {"FINISHED"}


class ISB_OT_enable_gpu(bpy.types.Operator):
    bl_idname = "isb.enable_gpu"
    bl_label = "启用 GPU 加速"
    bl_description = "用显卡运行本地 AI；原环境保留"

    def invoke(self, context, event):
        from .runtime_status import gpu_root
        try:
            prefs = ai_jobs.preferences()
            current = preparation_plan(prefs)
            self._plan = preparation_plan(prefs, root=gpu_root(), profile="directml")
            self._plan["include_background"] = current["background_installed"]
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=560, title="启用 GPU 加速", confirm_text="开始准备")

    def draw(self, context):
        plan = getattr(self, "_plan", None)
        layout = self.layout
        if plan is None:
            layout.label(text="请关闭后重新打开")
            return
        layout.label(text=f"显卡推理，下载约 {plan['dependencies_bytes'] / 1_000_000:.0f} MB，模型复用。", icon="MEMORY")
        if not bpy.app.online_access:
            layout.label(text="需先在 首选项 > 系统 允许联网", icon="ERROR")

    def execute(self, context):
        from .runtime_status import gpu_root
        try:
            if not bpy.app.online_access:
                raise ValueError("准备 GPU 环境需要下载依赖；请先在首选项 > 系统 中允许联网")
            prefs = ai_jobs.preferences()
            current = preparation_plan(prefs)
            operation = "prepare_background" if current["background_installed"] else "prepare_runtime"
            ai_jobs.enqueue(operation, profile="directml", runtime_root=gpu_root(), switch_root=True)
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "GPU 环境准备已加入任务；完成后自动切换")
        return {"FINISHED"}


class ISB_OT_install_bundle(bpy.types.Operator):
    bl_idname = "isb.install_bundle"
    bl_label = "从离线包安装 AI"
    bl_description = "用离线依赖包安装本地 AI，无需联网"
    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.zip", options={"HIDDEN"})
    backend: StringProperty(default='', options={'SKIP_SAVE', 'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from .runtime_status import gpu_root, is_gpu_runtime
        try:
            path = Path(bpy.path.abspath(self.filepath))
            if not path.is_file() or path.suffix.lower() != ".zip":
                raise ValueError("请选择离线依赖包 ZIP")
            prefs = ai_jobs.preferences()
            from .runtime.moge3_prepare import is_moge3_bundle
            from .runtime.gen_feature import ENABLED
            from .runtime.hunyuan_prepare import is_hunyuan_bundle
            if self.backend == 'hunyuan' or is_hunyuan_bundle(path):
                ai_jobs.enqueue('prepare_runtime', hunyuan=True, runtime_root=effective_hunyuan_root(prefs), bundle=str(path))
                return {'FINISHED'}
            if self.backend == 'triposr':
                gen_bundle = True
            elif ENABLED:
                from .runtime.gen_prepare import is_gen_bundle
                gen_bundle = is_gen_bundle(path)
            else:gen_bundle = False
            if gen_bundle:
                ai_jobs.enqueue('prepare_runtime', triposr=True, runtime_root=effective_gen_root(prefs), bundle=str(path))
            elif is_moge3_bundle(path):
                ai_jobs.enqueue("prepare_runtime", moge3=True, runtime_root=effective_pro_root(prefs),
                                bundle=str(path))
            else:
                current = Path(bpy.path.abspath(prefs.runtime_root))
                root = current if (not (current / ".isb-runtime.json").is_file() or is_gpu_runtime(current)) else Path(gpu_root())
                ai_jobs.enqueue("prepare_background", profile="directml", runtime_root=str(root),
                                switch_root=True, bundle=str(path))
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "正在从离线包安装")
        return {"FINISHED"}


class ISB_OT_upgrade_models(bpy.types.Operator):
    bl_idname = "isb.upgrade_models"
    bl_label = "下载高质量模型"
    bl_description = "高质量深度模型（约 420 MB）和快速去背景；需联网"

    def execute(self, context):
        try:
            if not bpy.app.online_access:
                raise ValueError("需先在 首选项 > 系统 允许联网；或使用离线包")
            from . import runtime_status
            state = runtime_status.refresh_status(bpy.path.abspath(ai_jobs.preferences().runtime_root))
            operation = "prepare_background" if state["background"]["installed"] else "prepare_runtime"
            ai_jobs.enqueue(operation, high_depth=True)
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        return {"FINISHED"}


def _model_manager_state(prefs):
    from . import runtime_status
    plan = preparation_plan(prefs)
    plan["pro_root"] = effective_pro_root(prefs)
    runtime_status.refresh_pro_status(plan["pro_root"])
    runtime_status.get_gen_status(effective_gen_root(prefs), refresh=True)
    runtime_status.get_hunyuan_status(effective_hunyuan_root(prefs), refresh=True)
    return plan, runtime_status.get_status(plan["root"])


def draw_model_management(layout, prefs, plan=None):
    """Draw existing management actions from cached status; never prepare on draw."""
    import os
    from . import runtime_status
    root = bpy.path.abspath(prefs.runtime_root)
    state = runtime_status.get_status(root)
    pro = runtime_status.get_pro_status(effective_pro_root(prefs))
    provider = state.get("provider")
    profile = plan.get("profile") if plan is not None else (
        "directml" if provider == "DmlExecutionProvider" or provider is None and os.name == "nt" else None)
    gpu = plan.get("gpu", False) if plan is not None else profile == "directml"
    layout.label(text="本地模型 · 图片不上传", icon="LOCKED")
    for _key, label, hint in model_rows(state, profile, pro):
        row = layout.row(align=True)
        row.label(text=label)
        row.label(text=hint)
    try:
        action = missing_models_plan(state, profile)
    except ValueError:
        action = None
        layout.label(text="文件异常，请先检查", icon="ERROR")
    else:
        if action is None:
            layout.label(text="基础模型已齐全", icon="CHECKMARK")
    if action is not None:
        row = layout.row()
        row.enabled = bool(bpy.app.online_access)
        row.operator("isb.prepare_missing_models", text="下载缺失模型", icon="IMPORT")
        if not bpy.app.online_access:
            layout.label(text="需允许 Blender 联网，或使用离线包", icon="INFO")
    row = layout.row(align=True)
    if pro["depth"]["installed"] or pro["depth"]["state"] == "invalid":
        row.operator("isb.prepare_pro", text="检查 Pro", icon="FILE_REFRESH").verify_only = True
    else:
        row.enabled = bool(bpy.app.online_access)
        row.operator("isb.prepare_pro", text="下载 Pro", icon="IMPORT")
        layout.label(text="Pro 需 RTX 30+ 或同代专业卡", icon="MEMORY")
    row = layout.row(align=True)
    row.operator("isb.check_runtime", text="检查本地文件", icon="FILE_REFRESH")
    row.operator("isb.install_bundle", text="离线包", icon="PACKAGE")
    from .runtime.gen_feature import ENABLED
    if ENABLED:
        gen = runtime_status.get_gen_status(effective_gen_root(prefs))
        installed = bool(gen['depth']['installed'])
        invalid = gen['depth']['state'] == 'invalid'
        hint = '需准备' if invalid else '已安装' if installed else '未安装'
        layout.label(text='完整生成 · TripoSR · ' + hint)
        failure = gen.get('prepare_failure')
        if failure:
            layout.label(text=failure['reason'], icon='ERROR')
        row = layout.row(align=True)
        download = row.row(align=True)
        download.enabled = bool(bpy.app.online_access)
        download.operator('isb.prepare_gen', text='重新准备' if installed or invalid or failure else '安装模型',
                          icon='IMPORT').force_prepare = True
        row.operator('isb.install_bundle', text='离线包', icon='PACKAGE').backend = 'triposr'
        if installed:
            row.operator('isb.prepare_gen', text='检查', icon='FILE_REFRESH').verify_only = True
        layout.prop(prefs, 'gen_runtime_root', text='生成目录')
        multi = runtime_status.get_hunyuan_status(effective_hunyuan_root(prefs))
        layout.label(text='多图生成 · Hunyuan · ' + multi['depth']['label'])
        if multi.get('prepare_failure'):
            layout.label(text=multi['prepare_failure']['reason'], icon='ERROR')
        row = layout.row(align=True)
        row.operator('isb.prepare_hunyuan', text='重新准备' if multi['depth']['installed'] else '安装模型', icon='IMPORT')
        row.operator('isb.install_bundle', text='离线包', icon='PACKAGE').backend = 'hunyuan'
        row.operator('isb.prepare_hunyuan', text='检查', icon='FILE_REFRESH').verify_only = True
        layout.prop(prefs, 'hunyuan_runtime_root', text='多图目录')
        layout.prop(prefs, 'paint_runtime_root', text='Paint 模型目录')
        layout.prop(prefs, 'paint21_runtime_root', text='Paint 2.1 目录')
        layout.prop(prefs, 'trellis2_runtime_root', text='TRELLIS.2 目录')
        layout.prop(prefs, 'flux_runtime_root', text='贴图增强目录')
        layout.prop(prefs, 'pixal_runtime_root', text='Pixal3D 目录')
        layout.prop(prefs, 'pixal_encoder_root', text='TRELLIS.2 编码器')
        layout.prop(prefs, 'hi3d_runtime_root', text='Hi3D 目录')
    if not gpu:
        import os
        if os.name == "nt":
            layout.operator("isb.enable_gpu", icon="MEMORY")


class ISB_OT_download_models(bpy.types.Operator):
    bl_idname = "isb.download_models"
    bl_label = "模型管理"
    bl_description = "查看已安装模型；需要时下载缺失模型或安装离线包"

    def invoke(self, context, event):
        try:
            self._plan, _state = _model_manager_state(ai_jobs.preferences())
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        return context.window_manager.invoke_popup(self, width=390)

    def draw(self, context):
        plan = getattr(self, "_plan", None)
        if plan is None:
            self.layout.label(text="请关闭后重新打开")
            return
        draw_model_management(self.layout, ai_jobs.preferences(), plan)

    def execute(self, context):
        return {"FINISHED"}


class ISB_OT_generation_setup(bpy.types.Operator):
    bl_idname = 'isb.generation_setup'
    bl_label = '完整生成'
    bl_description = '查看完整生成需要的设置'
    action: EnumProperty(items=[('OPEN', '查看', ''), ('GPU', '开启 GPU', ''),
                                ('FAST', '切换 Fast', '')], default='OPEN', options={'SKIP_SAVE'})

    def invoke(self, context, event):
        if self.action != 'OPEN':
            return self.execute(context)
        return context.window_manager.invoke_popup(self, width=360)

    def draw(self, context):
        from .generation_ops import access
        reason, action = access()
        if reason:
            self.layout.label(text=reason)
        if action == 'INSTALL':
            self.layout.operator('isb.download_models', text='安装模型', icon='IMPORT')
        elif action in {'GPU', 'FAST'}:
            self.layout.operator('isb.generation_setup',
                text='开启 GPU' if action == 'GPU' else '切换 Fast').action = action
        else:
            self.layout.label(text='已就绪')

    def execute(self, context):
        prefs = ai_jobs.preferences()
        if self.action == 'GPU':
            prefs.ai_use_gpu = True
        elif self.action == 'FAST':
            prefs.ai_depth_quality = 'FAST'
        return {'FINISHED'}


class ISB_OT_prepare_missing_models(bpy.types.Operator):
    bl_idname = "isb.prepare_missing_models"
    bl_label = "下载缺失模型"
    bl_description = "只补齐当前环境的缺失模型，复用已校验文件，不重装已有依赖"

    def execute(self, context):
        try:
            prefs = ai_jobs.preferences()
            plan, state = _model_manager_state(prefs)
            action = missing_models_plan(state, plan["profile"])
            if action is None:
                self.report({"INFO"}, "模型已齐全，无需下载")
                return {"FINISHED"}
            if not bpy.app.online_access:
                raise ValueError("需先在 首选项 > 系统 允许联网；或使用离线包")
            if any(job["operation"] in ai_jobs.PREPARATION and job["status"] not in ai_jobs.TERMINAL
                   and job["runtime_root"] == plan["root"] for job in ai_jobs.JOBS):
                self.report({"INFO"}, "模型准备已在任务中")
                return {"FINISHED"}
            validate_preparation_bootstrap(prefs, plan,
                                           include_background=action["operation"] == "prepare_background")
            ai_jobs.enqueue(action["operation"], profile=action["profile"], high_depth=action["high_depth"],
                            upscale=action["upscale"])
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "缺失模型已加入下载任务")
        return {"FINISHED"}


class ISB_OT_run_depth(bpy.types.Operator):
    bl_idname = "isb.run_depth"
    bl_label = "生成 AI 深度"
    bl_description = "在本机 CPU 运行 MoGe 深度，完成后由你点击应用"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _active(context) is not None

    def execute(self, context):
        try:
            obj = _active(context)
            check_geometry(obj)
            ai_jobs.enqueue("depth", obj, explicit=True)
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        return {"FINISHED"}


class ISB_OT_cancel_job(bpy.types.Operator):
    bl_idname = "isb.cancel_job"
    bl_label = "取消任务"
    job_id: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        job = ai_jobs.find_job(self.job_id)
        if job is None:
            self.report({"ERROR"}, "任务不存在")
            return {"CANCELLED"}
        ai_jobs.cancel(job)
        return {"FINISHED"}


class ISB_OT_apply_ai_depth(bpy.types.Operator):
    bl_idname = "isb.apply_ai_depth"
    bl_label = "应用深度结果"
    bl_description = "再次核对对象与参数，将结果保存为持久深度并一次提交几何"
    bl_options = {"REGISTER", "UNDO"}
    job_id: StringProperty(options={"HIDDEN"})
    asset_directory: StringProperty(name="持久深度资产目录", subtype="DIR_PATH")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        if not bpy.data.filepath:
            return context.window_manager.invoke_props_dialog(self, width=460)
        return self.execute(context)

    def execute(self, context):
        job = ai_jobs.find_job(self.job_id)
        if job is None or job["operation"] != "depth" or job["status"] != "READY_TO_IMPORT":
            self.report({"ERROR"}, "任务没有可应用的结果，或已经应用/取消")
            return {"CANCELLED"}
        try:
            from .licensing import require_active
            require_active()
        except ValueError as exc:
            _report_error(self, exc)
            return {'CANCELLED'}
        try:
            obj = ai_jobs.validate_target(job)
            ai_jobs.validate_result(job, job["result"])
        except Exception as exc:
            ai_jobs.change(job, "STALE", str(exc))
            _report_error(self, exc)
            return {"CANCELLED"}
        try:
            with context.temp_override(object=obj, active_object=obj):
                result = bpy.ops.isb.import_depth(filepath=job["result"]["manifest_absolute_path"],
                    asset_directory=self.asset_directory, aspect_policy=obj.isb.depth_aspect_policy)
            if result != {"FINISHED"}:
                raise ValueError("深度应用未完成；保留已有网格和待应用结果")
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        ai_jobs.change(job, "SUCCEEDED", "已应用并保存为持久深度资产")
        return {"FINISHED"}


class ISB_OT_retry_job(bpy.types.Operator):
    bl_idname = "isb.retry_job"
    bl_label = "按当前图片重新运行"
    bl_description = "创建新任务，重新读取当前源图片与参数；不会重新应用旧结果"
    job_id: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        try:
            job = ai_jobs.find_job(self.job_id)
            if not job or job["status"] not in ai_jobs.TERMINAL:
                raise ValueError("任务还未结束")
            obj = None
            if job["operation"] not in ai_jobs.PREPARATION:
                identity = job.get("identity") or {}
                objects = [o for o in bpy.data.objects if o.isb.managed and o.isb.object_uuid == identity.get("object_uuid")]
                if len(objects) != 1:
                    raise ValueError("原目标不再唯一可用，请选择对象并新建任务")
                obj = objects[0]
                if job["operation"] == "depth":
                    check_geometry(obj)
            if job["operation"] in ai_jobs.PREPARATION:
                from .runtime_actions import prepare_retry_kwargs
                ai_jobs.enqueue(job["operation"], **prepare_retry_kwargs(job))
            else:
                ai_jobs.enqueue(job["operation"], obj)
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        return {"FINISHED"}


CLASSES = (ISB_preferences, ISB_OT_open_settings, ISB_OT_repair_runtime, ISB_OT_check_runtime, ISB_OT_refresh_runtime_status, ISB_OT_prepare_pro, ISB_OT_prepare_gen, ISB_OT_prepare_hunyuan, ISB_OT_prepare_runtime, ISB_OT_enable_gpu, ISB_OT_install_bundle, ISB_OT_upgrade_models, ISB_OT_download_models, ISB_OT_generation_setup, ISB_OT_prepare_missing_models, ISB_OT_run_depth, ISB_OT_cancel_job, ISB_OT_apply_ai_depth, ISB_OT_retry_job)
