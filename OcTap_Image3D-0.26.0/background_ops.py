"""Explicit continuous-alpha preview, apply and original-image restoration."""
from pathlib import Path

import bpy
from .error_reporting import report_error as _report_error
from bpy.props import EnumProperty, StringProperty

from . import ai_jobs
from .adapters.background import persist_background_asset, read_background_asset
from .adapters.images import copy_pixels, load_source_image
from .adapters.materials import create_material
from .image_ops import _active, _commit_mesh, _remove_unused, _uuid_for

_previews = []


def _replace_texture(obj, image, orientation, state):
    mesh = material = None
    try:
        if obj.library or obj.data.library:
            raise ValueError("请先将链接对象及网格转为本地")
        material = create_material(image, obj.isb.applied_shader_mode, orientation)
        mesh = obj.data.copy()
        mesh["isb_owned_mesh"] = True
        indices = [face.material_index for face in mesh.polygons]
        mesh.materials.clear()
        for index, slot in enumerate(obj.material_slots):
            mesh.materials.append(material if index == 0 else slot.material)
        if not obj.material_slots:
            mesh.materials.append(material)
        for face, index in zip(mesh.polygons, indices):
            face.material_index = index
        _commit_mesh(obj, mesh, {"object_uuid": _uuid_for(obj), **state})
    except Exception:
        _remove_unused([mesh], [material])
        raise


def _directory(explicit):
    if explicit.strip():
        return Path(bpy.path.abspath(explicit)).resolve()
    if bpy.data.filepath:
        blend = Path(bpy.data.filepath)
        return blend.parent / (blend.stem + "_isb_assets") / "background"
    raise ValueError("请先保存工程，或指定去背景资产目录")


class ISB_OT_prepare_background(bpy.types.Operator):
    bl_idname = "isb.prepare_background"
    bl_label = "准备去背景模型"
    bl_description = "打开统一准备对话框，包含 BiRefNet Lite；图片不上传"

    def invoke(self, context, event):
        return bpy.ops.isb.prepare_runtime("INVOKE_DEFAULT", include_background=True)

    def execute(self, context):
        return bpy.ops.isb.prepare_runtime("EXEC_DEFAULT", include_background=True)


class ISB_OT_run_background(bpy.types.Operator):
    bl_idname = "isb.run_background"
    bl_label = "生成去背景结果"
    bl_description = "本地 CPU 运行 BiRefNet Lite；完成后先预览，再点击应用"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _active(context) is not None

    def execute(self, context):
        try:
            ai_jobs.enqueue("background", _active(context), explicit=True)
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        return {"FINISHED"}


class ISB_OT_apply_background(bpy.types.Operator):
    bl_idname = "isb.apply_background"
    bl_label = "应用去背景结果"
    bl_description = "保留原图，独立打包 RGBA；仅替换当前对象的正面图片，保留几何"
    bl_options = {"REGISTER", "UNDO"}
    job_id: StringProperty(options={"HIDDEN"})
    asset_directory: StringProperty(name="去背景资产目录", subtype="DIR_PATH")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        if not bpy.data.filepath:
            return context.window_manager.invoke_props_dialog(self, width=460)
        return self.execute(context)

    def execute(self, context):
        job = ai_jobs.find_job(self.job_id)
        if not job or job["operation"] != "background" or job["status"] != "READY_TO_IMPORT":
            self.report({"ERROR"}, "没有可应用的去背景结果")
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
        image = original = None
        try:
            task_manifest = Path(job["result"]["manifest_absolute_path"])
            image, source = load_source_image(str(task_manifest.parent / "rgba.png"), pack=True)
            p = obj.isb
            state = {**source, "source_image": image, "source_revision": p.source_revision + 1}
            if p.original_image is None:
                original = p.source_image.copy()
                original["isb_owned_image"] = True
                if p.source_image.is_dirty:
                    copy_pixels(p.source_image, original)
                    original.update()
                original.pack()
                if original.packed_file is None:
                    raise ValueError("原图打包失败，未应用结果")
                state.update(original_image=original, original_hash=p.source_hash,
                             original_path=p.source_path, original_orientation=p.source_orientation)
            # Decode/pack both images before publishing any project asset.
            durable = persist_background_asset(task_manifest, _directory(self.asset_directory))
            image.filepath = str(durable.parent / "rgba.png")
            state.update(source_path=str(durable.parent / "rgba.png"), background_manifest=str(durable))
            _replace_texture(obj, image, 1, state)
            job["result"]["durable_manifest"] = str(durable)
            ai_jobs.change(job, "SUCCEEDED", "去背景已应用；原图可恢复")
        except Exception as exc:
            _remove_unused(images=[image, original])
            _report_error(self, exc)
            return {"CANCELLED"}
        return {"FINISHED"}


class ISB_OT_restore_original(bpy.types.Operator):
    bl_idname = "isb.restore_original"
    bl_label = "恢复去背景前原图"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = _active(context)
        return context.mode == "OBJECT" and obj is not None and obj.isb.original_image is not None

    def execute(self, context):
        try:
            obj = _active(context)
            p = obj.isb
            image = p.original_image
            if not len(image.pixels):
                raise ValueError("保留的原图无法解码")
            _replace_texture(obj, image, p.original_orientation, {
                "source_image": image, "source_orientation": p.original_orientation,
                "source_hash": p.original_hash, "source_path": p.original_path,
                "source_revision": p.source_revision + 1, "background_manifest": "",
                "original_image": None, "original_hash": "", "original_path": "", "original_orientation": 1})
        except Exception as exc:
            _report_error(self, exc)
            return {"CANCELLED"}
        return {"FINISHED"}


class ISB_OT_preview_background(bpy.types.Operator):
    bl_idname = "isb.preview_background"
    bl_label = "原图与结果对照"
    bl_description = "左侧原图、右侧连续 Alpha 结果；Esc 返回 3D 视图"
    job_id: StringProperty(options={"HIDDEN"})
    background: EnumProperty(items=[("black", "黑底", ""), ("white", "白底", ""), ("checker", "棋盘格", "")], default="checker")

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        image = None
        try:
            job = ai_jobs.find_job(self.job_id)
            if job is None:
                from .task_cache import task_id
                if task_id(self.job_id) and not (ai_jobs.jobs_root() / self.job_id).is_dir():
                    self.report({'INFO'}, '原任务缓存已清理')
                    return {'CANCELLED'}
            if not job or job["status"] not in {"READY_TO_IMPORT", "SUCCEEDED"} or job["operation"] != "background":
                raise ValueError("没有可预览的去背景结果")
            manifest = job["result"].get("durable_manifest") or job["result"]["manifest_absolute_path"]
            if not Path(manifest).is_file() or any(not (Path(manifest).parent / name).is_file()
                    for name in ('rgba.png', 'alpha.png', 'preview_black.png', 'preview_white.png', 'preview_checker.png')):
                self.report({'INFO'}, '原任务缓存已清理')
                return {'CANCELLED'}
            info = read_background_asset(manifest)
            image, _ = load_source_image(str(Path(manifest).parent / info["previews"][self.background]["file"]), pack=False)
            self._area, self._image = context.area, image
            self._old_type = context.area.type
            _previews.append(self)
            context.area.type = "IMAGE_EDITOR"
            context.area.spaces.active.image = image
            context.area.spaces.active.display_channels = "COLOR"
            bpy.ops.image.view_all(fit_view=True)
            context.window_manager.modal_handler_add(self)
            self.report({"INFO"}, "左：原图；右：去背景。Esc 返回 3D 视图")
        except Exception as exc:
            if self in _previews:
                self.finish()
            else:
                _remove_unused(images=[image])
            _report_error(self, exc)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def finish(self):
        try:
            if self._area.type == "IMAGE_EDITOR":
                self._area.spaces.active.image = None
                self._area.type = self._old_type
        except (ReferenceError, AttributeError):
            pass
        # Blender's retained Image Editor space can keep a UI user after image
        # is set to None. This ID was exclusively created by this preview.
        try:
            bpy.data.images.remove(self._image, do_unlink=True)
        except ReferenceError:
            pass
        if self in _previews:
            _previews.remove(self)

    def modal(self, context, event):
        if self not in _previews:
            return {"CANCELLED"}
        if event.type == "ESC" or self._area.type != "IMAGE_EDITOR":
            self.finish()
            return {"CANCELLED"}
        return {"PASS_THROUGH"}


def close_previews():
    for preview in tuple(_previews):
        preview.finish()


CLASSES = (ISB_OT_prepare_background, ISB_OT_run_background, ISB_OT_apply_background,
           ISB_OT_restore_original, ISB_OT_preview_background)
