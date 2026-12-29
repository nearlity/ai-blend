"""View-aligned image paste with conservative native-copy arbitration."""
import hashlib
from pathlib import Path
import tempfile

import bpy
from bpy.props import BoolProperty
from mathutils import Matrix, Vector
from bpy_extras import view3d_utils

from . import log
from .adapters import clipboard
from .adapters.images import MAX_DIMENSION, MAX_PIXELS, load_source_image, inspect_image, file_hash, copy_pixels
from .error_reporting import report_error
from .image_ops import create_image_object, _remove_unused, _active

_keymaps = []
_menu_registered = False
_router = clipboard.PasteRouter()


def image_reference(context):
    obj = context.active_object
    return obj if (obj and obj.type == "EMPTY" and obj.empty_display_type == "IMAGE"
                   and isinstance(obj.data, bpy.types.Image)) else None


def _copybuffer_stamp():
    # Blender's copybuffer is in the base temp directory, not its per-session
    # blender_* directory. Include both for a custom user temporary directory.
    roots = {Path(tempfile.gettempdir())}
    if bpy.app.tempdir:
        roots.update((Path(bpy.app.tempdir), Path(bpy.app.tempdir).parent))
    values = []
    for root in roots:
        path = root / "copybuffer.blend"
        try:
            stat = path.stat()
            values.append((str(path), stat.st_mtime_ns, stat.st_size))
        except OSError:
            pass
    return tuple(sorted(values)) or None


def _sequence():
    try:
        return clipboard.sequence_number()
    except OSError:
        return None


def _observe_copybuffer():
    _router.observe(_sequence(), _copybuffer_stamp())
    return .1


def _view_placement(context, mouse=None):
    area = context.area
    if area is None or area.type != "VIEW_3D":
        raise ValueError("请把鼠标移到 3D 视图后粘贴图片")
    region = context.region
    if region is None or region.type != "WINDOW":
        region = next((r for r in area.regions if r.type == "WINDOW"), None)
    rv3d = context.region_data or area.spaces.active.region_3d
    if region is None or rv3d is None or min(region.width, region.height) < 2:
        raise ValueError("当前 3D 视图尚未就绪，请稍后重试")
    point = mouse if mouse is not None else (region.width * .5, region.height * .5)
    depth = context.scene.cursor.location
    # A cursor behind the camera must not make the pasted image invisible.
    if rv3d.is_perspective:
        eye = rv3d.view_matrix.inverted().translation
        forward = -(rv3d.view_rotation @ Vector((0, 0, 1)))
        if (depth - eye).dot(forward) <= .001:
            depth = rv3d.view_location
    position = view3d_utils.region_2d_to_location_3d(region, rv3d, point, depth)
    low = view3d_utils.region_2d_to_location_3d(region, rv3d, (point[0], 0), depth)
    high = view3d_utils.region_2d_to_location_3d(region, rv3d, (point[0], region.height), depth)
    height = max(.001, min(100000.0, (high - low).length * .5))
    matrix = rv3d.view_rotation.to_matrix().to_4x4()
    matrix.translation = position
    return matrix, height


def _orientation_matrix(orientation):
    # Inverse of the material's output-UV -> raw-image mapping. Image Empty
    # displays raw pixels, so apply EXIF orientation in its local transform.
    rows = {1: (1, 0, 0, 1), 2: (-1, 0, 0, 1), 3: (-1, 0, 0, -1),
            4: (1, 0, 0, -1), 5: (0, -1, -1, 0), 6: (0, 1, -1, 0),
            7: (0, 1, 1, 0), 8: (0, -1, 1, 0)}
    a, b, c, d = rows[orientation]
    return Matrix(((a, b, 0, 0), (c, d, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))


def _cached_image(digest):
    for image in bpy.data.images:
        if (image.get("isb_sha256") == digest and image.source == "FILE"
                and not image.is_dirty and image.has_data and image.packed_file
                and image.alpha_mode == "STRAIGHT"
                and image.colorspace_settings.name == image.get("isb_paste_colorspace")
                and not image.use_view_as_render
                and hashlib.sha256(image.packed_file.data).hexdigest() == digest):
            return image
    return None


def _load_paste_path(path):
    width, height, orientation = inspect_image(path)
    digest = file_hash(path)
    image = _cached_image(digest)
    if image is not None:
        if orientation >= 5:
            width, height = height, width
        return image, {"source_path": str(path), "source_hash": digest,
                       "image_width": width, "image_height": height,
                       "source_orientation": orientation}, False
    image, source = load_source_image(str(path), pack=True)
    image["isb_sha256"] = source["source_hash"]
    image["isb_paste_colorspace"] = image.colorspace_settings.name
    return image, source, True


def create_reference(context, image, source, *, matrix, height, name, owned=False):
    """Commit one native Image Empty; failure leaves borrowed images intact."""
    obj = None
    previous_active = context.view_layer.objects.active
    previous_selected = list(context.selected_objects)
    try:
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_type = "IMAGE"
        obj.data = image
        obj.empty_image_depth = "DEFAULT"
        obj.empty_image_side = "DOUBLE_SIDED"
        obj.use_empty_image_alpha = True
        obj.show_empty_image_orthographic = True
        obj.show_empty_image_perspective = True
        obj.show_empty_image_only_axis_aligned = False
        obj.empty_image_offset = (-.5, -.5)
        obj.empty_display_size = height * max(image.size) / source["image_height"]
        obj.matrix_world = matrix @ _orientation_matrix(source["source_orientation"])
        obj["isb_reference"] = True
        obj["isb_source_path"] = source["source_path"]
        obj["isb_source_hash"] = source["source_hash"]
        context.collection.objects.link(obj)
        for selected in previous_selected:
            selected.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return obj
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        if owned:
            _remove_unused(images=[image])
        for selected in previous_selected:
            selected.select_set(True)
        context.view_layer.objects.active = previous_active
        raise


def _paste_path(context, path, *, matrix, height, mode, clipboard_source=False):
    image, source, owned = _load_paste_path(path)
    if clipboard_source:
        source["source_path"] = "clipboard://image"
        if owned:
            image.filepath_raw = "//ISB_Clipboard.png"
    if mode == "REFERENCE":
        return create_reference(context, image, source, matrix=matrix, height=height,
                                name="ISB 图片参考", owned=owned)
    # The existing plane transaction owns its input. Protect a borrowed cached
    # image from zero-user cleanup if creation fails before an object links it.
    previous_fake_user = image.use_fake_user
    if not owned:
        image.use_fake_user = True
    try:
        obj = create_image_object(context, image, source, name="ISB 图片平面",
                                  height=height, matrix_world=matrix)
    finally:
        if not owned:
            image.use_fake_user = previous_fake_user
    # A textured mesh is grey in Solid shading. This is the explicit PLANE
    # preference; reference paste leaves the current viewport shading intact.
    context.space_data.shading.type = "MATERIAL"
    return obj


def paste_payload(context, payload, *, mouse=None, mode=None):
    from .licensing import require_active
    require_active()
    if payload is None:
        raise ValueError("剪贴板中没有图片。请在浏览器中复制图片，或复制一个 PNG/JPEG 文件")
    if mode is None:
        from .ai_jobs import preferences
        prefs = preferences()
        mode = getattr(prefs, "paste_mode", "REFERENCE")
    if mode not in {"REFERENCE", "PLANE"}:
        raise ValueError("图片粘贴模式无效")
    matrix, height = _view_placement(context, mouse)
    if payload["kind"] == "file":
        result = _paste_path(context, Path(payload["path"]), matrix=matrix, height=height, mode=mode)
    elif payload["kind"] != "png":
        raise ValueError("不支持的剪贴板图片格式")
    else:
        with tempfile.TemporaryDirectory(prefix="isb-paste-", ignore_cleanup_errors=True) as directory:
            path = Path(directory) / "剪贴板图片.png"
            path.write_bytes(clipboard.validate_png(payload["data"]))
            result = _paste_path(context, path, matrix=matrix, height=height, mode=mode, clipboard_source=True)
    from .ai_jobs import warm
    warm(["depth"])
    if mode == "REFERENCE" and result is not None:
        name = result.name

        def warm_background():
            # An opaque photo usually gets its background removed next; images
            # that already carry transparency do not need BiRefNet at all.
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.type == "EMPTY" and obj.data is not None:
                try:
                    from .shape_ops import image_pixels
                    if int(image_pixels(obj.data)["alpha"].min()) == 255:
                        warm(["background"])
                except Exception as exc:
                    log.logger().info("Background warmup skipped: %s", exc)
            return None
        bpy.app.timers.register(warm_background, first_interval=.05)
    return result


class ISB_OT_paste_image(bpy.types.Operator):
    bl_idname = "isb.paste_image"
    bl_label = "粘贴图片"
    bl_description = "粘贴剪贴板图片（Ctrl+Shift+V）"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if context.mode != "OBJECT":
            cls.poll_message_set("请先切换到物体模式，再粘贴图片")
            return False
        return context.collection is not None and context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        region = next(r for r in context.area.regions if r.type == "WINDOW")
        self._paste_mouse = (event.mouse_x - region.x, event.mouse_y - region.y)
        return self.execute(context)

    def execute(self, context):
        try:
            paste_payload(context, clipboard.read_image(), mouse=getattr(self, "_paste_mouse", None))
        except Exception as exc:
            log.logger().exception("Clipboard image paste failed")
            report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "图片已粘贴并打包")
        return {"FINISHED"}


class ISB_OT_smart_paste_image(bpy.types.Operator):
    bl_idname = "isb.smart_paste_image"
    bl_label = "粘贴图片或对象"
    bl_description = "粘贴图片；复制的物体照常粘贴"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return ISB_OT_paste_image.poll(context)

    def invoke(self, context, event):
        if not _router.allows_image(_sequence(), _copybuffer_stamp()):
            return {"PASS_THROUGH"}
        try:
            payload = clipboard.read_image()
            if payload is None:
                return {"PASS_THROUGH"}
            region = next(r for r in context.area.regions if r.type == "WINDOW")
            paste_payload(context, payload, mouse=(event.mouse_x - region.x, event.mouse_y - region.y))
        except Exception as exc:
            # A recognized image with invalid content is not an instruction to
            # unexpectedly paste an old object from Blender's private buffer.
            log.logger().exception("Smart clipboard image paste failed")
            report_error(self, exc)
            return {"CANCELLED"}
        return {"FINISHED"}


class ISB_OT_track_object_copy(bpy.types.Operator):
    bl_idname = "isb.track_object_copy"
    bl_label = "跟踪对象复制"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        if context.selected_objects:
            _router.note_copy(_sequence(), _copybuffer_stamp())
        return {"PASS_THROUGH"}


def copy_reference_image(image):
    if image.source not in {"FILE", "GENERATED"}:
        raise ValueError("当前仅支持静态图片参考；序列、影片和 UDIM 请先导出为 PNG/JPEG")
    if not len(image.pixels):
        raise ValueError("参考图片没有可读取的像素，请检查源文件")
    width, height = image.size
    if min(width, height) < 1 or max(width, height) > MAX_DIMENSION or width * height > MAX_PIXELS:
        raise ValueError("图片过大或尺寸无效：单边不超过 16384，总像素不超过 33554432")
    copied = image.copy()
    copied["isb_owned_image"] = True
    try:
        if image.is_dirty or image.source == "GENERATED":
            copy_pixels(image, copied)
            copied.update()
        copied.pack()
        if copied.packed_file is None:
            raise ValueError("参考图片无法打包")
        return copied, {
            "source_path": bpy.path.abspath(image.filepath) if image.filepath else "blender://reference-image",
            "source_hash": hashlib.sha256(copied.packed_file.data).hexdigest(),
            "image_width": width, "image_height": height, "source_orientation": 1,
        }
    except Exception:
        _remove_unused(images=[copied])
        raise


class ISB_OT_use_reference(bpy.types.Operator):
    bl_idname = "isb.use_reference"
    bl_label = "使用当前参考图"
    bl_description = "复制为图片平面，原图保留"
    bl_options = {"REGISTER", "UNDO"}
    hide_reference: BoolProperty(name="隐藏原参考图", default=True)

    @classmethod
    def poll(cls, context):
        if context.mode != "OBJECT":
            cls.poll_message_set("请先切换到物体模式")
            return False
        if image_reference(context) is None:
            cls.poll_message_set("请选中一个图片参考对象（Image Empty）")
            return False
        return True

    def execute(self, context):
        reference = image_reference(context)
        if reference is None:
            return {"CANCELLED"}
        try:
            # Blender Empty Size is its longest image dimension. Offset uses
            # full image width/height, and the parent transform is already in world.
            from .licensing import require_active
            require_active()
            width, height = reference.data.size
            if min(width, height) < 1 or reference.empty_display_size <= 0:
                raise ValueError("参考图尺寸无效")
            physical_width = reference.empty_display_size * width / max(width, height)
            physical_height = reference.empty_display_size * height / max(width, height)
            offset = reference.empty_image_offset
            matrix = reference.matrix_world @ Matrix.Translation(
                ((offset[0] + .5) * physical_width, (offset[1] + .5) * physical_height, 0))
            location, rotation, scale = matrix.decompose()
            decomposed = Matrix.LocRotScale(location, rotation, scale)
            tolerance = 1e-5 * max(1.0, *(abs(matrix[r][c]) for r in range(3) for c in range(3)))
            if max(abs(matrix[r][c] - decomposed[r][c]) for r in range(3) for c in range(3)) > tolerance:
                raise ValueError("参考图含父级或约束产生的剪切变换，无法直接复制为独立平面；请先在副本中处理该变换")
            image, source = copy_reference_image(reference.data)
            if reference.get("isb_source_path"):
                source["source_path"] = reference["isb_source_path"]
            create_image_object(context, image, source, name=f"ISB {reference.name}",
                                height=physical_height, matrix_world=matrix,
                                hide_source=reference if self.hide_reference else None)
            if context.area and context.area.type == "VIEW_3D":
                context.area.spaces.active.shading.type = "MATERIAL"
        except Exception as exc:
            log.logger().exception("Image reference conversion failed")
            report_error(self, exc)
            return {"CANCELLED"}
        self.report({"INFO"}, "参考图已复制为图片平面；原图保留，一次撤销可恢复")
        return {"FINISHED"}


class ISB_OT_extract_reference(bpy.types.Operator):
    bl_idname = "isb.extract_reference"
    bl_label = "提取图片参考"
    bl_description = "从旧版图片对象提取独立参考图，保留原模型及其修改"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = _active(context)
        return context.mode == "OBJECT" and obj is not None and obj.isb.source_image is not None

    def execute(self, context):
        original = _active(context)
        try:
            matrix = original.matrix_world.copy()
            location, rotation, scale = matrix.decompose()
            reconstructed = Matrix.LocRotScale(location, rotation, scale)
            tolerance = 1e-5 * max(1.0, *(abs(matrix[r][c]) for r in range(3) for c in range(3)))
            if max(abs(matrix[r][c] - reconstructed[r][c]) for r in range(3) for c in range(3)) > tolerance:
                raise ValueError("原对象含剪切变换，请先在副本中处理该变换再提取参考图")
            image, source = copy_reference_image(original.isb.source_image)
            orientation = original.isb.source_orientation
            source.update(source_path=original.isb.source_path, source_orientation=orientation)
            if orientation >= 5:
                source["image_width"], source["image_height"] = source["image_height"], source["image_width"]
            create_reference(context, image, source, matrix=matrix,
                             height=original.isb.applied_height, name=f"{original.name} 参考图", owned=True)
        except Exception as exc:
            log.logger().exception("Image reference extraction failed")
            report_error(self, exc)
            return {"CANCELLED"}
        return {"FINISHED"}


def _context_menu(self, context):
    if image_reference(context) is not None or _active(context) is not None:
        self.layout.separator()
        self.layout.menu("ISB_MT_object_menu")


def register_shortcuts():
    global _menu_registered
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is not None and not _keymaps:
        keymap = keyconfig.keymaps.new(name="Object Mode", space_type="EMPTY")
        for operator, key, shift in (("isb.smart_paste_image", "V", False),
                                     ("isb.paste_image", "V", True),
                                     ("isb.track_object_copy", "C", False)):
            item = keymap.keymap_items.new(operator, key, "PRESS", ctrl=True, shift=shift)
            _keymaps.append((keymap, item))
    _router.reset(_sequence(), _copybuffer_stamp())
    if not bpy.app.timers.is_registered(_observe_copybuffer):
        bpy.app.timers.register(_observe_copybuffer, first_interval=.1, persistent=True)
    if not _menu_registered:
        bpy.types.VIEW3D_MT_object_context_menu.append(_context_menu)
        _menu_registered = True


def unregister_shortcuts():
    global _menu_registered
    if bpy.app.timers.is_registered(_observe_copybuffer):
        bpy.app.timers.unregister(_observe_copybuffer)
    _router.reset(None, None)
    if _menu_registered:
        bpy.types.VIEW3D_MT_object_context_menu.remove(_context_menu)
        _menu_registered = False
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()


CLASSES = (ISB_OT_paste_image, ISB_OT_smart_paste_image, ISB_OT_track_object_copy,
           ISB_OT_use_reference, ISB_OT_extract_reference)
