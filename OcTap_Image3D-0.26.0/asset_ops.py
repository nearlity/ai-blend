"""Explicit asset import with saved scene identity and per-instance receipts."""
import json
from pathlib import Path
import uuid

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, StringProperty
import numpy as np
from mathutils import Matrix

from .runtime import mesh_asset

_SCENES = {}


def _uuid(value):
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError):
        return None


@persistent
def sync_scene_ids(*args):
    scenes = list(bpy.data.scenes)
    project = next((_uuid(s.get('isb_project_uuid')) for s in scenes if _uuid(s.get('isb_project_uuid'))), None) or str(uuid.uuid4())
    used = set()
    # Existing scene identities win over copies with the same saved UUID.
    scenes.sort(key=lambda s: 0 if _SCENES.get(s.session_uid) == s.get('isb_scene_uuid') else 1)
    for scene in scenes:
        if scene.library:
            continue
        identity = _uuid(scene.get('isb_scene_uuid'))
        if identity is None or identity in used:
            identity = str(uuid.uuid4())
        scene['isb_project_uuid'], scene['isb_scene_uuid'] = project, identity
        used.add(identity)
        _SCENES[scene.session_uid] = identity
    alive = {scene.session_uid for scene in scenes}
    for key in list(_SCENES):
        if key not in alive:
            del _SCENES[key]


def project_identity(scene):
    sync_scene_ids()
    return scene['isb_project_uuid'], scene['isb_scene_uuid']


def find_import(scene, revision, intent):
    project, scene_id = project_identity(scene)
    for obj in scene.objects:
        try:
            raw = obj.get('isb_import_receipt', '{}')
            if not isinstance(raw, str) or len(raw) > 16384:
                continue
            receipt = json.loads(raw)
            if not isinstance(receipt, dict):
                continue
        except (ValueError, TypeError):
            continue
        if (receipt.get('project_uuid') == project and receipt.get('scene_uuid') == scene_id
                and receipt.get('revision_id') == revision and receipt.get('import_intent') == intent
                and receipt.get('object_uuid') == obj.isb.object_uuid):
            return obj
    return None


def build_material(description, resources, root, images):
    from .adapters.asset_materials import build
    return build(description, resources, root, images)


def _legacy_preview(manifest):
    from .adapters.generated import read_generated_asset
    info = read_generated_asset(manifest)
    identity = str(uuid.uuid5(uuid.NAMESPACE_URL, mesh_asset.sha256(manifest)))
    return dict(asset_id=identity, revision_id=identity, materials=[{'vertex_color': True}],
        resources={}, provenance=info['metadata'], digests={}, working=dict(vertices=info['vertices'],
        faces=info['faces'], material_indices=np.zeros(len(info['faces']), np.int32), colors=info['colors'],
        uv_sets={'UVMap': info['uv'][info['faces']]}))


def import_revision(context, manifest, *, import_intent, preview_only=False, transform=None):
    if context.mode != 'OBJECT':
        raise ValueError('请切换到物体模式')
    if not _uuid(import_intent):
        raise ValueError('导入意图无效')
    manifest = mesh_asset.no_links(manifest)
    header = mesh_asset.json_file(manifest)
    if header.get('schema_version') == 1:
        if not preview_only:
            raise ValueError('旧结果缺少完整外观，请选择顶点色预览')
        info = _legacy_preview(manifest)
    else:
        info = mesh_asset.read_asset(manifest)
    existing = find_import(context.scene, info['revision_id'], import_intent)
    if existing:
        return existing
    value = info['working']
    mesh = obj = None
    materials, images = [], []
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    try:
        mesh = bpy.data.meshes.new('ISB Working Mesh')
        mesh['isb_owned_mesh'] = True
        from .runtime.mesh_rna import fill_triangles
        fill_triangles(mesh, value['vertices'], value['faces'])
        for name, uv in value['uv_sets'].items():
            layer = mesh.uv_layers.new(name=name)
            layer.data.foreach_set('uv', uv.ravel())
        if 'colors' in value:
            colors = value['colors']
            if colors.shape[1] == 3:
                colors = np.column_stack((colors, np.ones(len(colors), np.float32)))
            linear = colors.copy(); rgb = linear[:, :3]
            linear[:, :3] = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            layer = mesh.color_attributes.new(name='ISB Generated Color', type='FLOAT_COLOR', domain='POINT')
            layer.data.foreach_set('color', linear.ravel())
        for description in info['materials']:
            material = build_material(description, info['resources'], manifest.parent, images)
            materials.append(material); mesh.materials.append(material)
        mesh.polygons.foreach_set('material_index', value['material_indices'])
        mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
        mesh.update()
        if 'normals' in value:
            mesh.normals_split_custom_set(value['normals'].reshape(-1, 3))
        obj = bpy.data.objects.new('ISB 完整生成', mesh)
        if transform is not None:
            matrix = np.asarray(transform, dtype=np.float64)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError('导入变换无效')
            obj.matrix_world = Matrix(matrix.tolist())
        state = obj.isb
        state.managed = True; state.geometry_type = 'GENERATED'; state.schema_version = 2
        state.object_uuid = str(uuid.uuid4())
        if images:
            state.source_image = images[0]
            state.image_width, state.image_height = images[0].size
        state.source_hash = str(info['provenance'].get('input_sha256') or '')
        state.source_revision = 1
        from .adapters.meshes import mesh_signature
        state.mesh_signature = mesh_signature(mesh)
        obj['isb_generated_version'] = 2
        obj['isb_asset_manifest'] = str(manifest)
        obj['isb_asset_digests'] = json.dumps(info['digests'], sort_keys=True)
        project, scene_id = project_identity(context.scene)
        receipt = dict(project_uuid=project, scene_uuid=scene_id, asset_id=info['asset_id'],
            revision_id=info['revision_id'], import_intent=import_intent, object_uuid=state.object_uuid,
            manifest_sha256=mesh_asset.sha256(manifest), preview_only=preview_only)
        obj['isb_import_receipt'] = json.dumps(receipt, sort_keys=True)
        context.collection.objects.link(obj)
        for other in selected:
            other.select_set(False)
        obj.select_set(True); context.view_layer.objects.active = obj
        context.view_layer.update()
        from .normal_binding import track
        track(obj)
        return obj
    except BaseException:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        for material in materials:
            if material.users == 0:
                bpy.data.materials.remove(material)
        for image in images:
            if image.users == 0:
                bpy.data.images.remove(image)
        for other in selected:
            other.select_set(True)
        context.view_layer.objects.active = active
        raise


def recoverable(job):
    return (job.get('operation') == 'generate' and job.get('status') != 'CANCELLED'
            and bool(job.get('result_validated') or job.get('status') == 'SUCCEEDED')
            and bool((job.get('result') or {}).get('manifest_absolute_path')))


def job_manifest(job):
    from .runtime.data_paths import resolve_saved
    directory = mesh_asset.no_links(job['directory'])
    path = resolve_saved(job['result']['manifest_absolute_path'])
    if not path.is_relative_to(directory):
        raise ValueError('结果文件越出任务目录')
    return path


class ISB_OT_import_generated(bpy.types.Operator):
    bl_idname = 'isb.import_generated'
    bl_label = '导入结果'
    bl_description = '导入已完成的资产，不运行模型'
    bl_options = {'REGISTER', 'UNDO'}
    job_id: StringProperty(options={'SKIP_SAVE'})
    new_instance: BoolProperty(default=False, options={'SKIP_SAVE'})
    preview_only: BoolProperty(name='顶点色预览', default=False, options={'SKIP_SAVE'})

    def invoke(self, context, event):
        from . import ai_jobs
        job = ai_jobs.find_job(self.job_id)
        if not job or not recoverable(job):
            return self.execute(context)
        try:
            header = mesh_asset.json_file(job_manifest(job))
        except (ValueError, OSError, KeyError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if header.get('schema_version') == 1:
            self.preview_only = True
            return context.window_manager.invoke_props_dialog(self, width=320, confirm_text='导入预览')
        return self.execute(context)

    def draw(self, context):
        self.layout.label(text='旧结果缺少完整贴图，导入顶点色预览')

    def execute(self, context):
        from . import ai_jobs
        from .licensing import require_active
        try:
            require_active()
            job = ai_jobs.find_job(self.job_id)
            if not job or not recoverable(job):
                raise ValueError('没有已校验的可导入结果')
            if not _uuid(job.get('import_intent')):
                job['import_intent'] = str(uuid.uuid4())
                ai_jobs.save_record(job)
            intent = str(uuid.uuid4()) if self.new_instance else job['import_intent']
            obj = import_revision(context, job_manifest(job), import_intent=intent,
                                  preview_only=self.preview_only, transform=job.get('import_transform'))
            job['pipeline_import'] = dict(state='SUCCEEDED', receipt=json.loads(obj['isb_import_receipt']))
            ai_jobs.change(job, 'SUCCEEDED', '结果已导入')
            if context.area and context.area.type=='VIEW_3D' and obj.isb.source_image:
                from .generation_style import material_preview
                material_preview(context,area=context.area)
        except (ValueError, OSError, KeyError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def draw_history(layout, jobs, *, show_results=True):
    for job in ([j for j in jobs if recoverable(j)][-5:] if show_results else []):
        row = layout.row(align=True)
        row.label(text=job['job_id'][:8])
        row.operator('isb.import_generated', text='导入结果', icon='IMPORT').job_id = job['job_id']
        op = row.operator('isb.import_generated', text='新建实例', icon='DUPLICATE')
        op.job_id, op.new_instance = job['job_id'], True


class ISB_OT_retry_generated(bpy.types.Operator):
    bl_idname = 'isb.retry_generated'
    bl_label = '重试失败阶段'
    bl_description = '新建尝试，复用已校验的上游结果'
    job_id: StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        from . import ai_jobs
        try:
            job = ai_jobs.find_job(self.job_id)
            if job is None:
                raise ValueError('原任务不存在')
            ai_jobs.enqueue_generation_retry(job)
        except (ValueError, OSError, KeyError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def register():
    for handlers in (bpy.app.handlers.save_pre, bpy.app.handlers.load_post):
        if sync_scene_ids not in handlers:
            handlers.append(sync_scene_ids)


def unregister():
    for handlers in (bpy.app.handlers.save_pre, bpy.app.handlers.load_post):
        if sync_scene_ids in handlers:
            handlers.remove(sync_scene_ids)
    _SCENES.clear()


CLASSES = (ISB_OT_import_generated, ISB_OT_retry_generated)
