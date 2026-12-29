"""Hi3D detail enhancement ("增强细节") of an existing generated asset.

The operation first creates an untextured geometry revision. An explicit
checkbox can chain a repaint; texture history can restore the previous model.
"""
import json
from pathlib import Path
import uuid

import bpy

from . import appearance_jobs, ai_jobs, asset_ops, texture_history
from .runtime import mesh_asset
from .adapters.meshes import mesh_signature

QUALITY = [('512', '512', '最快，细节较少'), ('1024', '1024', '推荐：约 4–6 分钟，显存约 6 GB'),
           ('1536', '1536', '最细：约 10–15 分钟，显存约 10 GB')]


def hi3d_environment():
    prefs = ai_jobs.preferences()
    if not prefs.ai_use_gpu:
        raise ValueError('增强细节需要 NVIDIA GPU')
    root = (getattr(prefs, 'hi3d_runtime_root', '') or '').strip()
    if not root:
        raise ValueError('请在设置中连接 Hi3D 目录')
    root = Path(bpy.path.abspath(root))
    from .runtime import hi3d_runtime
    hi3d_runtime.verify(root)
    return dict(hi3d_root=str(root))


def enqueue(obj, *, mode='SHAPE', resolution=1024, source_faces=1000000, work_faces=0, texture_resolution=2048, seed=12345):
    if mode not in ('DETAIL','SHAPE','REPAINT') or int(resolution) not in (512, 1024, 1536):
        raise ValueError('增强设置无效')
    settings = dict(method='HI3D', mode=mode, resolution=int(resolution), source_faces=int(source_faces),
                    work_faces=int(work_faces), texture_resolution=int(texture_resolution), seed=int(seed), steps=25)
    settings.update(hi3d_environment())
    job = appearance_jobs.enqueue(obj, settings, operation='asset_refine')
    job['detail'] = '增强细节 · Hi3D'
    ai_jobs.save_record(job)
    return job


def validate(job, path, payload):
    appearance_jobs.target(job)
    before = mesh_asset.read_asset(Path(job['directory'])/'input/manifest.json')
    after = mesh_asset.read_asset(path)
    if payload.get('kind') != 'asset_refine' or payload.get('backend') != 'onnx' or payload.get('provider') != 'PyTorchCUDA':
        raise ValueError('增强结果后端错误')
    if after['asset_id'] != before['asset_id'] or after['parent_revision_id'] != before['revision_id']:
        raise ValueError('增强结果来源错误')
    if not after['provenance'].get('refinement'):
        raise ValueError('缺少增强记录')
    job['result'] = dict(payload, manifest_absolute_path=str(path))
    job['result_validated'] = True


def apply(job):
    """Swap in the refined mesh and its freshly built material as a new version."""
    if job is None or job['status'] != 'READY_TO_IMPORT' or not job.get('result_validated'):
        raise ValueError('没有可应用的增强结果')
    obj = appearance_jobs.target(job)
    if obj.mode != 'OBJECT':
        raise ValueError('请切换物体模式')
    path = Path(job['result']['manifest_absolute_path'])
    if job['params'].get('mode') == 'DETAIL':
        # Same mesh, UV and colour: only the normal channel changes.
        appearance_jobs.apply_revision(obj, path, ['normal'], label='Hi3D 细节', guard=lambda: appearance_jobs.target(job))
        ai_jobs.change(job, 'SUCCEEDED', '细节已增强 · 形状保持')
        return obj
    old = obj.data
    transaction = texture_history.checkpoint(obj)
    if len(obj.get(texture_history.KEY, {})) > 60:
        raise ValueError('版本数量已满，请另存工程')
    selected, active = list(bpy.context.selected_objects), bpy.context.view_layer.objects.active
    temporary = None
    committed = False
    try:
        temporary = asset_ops.import_revision(bpy.context, path, import_intent=str(uuid.uuid4()))
        appearance_jobs.target(job)
        texture_history.capture(obj, '增强前')
        obj.data = temporary.data
        for slot in obj.material_slots:
            slot.link = 'DATA'
        for key in ('isb_asset_manifest', 'isb_asset_digests'):
            obj[key] = temporary[key]
        receipt = json.loads(temporary['isb_import_receipt'])
        receipt.update(object_uuid=obj.isb.object_uuid, import_intent=json.loads(obj['isb_import_receipt'])['import_intent'])
        obj['isb_import_receipt'] = json.dumps(receipt, sort_keys=True)
        obj.isb.mesh_signature = mesh_signature(obj.data)
        bpy.context.view_layer.update()
        from .normal_binding import track
        track(obj)
        texture_history.capture(obj, 'Hi3D 增强细节')
        info = mesh_asset.read_asset(path)
        ai_jobs.change(job, 'SUCCEEDED', '细节已增强 · %d 面' % len(info['working']['faces']))
        committed = True
        return obj
    except Exception:
        obj.data = old
        texture_history.rollback(obj, transaction)
        raise
    finally:
        if temporary is not None:
            mesh = temporary.data
            bpy.data.objects.remove(temporary, do_unlink=True)
            if not committed and mesh is not None and not mesh.users:
                bpy.data.meshes.remove(mesh)
        for other in list(bpy.context.selected_objects):
            other.select_set(False)
        for other in selected:
            try:
                other.select_set(True)
            except ReferenceError:
                pass
        bpy.context.view_layer.objects.active = active


class ISB_OT_refine_detail(bpy.types.Operator):
    bl_idname = 'isb.refine_detail'
    bl_label = '细化模型'
    bl_description = 'Hi3D 细化真实几何；仅模型输出白模，同时重绘贴图会继续运行所选贴图引擎；可恢复'
    mode: bpy.props.EnumProperty(name='Detail', items=[('DETAIL', '细节法线', '保持形状，只把细节烘焙到法线'),
        ('SHAPE', '仅模型', '替换为 Hi3D 几何'),
        ('REPAINT','同时重绘贴图','替换几何后重绘贴图')], default='SHAPE')
    quality: bpy.props.EnumProperty(name='精度', items=QUALITY, default='1024')
    source_faces: bpy.props.EnumProperty(name='增强面数', items=[('1000000', '100 万', ''), ('1500000', '150 万', '')],
                                         default='1000000')
    work_faces: bpy.props.IntProperty(name='模型面数', default=0, min=0, max=2000000,
                                      description='0 保持当前模型面数；更高面数保留更多几何细节')
    paint_engine: bpy.props.EnumProperty(name='Paint 引擎', items=[('HUNYUAN20', '2.0', ''),
                                                                 ('HUNYUAN21', '2.1 PBR', ''), ('PIXAL', 'Pixal3D', '')],
                                          default='HUNYUAN21')

    @classmethod
    def poll(cls, context):
        from .generation_draft import ACTIVE
        obj = context.active_object
        return bool(obj and obj.type == 'MESH' and obj.get('isb_generated_version') == 2 and not ACTIVE)

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        from .generation_draft import start_refine
        try:
            draft=context.scene.isb_generation
            from .generation_ui import refine_target
            # Normal-only baking remains explicit API functionality, not model refinement.
            if not self.properties.is_property_set('mode'):self.mode=draft.refine_mode
            if not self.properties.is_property_set('quality'):self.quality=draft.refine_quality
            if not self.properties.is_property_set('work_faces'):
                target=refine_target(draft,context.active_object)
                self.work_faces=0 if self.mode=='DETAIL' or target==len(context.active_object.data.polygons) else target
            current=len(context.active_object.data.polygons)
            if not self.properties.is_property_set('source_faces'):
                self.source_faces='1500000' if self.quality=='1536' or (self.work_faces or current)>=1000000 else '1000000'
            if not self.properties.is_property_set('paint_engine'):self.paint_engine=draft.paint_engine
            start_refine(context, mode=self.mode, resolution=int(self.quality), source_faces=int(self.source_faces),
                         work_faces=self.work_faces, paint_engine=self.paint_engine)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_apply_refine(bpy.types.Operator):
    bl_idname = 'isb.apply_refine'
    bl_label = '应用增强'
    bl_options = {'REGISTER', 'UNDO'}
    job_id: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        try:
            apply(ai_jobs.find_job(self.job_id))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


CLASSES = (ISB_OT_refine_detail, ISB_OT_apply_refine)
