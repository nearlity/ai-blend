"""CPU appearance attempts on the existing queue, with explicit owned commits."""
import hashlib
import json
from pathlib import Path
import time
import uuid

import bpy
import numpy as np

from .adapters.meshes import mesh_signature
from .runtime import mesh_asset


def fingerprint(obj, *, local_surface=False):
    graph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    try:
        normals = np.empty(len(mesh.corner_normals)*3, np.float32)
        mesh.corner_normals.foreach_get('vector', normals)
        state = [mesh_signature(obj.data), mesh_signature(mesh), None if local_surface else list(map(list, obj.matrix_world)),
                 hashlib.sha256(normals.tobytes()).hexdigest()]
        return mesh_asset.canonical_digest(state)
    finally:
        evaluated.to_mesh_clear()


def target(job):
    from . import ai_jobs
    identity = job['identity']
    if identity['project_session_id'] != ai_jobs._session or identity['mutation_epoch'] != ai_jobs._epoch:
        raise ValueError('工程或撤销状态已改变')
    uid = identity.get('object_session_uid')
    found = [o for o in bpy.context.scene.objects
             if o.isb.object_uuid == identity['object_uuid'] and (uid is None or o.session_uid == uid)]
    if not found:
        raise ValueError('原任务模型已删除或移出当前场景；请选择要处理的模型')
    if len(found) != 1:
        raise ValueError('复制模型的内部编号重复；请选中副本重新执行此操作')
    if fingerprint(found[0],local_surface=identity.get('local_surface',False)) != identity['mesh_signature']:
        raise ValueError('任务期间模型网格、UV 或修改器发生变化；请按当前模型重新执行此操作')
    return found[0]


def independent_identity(obj):
    """Fork copied custom identity only on an explicit operation, not scene load."""
    identity = obj.isb.object_uuid
    if identity and not any(o != obj and o.isb.object_uuid == identity for o in bpy.data.objects):
        return identity
    identity = str(uuid.uuid4())
    receipt = json.loads(obj.get('isb_import_receipt', '{}'))
    receipt.update(object_uuid=identity, import_intent=str(uuid.uuid4()))
    obj['isb_import_receipt'] = json.dumps(receipt, sort_keys=True)
    obj.isb.object_uuid = identity
    return identity


def resolve_paint_engine(engine='AUTO'):
    """AUTO prefers the connected 2.1 PBR Paint, otherwise the original 2.0 Turbo."""
    from . import ai_jobs
    prefs=ai_jobs.preferences()
    if engine in (None,'','AUTO'):
        return 'HUNYUAN21' if getattr(prefs,'paint21_runtime_root','').strip() else 'HUNYUAN20'
    if engine not in ('HUNYUAN20','HUNYUAN21','PIXAL'):raise ValueError('未知 Paint 引擎')
    return engine


def paint_environment(engine='HUNYUAN20'):
    """Fast local preflight shared by Generate and standalone Paint."""
    from . import ai_jobs, ai_ops
    from .runtime import paint_runtime
    prefs=ai_jobs.preferences()
    if not prefs.ai_use_gpu:raise ValueError('Paint 需要 NVIDIA GPU')
    engine=resolve_paint_engine(engine)
    def folder(value,message):
        value=(value or '').strip()
        if not value:raise ValueError(message)
        return Path(bpy.path.abspath(value))
    result=dict(paint_engine=engine,channels=paint_runtime.channels_for(engine))
    if engine=='PIXAL':
        result.update(pixal_root=str(folder(prefs.pixal_runtime_root,'请在设置中连接 Pixal3D 环境目录')),
                      pixal_encoder_root=str(folder(prefs.pixal_encoder_root,'请在设置中连接 TRELLIS.2 编码器目录')))
        python=Path(result['pixal_root'])/'venv/Scripts/python.exe'
        if not python.is_file():raise ValueError('Pixal3D 环境缺少 Python')
        result['pixal_python']=str(python)
    else:
        python=Path(ai_ops.effective_hunyuan_root(prefs))/'venv/Scripts/python.exe'
        if not python.is_file():raise ValueError('请先安装 Hunyuan 形状环境，Paint 复用其 Python')
        result['paint_python']=str(python)
        if engine=='HUNYUAN21':
            result['paint21_root']=str(folder(prefs.paint21_runtime_root,'请在设置中连接 Paint 2.1 模型目录'))
        else:
            result['paint_root']=str(folder(prefs.paint_runtime_root,'请在设置中连接 Paint 模型目录'))
    paint_runtime.verify_engine(engine,result)
    return result


def enqueue(obj, settings, *, operation='asset_appearance'):
    from . import ai_jobs, ai_ops
    from .runtime.generation_pipeline import _materialize
    from .runtime.data_paths import require_available, resolve_saved
    require_available()
    if operation not in {'asset_appearance','asset_structure','asset_refine'}:raise ValueError('未知资产操作')
    if not obj or obj.type != 'MESH' or obj.mode != 'OBJECT' or obj.library or obj.override_library:
        raise ValueError('请选择本地生成网格')
    if not obj.get('isb_asset_manifest') or obj.get('isb_generated_version') != 2:
        raise ValueError('需要完整生成 V2 资产')
    if mesh_signature(obj.data) != obj.isb.mesh_signature:
        raise ValueError('网格或 UV 已编辑，请保留当前结果')
    if any(j['status'] not in ai_jobs.TERMINAL for j in ai_jobs.JOBS):
        raise ValueError('请等待当前任务结束')
    manifest = resolve_saved(obj['isb_asset_manifest'])
    info = mesh_asset.read_asset(manifest)
    if 'ISBWorkUV' not in info['working']['uv_sets']:
        raise ValueError('此资产没有工作 UV')
    settings = dict(settings)
    paint=settings.get('method')=='PAINT'
    if settings.get('method')=='FLUX':
        from .runtime import flux_runtime
        prefs=ai_jobs.preferences()
        root=Path(bpy.path.abspath(prefs.flux_runtime_root)) if prefs.flux_runtime_root else None
        if not root:raise ValueError('请在设置中选择包含贴图增强资源的 AI 资源总文件夹')
        flux_runtime.verify(root)
        settings['flux_root']=str(root)
    if paint:
        settings.update(paint_environment(settings.get('paint_engine','HUNYUAN20')))
    job_id = str(uuid.uuid4()); directory = ai_jobs.jobs_root()/job_id
    # Texture baking uses immutable object-space geometry, not world placement.
    # Moving/rotating the object is safe; evaluated geometry/UV/normals still guard edits.
    local_surface = operation in {'asset_appearance', 'asset_refine'}
    signature = fingerprint(obj, local_surface=local_surface)
    source = _materialize(manifest, directory/'input', lambda: False)
    # Cage is optional and copied into this job's immutable input namespace.
    cage = settings.pop('cage_manifest', None)
    if cage:
        _materialize(Path(cage), directory/'cage', lambda: False)
        settings['cage_manifest'] = str(directory/'cage/manifest.json')
    identity = dict(project_session_id=ai_jobs._session, mutation_epoch=ai_jobs._epoch,
        object_uuid=independent_identity(obj), object_session_uid=obj.session_uid, source_revision=obj.isb.source_revision,
        source_hash=mesh_asset.sha256(source), input_hash=mesh_asset.sha256(source),
        geometry_params_hash=mesh_asset.canonical_digest(info['digests']),
        inference_params_hash=mesh_asset.canonical_digest(settings), mesh_signature=signature, local_surface=local_surface)
    job = dict(job_id=job_id, identity=identity, operation=operation,
        params=dict(settings, accelerator='cuda' if paint or settings.get('method') in {'HI3D','FLUX'} else 'cpu'),
        directory=str(directory), runtime_root=str(directory/'native-runtime'), python=ai_ops.default_bootstrap_python(),
        backend='onnx', expected_model=None, online_access=False, verify_only=False, status='QUEUED',
        detail='Paint' if paint else '增强细节' if settings.get('method')=='HI3D' else '处理贴图',
        provider='PyTorchCUDA' if paint or settings.get('method') in {'HI3D','FLUX'} else 'CPUExecutionProvider', result=None, created_at=time.time(),
        error_code=None, error_stage='', retryable=False, technical_detail='')
    ai_jobs.save_record(job); ai_jobs.JOBS.append(job); ai_jobs.SESSION_TASK_IDS.add(job_id)
    if not bpy.app.timers.is_registered(ai_jobs.tick): bpy.app.timers.register(ai_jobs.tick, first_interval=.1, persistent=True)
    return job


def validate(job, path, payload):
    target(job)
    source = mesh_asset.read_asset(Path(job['directory'])/'input/manifest.json')
    result = mesh_asset.read_asset(path)
    provider='PyTorchCUDA' if job['params'].get('method') in {'PAINT','FLUX'} else 'CPUExecutionProvider'
    if payload.get('kind') != 'asset_appearance' or payload.get('backend') != 'onnx' or payload.get('provider') != provider:
        raise ValueError('外观结果后端错误')
    if result['asset_id'] != source['asset_id'] or result['parent_revision_id'] != source['revision_id']:
        raise ValueError('外观结果来源错误')
    for key in ('topology', 'geometry', 'uv'):
        if result['digests'][key] != source['digests'][key]: raise ValueError('外观处理改变了网格或 UV')
    job['result'] = dict(payload, manifest_absolute_path=str(path))
    job['result_validated'] = True


def apply(job):
    from . import ai_jobs, texture_history
    from .adapters import materials as surface
    if job['status'] != 'READY_TO_IMPORT' or not job.get('result_validated'):
        raise ValueError('没有可应用的外观结果')
    obj = target(job)
    if obj.mode != 'OBJECT': raise ValueError('请切换物体模式')
    path = mesh_asset.no_links(job['result']['manifest_absolute_path']); info = mesh_asset.read_asset(path)
    apply_revision(obj, path, job['params'].get('channels', ['base_color','normal']),
        label='FLUX' if job['params'].get('method')=='FLUX' else 'Paint' if job['params'].get('method')=='PAINT' else ('颜色贴图' if job['params'].get('channels') == ['base_color'] else '法线烘焙'), guard=lambda: target(job))
    ai_jobs.change(job, 'SUCCEEDED', '外观已更新')
    return obj


def apply_revision(obj, path, channels, *, label, guard=lambda: None):
    from . import texture_history
    from .adapters import materials as surface
    info = mesh_asset.read_asset(path)
    if obj.mode != 'OBJECT' or obj.library or obj.override_library:
        raise ValueError('请选择本地物体模式网格')
    if mesh_signature(obj.data) != obj.isb.mesh_signature:
        raise ValueError('网格或 UV 已编辑，请保留当前结果')
    old = obj.data
    transaction = texture_history.checkpoint(obj)
    if len(obj.get(texture_history.KEY, {})) > 60: raise ValueError('贴图版本数量已满')
    if any(surface._surface_graph(s.material) is None for s in obj.material_slots):
        raise ValueError('材质接线已修改，请保留当前材质')
    mesh = old.copy(); images = []; copies = []
    try:
        from .adapters.asset_materials import replace_channel
        for index, slot in enumerate(obj.material_slots):
            material = slot.material.copy(); copies.append(material)
            for channel in channels:
                replace_channel(material, channel, info['materials'][index]['textures'][channel], info['resources'], path.parent, images)
            mesh.materials[index] = material
        guard()
        texture_history.capture(obj, '处理前')
        obj.data = mesh
        for slot in obj.material_slots: slot.link = 'DATA'
        obj['isb_asset_manifest'] = str(path)
        obj['isb_asset_digests'] = json.dumps(info['digests'], sort_keys=True)
        receipt = json.loads(obj.get('isb_import_receipt', '{}'))
        receipt.update(revision_id=info['revision_id'], manifest_sha256=mesh_asset.sha256(path))
        obj['isb_import_receipt'] = json.dumps(receipt, sort_keys=True)
        obj.isb.mesh_signature = mesh_signature(mesh)
        if 'normal' in channels:
            from .normal_binding import track
            bpy.context.view_layer.update(); track(obj)
        texture_history.capture(obj, label)
        return obj
    except Exception:
        obj.data = old
        texture_history.rollback(obj, transaction)
        if not mesh.users: bpy.data.meshes.remove(mesh)
        for material in copies:
            if not material.users: bpy.data.materials.remove(material)
        for image in images:
            if not image.users: bpy.data.images.remove(image)
        raise


class ISB_OT_asset_appearance(bpy.types.Operator):
    bl_idname = 'isb.asset_appearance'
    bl_label = '处理贴图'
    mode: bpy.props.EnumProperty(items=[('COLOR','只重做颜色',''),('BAKE','高低模烘焙',''),('PAINT','Paint','AI 重绘侧背与颜色，保持形状和 UV')])
    resolution: bpy.props.EnumProperty(name='分辨率', items=[('512','512',''),('1024','1K',''),('2048','2K',''),('4096','4K','')], default='1024')
    ray_distance: bpy.props.FloatProperty(name='射线距离', default=0., min=0., max=100., description='0 使用自动距离')
    cage_extrusion: bpy.props.FloatProperty(name='外扩距离', default=0., min=0., max=100., description='0 使用自动距离')
    cage_manifest: bpy.props.StringProperty(name='Cage 资产', subtype='FILE_PATH')
    seed: bpy.props.IntProperty(name='种子',default=12345,min=0,max=2147483647)
    delight: bpy.props.BoolProperty(name='先去除参考图光照',default=True)
    preserve_front: bpy.props.FloatProperty(default=0.,min=0,max=1,options={'HIDDEN','SKIP_SAVE'})
    paint_engine: bpy.props.EnumProperty(name='Paint 引擎',items=[('HUNYUAN20','2.0',''),
        ('HUNYUAN21','2.1 PBR',''),('PIXAL','Pixal3D','')],default='HUNYUAN21')

    def invoke(self, context, event):
        if self.mode=='PAINT' and not self.properties.is_property_set('resolution'):
            # The sidebar's 2K/4K choice must not silently become a 1K repaint.
            self.resolution=context.scene.isb_generation.texture_resolution
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context):
        self.layout.prop(self, 'resolution')
        if self.mode=='PAINT':
            from . import ai_jobs
            self.layout.prop(ai_jobs.preferences(),'paint_runtime_root')
            self.layout.prop(self,'paint_engine')
            self.layout.prop(self,'seed');self.layout.prop(self,'delight')
            self.layout.label(text='重绘颜色；侧背为 AI 推测')
        if self.mode == 'BAKE':
            self.layout.prop(self, 'ray_distance'); self.layout.prop(self, 'cage_extrusion')
            self.layout.prop(self, 'cage_manifest')

    def execute(self, context):
        try:
            settings = dict(resolution=int(self.resolution), uv_set='ISBWorkUV',
                channels=['base_color'] if self.mode in {'COLOR','PAINT'} else ['base_color','normal'])
            if self.mode=='PAINT':settings.update(method='PAINT',seed=self.seed,delight=self.delight,preserve_front=0.,
                                                   paint_engine=self.paint_engine)
            if self.ray_distance: settings['ray_distance'] = self.ray_distance
            if self.cage_extrusion: settings['cage_extrusion'] = self.cage_extrusion
            if self.cage_manifest: settings['cage_manifest'] = bpy.path.abspath(self.cage_manifest)
            enqueue(context.active_object, settings)
        except (ValueError, OSError, KeyError) as exc:
            self.report({'ERROR'}, str(exc)); return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_apply_appearance(bpy.types.Operator):
    bl_idname = 'isb.apply_appearance'
    bl_label = '应用贴图'
    bl_options = {'REGISTER', 'UNDO'}
    job_id: bpy.props.StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        from . import ai_jobs
        try: apply(ai_jobs.find_job(self.job_id))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.report({'ERROR'}, str(exc)); return {'CANCELLED'}
        return {'FINISHED'}


class ISB_OT_generate_texture(bpy.types.Operator):
    bl_idname='isb.generate_texture'
    bl_label='生成贴图'
    bl_description='为选中的生成模型制作贴图，保留形状和 UV'
    method:bpy.props.EnumProperty(name='贴图方式',items=[('SOURCE','原图投射','使用生成模型时的来源图'),('PAINT','完整贴图','AI 补全侧背贴图')],default='PAINT')
    paint_engine:bpy.props.EnumProperty(name='贴图引擎',items=[('HUNYUAN20','2.0',''),
        ('HUNYUAN21','2.1 PBR',''),('PIXAL','Pixal3D','')],default='HUNYUAN21')
    resolution:bpy.props.EnumProperty(name='贴图尺寸',items=[('1024','1K',''),('2048','2K',''),('4096','4K','')],default='2048')

    @classmethod
    def poll(cls,context):
        from .generation_draft import ACTIVE
        obj=context.active_object
        return bool(obj and obj.type=='MESH' and obj.get('isb_generated_version')==2 and not ACTIVE)

    def invoke(self,context,event):
        return self.execute(context)

    def execute(self,context):
        from .generation_draft import start_texture
        try:
            draft=context.scene.isb_generation
            if self.properties.is_property_set('paint_engine'):draft.paint_engine=self.paint_engine
            resolution=self.resolution if self.properties.is_property_set('resolution') else draft.texture_resolution
            start_texture(context,self.method,int(resolution))
        except (ValueError,OSError,KeyError) as exc:
            self.report({'ERROR'},str(exc));return {'CANCELLED'}
        return {'FINISHED'}


CLASSES = (ISB_OT_asset_appearance, ISB_OT_apply_appearance,ISB_OT_generate_texture)
