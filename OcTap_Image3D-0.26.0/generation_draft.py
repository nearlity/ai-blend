"""Scene drafts drive the existing queue; only a live explicit intent imports."""
import json
from pathlib import Path
import shutil
import time
import uuid

import bpy
import numpy as np

from .runtime import mesh_asset, multiview_inputs
from .runtime.data_paths import subdirectory, resolve_saved, require_available
from .runtime.protocol import canonical_hash

ACTIVE = {}


def current(scene):
    """Live work belongs to a scene, not its undoable draft UI fields."""
    for intent, state in ACTIVE.items():
        if state.get('scene') == scene:
            return intent, state
    return '', {}


def require_idle():
    from . import ai_jobs
    if ACTIVE or any(j['status'] not in ai_jobs.TERMINAL for j in ai_jobs.JOBS):
        raise ValueError('请等待当前任务完成，或先取消任务')


def settings(draft):
    return dict(engine=draft.engine, quality=draft.quality, max_faces=draft.max_faces,
                texture=draft.texture, texture_resolution=int(draft.texture_resolution),
                texture_method=draft.texture_method, paint_engine=getattr(draft,'paint_engine','HUNYUAN21'),
                view_policy='ALL',
                seed=draft.seed, remove_background=True, align_pose=draft.align_pose,
                shape_refinement=dict(kind='AUTO',strength=getattr(draft,'shape_strength',1.)))


def views(draft):
    supported = ('front',) if draft.engine in {'TRIPOSR','TRELLIS2'} else multiview_inputs.VIEWS
    return {view: str(resolve_saved(bpy.path.abspath(getattr(draft, view)))) for view in supported if getattr(draft, view)}


def signature(draft):
    return canonical_hash(dict(settings=settings(draft), views=views(draft)))


def changed(draft, context):
    draft['_engine_choices_version']=22
    draft.revision += 1
    draft.detail = ''


def _copy(source, target, digest=None):
    source, target = mesh_asset.no_links(source), mesh_asset.no_links(target)
    if target.exists():
        raise FileExistsError(str(target))
    digest = digest or mesh_asset.sha256(source)
    shutil.copyfile(source, target)
    if mesh_asset.sha256(target) != digest or mesh_asset.sha256(source) != digest:
        raise ValueError('复制期间图片改变')


def select_image(scene, view, source):
    require_available()
    from .adapters.images import inspect_image
    if view not in multiview_inputs.VIEWS:
        raise ValueError('未知视角')
    source = mesh_asset.no_links(Path(source).absolute())
    inspect_image(source)
    if source.stat().st_size > multiview_inputs.MAX_FILE:
        raise ValueError('图片文件超过预算')
    directory = subdirectory('inputs') / uuid.uuid4().hex
    directory.mkdir()
    path = directory / ('image' + source.suffix.lower())
    _copy(source, path)
    draft = scene.isb_generation
    setattr(draft, view, str(path))
    refresh_preview(draft, view, path)


def refresh_preview(draft, view, path):
    from .adapters.images import inspect_image
    inspect_image(path)
    image = bpy.data.images.load(str(path), check_existing=True)
    image.preview_ensure()
    setattr(draft, view + '_preview', image)


def _has_foreground_alpha(path):
    from .adapters.images import inspect_image
    inspect_image(path)
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        if image.channels != 4:
            return False
        data = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(data)
        alpha = data[3::4]
        return bool(np.any(alpha < .5) and np.count_nonzero(alpha >= .5) >= 16)
    finally:
        bpy.data.images.remove(image)


def validate_target(job):
    from . import ai_jobs
    identity, request = job['identity'], job['draft_request']
    if identity['project_session_id'] != ai_jobs._session or identity['mutation_epoch'] != ai_jobs._epoch:
        raise ValueError('工程或撤销状态已改变，生成结果已过期')
    scene = bpy.context.scene
    if (scene.get('isb_project_uuid') != identity['project_uuid']
            or scene.get('isb_scene_uuid') != identity['scene_uuid']):
        raise ValueError('当前工程已改变，结果可从历史导入')
    draft = scene.isb_generation
    if (draft.draft_id != identity['draft_uuid'] or draft.revision != identity['draft_revision']
            or signature(draft) != request['signature']):
        raise ValueError('输入或设置已改变，请重新生成')
    return None


def capture(request, directory, operation, params, backend, model):
    """Freeze each attempt under a fresh job ID before it enters the queue."""
    from . import ai_jobs
    request = json.loads(json.dumps(request))
    original = mesh_asset.no_links(request['original_manifest'])
    data = multiview_inputs.read(original)
    if operation == 'background':
        entry = data['views'][request['view']]
        _copy(original.parent / entry['file'], directory / 'input.png', entry['sha256'])
        input_hash = mesh_asset.sha256(directory / 'input.png')
    else:
        for view, entry in data['views'].items():
            _copy(original.parent / entry['file'], directory / entry['file'], entry['sha256'])
            prepared = request.get('prepared', {}).get(view)
            if prepared:
                name = view + '-prepared.png'
                _copy(prepared['path'], directory / name, prepared['sha256'])
                entry.update(prepared_file=name, prepared_sha256=prepared['sha256'])
        data['input_digest'] = mesh_asset.canonical_digest(dict(views=data['views'], settings=data['settings']))
        with (directory / 'input.json').open('x', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        multiview_inputs.read(directory / 'input.json')
        input_hash = mesh_asset.sha256(directory / 'input.json')
    identity = dict(project_session_id=ai_jobs._session, mutation_epoch=ai_jobs._epoch,
        target_kind='draft', project_uuid=request['project_uuid'], scene_uuid=request['scene_uuid'],
        draft_uuid=data['draft_id'], draft_revision=data['revision'], source_revision=data['revision'],
        source_hash=request['source_digest'], input_hash=input_hash,
        geometry_params_hash=request['signature'], mesh_signature=canonical_hash('draft'),
        inference_params_hash=canonical_hash(dict(params=params, backend=backend, model=model)))
    validate_target(dict(identity=identity, draft_request=request))
    return request, identity


def start(context):
    from . import ai_jobs, ai_ops, asset_ops, runtime_status
    from .adapters.images import inspect_image
    draft = context.scene.isb_generation
    require_idle()
    if draft.engine not in {'PIXAL','TRELLIS2'} and draft.texture_method!='PAINT':
        # Migrate the old projection-only choice; it is no longer a public
        # Generate3D mode. Pixal/TRELLIS supply their own generated PBR.
        draft.texture_method='PAINT'
    selected = multiview_inputs.ordered_views(views(draft))
    orientation = dict(checked=False)
    if 'front' in selected and ('left' in selected or 'right' in selected):
        from .runtime import view_orientation
        try:orientation = view_orientation.check(selected)
        except Exception as exc:orientation = dict(checked=False, reason=str(exc))
        # Confident left/right convention mix-ups would put the chest on the
        # back; reorder the frozen inputs only, the panel slots stay as chosen.
        if orientation.get('swapped'):
            selected = multiview_inputs.ordered_views(view_orientation.corrected(selected, orientation))
    prefs = ai_jobs.preferences()
    multi = runtime_status.get_hunyuan_status(ai_ops.effective_hunyuan_root(prefs), refresh=True)
    backend = multiview_inputs.engine_for(selected, draft.engine, multi['depth']['installed'])
    _, root = ai_jobs.runtime_route(prefs, 'generate', hunyuan=backend == 'hunyuan', pixal=backend == 'pixal', trellis2=backend == 'trellis2')
    if not ai_jobs._runtime_state(root, backend, refresh=True)['depth']['installed']:
        raise ValueError('请先安装 ' + {'hunyuan':'Hunyuan','pixal':'Pixal3D','trellis2':'TRELLIS.2'}.get(backend, 'TripoSR'))
    if draft.texture and draft.texture_method=='PAINT':
        from .appearance_jobs import paint_environment
        paint_environment(getattr(draft,'paint_engine','AUTO'))
    if not draft.draft_id:
        draft.draft_id = str(uuid.uuid4())
    draft.revision = max(1, draft.revision)
    project, scene = asset_ops.project_identity(context.scene)
    intent = str(uuid.uuid4())
    directory = subdirectory('inputs') / intent
    path, frozen = multiview_inputs.freeze(directory, selected, draft_id=draft.draft_id,
        revision=draft.revision, settings=settings(draft), inspect=inspect_image)
    pending = [view for view, entry in frozen['views'].items()
               if not _has_foreground_alpha(directory / entry['file'])]
    if pending and not runtime_status.refresh_status(bpy.path.abspath(prefs.runtime_root))['background']['installed']:
        raise ValueError('请在设置中连接基础 AI 资源，完成图像预处理')
    params = dict(max_faces=draft.max_faces)
    if backend=='hunyuan' and len(selected)==1:
        from .runtime import hunyuan21_shape
        if hunyuan21_shape.configuration(root):params['model_variant']='SINGLE21'
    if backend in ('hunyuan', 'pixal', 'trellis2'):
        # Uploaded images decide the input: front only, or every supplied view.
        params.update(quality=draft.quality, seed=draft.seed,view_policy='ALL')
    else:
        params['mc_resolution'] = {'FAST':128, 'HIGH':192, 'ULTRA':256}[draft.quality]
        params['align_pose'] = draft.align_pose
    # Both backends use x-right, y-up, z-front in their asset. Place at cursor.
    transform = [[1,0,0,float(context.scene.cursor.location.x)], [0,0,-1,float(context.scene.cursor.location.y)],
                 [0,1,0,float(context.scene.cursor.location.z)], [0,0,0,1]]
    request = dict(intent_id=intent, project_uuid=project, scene_uuid=scene, original_manifest=str(path),
        source_digest=frozen['input_digest'], signature=signature(draft), prepared={}, params=params,
        backend=backend, import_transform=transform,
        paint_settings=(dict(method='PAINT',resolution=int(draft.texture_resolution),uv_set='ISBWorkUV',
            channels=['base_color'],seed=draft.seed,delight=True,preserve_front=0.,
            paint_engine=getattr(draft,'paint_engine','AUTO'))
            if draft.texture and draft.texture_method=='PAINT' else None))
    state = dict(request=request, pending=pending, background_total=len(pending),job_id=None, started=time.time(), scene=context.scene,
                 session=ai_jobs._session, epoch=ai_jobs._epoch,window=context.window,area=context.area,
                 orientation=orientation)
    ACTIVE[intent] = state
    notice = ('已按画面朝向交换左/右侧图 · ' if orientation.get('swapped') else
              '左/右侧图可能互换，请核对 · ' if orientation.get('suspect') else '')
    draft.intent_id, draft.detail, draft.started = intent, notice+'准备输入', state['started']
    draft.actual_engine = {'hunyuan':'Hunyuan','pixal':'Pixal3D','trellis2':'TRELLIS.2'}.get(backend, 'TripoSR')
    try:
        _next(state)
    except Exception:
        ACTIVE.pop(intent, None)
        raise
    return state


def _next(state):
    from . import ai_jobs
    request = state['request']
    if state['pending']:
        view = state['pending'].pop(0)
        job = ai_jobs.enqueue('background', draft_request=dict(request, view=view))
    else:
        job = ai_jobs.enqueue('generate', draft_request=request, hunyuan=request['backend'] == 'hunyuan',
                             pixal=request['backend'] == 'pixal', trellis2=request['backend'] == 'trellis2')
        job['import_intent'] = request['intent_id']
        ai_jobs.save_record(job)
    state['job_id'] = job['job_id']
    state['scene'].isb_generation.job_id = job['job_id']


def start_texture(context,method,resolution):
    """An explicit texture-only intent; a white asset first receives a base bake."""
    from . import ai_jobs,appearance_jobs
    require_idle()
    if method not in {'SOURCE','PAINT'} or resolution not in (1024,2048,4096):raise ValueError('贴图设置无效')
    obj=context.active_object
    if not obj or obj.get('isb_generated_version')!=2:raise ValueError('请选择已生成的模型')
    info=mesh_asset.read_asset(resolve_saved(obj['isb_asset_manifest']))
    needs_base=any('base_color' not in mat.get('textures',{}) for mat in info['materials'])
    draft=context.scene.isb_generation
    paint=dict(method='PAINT',resolution=resolution,uv_set='ISBWorkUV',channels=['base_color'],
               seed=draft.seed,delight=True,preserve_front=0.,paint_engine=getattr(draft,'paint_engine','AUTO'))
    if method=='PAINT':appearance_jobs.paint_environment(paint['paint_engine'])
    params=paint if method=='PAINT' and not needs_base else dict(resolution=resolution,uv_set='ISBWorkUV',channels=['base_color','normal'])
    job=appearance_jobs.enqueue(obj,params)
    intent=str(uuid.uuid4());started=time.time()
    state=dict(phase='appearance_only',task_kind='texture',pending_paint=paint if method=='PAINT' and needs_base else None,
        texture_base=method=='PAINT' and needs_base,
        job_id=job['job_id'],faces=len(info['working']['faces']),started=started,scene=context.scene,
        window=context.window,area=context.area,stage_label='Paint' if params.get('method')=='PAINT' else '贴图')
    job['generation_intent_id']=intent;ai_jobs.save_record(job);ACTIVE[intent]=state
    draft.intent_id=intent;draft.job_id=job['job_id'];draft.started=started;draft.detail='准备贴图'
    return state


def start_flux(context):
    from . import ai_jobs,appearance_jobs
    require_idle()
    draft=context.scene.isb_generation;obj=context.active_object
    settings=dict(method='FLUX',quality=draft.flux_quality,resolution=int(draft.texture_resolution),
                  channels=['base_color'],uv_set='ISBWorkUV',seed=draft.seed)
    job=appearance_jobs.enqueue(obj,settings)
    intent=str(uuid.uuid4());started=time.time()
    state=dict(phase='appearance_only',task_kind='texture',job_id=job['job_id'],started=started,
        scene=context.scene,window=context.window,area=context.area,stage_label='FLUX',faces=len(obj.data.polygons))
    job['generation_intent_id']=intent;ai_jobs.save_record(job);ACTIVE[intent]=state
    draft.intent_id=intent;draft.job_id=job['job_id'];draft.started=started;draft.detail='准备增强贴图'
    return state


def start_refine(context,*,mode='SHAPE',resolution=1024,source_faces=1000000,work_faces=0,paint_engine='AUTO'):
    """Enhance geometry; optionally repaint only after successful refinement."""
    from . import ai_jobs,appearance_jobs,refine_jobs
    require_idle()
    if mode not in ('DETAIL','SHAPE','REPAINT'):raise ValueError('增强模式无效')
    obj=context.active_object
    if not obj or obj.get('isb_generated_version')!=2:raise ValueError('请选择已生成的模型')
    info=mesh_asset.read_asset(resolve_saved(obj['isb_asset_manifest']))
    draft=context.scene.isb_generation
    resolution_tex=int(draft.texture_resolution)
    paint=None
    if mode=='REPAINT':
        paint=dict(method='PAINT',resolution=resolution_tex,uv_set='ISBWorkUV',channels=['base_color'],
                   seed=draft.seed,delight=True,preserve_front=0.,paint_engine=paint_engine)
        appearance_jobs.paint_environment(paint_engine)
    job=refine_jobs.enqueue(obj,mode=mode,resolution=resolution,source_faces=source_faces,
        work_faces=work_faces or len(info['working']['faces']),texture_resolution=resolution_tex,seed=draft.seed)
    intent=str(uuid.uuid4());started=time.time()
    state=dict(phase='refine',task_kind='refine',pending_paint=paint,refine_chain=paint is not None,job_id=job['job_id'],
        faces=len(info['working']['faces']),started=started,scene=context.scene,
        window=context.window,area=context.area,stage_label='增强细节')
    job['generation_intent_id']=intent;ai_jobs.save_record(job);ACTIVE[intent]=state
    draft.intent_id=intent;draft.job_id=job['job_id'];draft.started=started;draft.detail='准备增强细节 · Hi3D'
    return state


def _chain_refine(state,intent,obj,draft):
    """Refine geometry first, then texture the final mesh when requested."""
    from . import ai_jobs,refine_jobs
    enhance=state.pop('pending_refine')
    faces=len(obj.data.polygons)
    job=refine_jobs.enqueue(obj,mode='SHAPE',resolution=enhance['resolution'],
        source_faces=1500000 if enhance['resolution']==1536 else 1000000,work_faces=faces,
        texture_resolution=enhance['texture_resolution'],seed=enhance['seed'])
    job['generation_intent_id']=intent;ai_jobs.save_record(job)
    state.update(phase='refine',task_kind='refine',chained_refine=True,job_id=job['job_id'],faces=faces,
                 pending_paint=state['request'].get('paint_settings'),pending_base=enhance['texture'],
                 texture_resolution=enhance['texture_resolution'],stage_label='细化模型')
    draft.job_id=job['job_id'];draft.detail='模型已生成 · 增强模型 · Hi3D'


def advance():
    from . import ai_jobs
    for intent, state in list(ACTIVE.items()):
        job = ai_jobs.find_job(state['job_id'])
        if not job:
            ACTIVE.pop(intent, None)
            continue
        try:
            draft = state['scene'].isb_generation
            if job['status'] in ai_jobs.TERMINAL:
                draft.detail = ('模型已保留 · ' if state.get('task_kind') in {'texture','refine'} else '')+job.get('detail','任务已结束')
                ACTIVE.pop(intent, None)
                continue
            # The chained appearance job has an object identity. Keep validating
            # the original Generate intent as well, including draft/session/undo.
            if state.get('task_kind') in ('texture','refine'):
                from . import appearance_jobs
                appearance_jobs.target(job)
            else:
                validate_target(ai_jobs.find_job(state['generate_job_id']) if state.get('phase')=='paint' else job)
                if state.get('phase')=='paint':
                    from . import appearance_jobs
                    appearance_jobs.target(job)
            draft = state['scene'].isb_generation
            draft.detail = job['detail']
            if job['status'] == 'READY_TO_IMPORT':
                if state.get('phase')=='refine':
                    result=bpy.ops.isb.apply_refine('EXEC_DEFAULT',job_id=job['job_id'])
                    if result!={'FINISHED'}:raise ValueError('增强结果未应用')
                    from . import appearance_jobs
                    # The refine job's identity names the pre-refine mesh; find the same object by uuid.
                    found=[o for o in state['scene'].objects if o.isb.object_uuid==job['identity']['object_uuid']]
                    if len(found)!=1:raise ValueError('增强后的模型已删除')
                    obj=found[0]
                    faces=len(obj.data.polygons)
                    if state.get('pending_paint') or state.get('pending_base'):
                        # Geometry revision has no texture. Prepare its source-camera
                        # projection only after the user requested a texture.
                        resolution=(state.get('pending_paint') or {}).get('resolution') or state.get('texture_resolution',2048)
                        settings=dict(resolution=resolution,uv_set='ISBWorkUV',channels=['base_color','normal'])
                        base=appearance_jobs.enqueue(obj,settings)
                        base['generation_intent_id']=intent;ai_jobs.save_record(base)
                        state.update(job_id=base['job_id'],phase='appearance_only',faces=faces,
                                     stage_label='重绘贴图' if state.get('pending_paint') else '贴图',
                                     task_kind='texture',texture_base=bool(state.get('pending_paint')))
                        draft.job_id=base['job_id'];draft.detail='增强完成 · 准备贴图'
                    else:
                        draft.detail=('细节已增强 · 形状与贴图保持' if job['params'].get('mode')=='DETAIL'
                                      else '增强完成 · %s 面 · 可重绘贴图' % faces)
                        ACTIVE.pop(intent,None)
                elif state.get('phase') in {'paint','appearance_only'}:
                    result=bpy.ops.isb.apply_appearance('EXEC_DEFAULT',job_id=job['job_id'])
                    if result!={'FINISHED'}:raise ValueError('贴图结果未应用')
                    if state.get('pending_paint'):
                        from . import appearance_jobs
                        obj=appearance_jobs.target(job)
                        paint=appearance_jobs.enqueue(obj,state['pending_paint'])
                        paint['generation_intent_id']=intent;ai_jobs.save_record(paint)
                        state.update(job_id=paint['job_id'],pending_paint=None,stage_label='Paint')
                        draft.job_id=paint['job_id'];draft.detail='原图贴图已完成 · Paint'
                    elif state.get('pending_refine'):
                        from . import appearance_jobs
                        _chain_refine(state,intent,appearance_jobs.target(job),draft)
                    else:
                        draft.detail='完成 · %.1fs · %s 面 · %s' % (time.time()-state['started'],state['faces'],state.get('stage_label','Paint'))
                        ACTIVE.pop(intent,None)
                elif job['operation'] == 'background':
                    from .adapters.background import read_background_asset
                    manifest = Path(job['result']['manifest_absolute_path'])
                    info = read_background_asset(manifest)
                    view = job['draft_request']['view']
                    path = Path(state['request']['original_manifest']).parent / (view+'-prepared.png')
                    _copy(manifest.parent / info['rgba_file'], path, info['rgba_sha256'])
                    state['request']['prepared'][view] = dict(path=str(path), sha256=info['rgba_sha256'])
                    refresh_preview(draft, view, path)
                    ai_jobs.change(job, 'SUCCEEDED', '前景已准备')
                    _next(state)
                else:
                    # Only this session's live action reaches this operator.
                    result = bpy.ops.isb.import_generated('EXEC_DEFAULT', job_id=job['job_id'])
                    if result != {'FINISHED'}:
                        raise ValueError('结果已保存，请从历史导入')
                    info = mesh_asset.read_asset(job['result']['manifest_absolute_path'])
                    from .generation_style import frame_result,white_preview
                    frame_result(bpy.context,bpy.context.active_object,window=state.get('window'),area=state.get('area'))
                    white_preview(bpy.context,window=state.get('window'),area=state.get('area'))
                    draft.show_empty_views = False
                    draft.detail = '完成 · %.1fs · %s 面' % (time.time()-state['started'], len(info['working']['faces']))
                    projected=(info['provenance'].get('bake_report') or {}).get('projection') or {}
                    rejected=projected.get('rejected_views',[])
                    if rejected:
                        labels=dict(front='主图',back='背面',left='左侧',right='右侧')
                        draft.detail+=' · 未贴入：'+'、'.join(labels[v] for v in rejected)
                    elif projected.get('observed_fraction',1.) < .5:
                        draft.detail+=' · 未见区域已填色'
                    enhance=state['request'].get('enhance')
                    state['pending_refine']=enhance
                    if enhance:
                        state.update(generate_job_id=job['job_id'],faces=len(info['working']['faces']))
                        _chain_refine(state,intent,bpy.context.active_object,draft)
                    elif state['request'].get('paint_settings'):
                        from . import appearance_jobs
                        state.update(phase='paint',generate_job_id=job['job_id'],faces=len(info['working']['faces']))
                        paint=appearance_jobs.enqueue(bpy.context.active_object,state['request']['paint_settings'])
                        paint['generation_intent_id']=intent;ai_jobs.save_record(paint)
                        state['job_id']=draft.job_id=paint['job_id']
                        draft.detail='模型已生成 · Paint'
                    else:ACTIVE.pop(intent, None)
        except Exception as exc:
            if job['status'] not in ai_jobs.TERMINAL:
                ai_jobs.cancel(job)
            try:
                state['scene'].isb_generation.detail = ('模型已保留 · ' if state.get('phase') in {'paint','appearance_only'} else '')+str(exc)
            except ReferenceError:
                pass
            ACTIVE.pop(intent, None)


def cancel_current(draft):
    from . import ai_jobs
    intent, _ = current(draft.id_data)
    state = ACTIVE.pop(intent, None)
    if state:
        job = ai_jobs.find_job(state['job_id'])
        if job and job['status'] not in ai_jobs.TERMINAL:
            ai_jobs.cancel(job)
    draft.detail = ('增强已取消，模型保留' if state and state.get('phase')=='refine' else
                    '贴图已取消，模型保留' if state and state.get('phase') in {'paint','appearance_only'} else '已取消')
