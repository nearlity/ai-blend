"""Main-thread Motion command boundary. No arbitrary Python execution."""
import hashlib,json,uuid
from functools import lru_cache
from pathlib import Path
import bpy
from .storage import data_root,read_json

from .agent_protocol import TOOLS, READ_ONLY, RESTORE_READ, RESTORE_WRITE, WORKFLOW, catalog
_owned_jobs=set()
_requests={}
_join_plans={}
_document_id=uuid.uuid4().hex


def reset_document(_):
    global _document_id
    _document_id=uuid.uuid4().hex
    _requests.clear()
    _join_plans.clear()
    _source_digest.cache_clear()

_ACCEPTANCE_WITNESSES = {'contact_review', 'scene_review', 'camera_review', 'picture'}


def forget_undone_requests(_):
    # Preview identifiers and revisions refer to the edit history just left.
    # Keep job ownership: Blender undo never removes the completed job files.
    _requests.clear()
    _join_plans.clear()


@lru_cache(maxsize=8)
def _source_digest(source, size, modified):
    from .storage import file_hash
    return file_hash(source)


def _current_result(scene, *, verify_source=True, allow_embedded=False):
    from . import blockout_scene, previs_project
    path=blockout_scene.source(scene)
    data=read_json(path,{}) if path else {}
    if not data.get('shots') and allow_embedded:
        embedded = previs_project.load(scene)
        if embedded:
            data = dict(embedded, embedded_only=True)
    if not data.get('shots'):raise ValueError('请先生成并打开预演，保留原任务缓存')
    clip=scene.octap_motion.video_path
    recorded = Path(bpy.path.abspath(data['source'], library=scene.library)).resolve()
    selected=Path(bpy.path.abspath(clip, library=scene.library)).resolve() if clip else None
    if selected!=recorded:
        # A portable project can outlive a still-readable job at its old address.
        from . import previs_resume
        embedded=previs_project.load(scene)
        if (not selected or not embedded or embedded.get('source_sha256')!=data.get('source_sha256')
                or not previs_resume.matches(selected,data.get('source_sha256'))):
            raise ValueError('结果与当前素材不同，请先生成当前视频的预演')
        recorded=selected
    source = recorded
    if source != recorded or str(source) != data['source']:
        data = dict(data, source=str(source))
    if verify_source and source.is_file() and data.get('source_sha256'):
        stat=source.stat()
        if _source_digest(source,stat.st_size,stat.st_mtime_ns)!=data['source_sha256']:
            raise ValueError('视频内容已更换，请先生成新预演')
    return path,data


def _review_props(scene, data, shot_id):
    from . import agent_default_review, previs_project, previs_prop_scene
    result = previs_prop_scene.review(scene, data, shot_id)
    # The worker cache predates scene assembly. Only the captured project
    # knows which observations were actually installed in this take.
    project = data if data.get('embedded_only') else previs_project.load(scene) or data
    if project.get('source_sha256') != data.get('source_sha256'):
        project = {}
    result['detail_grips'] = agent_default_review.detail_grips(scene, project, shot_id)
    result['contact_objects'] = agent_default_review.contact_objects(scene, project, shot_id)
    result['detail_events'] = agent_default_review.insert_events(data, shot_id)
    return result


def _open_status(scene):
    from . import blockout_scene
    transaction = json.loads(scene.get('octap_previs_transaction', '{}'))
    return dict(status='preview_open', scene=scene.name, result=blockout_scene.source(scene),
                preview_id=transaction.get('owner'), next='motion_scene_state')


def _same_film(stage, source):
    from . import blockout_scene, previs_project
    embedded = previs_project.load(stage) or {}
    clip = embedded.get('source') or stage.octap_motion.video_path
    if not clip:
        return False
    original = Path(bpy.path.abspath(clip, library=stage.library)).resolve()
    digest = embedded.get('source_sha256')
    if not digest:
        path = blockout_scene.source(stage)
        digest = (read_json(path, {}) if path else {}).get('source_sha256')
    if not digest:
        return original == source  # Older portable projects stored the source path only.
    from . import previs_resume
    return previs_resume.matches(source,digest)


def start_white_previs(context, video, new_take=False, block_model=None, *,
                       people_focus=None, fast_mode=None, include_blockout=None, enhanced_blockout=None, held_prop_mode=None):
    from . import agent_rig, blockout_scene, operators, previs_project, previs_scene, shot_timeline
    if not isinstance(video, str) or not Path(video).is_absolute():
        raise ValueError('需要一个可访问的本地视频绝对路径')
    source = Path(video).resolve()
    if not source.is_file() or source.suffix.lower() not in {'.mp4','.mov','.mkv','.avi','.webm','.m4v'}:
        raise ValueError('视频路径无效')
    if type(new_take) is not bool:
        raise ValueError('新版本开关须为布尔值')
    if block_model is not None and block_model not in ('REFERENCE','CLASSIC','RIGIFY'):
        raise ValueError('请选择参考小人、经典小人或 Rigify 白模角色')
    if held_prop_mode is not None and held_prop_mode not in ('AUTO','OBSERVE','OFF'):
        raise ValueError('请选择手持道具自动、仅识别或关闭')
    if people_focus is not None and people_focus not in {'ALL', 'KEY'}:
        raise ValueError('请选择全部人物或主要人物')
    if any(value is not None and type(value) is not bool for value in (fast_mode, include_blockout, enhanced_blockout)):
        raise ValueError('预演设置开关须为布尔值')
    scene = context.scene
    from . import previs_resume
    project = previs_project.is_project(scene)
    if not new_take:
        if not project and scene.get(previs_project.KEY) and not scene.octap_motion.busy:
            project=previs_resume.reconnect(scene,source)
        current_video=scene.octap_motion.video_path
        stage = scene if project else None
        if not project and current_video:
            active_source=Path(bpy.path.abspath(current_video)).resolve()
            if active_source==source:
                stage=previs_scene.applied_for(scene)
            else:
                stage=scene.octap_motion_shots.applied_scene
                if stage and (stage.octap_motion_shots.original_scene!=scene or stage.get('octap_previs_transaction')
                              or stage.get('octap_previs_replacement')):
                    stage=None
        if stage is not None and _same_film(stage, source):
            if held_prop_mode is not None and getattr(stage.octap_motion_shots,'held_prop_mode','AUTO')!=held_prop_mode:
                raise ValueError('已有工程保留原道具设置，另建版本请设置 new_take')
            if block_model is not None and stage.octap_motion_shots.block_model!=block_model:
                raise ValueError('当前预演使用其他白模。保留当前工程并另建角色版本时请设置 new_take')
            embedded=previs_project.load(stage) or {}
            if embedded.get('source_sha256') and previs_resume.absolute(embedded['source'])!=source:
                if not previs_resume.reconnect(stage,source):
                    raise ValueError('无法关联原片，请确认工程可编辑')
            if stage != scene:
                previs_scene.revisit(context, stage)
            return _open_status(stage)
    operators._require_task_slot(context)
    if any(scene.get(k) for k in ('octap_blockout_transaction','octap_agent_animation_preview','octap_agent_camera_preview','octap_previs_replacement')):
        raise ValueError('请先完成当前编辑预览')
    path = blockout_scene.source(scene)
    data = read_json(path, {}) if path else {}
    current = data.get('source') and Path(data['source']).resolve() == source
    stat=source.stat()
    old_settings=scene.octap_motion_shots
    preset=block_model or old_settings.block_model
    family='BLOCK' if block_model else old_settings.character_family
    standard=old_settings.standard_model
    cast_source=old_settings.cast_source
    cast_target=old_settings.cast_target if cast_source=='SCENE' else None
    slots=[(row.identity,row.target) for row in old_settings.cast_overrides if row.target]
    from . import my_characters
    if block_model is None and not project and my_characters.pending(old_settings):
        from .target_sync import resolve_target
        if resolve_target(context) is None:
            cast_target=my_characters.load(context)
            cast_source='SCENE'
    separate_cast=block_model is not None and (cast_source=='SCENE' or bool(slots))
    if block_model is not None:
        cast_source,cast_target,slots='BUILTIN',None,[]
    elif not cast_target and not slots:
        if project:
            slots=agent_rig.project_cast(scene)
        if not slots and not (cast_source=='BUILTIN' and old_settings.is_property_set('cast_source')):
            cast_target=agent_rig.selected_target(context)
            if cast_target:
                cast_source='SCENE'
    if cast_source=='SCENE' and not cast_target and not slots:
        raise ValueError('请先选择场景中的已绑定角色，或在角色库中指定人物')
    defaults = shot_timeline.DEFAULT_PREVIS
    specified_cast = bool(cast_target or slots)
    saved_selection = bool(project or specified_cast)
    if not (saved_selection or new_take or block_model is not None):
        preset, family, standard = (defaults[key] for key in ('block_model', 'character_family', 'standard_model'))
    mode='SIMPLIFIED' if family=='BLOCK' else 'STANDARD'
    active_path = scene.octap_motion.video_path
    same_input = bool(active_path and Path(bpy.path.abspath(active_path)).resolve() == source)
    saved_scope = same_input and not new_take and old_settings.is_property_set('people_focus')
    scope = people_focus or (old_settings.people_focus if saved_scope or (project and not new_take) else defaults['people_focus'])
    props=held_prop_mode or (getattr(old_settings,'held_prop_mode','AUTO') if same_input or not project else 'AUTO')
    configuration = dict(held_prop_mode=props,fast_mode=defaults['fast_mode'] if fast_mode is None else fast_mode, people_focus=scope,
                         motion_profile=mode, block_model=preset, character_model=standard, cast_source=cast_source,
                         include_blockout=defaults['include_blockout'] if include_blockout is None else include_blockout,
                         enhanced_blockout=defaults['enhanced_blockout'] if enhanced_blockout is None else enhanced_blockout,
                         height_scaling=bool(old_settings.height_scaling),quality_finish=True)
    same = (current and data.get('motion_profile') == mode and data.get('block_model') == preset
            and previs_project.cached_prop_mode(data)==props
            and data.get('include_blockout') == configuration['include_blockout']
            and data.get('source_sha256') == _source_digest(source,stat.st_size,stat.st_mtime_ns))
    if scene.get('octap_previs_transaction') or scene.octap_motion_shots.preview:
        raise ValueError('请先完成已有预览')
    original = scene
    # Retain an edited project and the previous source setup on starting a different film.
    old_video = scene.octap_motion.video_path
    if new_take or project or separate_cast or (old_video and Path(bpy.path.abspath(old_video)).resolve() != source):
        scene = bpy.data.scenes.new('OcTap · '+source.stem)
        scene.render.engine = original.render.engine
        context.window.scene = scene
    settings = scene.octap_motion_shots
    fields = ('recognize_shots','standard_model','character_family','cast_source','cast_target','cast_lead_only',
              'block_model','include_blockout','enhanced_blockout','people_focus','fast_mode','height_scaling')
    if hasattr(settings,'held_prop_mode'):fields+=('held_prop_mode',)
    previous = {k:getattr(settings,k) for k in fields}
    old_slots=[(row.identity,row.target,row.picker_id) for row in settings.cast_overrides]
    old_video = scene.octap_motion.video_path
    try:
        if not old_video or Path(bpy.path.abspath(old_video)).resolve() != source:
            scene.octap_motion.video_path = str(source)
        settings.recognize_shots = True
        settings.standard_model=standard
        settings.character_family=family
        if scene != original:
            agent_rig.link_cast(scene, original, {rig for _,rig in slots} | ({cast_target} if cast_target else set()))
        settings.cast_source=cast_source
        settings.cast_target=cast_target
        settings.cast_lead_only=old_settings.cast_lead_only if block_model is None else False
        if scene != original or block_model is not None:
            settings.cast_overrides.clear()
            for identity,rig in slots:
                row=settings.cast_overrides.add()
                row.identity,row.target=identity,rig
        settings.block_model = preset
        settings.include_blockout = configuration['include_blockout']
        settings.enhanced_blockout = configuration['enhanced_blockout']
        if hasattr(settings,'held_prop_mode'):settings.held_prop_mode=props
        settings.people_focus = scope
        settings.fast_mode = configuration['fast_mode']
        settings.height_scaling = configuration['height_scaling']
        if not new_take and same and shot_timeline.result_matches(scene):
            applied=previs_scene.applied_for(scene,settings.previs_result)
            if applied:
                previs_scene.revisit(context,applied)
                return _open_status(applied)
            return dict(status='ready', result=path, configuration=configuration, next='motion_preview_result')
        if not new_take and not slots and not cast_target and previs_resume.adopt(scene,source):
            return dict(status='ready',result=settings.previs_result,configuration=configuration,
                        next='motion_preview_result',reused=True)
        status = bpy.ops.octap_motion.shots(action='PREVIS_GENERATE')
        if status != {'FINISHED'}:
            raise ValueError('白模预演未启动')
        return dict(status='submitted', job_id=scene.octap_motion.job_id, configuration=configuration, next='motion_job_status')
    except Exception:
        if scene != original:
            previs_scene.switch_scene(context, original)
            bpy.data.scenes.remove(scene)
        else:
            for k,v in previous.items():
                setattr(settings,k,v)
            if block_model is not None:
                settings.cast_overrides.clear()
                for identity,target,picker in old_slots:
                    row=settings.cast_overrides.add()
                    row.identity,row.target,row.picker_id=identity,target,picker
            if scene.octap_motion.video_path != old_video:
                scene.octap_motion.video_path = old_video
        raise


def _layout_matrix(obj):
    # A shot-hidden object may retain the world matrix of the last visible
    # frame, even after its parent has returned to the requested frame.
    if (not obj.hide_viewport or not (obj.get('octap_blockout_id') or obj.get('octap_previs_owner'))
            or obj.constraints or obj.rigid_body is not None):
        return obj.matrix_world
    parent = obj.parent
    if parent is None:
        return obj.matrix_basis
    if obj.parent_type == 'OBJECT' and parent.type in {'EMPTY', 'ARMATURE', 'MESH'}:
        return _layout_matrix(parent) @ obj.matrix_parent_inverse @ obj.matrix_basis
    return obj.matrix_world


def _layout_object(obj):
    from .agent_scene_mesh import object_key
    from .agent_set_review import _assigned_shots
    matrix = _layout_matrix(obj)
    dimensions = list(obj.dimensions)
    if (obj.type == 'MESH' and obj.get('octap_blockout_id') and obj.hide_viewport
            and not obj.modifiers and not obj.data.shape_keys and len(obj.data.vertices)):
        # dimensions also uses the last evaluated world scale. The local
        # bounds of these undeformed proxy meshes are available while hidden.
        dimensions = [(max(coords) - min(coords)) * matrix.col[i].to_3d().length
                      for i, coords in enumerate(zip(*obj.bound_box))]
    return dict(name=obj.name, object_key=object_key(obj), type=obj.type, location=list(obj.location), dimensions=dimensions,
                matrix=[list(row) for row in matrix], proxy_id=obj.get('octap_blockout_id'),
                landmark_id=obj.get('octap_scene_landmark'),
                set_asset=obj.get('octap_set_asset'), place=obj.get('octap_scene_place'),
                visible_shots=(_assigned_shots(obj) if obj.type=='MESH' and obj.get('octap_blockout_shot')
                               else json.loads(obj.get('octap_set_views','[]'))),
                actor_id=obj.get('octap_previs_actor'), **_actor_action(obj))


def revision(scene):
    from . import agent_seat
    # Include the evaluated layout: an intervening edit or animated-frame change requires a refresh.
    rows=[(o.name,o.type,[round(x,6) for row in _layout_matrix(o) for x in row],o.get('octap_blockout_id',''),o.animation_data.action.name if o.animation_data and o.animation_data.action else '') for o in scene.objects]
    rows.extend((rig.name,b.name,[round(v,6) for row in b.matrix_basis for v in row])
                for rig in scene.objects if rig.type=='ARMATURE' and 'octap_previs_actor' in rig
                for b in rig.pose.bones)
    cuts=[(m.frame,m.camera.name) for m in scene.timeline_markers if m.camera]
    lenses=[(o.name,round(o.data.lens,6),o.data.shift_x,o.data.shift_y) for o in scene.objects if o.type=='CAMERA']
    rows.extend((obj.name, obj.data.name, agent_seat.describe(obj)) for obj in agent_seat.seats(scene))
    rows.append((_document_id, bpy.data.filepath, scene.get('octap_previs_result',''),
                 getattr(getattr(scene,'octap_motion',None),'video_path','')))
    rows.append(scene.get(agent_seat.PENDING,''))
    rows.append(scene.get('octap_agent_prop_preview',''))
    rows.append(scene.get('octap_previs_replacement',''))
    if hasattr(scene,'octap_motion_shots'):
        from . import previs_cast
        rows.append(previs_cast.signature(scene.octap_motion_shots))
        target=scene.octap_motion.target
        rows.append(target.name if target else '')
    return hashlib.sha256(json.dumps([scene.name,scene.frame_current,scene.frame_subframe,rows,cuts,lenses,scene.get('octap_blockout_transaction',''),scene.get('octap_agent_animation_preview',''),scene.get('octap_agent_camera_preview',''),scene.get('octap_previs_transaction',''),scene.get('octap_agent_screen_parts_preview',''),scene.get('octap_agent_actor_range_preview',''),scene.get('octap_agent_cast_color_preview',''),scene.get('octap_agent_cast_color_history','')],ensure_ascii=False).encode()).hexdigest()[:20]


def dispatch(name, args, session):
    from . import blockout_scene, job_diagnostics
    if (name in RESTORE_READ or name in {'motion_review_props','motion_measure_relative_motion','motion_camera_projection','motion_actor_pose','motion_preview_image'}
            or name == 'motion_review_previs' and 'frames' in args):
        from . import agent_animation
        placements=agent_animation.capture_placements(bpy.context.scene)
        try:
            return _dispatch(name,args,session)
        finally:
            agent_animation.restore_placements(placements)
            bpy.context.view_layer.update()
    if name not in job_diagnostics._ASSISTANT_TOOLS:
        return _dispatch(name, args, session)
    # A discard may return to another scene. Capture the owner before dispatch.
    source = blockout_scene.source(bpy.context.scene)
    repeated = (session, args.get('request_id')) in _requests
    result = {}
    success = False
    try:
        result = _dispatch(name, args, session)
        success = True
        return result
    finally:
        if not (repeated and success):
            try:
                jobs = data_root()/'jobs'
                if result.get('job_id'):
                    folder = jobs/result['job_id']
                else:
                    path = source if name == 'motion_discard_preview' else None
                    path = path or (blockout_scene.source(bpy.context.scene) if success else None) or source
                    folder = Path(path).parent if path else None
                job_diagnostics.record_assistant(jobs, folder, name, args, result, failed=not success)
            except (OSError, ValueError, TypeError):
                pass  # Diagnostic storage is optional and must not interrupt an edit.


def prepare_comparison(args,session):
    """Capture both the edited scene and the job whose review history receives this reply."""
    from . import blockout_scene,job_diagnostics
    source=blockout_scene.source(bpy.context.scene)
    folder=Path(source).parent if source else None
    jobs=data_root()/'jobs'
    def record(result,failed):
        try:job_diagnostics.record_assistant(jobs,folder,'motion_compare_frames',args,result,failed=failed)
        except (OSError,ValueError,TypeError):pass
    try:
        return _dispatch('motion_compare_frames',args,session,defer_review=True),record
    except Exception:
        record({},True)
        raise


def _join_preview(scene, session, args):
    from . import previs_actor_join
    names = tuple(args.get(k) for k in ('shot_id', 'reference_actor', 'other_actor'))
    plan, guard = previs_actor_join.inspect(scene, *names)
    token = uuid.uuid4().hex
    current = revision(scene)
    _join_plans[session, token] = (current, names, plan, guard)
    if len(_join_plans) > 32:
        _join_plans.pop(next(iter(_join_plans)))
    return dict(plan, preview_id=token, kind='actor_join', revision=current, applied=False)


def _finish_join(scene, session, args, keep):
    from . import previs_actor_join
    token = args.get('preview_id')
    if not isinstance(token, str) or (session, token) not in _join_plans:
        raise ValueError('接续预检已失效，请重新核对两段白模')
    key = session, token
    if not keep:
        del _join_plans[key]
        return dict(applied=False, kind='actor_join', status='unchanged')
    current, names, plan, guard = _join_plans[key]
    if args.get('revision') != current or previs_actor_join.inspect(scene, *names) != (plan, guard):
        raise ValueError('场景或动作已变化，请重新预检接续')
    _, ref, other = names
    reference, removed = scene.objects[ref], scene.objects[other]
    if bpy.context.mode != 'OBJECT':
        raise ValueError('请先切回物体模式再接续')
    gap = previs_actor_join.join(scene, reference, removed)
    del _join_plans[key]
    return dict(applied=True, kind='actor_join', actor=ref, gap_frames=gap, **_actor_action(reference))


def _dispatch(name,args,session,*,defer_review=False):
    from . import agent_seat,blockout_scene,shot_timeline,licensing,jobs
    if name not in TOOLS:raise ValueError('不支持的 Motion 工具')
    allowed=set(TOOLS[name][1])|{'session_id','request_id','revision'}
    if set(args)-allowed:raise ValueError('包含未知参数')
    if name in {'motion_generate_previs','motion_refine_previs'}:
        from .agent_protocol import route
        tool, params = route(name, args)
        return dispatch(tool, params, session)
    scene=bpy.context.scene
    record_acceptance = name == 'motion_acceptance_check' and bool(_ACCEPTANCE_WITNESSES.intersection(args))
    mutating = name not in READ_ONLY or record_acceptance
    request=args.get('request_id')
    key=(session,request)
    payload=json.dumps([name,args],sort_keys=True,ensure_ascii=False)
    if mutating:
        if name not in {'motion_cancel_job','motion_discard_preview'}:licensing.require_authorized()
        if not isinstance(request,str) or not 1<=len(request)<=100:raise ValueError('写入操作需要 request_id')
        if key in _requests:
            old,result=_requests[key]
            if old!=payload:raise ValueError('request_id 已用于不同请求')
            return result
        if args.get('revision')!=revision(scene):raise ValueError('场景已变化，请重新读取 motion_scene_state')
    # Read-only join plans still require a settled stage. No scene edits
    # or undo steps are made until the matching session applies the plan.
    if mutating or name == 'motion_join_actor_segments':
        if scene.get('octap_previs_replacement') and name!='motion_cancel_job' and not (
                name in {'motion_apply_preview','motion_discard_preview'} and args.get('kind')=='recast'):
            raise ValueError('请先应用或取消换角预览')
        if scene.get('octap_agent_prop_preview') and name!='motion_cancel_job' and not (
                name in {'motion_apply_preview','motion_discard_preview'} and args.get('kind')=='held_props'):
            raise ValueError('请先采用或取消当前握持预览')
        if scene.get('octap_agent_scene_restore') and not (
                name in {'motion_apply_preview','motion_discard_preview'} and args.get('kind')=='scene_restore'):
            raise ValueError('请先采用或取消当前场景还原')
        if scene.get('octap_agent_recovered_person_preview') and not (
                name in {'motion_apply_preview','motion_discard_preview'} and args.get('kind')=='recovered_person'):
            raise ValueError('请先采用或取消当前补人预览')
        if scene.get(agent_seat.PENDING) and name!='motion_cancel_job' and not (
                name in {'motion_apply_preview','motion_discard_preview'} and args.get('kind')=='blockout'):
            raise ValueError('请先应用或取消当前座椅预览')
        if scene.get('octap_agent_camera_preview') and (name in {'motion_retake_shot','motion_start_white_previs'} or
            (args.get('kind') in {'previs','retake'} and name in {'motion_preview_result','motion_apply_preview','motion_discard_preview'})):
            raise ValueError('请先应用或取消当前相机预览')
        parts_active = scene.get('octap_agent_screen_parts_preview')
        finish_parts = name in {'motion_apply_preview','motion_discard_preview'} and args.get('kind')=='screen_parts'
        if parts_active and not finish_parts and name!='motion_cancel_job':
            raise ValueError('请先采用或取消当前局部白模候选')
        if scene.get('octap_agent_cast_color_preview') and not (
                name in {'motion_apply_preview','motion_discard_preview'} and args.get('kind')=='cast_color') and name!='motion_cancel_job':
            raise ValueError('请先采用或取消当前身份色')
        finishing_range = name in {'motion_apply_preview','motion_discard_preview'} and args.get('kind')=='actor_range'
        if scene.get('octap_agent_actor_range_preview') and not finishing_range and name!='motion_cancel_job':
            raise ValueError('请先采用或取消当前角色可见区间')
        cast_color_tools = {'motion_set_cast_color','motion_swap_cast_color','motion_match_cast_color','motion_restore_cast_color'}
        joining = name == 'motion_join_actor_segments' or (
            name == 'motion_apply_preview' and args.get('kind') == 'actor_join')
        if (joining or name in cast_color_tools - {'motion_set_cast_color'}) and scene.get('octap_previs_transaction'):
            raise ValueError('请先采用或取消当前预演')
        if joining or name in {'motion_preview_prop_refine','motion_build_screen_parts','motion_restore_screen_parts','motion_adjust_screen_pose','motion_refit_phone_pose',
                    'motion_extend_actor_visibility','motion_restore_actor_visibility'} | cast_color_tools:
            if scene.octap_motion.busy or any(scene.get(k) for k in
                    ('octap_blockout_transaction','octap_agent_camera_preview','octap_agent_animation_preview')):
                raise ValueError('请先完成当前任务或编辑预览')
    if name=='motion_capabilities':
        from . import __version__
        from .agent_default_review import policy
        from .agent_protocol import workflow_text
        workflow,topic=workflow_text(args.get('workflow_topic'))
        result=dict(version=__version__,api='1',blender=bpy.app.version_string,tools=list(TOOLS),blockout_templates=['BOX','WEDGE','DOOR','MIRROR','CAR','HULL'],arbitrary_python=False,
                    scene_splats=bpy.app.version >= (5,3,0),
                    held_props=dict(modes=['AUTO','OBSERVE','OFF'],default='AUTO',preview_kind='held_props',
                                    review='motion_review_props',refine='motion_preview_prop_refine',automatic_family='BLOCK',
                                    add_hand_details=False,hand_details_opt_in=True,detail_grips_read_only=True),
                    default_workflow=WORKFLOW,default_review=policy(),workflow=workflow,workflow_topic=topic,
                    asset_checks=dict(blender=bpy.app.binary_path,
                                      script=str(Path(__file__).parent/'assets'/'blender_checks'/'inspect_asset.py'),
                                      kinds=['geometry', 'rig']))
    elif name=='motion_analyze_video':
        from . import agent_workflow
        result=agent_workflow.analyze(scene,args.get('video'))
    elif name=='motion_review_all':
        from . import agent_workflow, previs_acceptance
        path,data=_current_result(scene,allow_embedded=True)
        report=previs_acceptance.check(bpy.context,data,path=path,persist=False)
        result=dict(agent_workflow.review(data,report),revision=revision(scene))
    elif name=='motion_deliver':
        from . import agent_delivery
        _,data=_current_result(scene,allow_embedded=True)
        result=agent_delivery.launch(bpy.context,data)
        _owned_jobs.add(result['job_id'])
    elif name in RESTORE_READ or name in RESTORE_WRITE:
        from . import agent_previs_review
        _, data = _current_result(scene,allow_embedded=name in {'motion_register_scene_views','motion_register_scene_asset'})
        _, shot = agent_previs_review.shot_for(data, args['shot_id'])
        contract = RESTORE_READ.get(name) or RESTORE_WRITE[name]
        result = contract.dispatch(name, bpy.context, shot, data, args)
    elif name in {'motion_inspect_action','motion_preview_action_edit'}:
        from . import agent_action_edit
        if scene.octap_motion.busy:raise ValueError('请等待当前任务完成')
        result=(agent_action_edit.inspect if name=='motion_inspect_action' else agent_action_edit.preview)(bpy.context,args)
    elif name=='motion_inspect_scene_object':
        from . import agent_scene_mesh
        result=agent_scene_mesh.inspect(scene,args['name'],args.get('start',0),args.get('count',64))
    elif name in {'motion_build_scene_meshes','motion_edit_scene_objects'}:
        from . import agent_scene_mesh,agent_previs_review
        if scene.octap_motion.busy or scene.get(blockout_scene.TRANSACTION) or scene.get('octap_previs_transaction'):
            raise ValueError('请先完成当前任务或采用当前预演')
        if name=='motion_edit_scene_objects':
            result=agent_scene_mesh.edit(bpy.context,args['edits'])
        else:
            _,data=_current_result(scene,allow_embedded=True)
            _,shot=agent_previs_review.shot_for(data,args['shot_id'])
            result=agent_scene_mesh.model(bpy.context,shot,args['frame'],args['objects'],
                                          landmark_id=args.get('landmark_id'),data=data,instance_id=args.get('instance_id'))
    elif name=='motion_build_scene_splats':
        from . import agent_scene_splats, agent_previs_review
        manifest,data=_current_result(scene,verify_source=not args.get('filepath'))
        _,shot=agent_previs_review.shot_for(data,args['shot_id'])
        result=agent_scene_splats.build(bpy.context,manifest,shot,args)
    elif name=='motion_compare_frames':
        from . import agent_frame_review
        _,data=_current_result(scene,verify_source=False,allow_embedded=True)
        compare = agent_frame_review.prepare if defer_review else agent_frame_review.compare
        result=compare(bpy.context, data, args.get('frames'), args.get('shot_id'),
                                          args.get('reference_video'), args.get('lift_shadows',True),compact=args.get('compact',False))
    elif name=='motion_measure_relative_motion':
        from . import agent_motion_measure,agent_previs_review
        _,data=_current_result(scene)
        _,shot=agent_previs_review.shot_for(data,args['shot_id'])
        result=agent_motion_measure.measure(bpy.context,data,shot,args['actor'],args['joint'],args['anchor_id'],args['frames'],args.get('anchor_top',False))
    elif name=='motion_adjust_screen_pose':
        from . import agent_screen_pose
        _current_result(scene)
        result=agent_screen_pose.preview(bpy.context,args.get('spec'))
    elif name=='motion_refit_phone_pose':
        from . import agent_phone_pose,agent_previs_review
        _,data=_current_result(scene)
        _,shot=agent_previs_review.shot_for(data,args['shot_id'])
        result=agent_phone_pose.preview(bpy.context,shot,data,args['actor'])
    elif name=='motion_join_actor_segments':
        result=_join_preview(scene,session,args)
    elif name=='motion_set_cast_color':
        from . import agent_cast_color
        _current_result(scene,allow_embedded=True)
        result=agent_cast_color.preview(scene,args['actors'],args['palette_id'],
                                        swap_on_collision=args.get('swap_on_collision',False),only_shot=args.get('only_shot',False))
    elif name=='motion_swap_cast_color':
        from . import agent_cast_color
        result=agent_cast_color.swap(scene,args['actor_a'],args['actor_b'],only_shot=args.get('only_shot',False))
    elif name=='motion_match_cast_color':
        from . import agent_cast_color
        result=agent_cast_color.match(scene,args['actors'],args['reference_actor'],only_shot=args.get('only_shot',False))
    elif name=='motion_restore_cast_color':
        from . import agent_cast_color
        result=agent_cast_color.restore(scene,args['preview_id'])
    elif name=='motion_extend_actor_visibility':
        from . import agent_actor_range, agent_previs_review
        _, data = _current_result(scene)
        _, shot = agent_previs_review.shot_for(data,args['shot_id'])
        result = agent_actor_range.preview(scene,shot,args['actor'],args['first'],args['last'],args.get('distinct_actors'))
    elif name=='motion_restore_actor_visibility':
        from . import agent_actor_range
        result = agent_actor_range.restore(scene,args['preview_id'])
    elif name=='motion_build_screen_parts':
        from . import agent_previs_review,agent_screen_parts,previs_project
        _,data=_current_result(scene)
        if not args.get('shot_id'):raise ValueError('请选择镜头')
        _,shot=agent_previs_review.shot_for(data,args['shot_id'])
        result=agent_screen_parts.preview(scene,shot,args.get('spec'),plugin_characters=previs_project.profile(scene)=='SIMPLIFIED')
    elif name=='motion_restore_screen_parts':
        from . import agent_screen_parts
        result=agent_screen_parts.restore(scene,args.get('preview_id'))
    elif name=='motion_camera_projection':
        from .agent_camera import projection
        result=projection(bpy.context,args.get('frame',scene.frame_current))
    elif name=='motion_preview_recast':
        from . import previs_replace, my_characters
        my_characters._guard(bpy.context)
        ident=args.get('identity')
        if not isinstance(ident,str) or not ident:raise ValueError('需要预演人物编号')
        asset=args.get('asset_id','')
        stage=previs_replace.begin(bpy.context,ident,'LOCAL' if asset else 'DEFAULT',asset_id=asset)
        token=json.loads(stage[previs_replace.TRANSACTION])['owner']
        result=dict(kind='recast',preview_id=token,scene=stage.name,identity=ident)
    elif name=='motion_preview_library_action':
        from . import library_actions, my_characters, motion
        my_characters._guard(bpy.context)
        key=args.get('asset_id')
        if not isinstance(key,str) or not key:raise ValueError('请使用动作查询返回的本地 ID')
        record=library_actions._selected(bpy.context,key)
        if record.get('asset_kind')=='character':raise ValueError('请选择动作')
        if record.get('frame_count',0)>1800:raise ValueError('长动作请通过动作库后台预览')
        library_actions.preview(bpy.context,record=record)
        preview=motion._preview_state(bpy.context)
        if preview is None:
            if not scene.octap_motion.busy:raise ValueError('动作预览未建立')
            result=dict(status='submitted',job_id=scene.octap_motion.job_id)
        else:
            import uuid
            token=uuid.uuid4().hex
            preview['action']['octap_agent_library_preview']=token
            result=dict(kind='library_action',preview_id=token,actor=preview['target'].name,action=preview['action'].name)
    elif name=='motion_characters':
        from . import my_characters
        result=my_characters.inventory(bpy.context)
    elif name=='motion_use_character':
        from . import my_characters
        action=args.get('action')
        path=args.get('filepath','')
        if action=='IMPORT' and (not isinstance(path,str) or not Path(path).is_absolute()):
            raise ValueError('请提供角色文件绝对路径')
        if type(args.get('auto_bind',True)) is not bool:
            raise ValueError('自动绑定须为布尔值')
        if action=='SAVE' and (args.get('asset_id') or args.get('object_name') or path):
            raise ValueError('请先选择目标，再保存当前角色')
        result=my_characters.route(bpy.context,action,filepath=path,object_name=args.get('object_name',''),
                                  asset_id=args.get('asset_id',''),auto_bind=args.get('auto_bind',True))
        result['characters']=my_characters.inventory(bpy.context)
    elif name=='motion_start_white_previs':
        result=start_white_previs(bpy.context, args['video'], args.get('new_take', False), args.get('block_model'),
                                  people_focus=args.get('people_focus'), fast_mode=args.get('fast_mode'),
                                  include_blockout=args.get('include_blockout'), enhanced_blockout=args.get('enhanced_blockout'),
                                  held_prop_mode=args.get('held_prop_mode'))
        if result.get('job_id'):_owned_jobs.add(result['job_id'])
    elif name in {'motion_review_props','motion_preview_prop_refine'}:
        from . import agent_previs_review, previs_prop_scene
        _,data=_current_result(scene,allow_embedded=True)
        sid=args.get('shot_id')
        for field in ('shot_id','prop_id'):
            if field in args and (not isinstance(args[field],str) or not args[field].strip()):
                raise ValueError('请提供有效的镜头或道具编号')
        if sid is not None:
            agent_previs_review.shot_for(data,sid)
        if name=='motion_review_props':
            result=_review_props(scene,data,sid)
        else:
            if not sid:raise ValueError('预览握持调整请指定镜头')
            if scene.get('octap_previs_replacement') or data.get('held_prop_mode')!='AUTO':
                raise ValueError('请在已启用自动道具且未换角的预演中操作')
            result=previs_prop_scene.preview(scene,data,shot_id=sid,prop_id=args.get('prop_id'),
                                             add_hand_details=args.get('add_hand_details',False))
    elif name=='motion_acceptance_check':
        from . import previs_acceptance
        path, data = _current_result(scene, verify_source=False, allow_embedded=True)
        result = previs_acceptance.check(bpy.context, data, path=path,
                                         contact_review=args.get('contact_review'),
                                         scene_review=args.get('scene_review'),
                                         camera_review=args.get('camera_review'), picture=args.get('picture'),
                                         refresh=args.get('refresh', False), persist=record_acceptance)
    elif name in {'motion_review_previs','motion_retake_shot'}:
        from . import agent_previs_review, previs_retake
        path,data=_current_result(scene,allow_embedded=name=='motion_review_previs')
        if name=='motion_review_previs':
            from . import agent_default_review, previs_acceptance
            acceptance = (previs_acceptance.check(bpy.context,data,path=path)
                          if 'frames' not in args and previs_acceptance.load(scene) else None)
            if data.get('embedded_only'):
                from .previs_cropped_sleeve import adjacent_cuts
                index, entry = agent_previs_review.shot_for(data, args.get('shot_id'))
                first, last = int(entry['first'])+1, int(entry['end'])
                if 'frames' in args:
                    from .agent_frame_review import _select
                    _select(data, first, args['frames'], str(entry['id']))
                result = dict(shot_id=str(entry['id']), shot_ids=[str(s['id']) for s in data['shots']],
                              frame_range=[first,last], adjacent_cuts=adjacent_cuts(data,index),
                              actors=[], unavailable=['source_observations_missing'], evidence='embedded_scene',
                              source_video_available=Path(data['source']).is_file())
            else:
                result=agent_previs_review.review(data,args.get('shot_id'),frames=args.get('frames'),acceptance=acceptance)
            from . import previs_object_animation
            _,reviewed_shot=agent_previs_review.shot_for(data,result['shot_id'])
            result['stage_roles']=reviewed_shot.get('stage_roles',{})
            result['visibility_and_grip']=agent_default_review.visibility_and_grip(scene,result['shot_id'])
            result['source_fps'] = float(data.get('fps') or scene.render.fps / scene.render.fps_base)
            observation = reviewed_shot
            if reviewed_shot.get('foot_contact_mode') and not data.get('embedded_only'):
                from . import previs_project
                observation = agent_default_review.reviewed_insert(reviewed_shot,data,previs_project.load(scene))
            if detail := agent_default_review.detail_view(observation):
                result['detail_view'] = detail
            if data.get('held_prop_mode'):
                result['held_props']=_review_props(scene,data,result['shot_id'])
            result['object_motion_review']=previs_object_animation.review(scene,reviewed_shot,args.get('frames',()))
            result['object_tracking_state']=data.get('object_motion_review',{}).get('state','not_measured')
            from . import previs_quality
            result['source_quality'] = previs_quality.shot_report(scene,result['shot_id']) or {'state':'not_measured'}
            result['generated_keyframe_review'] = json.loads(scene.get('octap_keyframe_review','{}'))
            generated = json.loads(scene.get('octap_previs_joint_review','{}'))
            if generated.get('schema') == 1 and generated.get('source_sha256') == data.get('source_sha256'):
                result['generated_joint_review'] = generated['shots'].get(result['shot_id'], [])
            if 'frames' in args and not data.get('embedded_only'):
                result['current_joint_review'] = agent_previs_review.live_joints(scene,data,result['shot_id'],args['frames'])
            from . import agent_contact_review
            physical = None
            if 'frames' in args:
                expected = agent_default_review.shared_assets(data.get('scene_continuity'), result['shot_id'])
                physical = agent_contact_review.sample(bpy.context, result['shot_id'], args['frames'], expected)
            result['default_review'] = agent_default_review.shot_review(
                result, physical, data.get('scene_continuity'), acceptance=acceptance,
                repeats=reviewed_shot.get('repeated_exposures', ()))
            from . import agent_set_review
            result['default_review']['background'] = agent_set_review.inspect(scene, data.get('scene_continuity'), result['shot_id'])
            from . import agent_phone_pose
            result['default_review']['phone_performances'] = agent_phone_pose.review(scene,reviewed_shot)
        else:
            if not args.get('shot_id'):raise ValueError('请选择要重算的镜头')
            if scene.get('octap_previs_transaction'):raise ValueError('请先应用第一版预演，再在独立副本中重算单镜')
            index,shot=agent_previs_review.shot_for(data,args['shot_id'])
            preserve=args.get('preserve_existing_cast',False)
            hints=None
            if 'person_hints' in args:
                from .people_region_hint import normalize
                hints = normalize(args['person_hints'], shot, data['fps'])
            options={}
            if 'object_regions' in args:
                if preserve:
                    raise ValueError('保留既有演员的补人模式仅接受人物提示。物体区域请使用普通单镜副本。')
                from .previs_object_animation import region_hints
                options['object_regions']=region_hints(args['object_regions'],shot,data['width'],data['height'])
            previs_retake.submit(bpy.context,index,person_hints=hints,preserve_existing_cast=preserve,**options)
            ident=scene.octap_motion_shots.retake_job_id
            _owned_jobs.add(ident)
            result=dict(job_id=ident,shot_id=str(shot['id']),base_result=path)
            if preserve:result['preserve_existing_cast']=True
    elif name=='motion_simplify_keyframes':
        from . import previs_sparse
        if scene.octap_motion.busy or scene.get('octap_agent_camera_preview') or scene.get('octap_agent_animation_preview'):
            raise ValueError('请先完成当前任务或镜头动作预览')
        mode=args.get('mode','EDITABLE')
        if mode not in {'EDITABLE','RAW'}:
            raise ValueError('请选择 EDITABLE 或 RAW')
        before=previs_sparse.state(scene)
        changes=previs_sparse.change_scene(bpy.context,mode=='EDITABLE',spacing=args.get('spacing'))
        state=previs_sparse.state(scene)
        result=dict(status='no_change' if not changes and state==before else 'applied',
                    keyframe_state=state,key_points_before=sum(old[0] for old,_ in changes),
                    key_points_after=sum(new[0] for _,new in changes),
                    controller_review=json.loads(scene.get('octap_keyframe_review','{}')))
    elif name=='motion_scene_state':
        from . import previs_project,previs_quality,previs_sparse
        raw=scene.get(blockout_scene.TRANSACTION);previs=scene.get('octap_previs_transaction')
        seat_preview=json.loads(scene.get(agent_seat.PENDING,'{}')).get('id')
        embedded=previs_project.load(scene) or {}
        if not embedded and scene.octap_motion_shots.manifest:
            try:embedded=shot_timeline.load(scene)
            except (OSError,ValueError,KeyError):pass
        frame_index=scene.frame_current-scene.frame_start
        current_entry=next((s for s in embedded.get('shots',()) if s['first']<=frame_index<s['end']),None)
        current_shot=str(current_entry['id']) if current_entry else None
        active=bpy.context.view_layer.objects.active
        scene_plan=embedded.get('scene_continuity') or {}
        observations=scene_plan.get('performance_candidates') or {}
        shot_world=next((row for row in observations.get('shots',[]) if str(row['shot'])==current_shot),None)
        result=dict(scene=scene.name,revision=revision(scene),frame=scene.frame_current,frames=[scene.frame_start,scene.frame_end],camera=scene.camera.name if scene.camera else None,
          active_object=active.name if active else None,current_shot_id=current_shot,
          held_prop_mode=embedded.get('held_prop_mode',getattr(scene.octap_motion_shots,'held_prop_mode','AUTO')),
          prop_review=embedded.get('prop_review',{}),stage_review=embedded.get('stage_review',{}),
          generated_props=json.loads(scene.get('octap_prop_install','{}')),
          generated_stage=json.loads(scene.get('octap_stage_review','{}')),
          held_props_preview=json.loads(scene.get('octap_agent_prop_preview','{}')).get('id'),
          scene_continuity=embedded.get('scene_continuity'),current_shot_observations=shot_world,
          source_quality=previs_quality.shot_report(scene,current_shot) or {'state':'not_measured'},
          generated_keyframe_review=json.loads(scene.get('octap_keyframe_review','{}')),
          keyframe_state=previs_sparse.state(scene),
          fast_mode=bool(embedded.get('fast_mode')),
          existing_previs=previs_project.is_project(scene),
          objects=[_layout_object(o) for o in scene.objects],
          shots=[dict(name=m.name,frame=m.frame,camera=m.camera.name if m.camera else None) for m in scene.timeline_markers],
          previs_result=blockout_scene.source(scene),blockout_preview=seat_preview or (json.loads(raw)['id'] if raw else None),
          seats=[agent_seat.describe(obj) for obj in agent_seat.seats(scene)],
          previs_preview=json.loads(previs)['owner'] if previs else None,blockout_spec=json.loads(raw)['spec'] if raw else json.loads(scene.get('octap_blockout_spec','null')),
          animation_preview=json.loads(scene.get('octap_agent_animation_preview','{}')).get('id'),
          screen_parts_preview=scene.get('octap_agent_screen_parts_preview') or None,
          cast_color_preview=json.loads(scene.get('octap_agent_cast_color_preview','{}')).get('id'),
          actor_range_preview=json.loads(scene.get('octap_agent_actor_range_preview','{}')).get('id'),
          camera_preview=json.loads(scene.get('octap_agent_camera_preview','{}')).get('id'),
          scene_restore_preview=json.loads(scene.get('octap_agent_scene_restore','{}')).get('id'),
          recovered_person_preview=json.loads(scene.get('octap_agent_recovered_person_preview','{}')).get('id'),
          job_id=scene.octap_motion.job_id,busy=scene.octap_motion.busy)
        if args.get('compact'):
            fields=('scene','revision','frame','frames','camera','active_object','current_shot_id','existing_previs','shots','job_id','busy')
            result={k:v for k,v in result.items() if k in fields or k.endswith('_preview')}
        from . import agent_default_review,agent_rig
        if detail := agent_default_review.detail_view(current_entry, compact=args.get('compact')):
            result['current_detail_view'] = detail
        result['actors']=agent_rig.actors(scene,active)
    elif name=='motion_reference_frames' and 'frame' in args:
        from . import agent_previs_review
        path=blockout_scene.source(scene)
        data=_current_result(scene,allow_embedded=True)[1] if path or scene.get('octap_previs_project') else shot_timeline.load(scene)
        result=agent_previs_review.reference_image(data,args['frame'],args.get('shot_id'))
    elif name=='motion_reference_frames':
        path=blockout_scene.source(scene);data=_current_result(scene,allow_embedded=True)[1] if path or scene.get('octap_previs_project') else shot_timeline.load(scene)
        selected=[s for s in data.get('shots',[]) if not args.get('shot_id') or str(s['id'])==args['shot_id']][:4]
        result=dict(images=[s['thumbnail'] for s in selected if Path(s.get('thumbnail','')).is_file()],shots=[dict(id=s['id'],first=s['first'],end=s['end']) for s in selected])
    elif name in {'motion_preview_image','motion_actor_pose'}:
        old=scene.frame_current;sub=scene.frame_subframe;cam=scene.camera
        frame=args.get('frame',old)
        if type(frame)!=int or not scene.frame_start<=frame<=scene.frame_end:raise ValueError('帧超出时间轴')
        try:
            if frame!=old:scene.frame_set(frame)
            from . import agent_animation
            result=_image(scene) if name=='motion_preview_image' else agent_animation.pose(scene,args.get('actor',''))
        finally:
            if frame!=old:scene.frame_set(old,subframe=sub)
            if scene.camera!=cam:scene.camera=cam
    elif name=='motion_find_actions':
        from . import agent_pose_constraints
        result=agent_pose_constraints.find_actions(bpy.context,args.get('query'),args.get('limit',12))
    elif name in {'motion_adjust_camera','motion_restore_camera'}:
        from . import agent_camera,agent_previs_review,previs_project
        if scene.octap_motion.busy:raise ValueError('请等待当前任务完成')
        data=previs_project.load(scene) or _current_result(scene)[1]
        if not args.get('shot_id'):raise ValueError('请选择要调整的镜头')
        _,shot=agent_previs_review.shot_for(data,args['shot_id'])
        result=agent_camera.preview(scene,shot,args) if name=='motion_adjust_camera' else agent_camera.restore(scene,shot)
    elif name=='motion_restore_animation':
        from . import agent_animation
        if scene.octap_motion.busy:raise ValueError('请等待当前任务完成')
        result=agent_animation.restore(bpy.context,args.get('actor',''))
    elif name=='motion_refine_with_motion_bricks':
        from . import motion_bricks_edit
        result=motion_bricks_edit.preview(bpy.context,args['actor'],args['first'],args['last'],args.get('locked_frames'))
    elif name=='motion_adjust_animation':
        from . import agent_animation
        if scene.octap_motion.busy:raise ValueError('请等待当前任务完成')
        result=agent_animation.preview(bpy.context,args['spec'])
    elif name=='motion_submit_job':
        kind=args.get('kind')
        focus=args.get('people_focus')
        if 'people_focus' in args and (kind!='previs' or focus not in ('KEY','ALL')):
            raise ValueError('人物范围仅适用于镜头预演，请选择 KEY 或 ALL')
        options={k:args[k] for k in ('motion_profile','include_blockout','held_prop_mode') if k in args}
        if options and kind!='previs':
            raise ValueError('角色与场景白模设置仅适用于预演')
        if 'motion_profile' in options and options['motion_profile'] not in ('SIMPLIFIED','STANDARD'):
            raise ValueError('请选择简化白模或标准角色')
        if 'held_prop_mode' in options and options['held_prop_mode'] not in ('AUTO','OBSERVE','OFF'):
            raise ValueError('无效的手持道具设置')
        if 'include_blockout' in options and type(options['include_blockout']) is not bool:
            raise ValueError('场景白模开关须为布尔值')
        if kind=='blockout':result=blockout_scene.submit(bpy.context,args.get('mode'))
        elif kind in {'shots','previs'}:
            from . import previs_project,previs_scene
            if previs_project.is_project(scene) or previs_scene.applied_for(scene) is not None:
                raise ValueError('当前已有预演，请用 motion_adjust_camera 调镜头或 motion_adjust_animation 改姿态。整段重做请用 motion_start_white_previs 的 new_take 创建独立版本。')
            if scene.octap_motion.busy or scene.get('octap_previs_transaction'):
                raise ValueError('当前有任务或预览，请先完成')
            video=None
            if args.get('video'):
                p=Path(args['video']).resolve()
                if not p.is_file() or p.suffix.lower() not in {'.mp4','.mov','.mkv','.avi','.webm','.m4v'}:raise ValueError('视频路径无效')
                video=str(p)
            settings=scene.octap_motion_shots
            fields={'motion_profile':'motion_mode','include_blockout':'include_blockout','held_prop_mode':'held_prop_mode'}
            old_family=settings.character_family
            old_props=getattr(settings,'held_prop_mode','AUTO')
            old_blockout=settings.include_blockout
            old_video=scene.octap_motion.video_path
            try:
                if video and video!=old_video:
                    scene.octap_motion.video_path=video
                for k,value in options.items():
                    setattr(settings,fields[k],value)
                op_args={'people_focus':focus} if focus is not None else {}
                from . import previs_resume
                reused=(kind=='previs' and (not focus or focus==settings.people_focus)
                        and previs_resume.adopt(scene,previs_resume.absolute(scene.octap_motion.video_path)))
                if not reused:
                    status=bpy.ops.octap_motion.shots(action='ANALYZE' if kind=='shots' else 'PREVIS_GENERATE',**op_args)
                    if status!={'FINISHED'}:raise ValueError('任务未能启动')
            except Exception:
                settings.character_family=old_family
                if 'held_prop_mode' in options:settings.held_prop_mode=old_props
                settings.include_blockout=old_blockout
                if video and video!=old_video:
                    scene.octap_motion.video_path=old_video
                raise
            result=(dict(job_id=settings.previs_job_id,status='ready',reused=True,
                         result=settings.previs_result,next='motion_preview_result') if reused
                    else dict(job_id=scene.octap_motion.job_id))
        else:raise ValueError('任务类型无效')
        _owned_jobs.add(result['job_id'])
    elif name in {'motion_job_status','motion_cancel_job'}:
        ident=args.get('job_id','')
        ids=_owned_jobs|{scene.octap_motion.job_id,scene.octap_motion_shots.job_id,scene.octap_motion_shots.previs_job_id,scene.octap_motion_blockout.job_id}
        if not ident or ident not in ids or Path(ident).name!=ident or '/' in ident or '\\' in ident:raise ValueError('任务不属于当前场景')
        folder=data_root()/'jobs'/ident
        if name=='motion_cancel_job':jobs.cancel(ident)
        result=dict(job_id=ident,running=ident in jobs._running,result=read_json(folder/'result.json'),progress=read_json(folder/'progress.json'))
    elif name=='motion_place_set_part':
        if scene.octap_motion.busy or scene.get(blockout_scene.TRANSACTION) or scene.get('octap_previs_transaction'):
            raise ValueError('请先完成当前任务或采用当前预演')
        from . import agent_place_set_part
        _,data=_current_result(scene,allow_embedded=True)
        result=agent_place_set_part.preview(bpy.context,data,args)
    elif name=='motion_find_set_parts':
        from .set_parts import search
        result=dict(parts=search(args.get('query','')))
    elif name=='motion_replace_set_part':
        from . import agent_scene_mesh
        result=agent_scene_mesh.replace_set_part(bpy.context,args)
    elif name=='motion_build_blockout':result=blockout_scene.preview(bpy.context,args['spec'],args.get('replace',True))
    elif name=='motion_update_blockout':
        if scene.get(blockout_scene.TRANSACTION):raise ValueError('请先应用或取消白模预览，再生成调整副本')
        seats=[obj for obj in agent_seat.seats(scene) if obj['octap_previs_seat_id']==args.get('object_id')]
        if seats or 'seat' in args:
            if len(seats)!=1:raise ValueError('请选择场景中有唯一编号的固定座椅')
            if scene.octap_motion.busy or scene.get('octap_agent_animation_preview') or scene.get('octap_agent_camera_preview'):
                raise ValueError('请先完成当前任务或编辑预览')
            result=agent_seat.preview(bpy.context,seats[0],args)
        else:
            spec=json.loads(scene.get('octap_blockout_spec','{}'));row=next((r for r in spec.get('objects',[]) if r['id']==args.get('object_id')),None)
            if row is None:raise ValueError('白模物体不存在')
            from . import previs_set_objects
            if not previs_set_objects.update_shared(spec['objects'],row,args):
                for k in ('location','rotation','size'):
                    if k in args:row[k]=args[k]
            result=blockout_scene.preview(bpy.context,spec)
    else:
        kind=args.get('kind');keep=name=='motion_apply_preview'
        if kind=='recast' and name in {'motion_apply_preview','motion_discard_preview'}:
            from . import previs_replace
            if not args.get('preview_id') or json.loads(scene.get(previs_replace.TRANSACTION,'{}')).get('owner')!=args['preview_id']:
                raise ValueError('换角预览已变化')
            previs_replace.finish(bpy.context,keep)
            result=dict(applied=keep,kind=kind)
        elif kind=='library_action' and name in {'motion_apply_preview','motion_discard_preview'}:
            from . import motion
            pending=motion._preview_state(bpy.context)
            if not pending or not args.get('preview_id') or pending['action'].get('octap_agent_library_preview')!=args['preview_id']:
                raise ValueError('动作预览已变化')
            if bpy.ops.octap_motion.action(action='APPLY' if keep else 'CANCEL_PREVIEW')!={'FINISHED'}:
                raise ValueError('请检查当前动作预览')
            result=dict(applied=keep,kind=kind)
        elif kind=='held_props' and name in {'motion_apply_preview','motion_discard_preview'}:
            from . import previs_prop_scene
            result=previs_prop_scene.finish(scene,keep,args.get('preview_id'))
        elif kind=='scene_restore' and name in {'motion_apply_preview','motion_discard_preview'}:
            from . import agent_scene_mesh
            result=agent_scene_mesh.restore_finish(bpy.context,keep,args.get('preview_id'))
        elif kind=='recovered_person' and name in {'motion_apply_preview','motion_discard_preview'}:
            from . import agent_restore_people
            result=agent_restore_people.finish(bpy.context,keep,args.get('preview_id'))
        elif kind=='retake' and name=='motion_preview_result':
            from . import previs_retake
            if scene.octap_motion.busy:raise ValueError('请等待当前任务完成')
            candidate=scene if scene.get('octap_retake_index') else previs_retake.present(bpy.context)
            result=dict(preview_id=json.loads(candidate['octap_previs_transaction'])['owner'],
                        shot_index=candidate['octap_retake_index'],kind='previs')
            if candidate.get('octap_retake_preserve_cast'):result['preserve_existing_cast']=True
        elif kind=='blockout':
            if name!='motion_preview_result' and not args.get('preview_id'):raise ValueError('需要 preview_id')
            if scene.get(agent_seat.PENDING):
                result=agent_seat.finish(scene,keep,args.get('preview_id'))
            else:
                result=blockout_scene.preview(bpy.context,read_json(scene.octap_motion_blockout.result)) if name=='motion_preview_result' else blockout_scene.finish(bpy.context,keep,args.get('preview_id'))
        elif kind=='actor_join' and name in {'motion_apply_preview','motion_discard_preview'}:
            result=_finish_join(scene,session,args,keep)
        elif kind=='cast_color' and name!='motion_preview_result':
            from . import agent_cast_color
            result=agent_cast_color.finish(scene,keep,args.get('preview_id'))
        elif kind=='actor_range' and name!='motion_preview_result':
            from . import agent_actor_range
            result=agent_actor_range.finish(scene,keep,args.get('preview_id'))
        elif kind=='screen_parts' and name!='motion_preview_result':
            from . import agent_screen_parts
            result=agent_screen_parts.finish(scene,keep,args.get('preview_id'))
        elif kind=='camera' and name!='motion_preview_result':
            from . import agent_camera
            result=agent_camera.finish(scene,keep,args.get('preview_id'))
        elif kind=='animation' and name!='motion_preview_result':
            from . import agent_animation
            result=agent_animation.finish(bpy.context,keep,args.get('preview_id'))
        elif kind=='previs':
            from . import previs_project,previs_scene
            if name=='motion_preview_result':
                if scene.octap_motion.busy:raise ValueError('请等待当前任务完成')
                value=scene.octap_motion_shots
                stage = scene if previs_project.is_project(scene) else previs_scene.applied_for(scene,value.previs_result)
                if stage is not None:
                    if stage != scene:previs_scene.revisit(bpy.context,stage)
                    result=_open_status(stage)
                else:
                    if not value.previs_result or value.previs_key!=shot_timeline.input_key(scene):raise ValueError('请先生成当前视频的镜头预演')
                    from . import previs_open
                    prepared, ident = previs_open.request(bpy.context,value.previs_result)
                    if ident:
                        _owned_jobs.add(ident)
                        result=dict(status='submitted',job_id=ident,next='motion_job_status')
                    else:
                        result=dict(preview_id=json.loads(prepared['octap_previs_transaction'])['owner'], next='motion_review_previs', compare='motion_compare_frames', review_status='unreviewed')
            else:
                saved=json.loads(scene.get('octap_previs_transaction','{}'))
                if not args.get('preview_id') or args['preview_id']!=saved.get('owner'):raise ValueError('预览已变化')
                retake_job=scene.get('octap_retake_job_id')
                origin=scene.get('octap_retake_origin')
                previs_scene.finish(bpy.context,keep)
                if not keep and origin and origin.octap_motion_shots.retake_job_id==retake_job:
                    origin.octap_motion_shots.retake_job_id=''
                result=dict(applied=keep)
        else:raise ValueError('预览类型无效')
    if mutating:
        if name not in {'motion_submit_job','motion_cancel_job','motion_retake_shot','motion_deliver'} and (
                name != 'motion_start_white_previs' or not result.get('job_id')) and (
                name != 'motion_preview_result' or (args.get('kind')!='previs' and not result.get('job_id'))) and (
                result.get('status') not in {'rejected','declined','no_change','unchanged'}):
            from .compat import scene_undo
            scene_undo(bpy.context, 'OcTap 助手编辑')
        result=dict(result,revision=revision(bpy.context.scene));_requests[key]=(payload,result)
        if len(_requests)>500:_requests.pop(next(iter(_requests)))
    return result


def _actor_action(obj):
    if obj.type != 'ARMATURE':
        return {}
    ad = obj.animation_data
    action = ad.action if ad else None
    details = dict(action=action.name if action else None,
                   action_frames=list(action.frame_range) if action else None,
                   nla_tracks=len(ad.nla_tracks) if ad else 0)
    if isinstance(obj.get('octap_previs_actor_segment'), int):
        details['actor_shot_id'] = str(obj.get('octap_previs_shot_id', ''))
        details['actor_segment'] = obj['octap_previs_actor_segment']
    if obj.get('octap_previs_actor_segments'):
        from .previs_cast_segments import bindings
        details['actor_segments'] = [dict(index=index,first=first,last=last)
                                     for index,first,last in bindings(obj)]
    return details


def _image(scene):
    from .compat import set_render_media
    if not scene.camera:raise ValueError('当前场景没有相机')
    render=scene.render;out=data_root()/'agent'/'images'/(uuid.uuid4().hex+'.png');out.parent.mkdir(parents=True,exist_ok=True)
    props=('engine','resolution_percentage','resolution_x','resolution_y','filepath','film_transparent')
    saved={p:getattr(render,p) for p in props}
    settings=render.image_settings
    fmt=settings.file_format
    media_type=getattr(settings,'media_type',None)
    try:
        studio = scene.world and scene.world.get('octap_output_template') == 'TENNIS_STUDIO'
        if not (studio and scene.get('octap_previs_result')):
            render.engine='BLENDER_WORKBENCH'
        render.resolution_percentage=100
        w,h=render.resolution_x,render.resolution_y;render.resolution_x=640;render.resolution_y=max(64,round(h/w*640));render.filepath=str(out)
        set_render_media(scene,'IMAGE')
        bpy.ops.render.render(write_still=True)
        return dict(images=[str(out)],frame=scene.frame_current)
    finally:
        for k,v in saved.items():setattr(render,k,v)
        if media_type is not None:settings.media_type=media_type
        settings.file_format=fmt
