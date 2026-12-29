"""Prepare a new cut in a private copy of the edited previs project."""
from pathlib import Path
from functools import lru_cache
import json
import bpy
from .compat import action_curves
from .storage import read_json, data_root


SHOT = 'octap_previs_shot_id'


@lru_cache(maxsize=16)
def _completed(folder, stamp):
    result=read_json(folder/'result.json',{})
    if result.get('ok') and result.get('retake_shot'):
        job=read_json(folder/'job.json',{})
        if job.get('retake_base'):
            # The saved request also survives a reopen with an earlier worker result.
            if job.get('preserve_existing_cast') is True or result.get('preserve_existing_cast') is True:
                if job.get('preserve_existing_cast') is not True or not job.get('person_hints'):
                    return None
                result=dict(result,preserve_existing_cast=True)
            return result,job['retake_base'],job.get('shot_input_key')
    return None


def _visibility_range(obj):
    ad = obj.animation_data
    if not ad or not ad.action:
        return None
    for curve in action_curves(ad.action, ad.action_slot):
        if curve.data_path == 'hide_render':
            keys = sorted((float(k.co.x), float(k.co.y)) for k in curve.keyframe_points)
            visible = [f for f,v in keys if v < .5]
            if visible:
                return min(visible), next((f for f,v in keys if f>max(visible) and v>=.5), float('inf'))
    return None


def remove_cut(scene, shot, before):
    """Remove only generated members of this cut from a private full copy."""
    ident = str(shot['id'])
    start, end = shot['first']+1, shot['end']+1
    marker = next((m for m in scene.timeline_markers if m.frame==start and m.camera), None)
    if marker is None:
        raise ValueError('此镜头的相机标记已改变，请先核对分镜')
    drop = {marker.camera}
    for obj in scene.objects:
        if obj.get(SHOT) == ident or str(obj.get('octap_blockout_shot','')) == ident:
            drop.add(obj)
        elif ('octap_previs_actor' in obj or obj.get('octap_previs_detail') or obj.get('octap_previs_partial')):
            # Older files have no cut ID. Prefer original name, then the
            # generated visibility interval for renamed rigs and partials.
            if obj.name.startswith(f'镜头 {ident} · '):
                drop.add(obj)
            else:
                visible = _visibility_range(obj)
                if visible and start-.01 <= visible[0] and visible[1] <= end+.01:
                    drop.add(obj)
    rigs = {obj for obj in drop if obj.type=='ARMATURE' and 'octap_previs_actor' in obj}
    for obj in scene.objects:
        if obj.type=='MESH' and obj.find_armature() in rigs:
            drop.add(obj)
    for rig in rigs:
        drop.update(o for o in rig.children_recursive if o.get('octap_previs_owner') or o.type=='MESH' and o.find_armature()==rig)
        if rig.parent and rig.parent.get('octap_previs_root'):
            drop.add(rig.parent)
    if drop & before['objects']:
        raise ValueError('此镜头含链接对象，无法独立替换')
    if any(m.camera in drop and m!=marker for m in scene.timeline_markers):
        raise ValueError('多个镜头共用此相机，已保留原工程')
    # Keep the marker (including its name and any user selection).
    marker.camera=None
    bpy.data.batch_remove(drop)
    return marker


def available(scene):
    """Return an explicitly completed take for this exact source result."""
    from .shot_timeline import input_key
    job_id=scene.octap_motion_shots.retake_job_id
    if not job_id or Path(job_id).name!=job_id:
        return None
    folder=data_root()/'jobs'/job_id
    try:stamp=(folder/'result.json').stat().st_mtime_ns
    except OSError:return None
    completed=_completed(folder,stamp)
    if completed is None or (folder/'cancel.request').exists():
        return None
    result,expected,key=completed
    base=scene.get('octap_previs_result') or scene.octap_motion_shots.previs_result
    if key!=input_key(scene) or not base or Path(bpy.path.abspath(base)).resolve()!=Path(expected).resolve():
        return None
    return result


def _check_project(scene):
    source = scene.octap_motion_shots.original_scene
    if source is not None:
        current = source.octap_motion_shots.applied_scene
        if current is not None and current != scene:
            raise ValueError('原场景已有更新的预演，请从当前已应用预演重算')


def check_adoption(candidate):
    origin = candidate.get('octap_retake_origin')
    if origin is None or origin.octap_motion_shots.retake_job_id != candidate['octap_retake_job_id']:
        raise ValueError('此单镜结果已采用或放弃，请取消此候选')
    source = candidate.octap_motion_shots.original_scene
    if source is not None and 'octap_retake_source_result' in candidate:
        settings = source.octap_motion_shots
        if (settings.applied_scene != candidate.get('octap_retake_source_applied') or
                settings.previs_result != candidate['octap_retake_source_result']):
            raise ValueError('原场景的预演已更新，请取消此候选并在最新预演中重算')


def submit(context,index,*,person_hints=None,preserve_existing_cast=False,object_regions=None):
    from . import jobs, operators, runtime, previs_model, previs_project, previs_scene, shot_timeline
    scene=context.scene
    settings=scene.octap_motion_shots
    if type(preserve_existing_cast) is not bool:
        raise ValueError('保留已有演员需要布尔值')
    if preserve_existing_cast:
        if not person_hints:
            raise ValueError('补入漏人需要同镜原片的人物提示')
        if not (previs_project.is_project(scene) or previs_scene.applied_for(scene,settings.previs_result)):
            raise ValueError('请先打开并应用要保留演员与机位的预演工程')
    operators._require_task_slot(context)
    if available(scene):
        raise ValueError('请先查看或放弃上一份单镜重算结果')
    _check_project(scene)
    if settings.preview or any(scene.get(key) for key in ('octap_retake_index','octap_previs_replacement','octap_blockout_transaction','octap_agent_animation_preview','octap_agent_prop_preview')):
        raise ValueError('请先应用或取消当前编辑')
    if not previs_project.is_project(scene) and settings.previs_result:
        applied = previs_scene.applied_for(scene,settings.previs_result)
        if applied and applied.get('octap_agent_prop_preview'):
            raise ValueError('请先应用或取消握持预览')
    base=scene.get('octap_previs_result') or settings.previs_result
    if not base:raise ValueError('请先生成整段预演')
    base=Path(bpy.path.abspath(base)).resolve()
    data=read_json(base,{})
    if not data.get('shots'):raise ValueError('请先恢复原预演任务目录，或重新生成整段预演')
    manifest=shot_timeline.load(scene)
    cuts=[(row['first'],row['end']) for row in manifest['shots']]
    if not 0<=index<len(cuts) or cuts!=[(row['first'],row['end']) for row in data['shots']]:
        raise ValueError('分镜边界已变化，请先按新分镜生成整段预演')
    source=Path(bpy.path.abspath(scene.octap_motion.video_path)).resolve()
    if not source.is_file():raise ValueError('请先连接原视频')
    worker=shot_timeline.require_previs_worker()
    if not runtime.runtime_python().is_file() or previs_model.locate() is None:
        raise ValueError('请先连接视频与相机资源')
    # Save a durable copy of the current boundaries even for a reopened
    # .blend whose original shots.json no longer exists.
    stored=read_json(data.get('raw_shots',''),{}) if data.get('raw_shots') else {}
    if [(r['first'],r['end']) for r in stored.get('shots',[])]==cuts:
        manifest=stored
    manifest=dict(manifest,source=str(source),source_sha256=data['source_sha256'])
    payload={key:data[key] for key in ('held_prop_mode','include_blockout','motion_profile','character_model','block_model','people_focus','cast_signature','enhanced_blockout') if key in data}
    payload.update(input=str(source),shot_input_key=shot_timeline.input_key(scene),
                   retake_shot=index+1,retake_base=str(base))
    if person_hints:
        payload['person_hints']=person_hints
    if object_regions:
        payload['object_regions']=object_regions
    if preserve_existing_cast:
        payload['preserve_existing_cast']=True
    folder=jobs.new_job('video',payload)
    from .storage import atomic_json,file_hash
    path=folder/'retake-source.json'
    atomic_json(path,manifest)
    job=read_json(folder/'job.json',{})
    job.update(shot_manifest=str(path),shot_manifest_sha256=file_hash(path))
    atomic_json(folder/'job.json',job)
    window=context.window
    def done(result,job_folder):
        if (not result.get('ok') or (job_folder/'cancel.request').exists() or
                scene not in bpy.data.scenes[:] or window not in bpy.context.window_manager.windows[:]):
            return
        if window.scene==scene and settings.retake_job_id==job_folder.name and available(scene):
            with bpy.context.temp_override(window=window):present(bpy.context)
    command=[str(runtime.runtime_python()),'-X','utf8','-E','-s','-B',str(worker),'--job',str(folder/'job.json')]
    operators._launch(context,folder,command,done)
    settings.retake_job_id=folder.name


def present(context):
    from . import previs_scene, previs_project
    origin=context.scene
    result=available(origin)
    if not result:raise ValueError('当前工程没有待预览的单镜重算结果')
    if origin.get('octap_agent_prop_preview'):
        raise ValueError('请先应用或取消握持预览')
    _check_project(origin)
    project=origin if previs_project.is_project(origin) else previs_scene.applied_for(origin,origin.octap_motion_shots.previs_result)
    preserve=result.get('preserve_existing_cast') is True
    if preserve and project is None:
        raise ValueError('找不到要保留演员与机位的原预演，请重新打开该工程')
    try:
        if project is not None:
            cuts=json.loads(project[previs_project.KEY])['shots']
            frames=sorted(m.frame for m in project.timeline_markers if m.camera)
            if frames!=[s['first']+1 for s in cuts] or project.frame_start!=1 or project.frame_end!=cuts[-1]['end']:
                raise ValueError('预演时间轴已改动，请先恢复原镜头的帧范围或重新生成分镜')
            if any(project.get(name) for name in ('octap_previs_replacement','octap_blockout_transaction','octap_agent_animation_preview','octap_agent_prop_preview')):
                raise ValueError('请先应用或取消当前编辑，再打开单镜结果')
            context.window.scene=project
        options={'preserve_existing_cast':True} if preserve else {}
        candidate=previs_scene.begin(context,result['previs_result'],retake=result['retake_shot'] if project is not None else None,**options)
        if preserve:candidate['octap_retake_preserve_cast']=True
        candidate['octap_retake_origin']=origin
        candidate['octap_retake_index']=result['retake_shot']
        candidate['octap_retake_job_id']=origin.octap_motion_shots.retake_job_id
        candidate.octap_motion_shots.retake_job_id=''
        source = candidate.octap_motion_shots.original_scene
        if source is not None:
            settings = source.octap_motion_shots
            candidate['octap_retake_source_result'] = settings.previs_result
            if settings.applied_scene is not None:
                candidate['octap_retake_source_applied'] = settings.applied_scene
        if not preserve:
            shot=json.loads(candidate[previs_project.KEY])['shots'][result['retake_shot']-1]
            candidate.frame_set(shot['first']+1)
        return candidate
    except Exception:
        context.window.scene=origin
        raise
