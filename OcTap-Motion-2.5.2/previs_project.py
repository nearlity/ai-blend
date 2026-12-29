"""Embedded project state; opening a rendered previs never requires re-analysis."""
from functools import lru_cache
import json
import re
import os
from pathlib import Path

KEY='octap_previs_project'
PROFILE='octap_previs_motion_profile'


def cached_prop_mode(data):
    """A legacy or partly re-analysed file can be opened, but is not a complete automatic result."""
    mode = data.get('held_prop_mode')
    if mode=='OFF':
        return mode
    review = data.get('prop_review')
    if (mode not in ('AUTO','OBSERVE') or not isinstance(review,dict)
            or review.get('schema')!='octap-prop-review-1' or review.get('mode')!=mode):
        return None
    shots = {str(s.get('id')) for s in data.get('shots') or () if isinstance(s,dict)}
    records = {str(s.get('shot')) for s in review.get('shots') or () if isinstance(s,dict)}
    return mode if shots and shots==records else None


def profile(scene):
    stored=scene.get(PROFILE)
    if stored in {'SIMPLIFIED','STANDARD'}:return stored
    # A .47 replacement of a block actor still contains simplified motion.
    # The scene's saved family retains that provenance after the mesh changed.
    simplified=scene.octap_motion_shots.character_family=='BLOCK' or any(
        o.get('octap_previs_character_family')=='BLOCK' or o.get(PROFILE)=='SIMPLIFIED'
        for o in scene.objects if o.type=='ARMATURE' and 'octap_previs_actor' in o)
    return 'SIMPLIFIED' if simplified else 'STANDARD'


@lru_cache(maxsize=8)
def _stored_input(raw):
    return {'source':json.loads(raw).get('source','')}


def is_project(scene):
    if scene.get(KEY):
        try:
            if not _same_input(scene,_stored_input(scene[KEY])):return False
        except (TypeError,ValueError,AttributeError):return False
    return bool(scene.get(KEY) or scene.get('octap_previs_result'))


def _same_input(scene,data):
    import bpy
    current=scene.octap_motion.video_path
    if not current:return True
    return os.path.normcase(os.path.abspath(bpy.path.abspath(current)))==os.path.normcase(os.path.abspath(bpy.path.abspath(data.get('source',''))))


def capture(scene, data=None):
    if data is None:
        path=scene.get('octap_previs_result','')
        try:data=json.loads(Path(path).read_text('utf8')) if path else {}
        except (OSError,ValueError):data={}
    if not data and scene.get(KEY):
        return load(scene)
    fps=scene.render.fps/scene.render.fps_base
    markers=sorted((m for m in scene.timeline_markers if m.camera),key=lambda m:m.frame)
    shots=[]
    pending={str(shot['id']):shot.get('detail_kind') for shot in data.get('shots',[]) if shot.get('limb_detail_pending')}
    for i,marker in enumerate(markers):
        first=marker.frame-scene.frame_start
        end=markers[i+1].frame-scene.frame_start if i+1<len(markers) else scene.frame_end-scene.frame_start+1
        shots.append(dict(id=str(i+1),first=first,end=end,start_seconds=first/fps,end_seconds=end/fps,camera=marker.camera.name))
        if shots[-1]['id'] in pending:
            shots[-1]['limb_detail_pending']=True
            if pending[shots[-1]['id']]:
                shots[-1]['detail_kind']=pending[shots[-1]['id']]
    if not shots:return None
    aliases={}
    for shot in data.get('shots',[]):
        for actor in shot.get('actors',[]):aliases[(str(shot['id']),str(actor['id']))]=str(actor.get('color_id',actor['id']))
    for rig in scene.objects:
        if rig.type!='ARMATURE' or 'octap_previs_actor' not in rig:continue
        match=re.search(r'镜头 (\S+) · 人物',rig.name)
        identity=rig.get('octap_previs_identity',aliases.get((match[1] if match else '',str(rig['octap_previs_actor']))))
        if identity is None:
            # Older deliveries stored the stable color identity on generated materials.
            # A shot-local actor number is not a reliable cross-shot identity.
            legacy=set()
            for child in rig.children_recursive:
                if child.type=='MESH' and child.data.materials:
                    material=child.data.materials[0]
                    label=re.match(r'^人物 (\d+)(?:\.|$)',material.name) if material else None
                    if label:legacy.add(label[1])
            identity=next(iter(legacy)) if len(legacy)==1 else '0'
        identity=str(identity)
        # Unknown actors are separate selectable entries, not one assumed identity.
        rig['octap_previs_identity']=identity if identity!='0' else 'unknown:'+rig.name
    frames=scene.frame_end-scene.frame_start+1
    value=dict(schema='octap-shots-1',source=data.get('source',scene.octap_motion.video_path),fps=fps,frames=frames,
               width=scene.render.resolution_x,height=scene.render.resolution_y,timestamps_s=[i/fps for i in range(frames)],duration=frames/fps,shots=shots)
    # Keep the observations usable on another computer without the worker cache.
    observed={str(s['id']):s for s in data.get('shots',())}
    # Worker data predates rig assembly. Preserve its actual outcome when a
    # prepared scene is appended and camera names have to be refreshed.
    previous={}
    if data.get('source_sha256') and any(s.get('detail_view') or s.get('foot_contact_mode')
                                         or s.get('hand_detail') for s in observed.values()):
        try:
            embedded=json.loads(scene.get(KEY,'{}'))
        except (TypeError,ValueError):
            embedded={}
        if embedded.get('source_sha256')==data['source_sha256']:
            previous={str(s['id']):s for s in embedded.get('shots',())}
    from . import previs_review_reference as reference
    prop_index=reference.prop_index(data)
    for shot in shots:
        source=observed.get(shot['id'],{})
        if (all(shot[k]==source.get(k) for k in ('first','end'))
                and (source.get('stage_roles') or source.get('continuous_spikes') or shot['id'] in prop_index)):
            shot['source_review']=reference.source_review(source,prop_index.get(shot['id']))
        for field in ('stage_roles','held_props','street_context','detail_view'):
            if field in source:
                shot[field]=source[field]
        detail=shot.get('detail_view')
        prior=previous.get(shot['id'],{})
        old=prior.get('detail_view',{})
        if not detail and all(shot[k]==source.get(k) for k in ('first','end')):
            from .agent_default_review import insert_timing
            timing=insert_timing(source)
            if timing:
                # Reopening a prepared scene may re-read the uncorrected detection times.
                if (timing.get('support')=='paired_jump' and prior.get('insert_timing')
                        and all(shot[k]==prior.get(k) for k in ('first','end'))):
                    last=insert_timing(prior)
                    if (last and last.get('support')==timing['support']
                            and [b for _,b in last['support_events']]==[b for _,b in timing['support_events']]):
                        timing=last
                shot['insert_timing']=timing
        if (detail and 'applied' not in detail and 'applied' in old
                and all(shot[k]==prior.get(k) for k in ('first','end'))
                and all(detail.get(k)==old.get(k) for k in ('kind','actor','side','prop'))):
            shot['detail_view']=dict(detail,applied=old['applied'])
    if data.get('motion_profile'):
        from .previs_resume import result_options
        value['generation_options']=result_options(data)
    for field in ('held_prop_mode','stage_review','prop_review'):
        if field in data:
            value[field]=data[field]
    if data.get('source_sha256'):
        value['source_sha256']=data['source_sha256']
        # Rebuilding the camera list must not undo a verified portable relink.
        if scene.get(KEY) and scene.octap_motion.video_path!=value['source']:
            from . import previs_resume
            bound=previs_resume.document(scene)
            if (bound.get('source_sha256')==value['source_sha256']
                    and bound.get('source')==scene.octap_motion.video_path and bound.get('source')):
                value['source']=bound['source']
    if data.get('fast_mode'):
        value['fast_mode']=True
    if data.get('scene_continuity'):
        value['scene_continuity']=data['scene_continuity']
    clock=data.get('exposure_clock')
    if clock and len(clock.get('pts_ticks',()))==frames:
        value['exposure_clock']=clock
        value['source_pts_s']=data['source_pts_s']
    scene[KEY]=json.dumps(value,ensure_ascii=False)
    if data.get('recovery_notice'):
        scene['octap_previs_recovery_notice']=data['recovery_notice']
    return value


def load(scene):
    raw=scene.get(KEY)
    if not raw:return None
    from .shot_detection import validate
    try:
        data=json.loads(raw)
        return validate(data) if _same_input(scene,data) else None
    except (TypeError,ValueError,KeyError):return None


def restore(scene):
    if not is_project(scene):return
    data=load(scene) or capture(scene)
    if not data:return
    scene[PROFILE]=profile(scene)
    if not scene.octap_motion_shots.is_property_set('block_model') and any(
            obj.get('octap_previs_character_family')=='BLOCK' for obj in scene.objects):
        scene.octap_motion_shots.block_model='CLASSIC'
    settings=scene.octap_motion;shots=scene.octap_motion_shots
    if not settings.video_path:settings.video_path=data['source']
    if not shots.is_property_set('show_reference'):
        shots.show_reference=True
    if not settings.end_seconds:settings.end_seconds=data['duration']
    settings.video_duration=data['duration']
    identities={o.get('octap_previs_identity',str(o.get('octap_previs_actor'))) for o in scene.objects if o.type=='ARMATURE' and 'octap_previs_actor' in o}
    scene.octap_motion_people.mode='PEOPLE' if len(identities)>1 else 'SINGLE'
    if not scene.get('octap_previs_ui_restored'):
        scene['octap_previs_ui_restored']=True
    path=scene.get('octap_previs_result','')
    if path:
        shots.previs_result=path
        from .shot_timeline import input_key
        shots.previs_key=input_key(scene)


def draw(layout,context):
    from . import media_input,previs_replace,shot_timeline
    scene=context.scene;data=load(scene)
    media_input.draw_input(layout,context)
    if data:layout.label(text=f"镜头预演 · {len(data['shots'])} 镜头 · {data['duration']:.2f} 秒")
    layout.label(text='简化白模 · 动作趋势' if profile(scene)=='SIMPLIFIED' else '标准角色 · 可换角')
    notice=scene.get('octap_previs_recovery_notice')
    if notice:
        for note in notice.split(' · '):
            for line in note.rstrip('。').split('，'):
                layout.label(text=line,icon='INFO')
    from . import previs_acceptance
    detail = previs_acceptance.load(scene).get('checks', {}).get('scene_detail', {})
    incomplete = [str(row['shot']) for row in (*detail.get('failures', ()), *detail.get('pending', ()))
                  if 'shot' in row]
    if incomplete:
        numbers = '、'.join(dict.fromkeys(incomplete))
        layout.label(text=f'镜头 {numbers} 待布景细化，可交给 Codex', icon='INFO')
    if data and not scene.get('octap_previs_transaction'):
        layout.label(text='预演已载入，可直接播放',icon='CHECKMARK')
    layout.prop(scene.octap_motion_shots,'show_reference')
    if scene.octap_motion_shots.show_reference:
        from . import previs_reference_view
        message=previs_reference_view.status(scene)
        if message:
            layout.label(text=message,icon='INFO')
            layout.operator('octap_motion.media_input',text='重新选择原片',icon='FILE_FOLDER').action='RELINK' if data and data.get('source_sha256') else 'SELECT'
    if not scene.get('octap_previs_transaction') and not scene.get('octap_previs_replacement'):
        if scene.octap_motion_shots.original_scene:
            layout.operator('octap_motion.shots',text='返回原场景',icon='BACK').action='PREVIS_RETURN'
    previs_replace.draw(layout,context)
    shot_timeline.draw(layout,context)


def draw_revisit(layout,scene,primary=None):
    shots=scene.octap_motion_shots
    applied=shots.applied_scene
    if applied is None or applied.octap_motion_shots.original_scene!=scene:return
    if primary=='PREVIS_PREVIEW' and applied.get('octap_previs_result')==shots.previs_result:return
    layout.operator('octap_motion.shots',text='回到已应用预演',icon='FORWARD').action='PREVIS_REVISIT'
