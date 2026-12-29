"""Transactional group preview using separate NLA strips on a shared timeline."""
import json
import math
import uuid
import bpy
from mathutils import Matrix, Vector
from . import motion, characters, motion_asset, motion_asset_blender

KEY = 'octap_people_backup'
REFERENCE_FIELDS=('reference_video_path','reference_start_seconds','reference_start_frame','reference_speed','review_data_path')


def _save(target):
    old = motion.capture_animation(target)
    data = {k:old[k] for k in ('had_animation','use_nla','blend','influence','extrapolation','action_fake_user')}
    data['action'] = old['action'].name if old['action'] else None
    data['slot'] = old['slot'].identifier if old['slot'] else None
    data['tracks'] = [(track.name,mute,solo) for track,mute,solo in old['tracks']]
    data['pose'] = {name:[mode,[list(r) for r in matrix]] for name,(mode,matrix) in old['pose'].items()}
    if old['action']:
        old['action'].use_fake_user=True
    return data


def _restore(target, saved):
    data=dict(saved)
    data['action']=bpy.data.actions.get(data['action']) if data['action'] else None
    data['slot']=data['action'].slots.get(data['slot']) if data['action'] and data['slot'] else None
    animation=target.animation_data
    data['tracks']=[(animation.nla_tracks.get(n),m,s) for n,m,s in data['tracks']
                    if animation and animation.nla_tracks.get(n)]
    data['pose']={n:(mode,Matrix(matrix)) for n,(mode,matrix) in data['pose'].items()}
    motion.restore_animation(target,data)


def active(scene):
    return any(o.type=='ARMATURE' and o.get(KEY) for o in scene.objects)


def finish(context, keep=False):
    scene=context.scene
    scene_state=None
    for target in list(scene.objects):
        if target.type!='ARMATURE' or not target.get(KEY):
            continue
        saved=json.loads(target[KEY]);scene_state=saved
        if not keep:
            animation=target.animation_data
            candidates=[]
            if animation:
                for track in list(animation.nla_tracks):
                    if track.name in saved['new_tracks']:
                        candidates.extend(strip.action for strip in track.strips)
                        animation.nla_tracks.remove(track)
            _restore(target,saved['animation'])
            for action in candidates:
                if action.get('octap_people_group')==saved['group'] and action.users==int(action.use_fake_user):
                    action.use_fake_user=False;bpy.data.actions.remove(action)
        else:
            for track in target.animation_data.nla_tracks:
                if track.name in saved['new_tracks']:
                    for strip in track.strips:
                        strip.action.use_fake_user=True;strip.action['octap_applied']=True
        del target[KEY]
    if scene_state and not keep:
        scene.frame_start,scene.frame_end=scene_state['range']
        scene.frame_set(scene_state['frame'],subframe=scene_state['subframe'])
        for key,value in scene_state.get('reference',{}).items():setattr(scene.octap_motion,key,value)
    elif scene_state and keep:
        from .render_reference import remember_generated
        s=scene.octap_motion
        remember_generated(s,dict(source='video',reference_video_path=s.reference_video_path,
                                 reference_start_seconds=s.reference_start_seconds))
    context.view_layer.update()


def _shared_placement(scene, targets, assets):
    """Use a common origin only when the source explicitly supplies one."""
    if not all(t.get('octap_base_body') in {'BASE_1','BASE_2'} for t in targets):return None
    metas=[metadata for _result,metadata,_arrays in assets]
    if not all(m.get('processing',{}).get('shared_pair_origin') for m in metas):return None
    origins=[m.get('source_to_canonical') for m in metas]
    if not origins[0] or any(origin!=origins[0] for origin in origins[1:]):return None
    rotation=targets[0].matrix_world.to_quaternion();scale=targets[0].matrix_world.to_scale()
    if any(abs(rotation.dot(t.matrix_world.to_quaternion()))<.999999 or
           (t.matrix_world.to_scale()-scale).length>1e-5 for t in targets):return None
    for group in scene.collection.children:
        if 'octap_people_origin' in group and all(t.name in group.all_objects for t in targets):
            return list(group['octap_people_origin'])
    return list(sum((t.matrix_world.translation for t in targets),Vector())/len(targets))


def begin(context, summary, mappings):
    scene=context.scene
    if active(scene) or motion.preview_active(context):
        raise ValueError('请先应用或取消当前预览')
    ids={r['person_id'] for r in summary['results']}
    if not ids or ids-set(mappings):
        raise ValueError('请为每个人物选择对应角色')
    targets=[mappings[i] for i in ids]
    if any(t is None or t.type!='ARMATURE' or t.name not in scene.objects for t in targets):
        raise ValueError('对应角色必须是当前场景中的骨架')
    if len({t.as_pointer() for t in targets})!=len(targets):
        raise ValueError('不同人物请选择不同角色')
    fps=scene.render.fps/scene.render.fps_base
    source_fps=float(summary.get('fps',30))
    if not math.isfinite(source_fps) or source_fps<=0:raise ValueError('动作帧率无效')
    start=scene.frame_start
    prepared=[]
    assets=[(r,*motion_asset.read_asset(r['motion_asset'])) for r in summary['results']]
    shared_origin=_shared_placement(scene,targets,assets)
    # Build every candidate before changing any target animation.
    try:
        for result,metadata,arrays in assets:
            target=mappings[result['person_id']]
            mapping=characters.validate_mapping(target,characters.auto_mapping(target))
            from .motion_curve_publish import enabled
            settings={'speed':1.,'editable_motion':enabled(scene)}
            if shared_origin is not None:settings['shared_origin_world']=shared_origin
            action=motion_asset_blender.apply_asset(context,target,metadata,arrays,mapping=mapping,
                name=f"OcTap · 人物{result['person_id']} · {result['run']+1}",root_policy='PRESERVE' if shared_origin is not None else 'RECENTER',
                start_frame=start+result['first']*fps/source_fps,target_fps=fps,settings=settings)
            prepared.append((target,action))
        group=uuid.uuid4().hex
        for target in targets:
            saved=dict(animation=_save(target),new_tracks=[],range=[scene.frame_start,scene.frame_end],
                       frame=scene.frame_current,subframe=scene.frame_subframe,group=group,
                       reference={key:getattr(scene.octap_motion,key) for key in REFERENCE_FIELDS})
            target[KEY]=json.dumps(saved)
            animation=target.animation_data_create()
            animation.action=None;animation.use_nla=True
            for track in animation.nla_tracks:
                track.mute=True;track.is_solo=False
            # NLA track names are not automatically unique. Rollback identifies
            # this preview's tracks by name, so never reuse an applied track's name.
            names={track.name for track in animation.nla_tracks}
            track_name='OcTap · 多人动作';suffix=1
            while track_name in names:
                track_name=f'OcTap · 多人动作.{suffix:03d}';suffix+=1
            track=animation.nla_tracks.new();track.name=track_name
            saved['new_tracks'].append(track.name);target[KEY]=json.dumps(saved)
            for owner,action in prepared:
                if owner!=target:continue
                action['octap_people_group']=group
                strip=track.strips.new(action.name,int(math.floor(action.frame_range.x)),action)
                strip.frame_start=action.frame_range.x
                strip.action_frame_start=action.frame_range.x;strip.action_frame_end=action.frame_range.y
                strip.extrapolation='NOTHING';strip.blend_type='REPLACE';strip.use_auto_blend=False
                if hasattr(strip,'action_slot') and action.slots:strip.action_slot=action.slots[0]
                for name,mode in json.loads(action.get('octap_rotation_modes','{}')).items():
                    if name in target.pose.bones:target.pose.bones[name].rotation_mode=mode
            # Brief gaps between two takes of the same performer can otherwise
            # expose the rig's rest pose for a frame at the cut.
            strips = sorted(track.strips, key=lambda s: s.frame_start)
            for previous, following in zip(strips, strips[1:]):
                gap_samples = (following.frame_start - previous.frame_end) * source_fps/fps - 1
                if 0.01 < gap_samples <= 2.01:
                    previous.extrapolation = 'HOLD_FORWARD'
        scene.frame_end=max(scene.frame_start,math.ceil(start+(summary['frames']-1)*fps/source_fps))
        if summary.get('source'):
            s=scene.octap_motion;s.reference_video_path=summary['source']
            s.reference_start_seconds=summary.get('start_seconds',0);s.reference_start_frame=start
            s.reference_speed=1;s.review_data_path=''
        scene.frame_set(start);context.view_layer.update()
    except Exception:
        finish(context)
        for _target,action in prepared:
            try:
                if action.users==int(action.use_fake_user):
                    action.use_fake_user=False;bpy.data.actions.remove(action)
            except ReferenceError:pass
        raise
