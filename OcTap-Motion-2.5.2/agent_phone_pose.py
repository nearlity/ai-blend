"""Refit the visible calling arm of an existing reference figure on a reversible Action."""
import json
import uuid

from . import agent_animation, previs_contact_projection
from .compat import action_curves


def source_actor(shot, rig):
    if (rig.type != 'ARMATURE' or str(rig.get('octap_previs_shot_id')) != str(shot['id'])
            or rig.get('octap_previs_actor_segments')):
        return None
    actors = shot.get('actors', ())
    segment = rig.get('octap_previs_actor_segment', -1)
    if not isinstance(segment, int) or not 0 <= segment < len(actors):
        return None
    actor = actors[segment]
    if str(rig.get('octap_previs_actor')) == str(actor['id']) and actor.get('phone_performance'):
        return actor
    return None


def review(scene, shot):
    rows = []
    for rig in scene.objects:
        actor = source_actor(shot, rig)
        if actor is None:
            continue
        supported = rig.get('octap_block_preset') == 'REFERENCE' and not rig.get('octap_custom_character')
        rows.append(dict(actor=rig.name, source_cues=actor['phone_performance'],
                         review='compare_visible_palm_elbow_and_cheek_in_neighboring_exposures',
                         preview='motion_refit_phone_pose' if supported else 'motion_adjust_animation'))
    return rows


def preview(context, shot, data, name):
    scene = context.scene
    rig = scene.objects.get(name)
    actor = source_actor(shot, rig) if rig else None
    if actor is None or rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character'):
        raise ValueError('请选择本镜头有原片通话观测的参考小人')
    ad = rig.animation_data
    if (len(rig.users_scene) != 1 or rig.library or not ad or not ad.action or ad.drivers
            or ad.use_tweak_mode or any(t.strips and not t.mute for t in ad.nla_tracks)
            or rig.constraints or any(b.constraints for b in rig.pose.bones)):
        raise ValueError('请在已有独立动作的参考小人副本上修整')
    cameras = {m.camera for m in scene.timeline_markers if m.camera
               and str(m.camera.get('octap_previs_shot_id')) == str(shot['id'])}
    if len(cameras) != 1:
        raise ValueError('未找到本镜头唯一的预演机位')
    clock = scene.frame_current, scene.frame_subframe
    placements = agent_animation.capture_placements(scene)
    token = uuid.uuid4().hex
    original = ad.action
    candidate = agent_animation.begin_copy(scene, rig, {'actor': name, 'phone_pose': True}, token)
    edited = set()
    try:
        count = previs_contact_projection._phone_contact(scene, rig, shot, actor, data, cameras.pop(), refine_only=True)
        if not count:
            agent_animation.finish(context, False, token)
            return dict(status='unchanged', actor=name, reason='原片与实际网格未提供可采用的通话姿态')
        snapshot = json.loads(scene[agent_animation.TRANSACTION])
        source = {(c.data_path, c.array_index): c for c in action_curves(original, original.slots[snapshot['slot']] if original.slots else None)}
        curves = {(c.data_path, c.array_index): c for c in action_curves(candidate, ad.action_slot)}
        moment = clock[0] + clock[1]
        channels = []
        for bone, prop, value in placements:
            if prop != 'rotation_quaternion' or getattr(bone,'id_data',None) != rig or bone.name not in (
                    'left_upper_arm','left_forearm','right_upper_arm','right_forearm'):
                continue
            keys = [(bone.path_from_id(prop), i) for i in range(4)]
            absent = [i for k, i in keys if (k, i) not in source]
            channels.append([bone.name, prop, value, absent])
            if any(k in curves and abs(curves[k].evaluate(moment) -
                   (source[k].evaluate(moment) if k in source else value[k[1]])) > 1.e-6 for k in keys):
                edited.add((bone, prop))
        snapshot.update(placement_frame=list(clock),channels=channels)
        scene[agent_animation.TRANSACTION] = json.dumps(snapshot,ensure_ascii=False)
        return dict(status='preview', kind='animation', preview_id=token, actor=name, fitted_frames=count,
                    original_action=original.name, action=candidate.name, next='motion_compare_frames')
    except Exception:
        if scene.get(agent_animation.TRANSACTION):
            agent_animation.finish(context, False, token)
        raise
    finally:
        scene.frame_set(clock[0], subframe=clock[1])
        agent_animation.restore_placements(placements, edited)
        context.view_layer.update()
