"""Extend an observed actor's visibility across an adjacent gap on copied Actions."""
import json
import uuid

import bpy

from .compat import action_curves


TRANSACTION = 'octap_agent_actor_range_preview'
ORIGINALS = 'octap_agent_actor_range_originals'
PATHS = ('hide_render', 'hide_viewport')


def _visibility(obj):
    ad = obj.animation_data
    if not ad or not ad.action:
        return {}
    return {c.data_path: c for c in action_curves(ad.action, ad.action_slot) if c.data_path in PATHS}


def _slot(obj, action, index):
    obj.animation_data.action = action
    if action.slots:
        obj.animation_data.action_slot = action.slots[index]


def _recover(record):
    for row in record['actions']:
        obj = bpy.data.objects.get(row['object'])
        candidate = bpy.data.actions.get(row['candidate'])
        original = bpy.data.actions.get(row['original'])
        if not obj or not original or not candidate or not obj.animation_data or obj.animation_data.action != candidate:
            raise ValueError('角色动作已经改变，请先恢复后续的动作修整')
    for row in record['actions']:
        original = bpy.data.actions[row['original']]
        obj = bpy.data.objects[row['object']]
        _slot(obj, original, row['slot'])
        original.use_fake_user = row['fake']
        candidate = bpy.data.actions[row['candidate']]
        candidate.use_fake_user = False
        if not candidate.users:
            bpy.data.actions.remove(candidate)


def preview(scene, shot, actor, first, last, distinct_actors=None):
    rig = scene.objects.get(actor) if isinstance(actor,str) else None
    if not rig or rig.type != 'ARMATURE' or str(rig.get('octap_previs_shot_id')) != str(shot['id']) or 'octap_previs_actor' not in rig:
        raise ValueError('请选择本镜头内已有的人物骨架')
    if type(first) != int or type(last) != int or not shot['first'] < first <= last <= shot['end']:
        raise ValueError('可见区间须在所选镜头内')
    if scene.get(TRANSACTION):
        raise ValueError('请先采用或取消当前可见区间')
    curves = _visibility(rig)
    if set(curves) != set(PATHS):
        raise ValueError('此角色没有生成的显隐轨道')
    hidden = curves['hide_render']
    if not all(hidden.evaluate(f) >= .5 for f in range(first,last+1)):
        raise ValueError('请选择连续的漏检帧，保留已经可见的动作')
    neighbors = [f for f in (first-1,last+1) if shot['first'] < f <= shot['end'] and hidden.evaluate(f) < .5]
    if not neighbors:
        raise ValueError('补全范围需紧邻同一人的可见动作')
    distinct = [] if distinct_actors is None else distinct_actors
    if not isinstance(distinct,list) or any(not isinstance(n,str) for n in distinct) or len(distinct)>32 or len(set(distinct))!=len(distinct):
        raise ValueError('请按原片列出同时可见的其他骨架名称')
    conflicts = set()
    for obj in scene.objects:
        if obj==rig or obj.type!='ARMATURE' or obj.get('octap_previs_shot_id')!=rig.get('octap_previs_shot_id') or obj.get('octap_previs_actor')!=rig.get('octap_previs_actor'):
            continue
        other = _visibility(obj).get('hide_render')
        if other and any(other.evaluate(f) < .5 for f in range(first,last+1)):
            conflicts.add(obj.name)
    if conflicts != set(distinct):
        raise ValueError('该检测编号的可见段重叠；仅在原片证实为两人时，逐一指定对应骨架')
    meshes = [o for o in scene.objects if o.type=='MESH' and o.find_armature()==rig]
    participants = []
    for obj in [rig,*meshes]:
        channels = _visibility(obj)
        if not channels or set(channels)==set(PATHS) and all(channels['hide_render'].evaluate(n)>=.5 for n in neighbors):
            continue
        ad = obj.animation_data
        if (len(obj.users_scene)>1 or obj.library or set(channels)!=set(PATHS) or any(d.data_path in PATHS for d in ad.drivers)
                or any(t.strips and not t.mute for t in ad.nla_tracks)
                or any(c.modifiers or any(k.interpolation!='CONSTANT' for k in c.keyframe_points) for c in channels.values())):
            raise ValueError('此角色的可见性有自定义动画，请先核对其显隐轨道')
        participants.append(obj)
    if len(participants)<2:
        raise ValueError('找不到与该人物一起显隐的蒙皮')
    record = dict(id=uuid.uuid4().hex, actor=actor, first=first, last=last, actions=[])
    previous_fake = {o.animation_data.action:o.animation_data.action.use_fake_user for o in participants}
    try:
        for obj in participants:
            ad = obj.animation_data
            old = ad.action
            index = list(old.slots).index(ad.action_slot) if ad.action_slot else 0
            candidate = old.copy()
            candidate.name = old.name+' · 延续可见'
            row = dict(object=obj.name, original=old.name, candidate=candidate.name, slot=index, fake=previous_fake[old])
            _slot(obj,candidate,index)
            record['actions'].append(row)
            old.use_fake_user = True
            for curve in _visibility(obj).values():
                after = curve.evaluate(last+1)
                for key in curve.keyframe_points:
                    if first<=key.co.x<=last:
                        key.co.y=0.
                for f, value in ((first,0.),(last+1,after)):
                    key = curve.keyframe_points.insert(f,value,options={'FAST'})
                    key.interpolation='CONSTANT'
                curve.update()
            candidate.update_tag()
        scene[TRANSACTION] = json.dumps(record,ensure_ascii=False)
    except Exception:
        _recover(record)
        raise
    scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
    result = dict(preview_id=record['id'],actor=actor,first=first,last=last,
                  next='motion_compare_frames',members=len(participants))
    if rig.get('octap_previs_actor_segments'):
        from .previs_cast_segments import bindings
        result['actor_segments'] = [dict(index=index,first=a,last=b) for index,a,b in bindings(rig)]
    return result


def finish(scene, keep, token):
    record = json.loads(scene.get(TRANSACTION,'{}'))
    if not token or record.get('id')!=token:
        raise ValueError('可见区间候选已变化')
    if keep:
        history=json.loads(scene.get(ORIGINALS,'{}'))
        history[token]=record
        scene[ORIGINALS]=json.dumps(history,ensure_ascii=False)
    else:
        _recover(record)
    del scene[TRANSACTION]
    scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
    return dict(applied=keep,actor=record['actor'])


def restore(scene, token):
    history=json.loads(scene.get(ORIGINALS,'{}'))
    if token not in history:
        raise ValueError('找不到已采用的可见区间')
    _recover(history.pop(token))
    scene[ORIGINALS]=json.dumps(history,ensure_ascii=False)
    scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
    return dict(restored=True)
