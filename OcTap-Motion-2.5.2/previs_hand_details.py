"""Opt-in hand meshes on top of existing prop and shoulder observations.

A detail is never an IK target. Keep it separate from prop controllers, their
edit fingerprints, and the user's character mesh and Action.
"""
import json
import uuid

import bpy

from . import previs_prop_scene as props
from . import previs_shoulder_touch as shoulder
from .compat import action_curves, solid_material
from .previs_characters import simplified_block

MARK = 'octap_hand_detail_id'
REFS = 'octap_hand_preview_refs'
ORIGIN = 'octap_hand_detail_for'
TRACKS = 'octap_contact_hand_tracks'
GRIPS = ('umbrella','bottle','cup')


def review(scene, shot_id):
    objects = [o for o in scene.objects if shot_id is None or str(o.get(props.SHOT))==str(shot_id)]
    return dict(default=False, explicit_only=True, grip_kinds=list(GRIPS),
                shoulder_shots=[str(o.get(props.SHOT)) for o in objects if o.type=='CAMERA' and o.get(TRACKS)],
                objects=[o.name for o in objects if o.get(MARK)
                         or o.get('octap_observed_detail')=='partial_hand'
                         or o.get(props.ROLE,'').startswith('piece_palm_')])


def _body_material(rig):
    body = next((m for m in rig.children if m.type=='MESH' and m.find_armature()==rig),None)
    if (body is None or props._locked(body) or not body.material_slots
            or not body.material_slots[0].material):
        raise ValueError('角色网格已锁定或没有身份色')
    return body.material_slots[0].material


def _grips(scene,shot,key,rows):
    controls = props._controls(scene,key)
    root = controls.get('root')
    if not root or root.get('octap_prop_kind') not in GRIPS:
        raise ValueError('请先核对已有握点及支持的道具类型')
    if (any(role.startswith('piece_palm_') for role in controls)
            or any(o.get(ORIGIN)==key for o in scene.objects)):
        raise ValueError('已附加握持手部')
    props._validate(shot,rows)
    rigs = [props._carrier(scene,shot,r) for r in rows]
    props._safe(scene,key,controls,rigs,rows,True,details=True)
    source = controls['piece0']
    ad = source.animation_data
    curves = action_curves(ad.action,ad.action_slot) if ad and ad.action else ()
    exposure = next((c for c in curves if c.data_path=='hide_render'),None)
    if exposure is None:
        raise ValueError('道具可见区间缺失')
    bindings = []
    for i,(rig,row) in enumerate(zip(rigs,rows)):
        if not simplified_block(rig):
            raise ValueError('仅适用于简化方块角色')
        material = _body_material(rig)
        for side in row['hands']:
            target = controls['hand'+str(i)+side]
            bone = rig.pose.bones[side+'_forearm']
            if not any(c.type=='IK' and c.target==target and not c.mute for c in bone.constraints):
                raise ValueError('正在使用的握点已改变')
            bindings.append((rig,target,material))
    for rig,target,material in bindings:
        obj = props.mesh.mitt(root,target,material)
        obj[props.SHOT] = str(shot['id'])
        obj[ORIGIN] = key
        obj['octap_cast_hand_owner'] = rig
        start,end = target['octap_prop_first'],target['octap_prop_last']
        props._show(obj,start,[exposure.evaluate(f)<.5 for f in range(start,end+1)])
        yield obj


def _shoulders(scene,shot):
    sid = str(shot['id'])
    camera = props._camera(scene,shot)
    if not camera.get(TRACKS):
        return
    if any(str(o.get(props.SHOT))==sid and o.get('octap_observed_detail')=='partial_hand'
           for o in scene.objects):
        return
    if props._locked(camera):
        raise ValueError('机位已锁定')
    rigs = [r for r in scene.objects if r.type=='ARMATURE' and str(r.get(props.SHOT))==sid
            and 'octap_previs_actor_segment' in r]
    if not rigs or any(props._locked(r) or r.get('octap_stage_locked')
                       or not simplified_block(r) for r in rigs):
        raise ValueError('镜头角色已更换或锁定')
    label = '按肩局部 · 镜头 '+sid
    for item in json.loads(camera[TRACKS]):
        side = item['side']
        actor = None
        if 'segment' in item:
            actor, = [r for r in rigs if r['octap_previs_actor_segment']==item['segment']]
            mat = _body_material(actor)
            name = '前景按肩 · 镜头 '+sid
        else:
            name = label+(' · 画左' if side<0 else ' · 画右')
            mat = solid_material(name,(.77,.41,.15,1.))
        obj = shoulder._mesh(scene,shot,name,mat,side,actor is not None)
        if actor is not None:
            obj['octap_partial_owner'] = item['segment']
            obj['octap_cast_hand_owner'] = actor
        shoulder._write(obj,'location',item['locations'],.00055,'按肩')
        shoulder._write(obj,'rotation_quaternion',item['rotations'],.006,'按肩')
        yield obj


def preview(scene,data,shot_id,prop_id):
    if REFS in scene:
        raise ValueError('尚有未结束的手部预览')
    if not shot_id:
        raise ValueError('请指定镜头')
    shot = next((s for s in data['shots'] if str(s['id'])==str(shot_id)),None)
    if not shot:
        raise ValueError('镜头不存在')
    token = uuid.uuid4().hex
    before = set(scene.objects)
    added,skipped = [],[]
    try:
        for _,key,rows in props._groups(data,shot_id,prop_id):
            try:
                fitted = list(_grips(scene,shot,key,rows))
                added.extend(fitted)
            except (ValueError,KeyError) as exc:
                if set(scene.objects)-before-set(added):
                    raise
                skipped.append(dict(prop=rows[0]['id'],reason=str(exc)))
        if prop_id is None and (shot.get('stage_roles') or {}).get('shoulder_contact'):
            added.extend(_shoulders(scene,shot))
        if not added:
            return dict(status='unchanged',reason='no_available_hand_details',skipped=skipped)
        ids = []
        for obj in added:
            obj[MARK] = uuid.uuid4().hex
            ids.append(obj[MARK])
        # A copied mesh inherits custom tags. Retain the precise Blender IDs so
        # renaming, copying or reopening a preview cannot redirect cancellation.
        scene[REFS] = dict(zip(ids,added))
        scene[props.PENDING] = json.dumps(dict(id=token,hand_details=ids))
    except Exception:
        if REFS in scene:
            del scene[REFS]
        props._erase(scene,set(scene.objects)-before,set())
        raise
    scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
    return dict(status='preview',kind='held_props',preview_id=token,skipped=skipped,
                added_hand_details=[o.name for o in added])


def finish(scene,keep,value):
    ids = set(value['hand_details'])
    refs = scene.get(REFS,{})
    objects = set()
    for ident in ids:
        obj = refs.get(ident)
        if obj is None:
            continue
        if (not isinstance(obj,bpy.types.Object) or obj.type!='MESH' or obj.get(MARK)!=ident
                or scene.objects.get(obj.name)!=obj or len(obj.users_scene)!=1
                or len(obj.users_collection)!=1 or obj.library or obj.override_library or obj.children):
            raise ValueError('手部预览被移出或共享，请先核对')
        objects.add(obj)
    if keep and len(objects)!=len(ids):
        raise ValueError('手部预览不完整，请取消后重试')
    if not keep:
        props._erase(scene,objects,set())
    if REFS in scene:
        del scene[REFS]
    del scene[props.PENDING]
    scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
    return dict(status='applied' if keep else 'discarded',kind='held_props',count=len(objects))
