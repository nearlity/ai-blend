"""Make a reversible sparse Action and verify its evaluated pose between keys."""
import bpy
import math
import json
import numpy as np
from bpy.props import EnumProperty
from .compat import action_curves
from .previs_person import character

RAW='octap_dense_action'
EDIT='octap_sparse_action'
DELTA='octap_sparse_camera_delta'
OLD_LAYERS='octap_sparse_camera_layers'


def _assign(rig, action, identifier):
    ad=rig.animation_data
    if rig.get(DELTA) and ad.action != action and rig.get(RAW) and rig.get(EDIT):
        variants=(rig[RAW],rig[EDIT])
        if ad.action in variants and action in variants:
            rows=json.loads(rig[DELTA])
            _remember_delta(rig,rows,variants.index(ad.action))
            _set_delta(rig,rows,variants.index(action))
            rig[DELTA]=json.dumps(rows)
    ad.action=action
    slot=next((s for s in action.slots if s.identifier==identifier),None)
    if slot:ad.action_slot=slot


def _poses(scene,rig,times,bones):
    pos=[];rot=[]
    for t in times:
        scene.frame_set(math.floor(t),subframe=float(t%1))
        posed=rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mats=[posed.matrix_world @ posed.pose.bones[name].matrix for name in bones]
        pos.append([list(m.translation) for m in mats])
        rot.append([list(m.to_quaternion()) for m in mats])
    return np.array(pos),np.array(rot)


def _counts(owner):
    ad=owner.animation_data
    keys=[float(key.co.x) for c in action_curves(ad.action,ad.action_slot) for key in c.keyframe_points]
    return len(keys),len(set(keys))


def _set_delta(owner, rows, field):
    for path, index, raw, editable in rows:
        getattr(owner, path)[index] = (raw, editable)[field]


def _remember_delta(owner, rows, field):
    for row in rows:
        row[2 + field] = getattr(owner, row[0])[row[1]]


def _camera_delta(scene, owner, candidate, slot):
    """Fold native quaternion and additive location into the editable slot only."""
    from mathutils import Quaternion
    from .previs_keyframe_reduce import indices

    if getattr(owner, 'type', None) != 'CAMERA':
        return [], ''
    curves = {(c.data_path, c.array_index): c for c in action_curves(candidate, slot, require_slot=True)}
    deltas = {key for key in curves if key[0].startswith('delta_')}
    if not deltas:
        return [], ''
    if (not owner.get('octap_previs_shot_id') or owner.parent or owner.constraints or
        owner.animation_data.drivers or any(not t.mute for t in owner.animation_data.nla_tracks) or
        len(candidate.layers) != 1 or len(candidate.layers[0].strips) != 1):
        return [], '外部约束、层或用户相机'
    bag = candidate.layers[0].strips[0].channelbag(slot)
    if not bag or owner.rotation_mode != 'QUATERNION':
        return [], '相机旋转模式或曲线槽未获验证'
    if any(path not in {'delta_location', 'delta_rotation_quaternion'} for path, _ in deltas):
        return [], '含其他附加变换'
    targets = [('location', axis) for p, axis in sorted(deltas) if p == 'delta_location']
    rotation = any(p == 'delta_rotation_quaternion' for p, _ in deltas)
    if rotation:
        targets.extend(('rotation_quaternion', axis) for axis in range(4))
    if any(key not in curves for key in targets):
        return [], '主层缺少必要通道'
    inputs = [curves[key] for key in (*targets, *deltas)]
    if any(c.lock or c.mute or c.modifiers or c.sampled_points or c.extrapolation != 'CONSTANT'
           or not c.keyframe_points or any(k.interpolation != 'LINEAR' for k in list(c.keyframe_points)[:-1])
           for c in inputs):
        return [], '受保护曲线或非线性插值'
    times = np.unique([float(k.co.x) for c in inputs for k in c.keyframe_points])
    # Linear-channel products in quaternion composition are checked at half exposures too.
    if rotation:
        times = np.unique(np.r_[times, (times[:-1] + times[1:]) * .5])
    pinned = {float(m.frame) for m in (*scene.timeline_markers, *candidate.pose_markers)}
    tags = {}
    for c in inputs:
        for key in c.keyframe_points:
            if key.type not in {'KEYFRAME', 'GENERATED'}:
                tags.setdefault((c.data_path.removeprefix('delta_'), c.array_index), {})[float(key.co.x)] = key.type
                pinned.add(float(key.co.x))

    def channel(path, axis):
        c = curves.get((path, axis))
        if c is None:
            return np.full(len(times), getattr(owner, path)[axis])
        return np.array([c.evaluate(float(t)) for t in times])

    values = {key: channel(*key) + channel('delta_location', key[1])
              for key in targets if key[0] == 'location'}
    if rotation:
        raw = np.transpose([channel('rotation_quaternion', i) for i in range(4)])
        extra = np.transpose([channel('delta_rotation_quaternion', i) for i in range(4)])
        if np.any(np.linalg.norm(raw,axis=1) < 1.e-5) or np.any(np.linalg.norm(extra,axis=1) < 1.e-5):
            return [], '含退化的四元数'
        joined = []
        for q, d in zip(raw, extra):
            combined = Quaternion(d).normalized() @ Quaternion(q).normalized()
            if joined and combined.dot(joined[-1]) < 0:
                combined.negate()
            joined.append(combined)
        for i, v in enumerate(np.asarray(joined).T):
            values['rotation_quaternion', i] = v
    for key, v in values.items():
        c = curves[key]
        holds = np.isclose(np.diff(v), 0., atol=1.e-8, rtol=0.)
        edges = times[1:-1][holds[:-1] != holds[1:]]
        keep = indices(times, v, .00045 if key[0] == 'location' else .00019, pinned.union(edges))
        c.keyframe_points.clear()
        c.keyframe_points.add(len(keep))
        c.keyframe_points.foreach_set('co',np.c_[times[keep], v[keep]].ravel())
        for k, j in zip(c.keyframe_points, keep):
            k.interpolation = 'LINEAR'
            k.type = tags.get(key, {}).get(times[j], 'KEYFRAME')
        c.update()
    reset = set(deltas)
    if rotation:
        reset.update(('delta_rotation_quaternion', axis) for axis in range(4))
    # Locked static axes of the source and unanimated additive offsets survive raw/edit switches.
    rows = [[path, axis, float(getattr(owner, path)[axis]),
             1. if path == 'delta_rotation_quaternion' and axis == 0 else 0.]
            for path, axis in sorted(reset)]
    for key in deltas:
        bag.fcurves.remove(curves[key])
    _set_delta(owner, rows, 1)
    return rows, ''


def _camera_copy(scene,owner):
    ad=owner.animation_data
    src=ad.action
    slot=ad.action_slot.identifier if ad.action_slot else ''
    candidate=src.copy()
    candidate.name=src.name+' · 可编辑'
    rows=[]
    from .previs_keyframe_reduce import indices
    try:
        _assign(owner,candidate,slot)
        rows,reason=_camera_delta(scene,owner,candidate,ad.action_slot)
        if reason:owner[OLD_LAYERS]=reason
        merged={(path.removeprefix('delta_'),axis) for path,axis,raw,edit in rows}
        removed=0
        for curve in action_curves(candidate,ad.action_slot,require_slot=True):
            if (curve.data_path,curve.array_index) in merged:continue
            tolerance={'location':.0005,'rotation_quaternion':.00025,'rotation_euler':.0005,'lens':.02}.get(curve.data_path)
            keys=list(curve.keyframe_points)
            if not tolerance or len(keys)<3 or curve.lock or curve.mute or curve.modifiers:continue
            if any(k.interpolation!='LINEAR' for k in keys[:-1]):continue
            times=np.array([k.co.x for k in keys])
            values=np.array([k.co.y for k in keys])
            keep={0,len(keys)-1}
            keep.update(i for i,k in enumerate(keys) if k.type not in {'GENERATED','KEYFRAME'})
            markers={m.frame for m in scene.timeline_markers}
            keep.update(i for i,t in enumerate(times) if t in markers)
            still=np.isclose(np.diff(values),0,rtol=0,atol=1.e-8)
            keep.update(int(i+1) for i in np.flatnonzero(still[:-1]!=still[1:]))
            keep=set(indices(times,values,tolerance,times[list(keep)]))
            for i in reversed(range(len(keys))):
                if i not in keep:
                    curve.keyframe_points.remove(curve.keyframe_points[i],fast=True)
                    removed+=1
            curve.update()
        if not removed and not rows:
            _assign(owner,src,slot)
            bpy.data.actions.remove(candidate)
            return False
        owner[RAW]=src;owner[EDIT]=candidate;owner['octap_sparse_slot']=slot
        if rows:owner[DELTA]=json.dumps(rows)
        return True
    except Exception:
        if rows:_set_delta(owner,rows,0)
        _assign(owner,src,slot)
        bpy.data.actions.remove(candidate)
        raise


def _scene_members(scene):
    rigs=[o for o in scene.objects if o.type=='ARMATURE' and 'octap_previs_actor' in o]
    cameras={m.camera for m in scene.timeline_markers if m.camera and m.camera.get('octap_previs_shot_id')}
    if scene.camera and scene.camera.get('octap_previs_shot_id'):cameras.add(scene.camera)
    cameras={c for c in cameras if not c.library and len(c.users_scene)==1}
    owners=[o for o in rigs if not o.library and len(o.users_scene)==1]+list(cameras)
    owners.extend(data for data in {c.data for c in cameras} if not data.library and data.users==1)
    return [o for o in owners if o.animation_data and o.animation_data.action]


def state(scene):
    """Read current actions, including changes made outside the panel."""
    raw=editable=other=unpaired=0
    for owner in _scene_members(scene):
        action=owner.animation_data.action
        if not owner.get(RAW) or not owner.get(EDIT):
            unpaired+=1
        elif action==owner[EDIT]:
            editable+=1
        elif action==owner[RAW]:
            raw+=1
        else:
            other+=1
    if other or (raw and editable):
        mode='MIXED'
    else:
        mode='EDITABLE' if editable else 'RAW'
    return dict(mode=mode,editable=editable,raw=raw,unpaired=unpaired,other_actions=other)


def _camera_steps(scene):
    positions=[];rotations=[];lenses=[];names=[]
    for half in range(2*scene.frame_start,2*scene.frame_end+1):
        if half%32==0:yield f"摄影机  {half//2}/{scene.frame_end}"
        scene.frame_set(half//2,subframe=(half%2)*.5)
        cam=scene.camera
        if cam:
            names.append(cam.name)
            positions.append(tuple(cam.matrix_world.translation))
            rotations.append(tuple(cam.matrix_world.to_quaternion()))
            lenses.append(cam.data.lens)
    return names,np.array(positions),np.array(rotations),np.array(lenses)


def change_scene(context,editable,spacing=None):
    from .previs_keyframe_reduce import _finish
    return _finish(_change_steps(context,editable,spacing))


def _change_steps(context,editable,spacing=None):
    from .previs_project import is_project,load
    scene=context.scene
    if spacing is None:spacing=scene.octap_motion_shots.keyframe_spacing
    if type(spacing)!=int or not 0<=spacing<=30:raise ValueError('目标间隔须为 0 至 30 帧')
    if not is_project(scene):raise ValueError('请先打开镜头预演')
    scene_keys='octap_sparse_scene'
    original={}
    prior_reviews={}
    replaced={}
    created=[]
    changes={}
    reports=[]
    protected=[]
    from .blockout_scene import source
    from .storage import read_json
    from pathlib import Path
    manifest=source(scene)
    data=read_json(Path(manifest),{}) if manifest else {}
    embedded_only=not isinstance(data,dict) or not data.get('shots')
    if embedded_only:data=load(scene) or {}
    frame,sub=scene.frame_current,scene.frame_subframe
    members=_scene_members(scene)
    new_cameras=editable and any(o.get(EDIT) is None and
                    (isinstance(o,bpy.types.Camera) or getattr(o,'type',None)=='CAMERA') for o in members)
    from .previs_keyframe_reduce import GENERATED_ACTION,action_signature
    try:
        truth=(yield from _camera_steps(scene)) if new_cameras else None
        for owner in members:
            if owner.get('octap_manual_actor_join'):
                protected.append(dict(owner=owner.name,status='preserved',reason='manual_actor_join'))
                continue
            animation=owner.animation_data
            before=animation.action
            ident=animation.action_slot.identifier if animation.action_slot else ''
            original[owner]=(before,ident)
            if getattr(owner,'type',None)=='ARMATURE':
                prior_reviews[owner]=owner.get('octap_keyframe_review')
            refit=False
            if before.get('octap_curve_version') and before.get('octap_local_edits') and editable:
                # The local editor has already verified this interval. A global
                # refit from RAW would erase its timing or a later manual change.
                protected.append(dict(owner=owner.name,status='preserved',reason='approved_local_edit'))
                continue
            if owner.get(EDIT):
                if before not in (owner[RAW],owner[EDIT]):
                    if not (editable and getattr(owner,'type',None)=='ARMATURE' and before.get('octap_agent_source_action')):
                        continue
                    refit=True
                elif (editable and getattr(owner,'type',None)=='ARMATURE'
                      and spacing!=owner.get('octap_sparse_spacing',0)):
                    _assign(owner,owner[EDIT],ident)
                    if (owner[EDIT].get('octap_local_edits')
                            or action_signature(owner)!=owner[EDIT].get('octap_sparse_signature')):
                        _assign(owner,before,ident)
                        protected.append(dict(owner=owner.name,status='preserved',reason='editable_copy_changed_or_unverified'))
                        continue
                    _assign(owner,owner[RAW],ident)
                    refit=True
                else:
                    _assign(owner,owner[EDIT] if editable else owner[RAW],owner['octap_sparse_slot'])
                    continue
                replaced[owner]={k:owner.get(k) for k in (RAW,EDIT,'octap_sparse_slot','octap_sparse_result',
                                                          'octap_keyframe_review','octap_sparse_spacing')}
            if not editable or owner.library:continue
            if (not refit and owner.get(GENERATED_ACTION) and owner[GENERATED_ACTION]!=action_signature(owner)
                    and not before.get('octap_agent_source_action')):
                protected.append(dict(owner=owner.name,status='preserved',reason='edited_since_generation'))
                continue
            initial=_counts(owner)
            if getattr(owner,'type',None)=='ARMATURE':
                from .previs_keyframe_reduce import from_project_steps
                report=yield from from_project_steps(scene,owner,data,spacing=spacing,refit=refit,embedded_only=embedded_only)
                reports.append(dict(rig=owner.name,shot=str(owner.get('octap_previs_shot_id','')),
                                    actor=str(owner.get('octap_previs_actor','')),**report))
                if report['status']!='reduced':
                    _assign(owner,before,ident)
                    continue
                owner['octap_sparse_spacing']=spacing
                owner[EDIT]['octap_sparse_signature']=action_signature(owner)
            elif not _camera_copy(scene,owner):
                continue
            created.append(owner)
            changes[owner]=(initial,_counts(owner))
        if truth and truth[0]:
            actual=yield from _camera_steps(scene)
            if actual[0]!=truth[0]:raise ValueError('精简时镜头切换发生了变化')
            shift=np.linalg.norm(actual[1]-truth[1],axis=1)
            a=actual[2]/np.linalg.norm(actual[2],axis=1,keepdims=True)
            b=truth[2]/np.linalg.norm(truth[2],axis=1,keepdims=True)
            angle=np.degrees(2*np.arccos(np.clip(np.abs((a*b).sum(axis=1)),0,1)))
            lens=np.abs(actual[3]-truth[3])
            # Validate each new counterpart. Other previously edited variants may
            # intentionally differ from raw, including lens edits on a shared shot.
            errors=[0.,0.,0.]
            for name in set(truth[0]):
                cam=scene.objects.get(name)
                at=np.asarray(truth[0])==name
                for owner,errs,limits,columns in (
                        (cam,(shift[at],angle[at]),(.002,.15),(0,1)),
                        (cam.data,(lens[at],),(.021,),(2,))):
                    if owner not in changes:continue
                    peaks=[float(v.max()) for v in errs]
                    if any(v>limit for v,limit in zip(peaks,limits)):
                        candidate=owner[EDIT]
                        _assign(owner,*original[owner])
                        for prop in (EDIT,RAW,DELTA,'octap_sparse_slot'):
                            if prop in owner:del owner[prop]
                        bpy.data.actions.remove(candidate)
                        created.remove(owner);del changes[owner]
                        owner[OLD_LAYERS]='实际机位超出误差，保留原动作'
                    else:
                        for i,v in zip(columns,peaks):errors[i]=max(errors[i],v)
            scene['octap_sparse_camera_error']=errors
        if reports or protected:
            try:
                previous=json.loads(scene.get('octap_keyframe_review','{}')).get('actors',[])
            except (ValueError,TypeError,AttributeError):
                previous=[]
            by_rig={r['rig']:r for r in previous if isinstance(r,dict) and 'rig' in r}
            by_rig.update({r['rig']:r for r in reports})
            scene['octap_keyframe_review']=json.dumps(dict(schema=1,automatic=False,actors=list(by_rig.values()),protected=protected))
        if not any(o.get(EDIT) for o in original):
            if protected:
                raise ValueError('已保留用户改过的原始关键帧')
            raise ValueError('当前预演没有可精简的逐帧动作')
        scene[scene_keys]=editable
        switched=sum(owner.animation_data.action!=before for owner,(before,ident) in original.items())
        unchanged=sum(r['status']!='reduced' for r in reports)+len(protected)
        if changes:
            old=sum(counts[0][0] for counts in changes.values())
            new=sum(counts[1][0] for counts in changes.values())
            actors=[o for o in changes if getattr(o,'type',None)=='ARMATURE']
            scene['octap_sparse_actor_count']=len(actors)
            if actors:
                message=f'{len(actors)} 位人物，动作键点 {sum(changes[o][0][0] for o in actors):,} → {sum(changes[o][1][0] for o in actors):,}'
            else:
                message=f'相机关键点 {old:,} → {new:,}'
            if unchanged:message+=f'，{unchanged} 项保留原动作'
        elif switched:
            message=f'已切换 {switched} 项到'+('精简副本' if editable else '原始逐帧')
        elif unchanged:
            message=f'此次没有进一步精简，{unchanged} 项保留当前动作'
        else:
            message='当前已是精简副本' if editable else '当前已是原始逐帧'
        scene['octap_sparse_feedback']=message
    except (Exception,GeneratorExit):
        for owner,(action,ident) in original.items():_assign(owner,action,ident)
        for owner,review in prior_reviews.items():
            if review is not None:owner['octap_keyframe_review']=review
            elif 'octap_keyframe_review' in owner:del owner['octap_keyframe_review']
        for owner in created:
            candidate=owner[EDIT]
            for name in (EDIT,RAW,DELTA,OLD_LAYERS,'octap_sparse_slot','octap_sparse_result','octap_sparse_spacing'):
                if name in owner:del owner[name]
            if owner in replaced:
                for key,value in replaced[owner].items():
                    if value is not None:owner[key]=value
            bpy.data.actions.remove(candidate)
        raise
    finally:
        scene.frame_set(frame,subframe=sub)
    return list(changes.values())


def reduce(context,rig,*,whole_scene=False):
    ad=rig.animation_data
    if not ad or not ad.action:raise ValueError('请选择有动作的角色')
    src=ad.action
    if rig.get(EDIT) is not None:
        if src not in (rig.get(RAW),rig.get(EDIT)):raise ValueError('该角色已切换到其他动作')
        _assign(rig,rig[EDIT],rig['octap_sparse_slot']);return
    slot=ad.action_slot;ident=slot.identifier if slot else ''
    scene=context.scene
    first,last=scene.frame_preview_start,scene.frame_preview_end
    if whole_scene or not scene.use_preview_range:first,last=scene.frame_start,scene.frame_end
    specs={}
    pinned=set()
    manual={}
    bones=set()
    for c in action_curves(src,slot,require_slot=True):
        if c.lock or c.mute or c.modifiers or not c.data_path.startswith('pose.bones['):continue
        if c.data_path.rsplit('.',1)[-1] not in {'location','rotation_quaternion','rotation_euler','scale'}:continue
        keys=[k for k in c.keyframe_points if first<=k.co.x<=last]
        if len(keys)<3 or any(k.interpolation!='LINEAR' for k in keys[:-1]):continue
        ts=np.array([k.co.x for k in keys]);ys=np.array([k.co.y for k in keys])
        specs[c.data_path,c.array_index]=(ts,ys)
        pinned.update((float(ts[0]),float(ts[-1])))
        manual[c.data_path,c.array_index]={float(k.co.x):k.type for k in keys if k.type not in {'KEYFRAME','GENERATED'}}
        pinned.update(manual[c.data_path,c.array_index])
        bones.add(rig.path_resolve(c.data_path.rsplit('.',1)[0]).name)
    if not specs:raise ValueError('所选范围没有可精简的逐帧动作')
    all_t=np.unique(np.concatenate([v[0] for v in specs.values()]))
    if len(all_t)>4500:raise ValueError('请用时间轴预览范围选择动作片段')
    # Shot cuts, marked contacts and manual event keys remain editable.
    pinned.update(float(m.frame) for m in [*src.pose_markers,*scene.timeline_markers] if all_t[0]<=m.frame<=all_t[-1])
    keeps=set(pinned);bones=sorted({b.name for b in rig.pose.bones if b.bone.use_deform}|bones)
    if not bones:raise ValueError('角色没有可测量的骨骼')
    check_t=np.unique(np.r_[all_t,(all_t[:-1]+all_t[1:])*.5])
    frame,sub=scene.frame_current,scene.frame_subframe
    candidate=None
    try:
        truth_pos,truth_rot=_poses(scene,rig,check_t,bones)
        # Preserve the entry and exit of sustained foot/hand contacts. Ignore
        # high-frequency jitter and treat each effector independently.
        samples=truth_pos[np.searchsorted(check_t,all_t)]
        dt=np.maximum(1.e-5,np.diff(all_t))
        for j,name in enumerate(bones):
            limb=name.lower()
            if len(all_t)<5 or not any(k in limb for k in ('hand','wrist','foot','ankle')):continue
            points=samples[:,j]
            speed=np.linalg.norm(np.diff(points,axis=0),axis=1)/dt
            contact=speed<.004
            if 'foot' in limb or 'ankle' in limb:
                contact &= points[1:,2]<np.percentile(points[:,2],25)+.04
            edges=np.flatnonzero(np.diff(np.r_[False,contact,False]))
            for start,end in edges.reshape(-1,2):
                if end-start>=2:keeps.update((float(all_t[start]),float(all_t[end])))
        candidate=src.copy();candidate.name=src.name+' · 可编辑'
        _assign(rig,candidate,ident)
        channels={(c.data_path,c.array_index):c for c in action_curves(candidate,ad.action_slot)}
        existing=sum(len(v[0]) for v in specs.values())
        # Subdivide failing intervals using the worst sampled body-space error.
        for step in range(21):
            keep=np.array(sorted(keeps))
            written=0
            for key,(ts,ys) in specs.items():
                c=channels[key]
                for i in reversed(range(len(c.keyframe_points))):
                    k=c.keyframe_points[i]
                    if ts[0]<=k.co.x<=ts[-1]:c.keyframe_points.remove(k,fast=True)
                subset=keep[(keep>=ts[0]) & (keep<=ts[-1])]
                # A constant channel only needs its own endpoints.
                if np.ptp(ys)<1.e-8:subset=sorted({ts[0],ts[-1],*manual[key]})
                for t,y in zip(subset,np.interp(subset,ts,ys)):
                    k=c.keyframe_points.insert(float(t),float(y),options={'FAST'})
                    k.interpolation='LINEAR'
                    if t in manual[key]:k.type=manual[key][t]
                c.update();written+=len(subset)
            pos,rot=_poses(scene,rig,check_t,bones)
            dx=np.linalg.norm(pos-truth_pos,axis=2)
            dot=np.clip(abs(np.sum(rot*truth_rot,axis=2)),0,1)
            degrees=np.rad2deg(2*np.arccos(dot))
            limits=np.array([.005 if any(s in b.lower() for s in ('foot','ankle','toe','shin')) else .010 for b in bones])
            error=np.maximum((dx/limits).max(1),degrees.max(1)/2.)
            if error.max()<=1.001:break
            count=len(keeps)
            for left,right in zip(keep[:-1],keep[1:]):
                interval=np.flatnonzero((check_t>left)&(check_t<right)&(error>1))
                available=all_t[(all_t>left)&(all_t<right)]
                if len(interval) and len(available):
                    worst=check_t[interval[error[interval].argmax()]]
                    keeps.add(float(available[np.abs(available-worst).argmin()]))
            if len(keeps)==count:raise ValueError('实际插值超出误差，请缩短所选动作范围')
        else:raise ValueError('未能满足精简误差')
        if written>=existing:raise ValueError('该动作在误差要求内无法进一步精简')
        rig[RAW]=src;rig[EDIT]=candidate;rig['octap_sparse_slot']=ident
        rig['octap_sparse_result']=[existing,written,float(dx.max()),float(degrees.max())]
    except Exception:
        _assign(rig,src,ident)
        if candidate:bpy.data.actions.remove(candidate)
        raise
    finally:scene.frame_set(frame,subframe=sub)


class OM_OT_SparseAction(bpy.types.Operator):
    bl_idname='octap_motion.sparse_action'
    bl_label='精简关键帧'
    bl_options={'REGISTER','UNDO','BLOCKING'}
    action:EnumProperty(items=[('EDIT','可编辑副本',''),('RAW','原始逐帧',''),
                               ('SCENE_EDIT','精简整段人物和镜头',''),('SCENE_RAW','切回整段原始帧','')])
    @classmethod
    def description(cls,context,properties):
        if properties.action.startswith('SCENE_'):
            return '切换全部预演人物和摄影机的关键帧副本，保留原始动作和镜头切点'
        if properties.action=='RAW':
            return '使用生成时保存的完整动作；对精简副本的修改会保留'
        return '首次为所选角色创建精简动作副本，保留动作起止和关键变化；再次点击切回此副本'
    def invoke(self,context,event):
        if self.action!='SCENE_EDIT' or bpy.app.background:
            return self.execute(context)
        if context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        self._steps=_change_steps(context,True)
        self._timer=context.window_manager.event_timer_add(.015,window=context.window)
        self._previous_feedback=context.scene.get('octap_sparse_feedback','')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _finish_modal(self,context):
        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)
        if context.area:context.area.tag_redraw()

    def cancel(self,context):
        if getattr(self,'_steps',None) is not None:
            self._steps.close()
            self._steps=None
            context.scene['octap_sparse_feedback']=self._previous_feedback
            self._finish_modal(context)

    def modal(self,context,event):
        if event.type=='ESC' and event.value=='PRESS':
            self.cancel(context)
            self.report({'INFO'},'精简已取消')
            return {'CANCELLED'}
        if event.type!='TIMER':return {'RUNNING_MODAL'}
        import time
        deadline=time.monotonic()+.025
        try:
            while True:
                text=next(self._steps)
                if time.monotonic()>=deadline:break
        except StopIteration:
            self._steps=None
            self._finish_modal(context)
            self._show_actor(context)
            self.report({'INFO'},context.scene['octap_sparse_feedback'])
            return {'FINISHED'}
        except Exception as error:
            self.cancel(context)
            context.scene['octap_sparse_feedback']=str(error)
            self.report({'ERROR'},str(error))
            return {'CANCELLED'}
        context.workspace.status_text_set(f'正在精简 · {text}　Esc 取消')
        return {'RUNNING_MODAL'}

    def _show_actor(self,context):
        from .previs_person import character
        if context.mode!='OBJECT' or character(context.active_object):return
        for obj in _scene_members(context.scene):
            if (getattr(obj,'type',None)=='ARMATURE' and obj.get(EDIT) and
                    obj.animation_data.action==obj[EDIT] and obj.visible_get()):
                obj.select_set(True)
                context.view_layer.objects.active=obj
                break

    def execute(self,context):
        if self.action.startswith('SCENE_'):
            try:
                change_scene(context,self.action=='SCENE_EDIT')
                self.report({'INFO'},context.scene['octap_sparse_feedback'])
            except (ValueError,RuntimeError) as error:
                context.scene['octap_sparse_feedback']=str(error)
                self.report({'WARNING'},str(error));return {'CANCELLED'}
            return {'FINISHED'}
        rig=character(context.active_object)
        if not rig:return {'CANCELLED'}
        try:
            if self.action=='EDIT':reduce(context,rig)
            elif rig.get(RAW):
                if not rig.animation_data or rig.animation_data.action not in (rig[RAW],rig.get(EDIT)):
                    raise ValueError('该角色已切换到其他动作')
                _assign(rig,rig[RAW],rig['octap_sparse_slot'])
            else:raise ValueError('当前已是原始动作')
        except (ValueError,RuntimeError) as error:
            self.report({'WARNING'},str(error));return {'CANCELLED'}
        return {'FINISHED'}
