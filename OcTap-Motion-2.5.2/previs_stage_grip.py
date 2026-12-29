"""A partial wrist resting on a supported near rail, distinct from a portable item."""
import numpy as np


def evidence(row,lines,first,end,w,h,fps):
    if row['role']!='occluder' or row['leg']>.13 or row['box'][1]>.1*h:
        return None
    other=row['box'][0]>.13*w
    observed=[]
    for group in lines:
        for x,y,u,v in group['edges']:
            if u-x>.12 and .015<min(y,v) and max(y,v)<.26 and abs(y-v)<.065 and (
                    u<.45 if other else x>.55):
                observed.append((group['frame'],u if other else x,v if other else y))
    if len({t for t,x,y in observed})<3:
        return None
    bearing=float(np.median([v for t,x,v in observed]))
    side='right' if other else 'left'
    pose=row['joints'][:,10 if other else 9]
    wrist=[]
    for i,(x,y,certainty) in enumerate(pose):
        if (certainty>.47 and .06<x/w<.94 and .022<y/h<.24 and abs(y/h-bearing)<.105
                and any(abs(t-i-first)<=.46*fps and abs(x/w-u)<.23 for t,u,v in observed)):
            wrist.append([int(i+first),float(x/w),float(y/h)])
    if len(wrist)<max(5,.25*fps):
        return None
    parts=np.split(np.array(wrist),np.where(np.diff(np.array(wrist)[:,0])>fps*.43)[0]+1)
    best=max(parts,key=len)
    if len(best)<max(5,.25*fps) or np.ptp(best[:,1])>.24:
        return None
    low=max(first,int(best[0,0]) - round(fps*.19))
    high=min(end,int(best[-1,0])+round(.22*fps))
    spans=[t for t,x,y in observed if abs(y-bearing)<.105 and abs(x-np.median(best[:,1]))<.25]
    if any(high<t<=high+fps*.55 for t in spans):
        high=min(end,max(spans)+round(.19*fps))
    if any(low-fps*.4<=t<low for t in spans):
        low=max(first,min(spans))
    return dict(side=side,first=int(low),last=int(high),x=round(float(np.median(best[:,1])),4),
                y=round(bearing,4),wrist_frames=best[:,0].astype(int).tolist(),edges=sorted(set(spans)))


def available(ev, segment, held, fps):
    """A wrist cannot hold both the fixed edge and a transferred item."""
    if not ev:
        return None
    windows = [(ev['first'], ev['last'])]
    blend = max(2, round(.20*fps))
    for obj in held:
        if obj.get('segment') != segment or ev['side'] not in obj.get('hands', ()):
            continue
        a, b = obj['first']-blend, obj['last']+blend
        windows = [(l, h) for low, high in windows
                   for l, h in ((low, min(a, high)), (max(b, low), high)) if l <= h]
    def witnesses(pair):
        return sum(pair[0] <= f <= pair[1] for f in ev['wrist_frames'])
    if not windows:
        return None
    best = max(windows, key=witnesses)
    if witnesses(best) < max(5, .25*fps) or best[1]-best[0] < .24*fps:
        return None
    return dict(ev, first=best[0], last=best[1])


def _fk(scene,rig,side,point,low,high,start,end,fps):
    from mathutils import Vector
    from .previs_stage_scene import _curves
    from .previs_prop_fit import sparse
    names=[side+'_'+suffix for suffix in ('upper_arm','forearm','hand')]
    upper,fore,hand=[rig.pose.bones[name] for name in names]
    samples={}
    blend=max(2,round(.18*fps))
    lo,hi=max(start,low-blend),min(end,high+blend)
    for f in range(lo,hi+1):
        scene.frame_set(f)
        inv=rig.matrix_world.inverted()
        root=upper.head.copy()
        wrist=inv@point
        delta=wrist-root
        gap=min(upper.length+fore.length-.012,max(.09,delta.length))
        direction=delta.normalized()
        elbow_side=Vector((.08 if side=='right' else -.08,-.28,-.11))
        pole=(elbow_side-direction*elbow_side.dot(direction)).normalized()
        along=(upper.length**2-fore.length**2+gap*gap)/(2.*gap)
        hinge=root+direction*along+pole*max(0.,upper.length**2-along*along)**.5
        rest=upper.parent.matrix
        w=min(1.,(f-lo)/blend if low>start else 1.,(hi-f)/blend if high<end else 1.)
        w=w*w*(3.-2.*w)
        for bone,target in ((upper,hinge-root),(fore,root+direction*gap-hinge),(hand,inv.to_3x3()@Vector((-.95 if side=='right' else .95,.03,-.32)))):
            q=(bone.tail-bone.head).rotation_difference(target)
            goal=(q@bone.matrix.to_quaternion()).to_matrix().to_4x4()
            goal.translation=bone.head
            local=bone.bone.convert_local_to_pose(goal,bone.bone.matrix_local,invert=True,
                  parent_matrix=rest,parent_matrix_local=bone.parent.bone.matrix_local)
            value=bone.rotation_quaternion.slerp(local.to_quaternion(),w)
            seq=samples.setdefault(bone.name,[])
            if seq:value.make_compatible(seq[-1])
            seq.append(value)
            rest=goal
    for name,seq in samples.items():
        bone=rig.pose.bones[name]
        for curve in _curves(rig):
            if curve.data_path!=bone.path_from_id('rotation_quaternion'):continue
            for j in reversed(range(len(curve.keyframe_points))):
                k=curve.keyframe_points[j]
                if lo-.01<=k.co.x<=hi+.01:
                    curve.keyframe_points.remove(k,fast=True)
            curve.update()
        for idx in sparse(np.asarray([tuple(q) for q in seq]),.006,(low-lo,high-lo)):
            bone.rotation_quaternion=seq[idx]
            bone.keyframe_insert('rotation_quaternion',frame=int(idx)+lo,group=name)
        for curve in _curves(rig):
            if curve.data_path==bone.path_from_id('rotation_quaternion'):
                for k in curve.keyframe_points:
                    if lo-.01<=k.co.x<=hi+.01:
                        k.interpolation='LINEAR'
                curve.update()


def install(scene,shot,cam,actors,edge_a,edge_b,add):
    from mathutils import Vector
    from .previs_stage_scene import _ray
    for rig,row in actors:
        ev=row.get('rail_grip')
        if not ev:continue
        side=ev['side']
        fps=scene.render.fps/scene.render.fps_base
        ev=available(ev,row['segment'],shot.get('held_props',()),fps)
        if not ev:
            continue
        low,high=ev['first'],ev['last']
        if any(not rig.pose.bones.get(side+'_'+name) or rig.pose.bones[side+'_'+name].rotation_mode!='QUATERNION'
               for name in ('upper_arm','forearm','hand')):
            continue
        up=rig.pose.bones[side+'_upper_arm']
        arm=rig.pose.bones[side+'_forearm']
        reach=.935*(up.length+arm.length)
        shoulders=[]
        targets=[]
        for t in np.unique(np.linspace(low,high,16).astype(int)):
            scene.frame_set(int(t))
            if rig.hide_render:continue
            origin=cam.matrix_world.translation
            ray=_ray(scene,cam,ev['x'],ev['y']+.018)
            shoulder=rig.matrix_world@up.head
            dist=min(edge_a.y-.04,shoulder.y+.135)
            point=origin+ray*((dist-origin.y)/max(.4,ray.y))
            targets.append(tuple(point))
            shoulders.append(tuple(shoulder))
        if len(targets)<4:continue
        target=Vector(np.median(targets,axis=0))
        target.z=min(edge_a.z+1.18,max(edge_a.z+.89,target.z))
        for _ in range(8):
            for xyz in shoulders:
                s=Vector(xyz)
                if (target-s).length>reach:
                    target=s+(target-s).normalized()*reach
        if abs(target.y-edge_a.y)>.84 or target.z<edge_a.z+.82:continue
        _fk(scene,rig,side,target,low,high,shot['first']+1,shot['end'],fps)
        touch=target-Vector((0.,0.,.067))
        for pt in (edge_a,edge_b):
            outer=Vector((pt.x,pt.y,touch.z+.04))
            diag=outer-touch
            obj=add('上沿握绳','rope',.5*(outer+touch),(.033,.033,diag.length),(.73,.62,.43),round_edge=True)
            obj.rotation_mode='QUATERNION'
            obj.rotation_quaternion=diag.to_track_quat('Z','Y')
        rig['octap_rail_contact']=[float(low),float(high),*target]
        return True
    return False
