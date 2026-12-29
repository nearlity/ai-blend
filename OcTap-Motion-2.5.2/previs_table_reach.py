"""Shoulder clearance while reaching over a measured table, with the stock block rig."""
import numpy as np

from . import previs_table_diner as diner


def _clear(parts, p, r, side, joint, offset, angle):
    from . import previs_writing_sleeves as ws
    index = 16+side+2*joint
    name = ('left_', 'right_')[side] + ('upper_arm','forearm')[joint]
    for i,(trunk,limbs) in enumerate(parts):
        vertices,faces = limbs[name]
        axes = r[i,index]
        local = (vertices-p[i,index])@axes
        radius = np.linalg.norm(local[:,[0,2]],axis=1).max()
        state = p[i,index]+offset[i],axes,local,faces,radius
        tree,points = ws._turned(state,angle)
        if joint == 0:
            if not ws._socket_clear(tree,points,state,trunk):
                return False
        elif tree.overlap(trunk):
            return False
    return True


def _roll(axes, degrees):
    c,s = np.cos(np.radians(degrees)),np.sin(np.radians(degrees))
    matrix = np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    return axes@matrix@axes.transpose(0,2,1)


def _solution(parts,p,r,side,forward):
    """Find one continuous correction. Preserve cuff heights and elbow bends.

    The reference sleeve has a square section, so an axial turn can be enough.
    A disconnected shoulder or an elbow bending backwards is never valid.
    """
    from .previs_finish_hinges import readings
    sign = 2*side-1
    points = p[:,[16+side,18+side,20+side]]
    for degrees in range(0,19,2):
        turn = diner._around_z(np.full(len(p),np.radians(sign*degrees)))
        delta = np.einsum('tij,tj->ti', turn-np.eye(3),p[:,16+side]-p[:,13+side])
        result = {13+side:turn}
        for joint in (0,1):
            index = 16+side+joint*2
            for angle in (0,10,-10,20,-20,30,-30):
                if not _clear(parts,p,r,side,joint,delta,angle*sign):
                    continue
                rotation = _roll(r[:,index],angle*sign)
                if not joint and readings(points,rotation@r[:,index]@forward,1.)[1].any():
                    continue
                result[index] = rotation
                break
            else:
                break
        if len(result)==3:
            return result


def _plan(scene, rig, mesh, frames, before, fps):
    import bpy
    from . import previs_writing_sleeves as ws
    p,r,_,_,contacts = before
    if any('cross' in c or 'external' in c for c in contacts):
        return
    if sum(bool(c) for c in contacts)<max(3,.1*fps):
        return
    parts, cache = [],{}
    for frame in frames:
        scene.frame_set(int(frame))
        limbs = ws._surface(mesh,bpy.context.evaluated_depsgraph_get(),cache)
        if not limbs or not {'body','left_upper_arm','right_upper_arm',
                             'left_forearm','right_forearm'}.issubset(limbs):
            return
        parts.append((ws._block(*limbs['body']),limbs))
    result = {k:np.tile(np.eye(3),(len(p),1,1)) for k in (13,14,16,17,18,19)}
    from .previs_finish_hinges import _rest_direction
    mapping = {n:n for n in ('left_thigh','right_thigh')}
    for j,side in enumerate(('left','right')):
        if not any(side in c for c in contacts):
            continue
        forward = _rest_direction(rig,rig.pose.bones[side+'_upper_arm'],mapping)
        plan = _solution(parts,p,r,j,np.asarray(forward))
        if plan is None:
            return
        result.update(plan)
    return result


def _check(before, after, source, frames, size, fps):
    from . import previs_assembly_motion as motion
    from .previs_finish_collision import _projection_passes
    p,r,view,_,hits = before
    q,t,_,_,remaining = after
    if (any(remaining) or np.max(abs(q[:,:16]-p[:,:16]))>1.e-5 or
            np.max(abs(t[:,20:22]-r[:,20:22]))>1.e-5 or
            np.max(abs(q[:,16:22,2]-p[:,16:22,2]))>1.e-5
            or np.max(abs(np.diff(q[:,[16,18,20,17,19,21]]-p[:,[16,18,20,17,19,21]],axis=1)[:,[0,1,3,4]]))>1.e-5):
        return
    indices = [13,14,16,17,18,19]
    rapid = motion.source_rapid(frames,source,size,fps)[:,indices]
    shake = lambda m: motion.jitter(m[:,indices],p[:,0],frames,rapid)[0]
    if np.any(shake(t)>shake(r)+1.e-5):
        return
    old,new = [diner._project(x[:,16:22],view,size) for x in (p,q)]
    xy = source[:,5:11,:2]
    valid = (source[:,5:11,2]>.65)&((xy>=0)&(xy<size)).all(axis=2)
    if (not valid.any() or np.linalg.norm(new-old,axis=2).max()>.065*min(size)
            or not np.isfinite(new).all()):
        return
    maps = [{(0,int(frames[i]),k):float(row[i,k]) for i,k in zip(*valid.nonzero())}
            for row in (np.linalg.norm(x-xy,axis=2) for x in (old,new))]
    if _projection_passes(*maps,size[1],fps):
        return dict(cleared=sum(bool(h) for h in hits),
                    median_error_px=[float(np.median(list(x.values()))) for x in maps])


def refine(scene,shot,camera,rig,cue,frames,size):
    import bpy
    from .base_bodies import NAMES
    from . import previs_finish_collision as col, previs_finish_ground as ground
    from .previs_source_joints import observations

    context = bpy.context
    fps = scene.render.fps/scene.render.fps_base
    if (scene!=context.scene or not 12<=fps<=120 or not fps*.5<=len(frames)<=900
            or len(frames)!=shot['end']-shot['first'] or not col._editable(rig)
            or rig.get('octap_block_preset')!='REFERENCE' or rig.mode!='OBJECT'
            or rig.data.library or rig.get('octap_previs_character_family')!='BLOCK'):
        return
    actor = shot['actors'][cue['segment']]
    bones = [rig.pose.bones.get(n) for n in NAMES]
    meshes = [m for m in rig.children_recursive if m.type=='MESH' and m.find_armature()==rig]
    if (len(meshes)!=1 or any(actor.get(k) for k in ('hand_supports','support','presence','raw_segments'))
            or any(not b or b.rotation_mode!='QUATERNION' or b.constraints for b in bones)):
        return
    frames = np.asarray(frames)
    source = observations(shot,actor,size,fps)
    if source.shape!=(len(frames),17,3) or not np.isfinite(source).all():
        return
    saved = scene.frame_current, scene.frame_subframe
    capture = lambda: diner._sample(context,rig,bones,frames,camera,size,meshes[0])
    try:
        before = capture()
        if before is None:
            return
        correction = _plan(scene,rig,meshes[0],frames,before,fps)
        if correction is None:
            return
        with ground._GroundActionTrials(scene,rig,rig.pose.bones) as trial:
            candidate = trial.copy(trial.original)
            trial.bind(candidate)
            diner._write(scene,rig,bones,frames,correction)
            after = capture()
            if after is not None:
                report = _check(before,after,source,frames,size,fps)
                if report:
                    trial.commit(candidate)
                    return report
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
