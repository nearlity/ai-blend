"""Blender-only two-Action trial for an already accepted reference shoulder pass.

No direct file or rig creation. Only invoke from generation, never as a re-edit
of installed or user Actions. A failed trial discards both Action copies.
"""
from pathlib import Path
import numpy as np

from .base_bodies import NAMES
from . import previs_exchange_clearance as exchange, previs_finish_collision as finish
from . import previs_contact_gap as gap, previs_exchange_stance as stance
from .previs_pose_constraints import _save_curve_samples, _restore
from .previs_sole_guard import _local_quaternions, _floor_surface
from .previs_source_joints import observations


def _ready(rig):
    return (finish._editable(rig) and rig.get('octap_block_preset')=='REFERENCE'
            and rig.get('octap_continuity_subject')=='exchange'
            and rig.animation_data and rig.animation_data.action
            and not rig.data.library and not rig.data.animation_data
            and all((b:=rig.pose.bones.get(name)) and b.rotation_mode=='QUATERNION'
                    and not b.constraints for name in NAMES))


def _joints(rigs):
    return np.asarray([[r.matrix_world@r.pose.bones[key].head for key in NAMES]for r in rigs])


def _lead_local(rig,rotations):
    """Convert on the full branching hierarchy, including the non-deforming root parent."""
    from mathutils import Matrix
    world=rig.matrix_world.to_3x3().normalized()
    nodes=[rig.pose.bones[k] for k in NAMES]
    matrices={}
    for k,bone in enumerate(nodes):
        orientation=world.inverted()@Matrix(rotations[k].tolist())@world@bone.matrix.to_3x3()
        matrices[bone]=orientation.to_4x4()
        matrices[bone].translation=bone.matrix.translation
    for k in (0,1,2,12,16,17,18,19):
        bone=nodes[k]
        args={} if bone.parent is None else {
            'parent_matrix':matrices.get(bone.parent,bone.parent.matrix),
            'parent_matrix_local':bone.parent.bone.matrix_local}
        local=bone.bone.convert_local_to_pose(matrices[bone],bone.bone.matrix_local,invert=True,**args)
        q=local.to_quaternion()
        q.make_compatible(bone.rotation_quaternion)
        yield bone.name,q


def _edits(scene,rigs,first,result):
    front,rear=rigs
    bones=[rear.pose.bones[NAMES[k]]for k in (13,16,18)]
    neck=rear.pose.bones[NAMES[12]]
    a,b={},{}
    for i,index in enumerate(result['indices']):
        frame=first+int(index)
        scene.frame_set(frame)
        for name,q in _lead_local(front,result['lead'][i]):
            a.setdefault(name,{})[frame]=None,q
        for bone,q in zip(bones,_local_quaternions(rear,bones,result['turns'][i])):
            b.setdefault(bone.name,{})[frame]=None,q
        q=next(_local_quaternions(rear,[neck],result['head'][i:i+1]))
        b.setdefault(neck.name,{})[frame]=None,q
    return a,b


def _gather(context,members,shot,data,roles,start,first,template):
    scene=context.scene
    camera=members[0][0]
    length=len(template['vertices'])
    frames=range(first+start,shot['end']+1)
    rigs=objects=None
    mesh,joints,projection,cameras,floors=[],[],[],[],[]
    for frame in frames:
        scene.frame_set(frame)
        if scene.camera!=camera:
            return
        live={}
        for cam,r,_,a in members:
            if not r.hide_render and r.visible_get():
                key=str(a['id'])
                if key in live or cam!=camera:
                    return
                live[key]=(r,a)
        if set(live)!=set(roles):
            return
        pair=[live[k][0] for k in roles]
        if rigs is None:
            rigs=pair
            if not all(_ready(r) for r in rigs):
                return
            objects=[]
            for r in rigs:
                bodies=[m for m in r.children_recursive if m.type=='MESH' and m.find_armature()==r]
                if len(bodies)!=1 or len(bodies[0].data.vertices)!=length:
                    return
                objects.append(bodies[0])
        elif rigs!=pair:
            return
        floor=_floor_surface(scene,shot['id'])
        if floor is None:
            return
        floors.append(floor[1])
        graph=context.evaluated_depsgraph_get()
        cameras.append(np.asarray(camera.matrix_world))
        view=np.asarray(camera.calc_matrix_camera(graph,x=data['width'],y=data['height'],
                  scale_x=scene.render.pixel_aspect_x,scale_y=scene.render.pixel_aspect_y)
                  @ camera.matrix_world.inverted())
        projection.append([(view[3]+view[0])*(data['width']/2),(view[3]-view[1])*(data['height']/2),view[3]])
        mesh.append([exchange._read_surface(obj,graph,length) for obj in objects])
        joints.append(_joints(rigs))
    if rigs is None or not mesh:
        return
    return (rigs,objects,[live[k][1]for k in roles],np.asarray(mesh,'f').astype(float),
            np.stack(joints),np.stack(cameras),np.stack(projection),np.array(floors))


def _verify(context,samples,result,first,start,template,cut):
    """Inspect evaluated geometry and the actual floor on every exposure, including repeats."""
    rigs,objects,_,mesh,joints,cameras,projection,floors=samples
    labels=template['weights'].argmax(1)
    fixed=~np.isin(labels,[15,16,18])
    for i,index in enumerate(result['indices']):
        k=index-start
        scene=context.scene
        scene.frame_set(first+int(index))
        graph=context.evaluated_depsgraph_get()
        current=np.stack([exchange._read_surface(obj,graph,len(labels)) for obj in objects])
        j=_joints(rigs)
        if (not np.isfinite(current).all() or np.max(abs(current[0]-result['lead_mesh'][i]))>.00002
                or np.max(abs(current[1,fixed]-mesh[k,1,fixed]))>.00002
                or np.max(abs(j[:,0]-joints[k,:,0]))>.00002
                or np.max(abs(j[0,[20,21]]-joints[k,0,[20,21]]))>.0001
                or np.max(abs(j[0,[7,8]]-joints[k,0,[7,8]]))>.001
                or np.max(abs(np.asarray(scene.camera.matrix_world)-cameras[k]))>.00001):
            return False
        if np.max(abs(stance._pixels(projection[k],j[1,[18,20]])-result['points'][i,:2]))>.05:
            return False
        for key in (4,5):
            old=mesh[k,0,labels==key,2].min()-floors[k]
            new=current[0,labels==key,2].min()-floors[k]
            if new<-.0001 or (old<=.001 and new>.001):
                return False
    return True


def attempt(context,cast,data,cut,before,hold,evidence,*,cancel=lambda: None,preview=False):
    """Run only if 'hold' is the actual successful result for this shot.

    'evidence' is the verified (hands, rim) belonging to the same shot and actor.
    'preview' exercises the entire path and rolls back even on success.
    """
    if (not hold or hold.get('rollback') or hold.get('method')!='tracked_shoulder'
            or hold.get('shot')!=cut or evidence is None or data.get('block_model')!='REFERENCE'):
        return before,None
    scene=context.scene
    origin=(scene.frame_current,scene.frame_subframe)
    saved=[]
    entry=dict(shot=cut,method='measured_partner_hold')
    try:
        members=[row for row in cast if str(row[2]['id'])==cut and
                 (row[3].get('continuity_subject')or{}).get('overlap_pair')]
        if not members:
            return before,None
        shot=members[0][2]
        if any(shot.get(key)for key in ('held_props','contact_groups','grasp_segments')):
            return before,None
        if any(a.get(k)for _,_,_,a in members for k in ('support','hand_supports','manual','seat_event')):
            return before,None
        n=shot['end']-shot['first']
        roles=exchange._roles([a for _,_,_,a in members],n)
        if not roles or roles[1]!=0:
            return before,None
        hands,rim=evidence
        repeats=shot.get('repeated_exposures',())
        if np.shape(hands)!=(n,8) or np.shape(rim)!=(n,):
            return before,None
        seen=np.flatnonzero(hands[:,7]>0)
        if not len(seen) or seen[0]<2 or np.any(roles[2][seen]<=0.):
            return before,None
        start=int(seen[0])-2
        while start>0 and start in repeats:
            start-=1
        first=shot['first']+1
        template=gap._resources(Path(gap.__file__).parent)[1]
        samples=_gather(context,members,shot,data,roles[0],start,first,template)
        if not samples:
            return before,dict(entry,rollback='samples')
        rigs,objects,actors,mesh,joints,cameras,projection,floors=samples
        if hold.get('objects')!=[rigs[1].name] or hold.get('side')!='left_shoulder':
            return before,None
        entry['objects']=[r.name for r in rigs]
        size=(data['width'],data['height'])
        with np.load(actors[1]['continuity_subject']['path'],allow_pickle=False) as record:
            targets=record['targets']
        obs=observations(shot,actors[0],size,data['fps'])
        candidate=stance.propose(actors[1],hands,rim,template,mesh,joints,cameras,projection,
                                 targets,obs,size,data['fps'],repeats,start,cancel)
        if not candidate:
            return before,dict(entry,rollback='evidence_or_motion')
        for rig,edits in zip(rigs,_edits(scene,rigs,first,candidate)):
            saved.append((rig,*_save_curve_samples(rig,edits)))
        if not _verify(context,samples,candidate,first,start,template,cut):
            return before,dict(entry,rollback='mesh_or_floor')
        frames={cut:set(range(first+start,shot['end']+1))}
        check=finish.scan(context,cast,data,frames_by_shot=frames)
        prior=finish._contacts_at(before,frames)
        now=finish._contacts_at(check,frames)
        if (finish._missing_at(check,frames) or
                any(key not in prior or value>prior[key]+.0001 for key,value in now.items())):
            return before,dict(entry,rollback='clearance')
        entry.update(first=first+int(seen[0]),last=shot['end'],yaw=candidate['degrees'])
        if preview:
            return before,dict(entry,preview=True)
        updated=finish._replace_checked(before,check,frames)
        saved.clear()
        return updated,entry
    except (OSError,ValueError,IndexError,TypeError,KeyError,np.linalg.LinAlgError) as exc:
        return before,dict(entry,rollback=type(exc).__name__)
    finally:
        for item in reversed(saved):
            _restore(*item)
        scene.frame_set(origin[0],subframe=origin[1])
