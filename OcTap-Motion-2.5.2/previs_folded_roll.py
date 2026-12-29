"""Bounded roll recovery on a measured fold and release, preserving both endpoints."""
import numpy as np

from . import previs_assembly_motion as motion
from . import previs_finish_hinges as hinges


def _observed(shot, actor, rig, fps, report):
    if (not 12 <= fps <= 120 or rig.get('octap_driving_interior_role') != 'outside'
            or rig.get('octap_previs_character_family') != 'BLOCK'
            or rig.get('octap_block_preset') != 'REFERENCE'
            or any(rig.get(key) for key in ('octap_fixed_support','octap_custom_character',
                                            'octap_rigify_native','octap_seated_contact_id'))
            or any(shot.get(key) for key in ('contact_groups','grasp_segments','held_props'))
            or any(actor.get(key) for key in ('hand_supports','support','seat_event','presence',
                                              'seated_profile','schematic','complete_partial','raw_segments'))
            or len(actor.get('source_person_ids', ())) != 1
            or report.get('unmeasured') or not report.get('contacts')):
        return
    count = int(shot['end'])-int(shot['first'])
    intervals = list(rig.get('octap_folded_arm_intervals', ()))
    if not intervals or len(intervals) % 2:
        return
    active = np.zeros(count, dtype=bool)
    for i,j in zip(intervals[::2], intervals[1::2]):
        if not 0 <= i < j <= count:
            return
        active[i:j] = True
    last = int(np.flatnonzero(active)[-1])+1
    if active.sum() < .5*fps or count-last < .5*fps:
        return
    sides = set()
    for row in report['contacts']:
        if (row['kind'] != 'self' or row['objects'] != [rig.name]
                or row['frame'] <= shot['first']+last):
            return
        sides.add(row.get('side'))
    if sides == {'left','right'}:
        return active


def _axis_turn(axis, angle):
    sine, cosine = np.sin(angle)[:,None,None], np.cos(angle)[:,None,None]
    cross = np.cross(axis[:,None,:],np.eye(3)[None]).transpose(0,2,1)
    return (cosine*np.eye(3)+sine*cross
            +(1.-cosine)*axis[:,:,None]*axis[:,None,:])


def _turn(points, forward, active, fps):
    """Recover a signed flexion plane without changing either bone direction."""
    if not np.isfinite(points).all() or not np.isfinite(forward).all():
        return
    bend, bad = hinges.readings(points,forward,1.)
    last = int(np.flatnonzero(active)[-1])+1
    if ((bend > 135.).any() or (bend < 10.).any()
            or np.mean(bad[active]) < .85 or not np.any(bad)
            or len(bend) < last+round(.5*fps)
            or np.max(bend[last+round(.4*fps):]) > 25.):
        return
    start, elbow, wrist = points.transpose(1,0,2)
    axis = hinges._unit(elbow-start)
    direction = hinges._unit(hinges._normal_plane(wrist-elbow,axis))
    front = hinges._unit(hinges._normal_plane(forward,axis))
    if (np.linalg.norm(direction,axis=1).min() < .95
            or np.linalg.norm(front,axis=1).min() < .95):
        return
    phi = np.degrees(np.arctan2((np.cross(front,direction)*axis).sum(1),(front*direction).sum(1)))
    if np.max(abs(phi)) > 95. or np.min(phi)*np.max(phi) <= 0.:
        return
    # A shallow released arm needs only the profile clearance of the stock
    # rectangular sleeve. Ease the required axial correction through release.
    strength = np.clip((bend-18.)/42.,0.,1.)
    strength = strength*strength*(3.-2.*strength)
    target = np.sign(phi)*(4.+strength*np.maximum(0.,abs(phi)-54.))
    turn = motion.lowpass(target,int(np.ceil(.25*fps)))
    if np.max(abs(turn)) > 45.:
        return
    rotation = _axis_turn(axis,np.radians(turn))
    if hinges.readings(points,(rotation@forward[:,:,None])[:,:,0],1.)[1].any():
        return
    return rotation,turn


def _samples(scene, rig, arms, frames, basis):
    xyz, forward, orientation = [], [], []
    for f in frames:
        scene.frame_set(int(f))
        if rig.hide_render:
            return
        world = rig.matrix_world
        xyz.append([[(world@bone.head)[:] for bone in chain] for chain in arms])
        forward.append([((world@chain[0].matrix).to_3x3()@axis)[:] for chain,axis in zip(arms,basis)])
        orientation.append([(world@bone.matrix).to_3x3().normalized() for chain in arms for bone in chain[:2]])
    return np.asarray(xyz),np.asarray(forward),np.asarray(orientation)


def _write(scene, rig, arms, frames, corrections):
    from .previs_sole_guard import _local_quaternions
    from .previs_finish_ground import _insert
    rows, previous = [], {}
    for i,f in enumerate(frames):
        scene.frame_set(int(f))
        values = []
        for chain,(rotation,_) in zip(arms,corrections):
            # Compensate at the elbow so the forearm and hand keep their
            # world orientations. Descendants require no keys.
            for bone,quat in zip(chain[:2],_local_quaternions(rig,chain[:2],(rotation[i],np.eye(3)))):
                quat.make_compatible(previous.get(bone.name,bone.rotation_quaternion))
                previous[bone.name] = quat
                values.append((bone,quat))
        rows.append((int(f),None,values))
    _insert(rig,rows,write_root=False)


def finish(context, data, changes):
    cabins = [record for record in changes if record.get('type') == 'cabin'
              and record.get('release') is not None]
    if not cabins:
        return
    from . import previs_acceptance, previs_finish_collision as collision
    cast = previs_acceptance.current_cast(context.scene, data)
    for record in cabins:
        cut = str(record['shot'])
        rows = [row for row in cast if str(row[2]['id']) == cut]
        if len(rows) != 2 or not all(row[2].get('driving_interior') for row in rows):
            continue
        local = collision.scan(context, rows, data)
        if cut in local:
            _, change = attempt(context, rows, data, cut, local)
            if change:
                record['folded_arm_roll'] = change
                from . import previs_folded_release
                eased = previs_folded_release.refine(context, rows, data, record['release'])
                if eased:
                    record['folded_arm_release'] = eased
                    from . import previs_folded_lean
                    posture = previs_folded_lean.refine(context, rows, data, record['release'])
                    if posture:
                        record['folded_lean'] = posture


def attempt(context, cast, data, cut, local):
    """One isolated trial, discarded unless all exposures improve safely."""
    from . import previs_finish_collision as collision
    from . import previs_finish_ground as ground
    from .previs_source_joints import observations

    rows = [r for r in cast if str(r[2]['id']) == str(cut)]
    if len(rows) != 2 or {r[1].get('octap_driving_interior_role') for r in rows} != {'outside','driver'}:
        return local,None
    _,rig,shot,actor = next(r for r in rows if r[1].get('octap_driving_interior_role') == 'outside')
    fps = data['fps']
    active = _observed(shot,actor,rig,fps,local[cut])
    if (active is None or not collision._editable(rig) or not rig.animation_data
            or not rig.animation_data.action or not rig.animation_data.action_slot
            or rig.data.library or rig.data.animation_data or rig.mode != 'OBJECT'
            or any(b.constraints for b in rig.pose.bones)):
        return local,None
    arms = [[rig.pose.bones.get(side+'_'+key) for key in ('upper_arm','forearm','hand')]
            for side in ('left','right')]
    if any(not b or b.rotation_mode != 'QUATERNION' or not b.parent for chain in arms for b in chain):
        return local,None
    mapping = {key:key for key in ('left_thigh','right_thigh')}
    basis = [hinges._rest_direction(rig,chain[0],mapping) for chain in arms]
    frames = np.arange(shot['first']+1,shot['end']+1)
    scene = context.scene
    saved = scene.frame_current,scene.frame_subframe
    try:
        sample = _samples(scene,rig,arms,frames,basis)
        if sample is None:
            return local,None
        points,forward,rotations = sample
        correction = [_turn(points[:,s],forward[:,s],active,fps) for s in (0,1)]
        if any(c is None for c in correction) or correction[0][1][0]*correction[1][1][0] >= 0.:
            return local,None
        size = data['width'],data['height']
        source = observations(shot,actor,size,fps)
        if len(source) != len(frames):
            return local,None
        rapid = motion.source_rapid(frames,source,size,fps)[:,[16,18,17,19]]
        def shake(r):return motion.jitter(r,points[:,0,0],frames,rapid)[0]
        initial = shake(rotations)
        with ground._GroundActionTrials(scene,rig,rig.pose.bones) as trial:
            candidate = trial.copy(trial.original)
            trial.bind(candidate)
            _write(scene,rig,arms,frames,correction)
            result = _samples(scene,rig,arms,frames,basis)
            if result is None:
                return local,None
            revised,axes,changed = result
            if (not np.isfinite(revised).all() or not np.isfinite(changed).all()
                    or np.linalg.norm(revised-points,axis=-1).max() > 1.e-5
                    or np.max(abs(changed[:,1::2]-rotations[:,1::2])) > 1.e-5
                    or np.any(shake(changed) > initial+1.e-5)
                    or any(hinges.readings(revised[:,s],axes[:,s],1.)[1].any() for s in (0,1))):
                return local,None
            checked = collision.scan(context,rows,data)
            if checked[cut]['contacts'] or checked[cut]['unmeasured']:
                return local,None
            trial.commit(candidate)
            return checked,dict(shot=cut,objects=[rig.name],method='folded_arm_roll',
                                  first=int(frames[0]),last=int(frames[-1]),
                                  max_endpoint_m=float(np.linalg.norm(revised-points,axis=-1).max()))
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
