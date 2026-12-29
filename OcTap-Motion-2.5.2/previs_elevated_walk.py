"""Ground co-moving upright groups in elevated stationary-camera pans."""

import numpy as np


def _project(proj, x):
    a = np.einsum('tab,tjb->tja', proj[:,:,:3], x) + proj[:,None,:,3]
    if np.min(a[:,:,2]) < .01:
        raise ValueError('behind camera')
    return a[:,:,:2]/a[:,:,2:]


def _smooth(q, fps):
    """Robust local lines preserve constant walking speed through brief track changes."""
    time = (np.arange(len(q))[:,None]-np.arange(len(q))[None,:]) / (.27*fps)
    w = np.exp(-.5*time**2)
    weights = np.ones(len(q))
    for _ in range(3):
        a = w*weights
        s0, s1, s2 = a.sum(1), (time*a).sum(1), (time**2*a).sum(1)
        xy = ((a@q)*s2[:,None]-((a*time)@q)*s1[:,None])/np.maximum(1.e-8,s0*s2-s1*s1)[:,None]
        weights = 1./np.maximum(1., np.linalg.norm(xy-q,axis=-1)/.1)
    return xy


def _standing(src, joints, size):
    seen = ((src[:,:,2]>.50) & (src[:,:,:2]>=0.).all(2) & (src[:,:,:2]<size).all(2))
    upright = joints[:,:2,2].mean(1)-joints[:,6:8,2].mean(1)
    legs = joints[:,6:8,2].mean(1)-joints[:,10:,2].mean(1)
    return (seen[:,15:].any(1).mean()>=.40 and np.min(upright)>.22 and np.mean(legs>.60)>=.80
            and np.mean(seen[:,5:7].any(1)&seen[:,11:13].any(1))>.35)


def _fit(hip, points, src, projection, camera, dz, fps, size):
    # The lowest shoe surface determines Z. Solve XY along the measured bearings.
    aim = points[:,[0,1,6,7,10,11]].mean(1)-camera
    if np.max(aim[:,2]) > -2.:
        return
    xy = hip[:,:2]+(dz/aim[:,2])[:,None]*aim[:,:2]
    known = ((src[:,5:,2]>.50) & (src[:,5:,:2]>=0.).all(2) & (src[:,5:,:2]<size).all(2))
    source = src[:,5:,:2]
    for _ in range(2):
        shift = np.c_[xy-hip[:,:2], dz]
        predicted = _project(projection, points+shift[:,None])
        error = source-predicted
        valid = known & (np.linalg.norm(error,axis=-1)<.08*size[1])
        mean = np.where(valid[:,:,None],error,0.).sum(1)/np.maximum(valid.sum(1),1)[:,None]
        ray = np.linalg.solve(projection[:,:,:3],np.c_[mean,np.zeros(len(mean))][:,:,None])[:,:,0]
        line = hip+shift-camera
        depth = np.sum(projection[:,2,:3]*line, axis=-1)
        xy += .65*(ray[:,:2]-ray[:,2:]/line[:,2:]*line[:,:2])*depth[:,None]
    shift = np.c_[_smooth(xy,fps)-hip[:,:2], dz]
    errors = [np.linalg.norm(_project(projection,p)-source,axis=-1)[known]
              for p in (points,points+shift[:,None])]
    if (not errors[0].size or np.mean(errors[1])>np.mean(errors[0])+.001*size[1]
            or np.median(errors[1])>.025*size[1]
            or np.max(np.abs(dz/(hip[:,2]-camera[:,2])))>.65):
        return
    return shift


def _plan(sample, floor, fps, size):
    visible, points = sample['visible'], sample['points']
    camera = sample['camera']
    if (np.min(camera[:,2,2]) < .16 or np.max(camera[:,2,2]) > .8
            or np.max(np.abs(camera[:,2,0]))>.05
            or np.linalg.norm(np.ptp(camera[:,:2,3],axis=0))>.16 or np.ptp(camera[:,2,3])>.35):
        return
    axes, speeds, levels = [], [], []
    changes = np.zeros((*visible.shape,3))
    for j in range(visible.shape[1]):
        t = np.flatnonzero(visible[:,j])
        if len(t)<2*fps or np.any(np.diff(t)!=1):
            continue
        src, p = sample['src'][t,j], points[t,j]
        if not _standing(src,p,size):
            continue
        sole = sample['meshes'][t,j,:,2].min(1)
        dz = floor+.004-sole
        if np.max(np.abs(dz))<.08:
            continue
        hip = sample['roots'][t,j]
        shift = _fit(hip,p,src,sample['projection'][t],camera[t,:3,3],dz,fps,size)
        if shift is None:
            continue
        path = hip+shift
        travel = (path[-1,:2]-path[0,:2])*fps/(len(t)-1)
        speed = np.linalg.norm(travel)
        if (not .65<speed<2.6 or np.max(np.linalg.norm(np.diff(path,axis=0),axis=-1))*fps>5.5
                or np.sum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=-1))>1.28*speed*len(t)/fps):
            continue
        changes[t,j] = shift
        axes.append(travel/speed)
        speeds.append(speed)
        levels.append(np.median(dz))
    if (len(axes)<max(5,.6*visible.shape[1]) or max(speeds)>1.35*min(speeds)
            or np.min(np.array(axes)@np.array(axes).T)<.90
            or max(levels)<.30 or min(levels)>-.30):
        return
    return changes


def _separate(mesh, visible, changed):
    # Require a clear physical lane for every translated body, including arm swings.
    lo, hi = mesh.min(2), mesh.max(2)
    for j in changed:
        overlap = ((hi[:,j,None]+.003>=lo)&(hi+.003>=lo[:,j,None])).all(2)
        overlap[:,j] = False
        if np.any(overlap & visible & visible[:,j,None]):
            return False
    return True


def _write(scene, rig, first, delta):
    from mathutils import Vector
    from .compat import action_curves
    keys = {}
    for index in np.flatnonzero(np.linalg.norm(delta,axis=1)>1.e-7):
        frame = int(first+index)
        scene.frame_set(frame)
        keys[frame] = rig.delta_location+Vector(delta[index])
    for frame, value in keys.items():
        rig.delta_location = value
        rig.keyframe_insert('delta_location', frame=frame, group='人物落位')
    anim = rig.animation_data
    for curve in action_curves(anim.action, anim.action_slot, require_slot=True):
        if curve.data_path=='delta_location':
            for point in curve.keyframe_points:
                if point.co.x in keys:
                    point.interpolation = 'LINEAR'


def _apply(context, data, group, shot, first, last):
    from . import previs_finish_collision as collision, previs_stationary_clearance as st
    from .previs_sole_guard import _ground_object
    from .previs_step_guard import AssemblyTrace
    scene = context.scene
    scene.frame_set(first)
    floor = _ground_object(scene, shot['id'])
    if (not floor or floor.modifiers or floor.constraints or floor.parent or len(floor.data.vertices)!=8
            or any(not collision._editable(r) or r.get('octap_block_preset')!='REFERENCE'
                   or r.get('octap_previs_actor_segments') or r.get('octap_walk_support')
                   or c!=group[0][0] or a.get('support') or a.get('seated_profile')
                   for c,r,_,a in group)):
        return
    from .compat import action_curves
    anim = floor.animation_data
    if anim and (anim.drivers or anim.nla_tracks or anim.action and any(
            c.data_path not in ('hide_render','hide_viewport') for c in action_curves(anim.action,anim.action_slot))):
        return
    corners = np.array([tuple(floor.matrix_world@v.co) for v in floor.data.vertices])
    height = np.max(corners[:,2])
    if (np.sum(corners[:,2]>height-.001)!=4 or np.ptp(corners[:,2])>.3
            or abs(floor.matrix_world.to_euler().z)>.001):
        return
    original = st._samples(context,group,data,first,last)
    shift = _plan(original,height,data['fps'],np.array([data['width'],data['height']]))
    if shift is None or not np.isfinite(shift).all():
        return
    changed = np.flatnonzero(shift.any((0,2)))
    mask = original['visible']
    goal = original['meshes']+shift[:,:,None,:]
    if (not _separate(goal,mask,changed) or (goal[mask][:,:,:2]<corners[:,:2].min(0)).any()
            or (goal[mask][:,:,:2]>corners[:,:2].max(0)).any()):
        return
    plans = []
    accepted = False
    try:
        for j in changed:
            rig = group[j][1]
            plans.append(AssemblyTrace._snapshot(rig))
            _write(scene,rig,first,shift[:,j])
        result = st._samples(context,group,data,first,last)
        if (not np.array_equal(result['visible'],mask)
                or np.max(np.abs(result['meshes'][mask]-goal[mask]))>.0005):
            return
        accepted = True
        return dict(shot=str(shot['id']), rigs=[group[j][1].name for j in changed])
    finally:
        for snapshot in plans:
            AssemblyTrace._dispose(snapshot,not accepted)


def install(context, cast, data):
    if data.get('block_model')!='REFERENCE' or not 15<=data['fps']<=60:
        return []
    saved = context.scene.frame_current, context.scene.frame_subframe
    records = []
    try:
        for shot in data['shots']:
            n = shot['end']-shot['first']
            group = [item for item in cast if str(item[2]['id'])==str(shot['id'])]
            if (not 6<=len(group)<=18 or not 3*data['fps']<=n or n*len(group)>6500
                    or any(shot.get(key) for key in ('contact_groups','held_props','support','mobile_support',
                                                      'detail_view','court_boundary','repeated_exposures','floor_motion'))
                    or shot.get('stage_roles',{}).get('kind') not in (None,'unknown')):
                continue
            try:
                record = _apply(context,data,group,shot,shot['first']+1,shot['end'])
            except (TypeError,ValueError,OSError,IndexError,KeyError,RuntimeError,np.linalg.LinAlgError):
                continue
            if record:
                records.append(record)
    finally:
        context.scene.frame_set(saved[0],subframe=saved[1])
    return records
