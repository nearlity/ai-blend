"""Ease a measured uncrossing at the window, with fixed boundary poses."""
import numpy as np

from . import previs_assembly_motion as motion


def _ease(rotations, rapid, fps):
    """Minimize discrete jerk of integrated local angular increments."""
    n = len(rotations)
    if (n < 13 or not 12 <= fps <= 120 or n > round(1.2*fps)+1
            or not np.isfinite(rotations).all() or rapid.shape != rotations.shape[:2]):
        return
    speed = motion._rotvec(rotations[:-1].swapaxes(-1,-2) @ rotations[1:])
    if np.max(np.linalg.norm(speed,axis=-1)) > np.pi/3:
        return
    # Pin three exposures at each join. Give reliable fast movement more
    # weight than interpolation through the occluded crossing.
    path = np.concatenate((np.zeros_like(speed[:1]),np.cumsum(speed,axis=0)))
    jerk = np.diff(np.eye(n),3,axis=0)
    weights = np.where(np.any(rapid,axis=1),8.,1.)
    model = np.diag(weights)+(fps/17.)**6*(jerk.T@jerk)
    delta = np.zeros_like(path)
    delta[3:-3] = np.linalg.solve(model[3:-3,3:-3],
        ((np.diag(weights)-model)@path.reshape(n,-1))[3:-3]).reshape(n-6,-1,3)
    phi = np.linalg.norm(delta,axis=-1)[...,None,None]
    if not np.isfinite(phi).all() or phi.max() > np.radians(11.):
        return
    skew = np.cross(delta[...,None,:],np.eye(3)).swapaxes(-1,-2)/np.maximum(1.e-10,phi)
    turn = np.eye(3)+np.sin(phi)*skew+(1.-np.cos(phi))*(skew@skew)
    return rotations@turn@rotations.swapaxes(-1,-2)


def _read(scene,rig,bones,frames):
    sampled = []
    for f in frames:
        scene.frame_set(int(f))
        sampled.append([(rig.matrix_world@b.matrix).to_3x3().normalized() for b in bones])
    return np.asarray(sampled)


def _write(scene,rig,chains,frames,turns):
    from .previs_sole_guard import _local_quaternions
    from .previs_finish_ground import _insert
    rows,previous = [],{}
    for f,changes in zip(frames,turns):
        scene.frame_set(int(f))
        values = []
        for chain,turn in zip(chains,np.split(changes,2)):
            for b,q in zip(chain,_local_quaternions(rig,chain,turn)):
                q.make_compatible(previous.get(b.name,b.rotation_quaternion))
                previous[b.name] = q
                values.append((b,q))
        rows.append((int(f),None,values))
    _insert(rig,rows,write_root=False)


def _wrist_check(scene,camera,size,frames,reference,original,revised):
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view
    x,y = size
    scale = float(min(size))
    changes,errors = [],[]
    for i,f in enumerate(frames):
        scene.frame_set(int(f))
        for side in (0,1):
            a,b = [world_to_camera_view(scene,camera,Vector(w[side,-1])) for w in
                   (original[i],revised[i])]
            if a.z <= 0. or b.z <= 0.:
                return
            xy = np.array([[p.x*x,(1.-p.y)*y] for p in (a,b)])
            changes.append(np.linalg.norm(xy[0]-xy[1]))
            wrist = reference[i,9+side]
            if wrist[2] >= .6 and np.all((wrist[:2]>=0.) & (wrist[:2]<size)):
                errors.append(np.linalg.norm(xy-wrist[:2],axis=1))
    if len(errors) < len(frames)//3 or not np.isfinite(errors).all() or not np.isfinite(changes).all():
        return
    loss = np.asarray(errors)[:,1]-np.asarray(errors)[:,0]
    return max(changes)/scale,max(loss)/scale,float(np.mean(loss))/scale


def refine(context,rows,data,release):
    """Called only after a verified bilateral roll on the generated stock rig."""
    from . import previs_finish_ground as ground, previs_finish_collision as collision
    from . import previs_finish_hinges as hinges, previs_folded_roll as roll
    from .previs_source_joints import observations

    cam,rig,shot,actor = next(r for r in rows if r[1].get('octap_driving_interior_role')=='outside')
    fps = data['fps']
    size = data['width'],data['height']
    all_frames = np.arange(shot['first']+1,shot['end']+1)
    sample = np.abs(all_frames-release) < round(.60*fps)
    frames = all_frames[sample]
    if (not len(frames) or sample[0] or sample[-1] or not cam or min(size)<=0
            or not collision._editable(rig)):
        return
    source = observations(shot,actor,size,fps)
    rapid = motion.source_rapid(all_frames,source,size,fps)[sample][:,[18,20,19,21]]
    arms = [[rig.pose.bones[side+'_'+name] for name in ('upper_arm','forearm','hand')]
            for side in ('left','right')]
    chains = [arm[1:] for arm in arms]
    bones = chains[0]+chains[1]
    mapping = {key:key for key in ('left_thigh','right_thigh')}
    basis = [hinges._rest_direction(rig,arm[0],mapping) for arm in arms]
    scene = context.scene
    saved = scene.frame_current,scene.frame_subframe
    try:
        before = _read(scene,rig,bones,frames)
        turns = _ease(before,rapid,fps)
        if turns is None:
            return
        prior = roll._samples(scene,rig,arms,frames,basis)
        if prior is None:
            return
        original = prior[0]
        def jitter(r):
            return motion.jitter(r,original[:,0,0],frames,rapid)[0]
        if not np.all(jitter(turns@before)<jitter(before)):
            return
        with ground._GroundActionTrials(scene,rig,rig.pose.bones) as trial:
            candidate = trial.copy(trial.original)
            trial.bind(candidate)
            _write(scene,rig,chains,frames,turns)
            current = roll._samples(scene,rig,arms,frames,basis)
            if current is None:
                return
            revised,axes,_ = current
            after = _read(scene,rig,bones,frames)
            distance = np.linalg.norm(revised-original,axis=-1)
            if (not np.isfinite(distance).all() or not np.isfinite(after).all()
                    or distance.max() > .048 or distance[:,:,:2].max() > 1.e-5
                    or np.max(abs(after-turns@before)) > 1.e-5
                    or any(hinges.readings(revised[:,s],axes[:,s],1.)[1].any() for s in (0,1))):
                return
            image = _wrist_check(scene,cam,size,frames,source[sample],original,revised)
            if image is None or image[0] > .035 or image[1] > .02 or image[2] > .001:
                return
            checked = collision.scan(context,rows,data)[str(shot['id'])]
            if checked['contacts'] or checked['unmeasured']:
                return
            trial.commit(candidate)
            return dict(first=int(frames[0]),last=int(frames[-1]),max_wrist_m=float(distance.max()),
                        peak_image_px=float(image[0]*min(size)),mean_error_delta_px=float(image[2]*min(size)))
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
