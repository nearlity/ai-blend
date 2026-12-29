"""Fit a sustained side-on lean after the measured stock fold and release."""
import numpy as np

from . import previs_assembly_motion as motion
from . import previs_folded_roll as roll
from . import previs_finish_hinges as hinges


def _project(p, clip, size):
    uvw = p @ clip[:,:3].T + clip[:,3]
    z = uvw[...,3:]
    return (.5 + .5 * uvw[...,:2] / np.where(z > 1.e-5, z, np.nan) * (1.,-1.)) * size


def _evidence(source, head, shoulders, time, size):
    """Require supported, consistent offsets both before and after the release."""
    if (source.shape != (len(time),17,3) or not np.isfinite(source).all()
            or np.any(source[:,11:,2] >= .5)):
        return
    uv = source[:,:,:2]
    visible = np.all((uv >= 0.) & (uv < size), axis=-1)
    eyes = (source[:,1:5,2] > .55) & visible[:,1:5]
    face = (uv[:,1:5]*eyes[:,:,None]).sum(1) / np.maximum(1,eyes.sum(1))[:,None]
    centre = uv[:,5:7].mean(1)
    valid = ((eyes.sum(1) >= 2) & (source[:,5:7,2].min(1) > .5) & visible[:,5:7].all(1))
    side = min(size)
    before = valid & (time < -.35)
    after = valid & (time > .35)
    near = valid & (abs(time) < .50)
    if any(mask.sum() < 6 or mask.sum() < .15*n for mask,n in
           ((before,(time < -.35).sum()),(after,(time > .35).sum()),(near,(abs(time)<.50).sum()))):
        return
    dx,dy = (face-centre).T
    sign = np.sign(np.median(dx[valid]))
    original = sign * (head[:,0]-shoulders[:,0])
    if (any(np.mean((sign*dx[mask] > .04*side) & (-dy[mask] > .07*side)) < .85
            for mask in (before,after,near))
            or np.median(original[before]) > -.04*side or np.median(original[near]) >= 0.
            or np.median(abs(head[valid,0]-face[valid,0])) > .05*side
            or np.median(sign*(shoulders[valid,0]-centre[valid,0])) < .055*side):
        return
    return face, centre, valid, sign


def _front(points):
    return hinges._unit(np.cross(points[:,16]-points[:,17],(0.,0.,1.)))


def _phase(points, front, time, fps):
    """Use measured clavicle excursion rather than imposing another release time."""
    collar = points[:,16:18]-points[:,13:15]
    distance = (front*collar.mean(1)).sum(1)
    length = np.median(np.linalg.norm(collar,axis=-1))
    if not .10 < length < .30:
        return
    first,last = (distance[mask] for mask in (time < -.35, time > .35))
    a,b = np.median(first), np.median(last)
    if (a-b < .35*length or max(np.ptp(first),np.ptp(last)) > .15*length
            or max(abs(a),abs(b)) >= .9*length):
        return
    amount = np.clip((distance-b)/(a-b),0.,1.)
    if np.maximum(0.,np.diff(amount)).sum() > .15:
        return
    swing = np.arcsin(a/length)-np.arcsin(b/length)
    return motion.lowpass(amount,round(.13*fps)), min(np.deg2rad(23.),.60*swing),length


def _turn(axis, angle):
    return roll._axis_turn(axis,np.broadcast_to(angle,(len(axis),)))


def _align(body, head, observed, valid, right, depth, clip, size):
    # One ground-plane translation for every exposure. No per-frame tracking
    # of the noisy face, floor-height change, or motion of the vehicle.
    def offset(point, axis, channel):
        now = _project(point,clip,size)
        gain = (_project(point+.05*axis,clip,size)-now)[valid,channel]
        if np.min(abs(gain)) < 1.:
            return 0.
        return float(np.median(.05*(observed[valid,channel]-now[valid,channel])/gain))
    dist = np.median(body@depth)
    if dist <= 0.:
        return np.full(3,np.inf)
    forward = np.clip(offset(head,depth,1),-.045*dist,0.)
    delta = depth*forward
    return delta + right*offset(head+delta,right,0)


def _plan(points, head, clip, camera, source, frames, release, fps, size):
    time = (frames-release)/fps
    project = lambda p:_project(p,clip,size)
    old = project(points[:,16:18]).mean(1)
    seen = _evidence(source,project(head),old,time,size)
    if seen is None:
        return
    face,centre,valid,sign = seen
    up = np.zeros_like(head)
    up[:,2] = 1.
    right = camera[:3,0].copy()
    right[2] = 0.
    if np.linalg.norm(right) < .95 or camera[2,1] < .90:
        return
    right /= np.linalg.norm(right)
    depth = np.cross(up[0],right)
    front = _front(points)
    if (np.min(sign*(front@right)) < .72 or np.ptp(front@depth) > .45
            or np.ptp(points[:,0],axis=0).max() > .32):
        return
    measured = _phase(points,front,time,fps)
    if measured is None:
        return
    phase,swing,length = measured
    axis = np.cross(up,front)
    dx,dy = (face[valid]-centre[valid]).T
    pitch = min(np.deg2rad(23.),np.median(np.arctan2(sign*dx,-dy)))
    if pitch < np.deg2rad(12.):
        return
    # Share the lean through the spine. The whole neck/head stack follows
    # the upper chest rigidly, retaining its original gaze and seam.
    turns = {j:_turn(axis,pitch*w) for j,w in ((3,.35),(6,.60),(9,1.))}
    def move(j,v):
        return (turns[j] @ v[:,:,None])[:,:,0]
    new = points.copy()
    for j,k in ((3,6),(6,9),(9,13),(9,14)):
        new[:,k] = new[:,j]+move(j,points[:,k]-points[:,j])
    new_head = new[:,9]+move(9,head-points[:,9])
    delta = _align(points[:,9]-camera[:3,3],new_head,face,valid,right,depth,clip,size)
    if np.linalg.norm(delta) > .215:
        return
    # In this pose a retracted clavicle alone drives the sleeves through
    # the ribs. Keep a fraction of the original upper-arm reach instead.
    shoulder = new[:,13:15].mean(1)+(points[:,16:18]-points[:,13:15]).mean(1)+delta
    rise = project(shoulder)[valid,1]-centre[valid,1]
    gain = (project(shoulder)-project(shoulder+length*up))[valid,1]
    if np.min(gain) <= 0.:
        return
    lift = np.clip(.66*np.median(rise/gain),0.,np.deg2rad(11.))
    smooth_axis = hinges._unit(motion.lowpass(axis,round(.5*fps)))
    # The high wrist crosses over the opposite upper sleeve. Retain more
    # reach for this arm. Reject an ambiguous or changing stacking order.
    heights = (points[:,20,2]-points[:,21,2])[time < -.35]
    stack = np.sign(np.median(heights))
    if np.min(heights*stack) < .3*length:
        return
    reach = swing*motion.lowpass(phase,round(.25*fps))
    for s,side in enumerate((1,-1)):
        turns[13+s] = _turn(front,side*lift) @ _turn(up,side*phase*swing)
        turns[16+s] = _turn(smooth_axis,-reach*(.65 if side == stack else .10))
    return turns,delta,seen,dict(pitch_deg=float(np.degrees(pitch)),swing_deg=float(np.degrees(swing)),
                                 lift_deg=float(np.degrees(lift)),stance_m=delta.tolist())

def _safer(points,head,tips,updated,face,ends,clip,size,source,seen):
    measured,centre,valid,sign = seen
    project = lambda p:_project(p,clip,size)
    baseline,corrected = [project(p[:,16:18]).mean(1) for p in (points,updated)]
    if (np.min(sign*(project(face)-corrected)[valid,0]) < .003*min(size)
            or not np.isfinite(updated).all() or not np.isfinite(ends).all()):
        return
    length = lambda v:np.linalg.norm(v,axis=-1)
    def pair(a,b,ref):
        return np.median(length((a-ref)[valid])),np.median(length((b-ref)[valid]))
    b,a = pair(baseline,corrected,centre)
    h0,h1 = pair(project(head),project(face),measured)
    if (not np.isfinite([a,b,h0,h1]).all() or a > .70*b or h1 > h0+.012*min(size)):
        return
    # True crossing must remain a single release at the same exposure.
    def crossing(p):
        side = np.cross((0.,0.,1.),_front(p))
        return ((p[:,20]-p[:,21])*side).sum(1)
    old,new = crossing(points),crossing(updated)
    if (np.min(old) > -.02 or np.max(old) < .10 or np.count_nonzero(np.diff(old<0)) != 1
            or np.any((old < 0) != (new < 0)) or np.max(abs(new-old)) > .025):
        return
    for prev,now in ((points[:,20:22],updated[:,20:22]),(tips,ends)):
        for n in (1,2):
            peak = lambda p:length(np.diff(p,n=n,axis=0)).max(0)
            if np.any(peak(now) > peak(prev)*1.04 + .0002):
                return
    for s in (0,1):
        for a0,a1,k in ((points[:,18+s],updated[:,18+s],7+s),
                        (points[:,20+s],updated[:,20+s],9+s),(tips[:,s],ends[:,s],9+s)):
            uv = source[:,k,:2]
            mask = (source[:,k,2] >= .6) & np.all((uv>=0.) & (uv<size),axis=1)
            if mask.sum() < 3:
                return
            change = (length(project(a1)-uv)-length(project(a0)-uv))[mask]
            if (not np.isfinite(change).all() or np.mean(change) >= 0.
                    or change.max() > min(size)*(.05 if k < 9 else .005)):
                return
    return dict(shoulder_error_px=[float(b),float(a)],head_error_px=[float(h0),float(h1)])



def _sleeves_clear(context,rig):
    """Keep the actual left and right meshes disjoint throughout a fold."""
    from . import previs_finish_collision as collision
    from .agent_restore_animation import _ContactExposure
    from mathutils.bvhtree import BVHTree
    exposure = _ContactExposure(context)
    mesh = next((o for o in rig.children_recursive if o.type=='MESH' and o.find_armature()==rig),None)
    if not mesh:
        return False
    surface = exposure.evaluated_surface(mesh)
    if surface is None:
        return False
    names = collision._surface_groups(mesh,surface[3],exposure.graph)
    halves = []
    for side in ('left','right'):
        faces = [f for f,k in zip(surface[3],names) if collision._arm_side(k) == side]
        if not faces:
            return False
        halves.append(BVHTree.FromPolygons(surface[1],faces))
    return not halves[0].overlap(halves[1])


def _sample(context,cam,rig,bones,frames,size,local,*,check=False):
    from .previs_stage_scene import _head
    points,head,tips,orientation = [],[],[],[]
    camera = clip = None
    for f in frames:
        context.scene.frame_set(int(f))
        if rig.hide_render or not rig.visible_get() or (check and not _sleeves_clear(context,rig)):
            return
        world = rig.matrix_world
        projection = cam.calc_matrix_camera(context.evaluated_depsgraph_get(),x=size[0],y=size[1])
        matrix = np.array(projection @ cam.matrix_world.inverted())
        if clip is None:
            clip,camera = matrix,np.array(cam.matrix_world)
        elif np.max(abs(matrix-clip)) > 1.e-5:
            return
        points.append([(world @ b.head)[:] for b in bones])
        head.append(_head(rig)[:])
        tips.append([(world @ bones[18+s].matrix @ local[s])[:] for s in (0,1)])
        orientation.append([(world @ bones[i].matrix).to_3x3().normalized()
                            for i in (16,18,17,19,20,21)])
    result = tuple(map(np.asarray,(points,head,tips,orientation,clip,camera)))
    if all(np.isfinite(arr).all() for arr in result):
        return result


def _write(scene,rig,bones,frames,turns,delta):
    from mathutils import Vector
    from .previs_sole_guard import _local_quaternions
    from .previs_finish_ground import _insert
    keys,previous = [],{}
    for i,f in enumerate(frames):
        scene.frame_set(int(f))
        values = []
        for ids in ((3,6,9),(9,13,16,18),(9,14,17,19)):
            chain = [bones[j] for j in ids]
            angles = [turns[j][i] for j in ids if j in turns]
            for j,(bone,q) in enumerate(zip(chain,_local_quaternions(rig,chain,angles))):
                if j == 0 and ids[0] == 9:
                    continue
                q.make_compatible(previous.get(bone.name,bone.rotation_quaternion))
                previous[bone.name] = q
                values.append((bone,q))
        keys.append((int(f),rig.delta_location+Vector(delta),values))
    _insert(rig,keys)


def refine(context,rows,data,release):
    """Only after successful stock fold, hinge and release corrections."""
    from mathutils import Vector
    from . import previs_finish_collision as collision, previs_finish_ground as ground
    from .base_bodies import NAMES
    from .previs_source_joints import observations
    from .previs_vehicle_contact import _tips

    if (len(rows) != 2 or {row[1].get('octap_driving_interior_role') for row in rows}
            != {'outside','driver'}):
        return
    cam,rig,shot,actor = next(r for r in rows if r[1].get('octap_driving_interior_role')=='outside')
    if (not cam or cam.data.type != 'PERSP' or not collision._editable(rig)
            or rig.get('octap_previs_character_family') != 'BLOCK'
            or rig.get('octap_block_preset') != 'REFERENCE'
            or any(shot.get(k) for k in ('contact_groups','grasp_segments','held_props'))
            or any(actor.get(k) for k in ('presence','hand_supports','support','seat_event','raw_segments'))
            or len(actor.get('source_person_ids',())) != 1):
        return
    bones = [rig.pose.bones.get(k) for k in NAMES]
    if any(not b or b.constraints or b.rotation_mode!='QUATERNION' for b in bones):
        return
    fps,size = data['fps'],(data['width'],data['height'])
    frames = np.arange(shot['first']+1,shot['end']+1)
    scene = context.scene
    source = observations(shot,actor,size,fps)
    tips = _tips(scene,rig,np.array([b.bone.head_local[:] for b in bones]))
    local = [bones[18+s].bone.matrix_local.inverted()@Vector(tips[s]) for s in (0,1)]
    sample = lambda:_sample(context,cam,rig,bones,frames,size,local)
    saved = scene.frame_current,scene.frame_subframe
    try:
        old = sample()
        if old is None:
            return
        points,head,tips,rotations,clip,camera = old
        plan = _plan(points,head,clip,camera,source,frames,release,fps,size)
        if plan is None:
            return
        turns,delta,seen,record = plan
        rapid = motion.source_rapid(frames,source,size,fps)[:,[16,18,17,19]]
        shake = lambda r:motion.jitter(r[:,:4],points[:,0],frames,rapid)[0]
        mapping = {k:k for k in ('left_thigh','right_thigh')}
        with ground._GroundActionTrials(scene,rig,rig.pose.bones) as trial:
            candidate = trial.copy(trial.original)
            trial.bind(candidate)
            _write(scene,rig,bones,frames,turns,delta)
            after = _sample(context,cam,rig,bones,frames,size,local,check=True)
            if after is None:
                return
            updated,face,ends,orientation = after[:4]
            locked = [1,3,4,5]
            if (np.max(abs(orientation[:,locked]-rotations[:,locked])) > 1.e-5
                    or np.any(shake(orientation) > shake(rotations)+1.e-5)
                    or np.max(abs(updated[:,7:9]-points[:,7:9]-delta)) > 1.e-5):
                return
            for s in (0,1):
                direction = hinges._rest_direction(rig,bones[16+s],mapping)
                angles = updated[:,[16+s,18+s,20+s]]
                if hinges.readings(angles,orientation[:,2*s]@np.asarray(direction),1.)[1].any():
                    return
            score = _safer(points,head,tips,updated,face,ends,clip,size,source,seen)
            if score is None:
                return
            checked = collision.scan(context,rows,data)[str(shot['id'])]
            if checked['contacts'] or checked['unmeasured']:
                return
            trial.commit(candidate)
            return dict(record,**score)
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
