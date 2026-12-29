"""A single stationary bearing for a returning seated bystander in a crowd."""
from contextlib import ExitStack

import numpy as np

from . import base_bodies
from .previs_block_motion import align
from .previs_deck_contact import _positions

_JOINTS = [16,17,18,19,20,21,1,2,4,5,7,8]
_UP = np.array([0.,0.,1.])


def _evidence(runs, fps, height):
    """Require repeated stable shin and thigh proportions plus an independent 3D bend."""
    if len(runs)<2 or not 12<=fps<=120:
        return
    witnessed = []
    complete = 0
    span = []
    for points,rot in runs:
        if (len(points)<.75*fps or points.shape!=(len(rot),12,3) or rot.shape[1:]!=(24,3,3)
                or not np.isfinite(points).all() or not np.isfinite(rot).all()):
            return
        # Under foreshortening the projected thigh can be quite short. The
        # independent fitted thigh must still be level and the calf upright.
        folded = ((np.abs(rot[:,1:3,2,1])<.38) & (rot[:,4:6,2,1]>.84)).all(1)
        if folded.mean()<.86:
            return
        visible = (points[:,:,2]>.56).reshape(-1,6,2)[:,[0,3,4,5]].all(1)
        shoulder,hip,knee,ankle = points[:,:,:2].reshape(-1,6,2,2)[:,[0,3,4,5]].transpose(1,0,2,3)
        torso = hip[:,:,1]-shoulder[:,:,1]
        upper = knee-hip
        lower = ankle-knee
        good = (visible & (torso>max(18.,.08*height)) & (abs(upper[:,:,1])<.38*torso)
                & (abs(upper[:,:,0])<1.1*torso) & (lower[:,:,1]>.72*torso)
                & (lower[:,:,1]<1.38*torso) & (abs(lower[:,:,0])<.52*torso))
        if (good.any(1).mean()<.58 or good.sum()<.9*visible.sum()
                or np.any(visible & (upper[:,:,1]>.67*torso))):
            return
        witnessed.append(good.sum(0))
        complete += np.count_nonzero(good.all(1))
        span.extend(torso[good])
    if complete<.48*fps or np.max(np.min(witnessed,axis=0))<.45*fps:
        return
    scale = float(np.median(span))
    if np.percentile(abs(np.asarray(span)-scale),95)>.15*scale:
        return
    return scale


def _continuous_background(shot,actor):
    """Require an independent interacting foreground pair and one full-shot observer."""
    owner = str(actor['id'])
    tracks = list(map(str,actor.get('source_person_ids',())))
    rows = (shot.get('stage_roles') or {}).get('actors',())
    mine = [r for r in rows if str(r.get('actor'))==owner]
    if (len(mine)!=1 or len(tracks)!=1 or mine[0].get('role')!='background'
            or list(map(str,mine[0].get('tracks',())))!=tracks
            or mine[0].get('support') not in (None,'unknown')
            or any(str(prop.get('actor'))==owner for prop in shot.get('held_props',()))
            or any(shot.get(k) for k in ('mobile_support','detail_view','step_seat'))
            or any(actor.get(k) for k in ('gap_frames','complete_partial','role_type','seat_event'))
            or abs(float(actor.get('height_scale',1.))-1.)>1.e-4):
        return False
    peers = {}
    for row in rows:
        link = (row.get('evidence') or {}).get('interaction') or {}
        if link.get('reciprocal_frames',0)>0:
            peers[str(row.get('actor'))] = row.get('role'),str(link.get('peer'))
    return any(role=='principal' and peers.get(peer)==('partner',key)
               for key,(role,peer) in peers.items())


def _fixed_witness(points,raw,fps,height):
    """Never convert an entrance, a partial view or a standing interval into a seat."""
    n = len(points)
    if (not 12<=fps<=120 or n<2*fps or points.shape!=(n,12,3) or raw.shape!=(n,24,3,3)
            or not np.isfinite(points).all() or not np.isfinite(raw).all()
            or not ((np.abs(raw[:,1:3,2,1])<.38) & (raw[:,4:6,2,1]>.88)).all()):
        return
    visible = (points[:,:,2]>.56).reshape(n,6,2)[:,[0,3,4,5]].all(1)
    shoulder,hip,knee,ankle = points[:,:,:2].reshape(n,6,2,2)[:,[0,3,4,5]].transpose(1,0,2,3)
    torso = hip[:,:,1]-shoulder[:,:,1]
    upper,lower = knee-hip,ankle-knee
    folded = ((torso>max(15.,.06*height)) & (abs(upper[:,:,1])<.50*torso)
              & (abs(upper[:,:,0])<1.1*torso) & (lower[:,:,1]>.62*torso)
              & (lower[:,:,1]<1.55*torso) & (abs(lower[:,:,0])<.52*torso))
    both = visible.all(1)
    if (not visible.any(1).all() or (visible & ~folded).any() or both.mean()<.70
            or min(w.mean() for w in np.array_split(both,3))<.45):
        return
    return float(np.median(torso[visible]))


def _project(clip,xyz,size):
    q = xyz@clip[:,:3,:3].transpose(0,2,1)+clip[:,None,:3,3]
    z = np.einsum('tij,tj->ti',xyz,clip[:,3,:3])+clip[:,None,3,3]
    if z.min()<.1:
        return
    return (q[:,:,:2]/z[:,:,None]*[1.,-1.]+1.)*(.5*np.array(size))


def _anchor(clip,offsets,points,size):
    """Fit one XY location on the surveyed plane across all exposures."""
    trusted = points[:,:,2]>.56
    trusted[:,2:6] = False
    ray = (2.*points[:,:,:2]/np.asarray(size)-1.)*[1.,-1.]
    planes = (clip[:,None,:2]-ray[:,:,:,None]*clip[:,None,3:4])[trusted]
    basis = planes[:,:,:2].reshape(-1,2)
    rhs = -(planes@np.c_[offsets[trusted],np.ones(trusted.sum())][:,:,None]).ravel()
    xy,_,rank,_ = np.linalg.lstsq(basis,rhs,rcond=None)
    if rank==2 and np.isfinite(xy).all():
        return xy


def _fit(points,raw,original,roots,clip,size,geometry,level,scale,windows,*,continuous=False):
    rest,vertices,groups = geometry
    frame = np.median(raw,0)
    forward = frame[0,:,2].copy()
    forward[2] = 0.
    if np.linalg.norm(forward)<.5:
        return
    forward /= np.linalg.norm(forward)
    across = np.cross(_UP,forward)
    upright = np.column_stack((across,_UP,forward))
    if (raw[:,0,:,0]@across<.88).mean()>.12:
        return
    target = original.copy()
    # The stock rigid trunk shares one orientation from hips through collar.
    # Preserve the original movement of the head, elbows and wrists.
    target[:,[0,3,6,9,12,13,14]] = upright
    # A rectangular torso needs clearance at the inside of the upper arm.
    # Apply a small outward correction through the take. The forearm
    # and head keep their independent angular motion.
    for j in (16,17):
        away = across if j==16 else -across
        vec = target[:,j]@(rest[j+2]-rest[j])
        vec /= np.linalg.norm(vec,axis=1)[:,None]
        extension = float((vec@away).min())
        if extension<(.50 if continuous else .42):
            if extension<.16:
                return
            amount = (.50 if continuous else .46)-extension
            for i,v in enumerate(vec):
                change = align(v,v+amount*away)
                target[i,j] = change@target[i,j]
                if continuous:
                    target[i,j+2] = change@target[i,j+2]
        if continuous:
            # Check the full rigid forearm against the trunk, not the wrist alone.
            elbow = upright@(rest[j]-rest[0]) + target[:,j]@(rest[j+2]-rest[j])
            forearm = (vertices[groups==j+2]-rest[j+2])@target[:,j+2].transpose(0,2,1)
            local = (elbow[:,None]+forearm)@upright
            trunk = vertices[groups==0]-rest[0]
            gap = np.maximum(local-trunk.max(0),trunk.min(0)-local).clip(0.)
            if np.min(np.linalg.norm(gap,axis=2))<.04:
                for i,v in enumerate(target[:,j+2]@(rest[j+4]-rest[j+2])):
                    v /= np.linalg.norm(v)
                    target[i,j+2] = align(v,v+.16*away)@target[i,j+2]
    torso = (vertices[groups==0]-rest[0])@upright.T
    clearance = float(-torso[:,2].min())
    measured = _positions(original,roots,rest)[:,_JOINTS]
    initial = _project(clip,measured,size)
    if initial is None:
        return
    visible = points[:,:,2]>.56
    previous = np.linalg.norm(initial-points[:,:,:2],axis=-1)
    if not np.isfinite(previous[visible]).all():
        return
    candidates = []
    # Fit the reference shin sole to the ground and let both source
    # intervals select one compatible seat height.
    for height in np.linspace(.37,.46,7):
        z = level+height+clearance+.001
        for j in range(2):
            hip,knee,ankle = 1+j,4+j,7+j
            thigh = rest[knee]-rest[hip]
            calf = rest[ankle]-rest[knee]
            shin = align(upright@calf,frame[knee]@calf)@upright
            bottom = ((vertices[groups==knee]-rest[knee])@shin.T)[:,2].min()
            dz = level+.003-bottom-z-(upright@(rest[hip]-rest[0]))[2]
            direction = frame[hip]@thigh
            direction[2] = 0.
            if direction@forward<.22 or abs(dz)>.4*np.linalg.norm(thigh):
                return
            direction *= np.sqrt(thigh@thigh-dz*dz)/np.linalg.norm(direction)
            target[:,hip] = align(upright@thigh,direction+dz*_UP)@upright
            target[:,knee] = shin
            target[:,ankle] = target[:,10+j] = upright
        offsets = _positions(target,np.broadcast_to([0.,0.,z],roots.shape),rest)[:,_JOINTS]
        xy = _anchor(clip,offsets,points,size)
        if xy is None:
            continue
        center = np.r_[xy,z]
        uv = _project(clip,offsets+np.r_[xy,0.],size)
        if uv is None or not np.isfinite(uv).all():
            continue
        error = np.linalg.norm(uv-points[:,:,:2],axis=-1)
        if continuous:
            before,after = previous[visible],error[visible]
            hips = visible[:,6:8]
            if (after.mean()>min(.22*scale,.85*before.mean())
                    or np.quantile(after,.90)>min(.40*scale,.85*np.quantile(before,.90))
                    or np.quantile(error[:,6:8][hips],.90)>.22*scale
                    or any(error[w][visible[w]].mean()>=previous[w][visible[w]].mean()
                           for w in np.array_split(np.arange(len(points)),3))):
                continue
        elif (np.quantile(error[visible],.90)>.31*scale or np.mean(error[visible])>.20*scale
                or any(error[w][visible[w]].mean()>=previous[w][visible[w]].mean() for w in windows)):
            continue
        candidates.append((float(np.mean(error[visible])),center,target.copy(),float(height),forward))
    if candidates:
        return min(candidates,key=lambda row: row[0])


def _runs(entries,shot,data):
    from .previs_source_joints import observations
    from .previs_prop_scene import _locked
    runs = []
    size = data['width'],data['height']
    for _,rig,_,actor in entries:
        animation = rig.animation_data
        if (rig.parent or rig.constraints or _locked(rig) or not animation or not animation.action
                or animation.action.users>1 or animation.nla_tracks or animation.drivers
                or rig.get('octap_block_preset')!='REFERENCE'
                or any(rig.get(key) for key in ('octap_custom_character','octap_fixed_support',
                                               'octap_seated_contact_id','octap_rigify_native'))
                or len(actor.get('source_person_ids',()))!=1
                or any(actor.get(key) for key in ('hand_supports','seat_event','support','schematic',
                                                  'presence','seated_profile','continuity_subject','raw_segments'))):
            return
        with np.load(actor['data'],allow_pickle=False) as pose:
            indices,raw = pose['indices'],pose['world_rotations']
        if (len(indices)<2 or indices[0]<0 or indices[-1]>=shot['end']-shot['first']
                or not np.all(np.diff(indices)==1)):
            return
        points = observations(shot,actor,size,data['fps'])[indices,5:17]
        runs.append((rig,indices+shot['first']+1,points,raw))
    runs.sort(key=lambda r: r[1][0])
    if any(b[1][0]<=a[1][-1]+data['fps'] for a,b in zip(runs,runs[1:])):
        return
    return runs


def _sample(context,cam,runs,size):
    from .previs_seated_contact import _body
    from .previs_finish_ground import _mesh_samples
    geometry = _body(runs[0][0])
    rotations,roots,matrices = [],[],[]
    for rig,frames,points,_ in runs:
        bind = np.array([rig.data.bones[n].matrix_local.to_3x3() for n in base_bodies.NAMES])
        bones = [rig.pose.bones[n] for n in base_bodies.NAMES]
        if (not np.allclose(_body(rig)[0],geometry[0]) or len(list(_mesh_samples(rig)))!=1
                or any(b.rotation_mode!='QUATERNION' or b.constraints for b in bones)):
            return
        for frame in frames:
            context.scene.frame_set(int(frame))
            if (rig.hide_render or not np.allclose(np.asarray(rig.matrix_world)[:3,:3],np.eye(3),atol=1.e-5)
                    or not np.allclose(rig.pose.bones['motion_root'].rotation_quaternion,(1.,0.,0.,0.),atol=1.e-5)):
                return
            graph = context.evaluated_depsgraph_get()
            view = cam.calc_matrix_camera(graph,x=size[0],y=size[1])@cam.matrix_world.inverted()
            matrices.append(np.asarray(view))
            rotations.append(np.asarray([b.matrix.to_3x3() for b in bones])@bind.transpose(0,2,1)@base_bodies.MODEL_TO_BODY)
            roots.append(np.asarray(rig.matrix_world@bones[0].head))
    return np.asarray(rotations),np.asarray(roots),np.asarray(matrices),geometry


def _write(scene,rig,frames,rotations,center,*,continuous=False):
    from mathutils import Matrix, Vector
    from .previs_geometry import PARENTS
    from .previs_finish_ground import _insert
    keys = []
    bones = [rig.pose.bones[n] for n in base_bodies.NAMES]
    bind = [np.asarray(b.bone.matrix_local)[:3,:3] for b in bones]
    previous = {}
    for f,r in zip(frames,rotations):
        scene.frame_set(int(f))
        delta = rig.delta_location + Vector(center) - rig.matrix_world@bones[0].head
        world = r@base_bodies.MODEL_TO_BODY.T
        values = []
        for j in range(20 if continuous else 18):
            relative = world[j] if not j else world[PARENTS[j]].T@world[j]
            q = Matrix(bind[j].T@relative@bind[j]).to_quaternion()
            q.make_compatible(previous.get(j,bones[j].rotation_quaternion))
            previous[j] = q
            values.append((bones[j],q))
        keys.append((int(f),delta,values))
    _insert(rig,keys)


def _verify(context,entries,runs,center,level,height,forward):
    """Check both loaded soles, the actual trunk and an empty support volume on every exposure."""
    from mathutils.bvhtree import BVHTree
    from . import previs_finish_ground as ground
    from . import previs_finish_collision as collision
    from .agent_restore_animation import _ContactExposure
    scene = context.scene
    shot = entries[0][2]
    floor = ground._floor(scene,shot['id'],{})
    support = ground._ground_object(scene,shot['id'])
    if not support:
        return
    across = np.cross(_UP,forward)
    base = center.copy()
    base[2] = level
    footprint = np.array([base+x*across+y*forward for x,y in ((-.17,-.20),(.17,-.20),(.17,.04),(-.17,.04))])
    if not np.allclose(floor.at(footprint),level,atol=.0005):
        return
    corners = np.vstack([footprint,footprint+height*_UP])
    faces = [(3,2,1,0),(4,5,6,7)]+[(i,(i+1)%4,(i+1)%4+4,i+4) for i in range(4)]
    seat = BVHTree.FromPolygons(corners.tolist(),faces)
    bounds = np.stack([corners.min(0),corners.max(0)])
    present = {}
    for rig,frames,_,_ in runs:
        samples = list(ground._mesh_samples(rig))
        mesh = samples[0][0]
        trunk = mesh.vertex_groups['hips'].index
        ids = [v.index for v in mesh.data.vertices if any(g.group==trunk and g.weight>.9 for g in v.groups)]
        if not ids:
            return
        present.update({int(i):(rig,samples,ids) for i in frames})
    # The seat remains in place under occlusion. Check the full cut even when
    # no wearer is exposed, and reject the layout if another person crosses it.
    for frame in range(shot['first']+1,shot['end']+1):
        scene.frame_set(frame)
        exposure = _ContactExposure(context)
        wearer = None
        targets = [(seat,bounds)]
        if frame in present:
            rig,samples,ids = present[frame]
            wearer = samples[0][0]
            point = np.asarray(rig.matrix_world@rig.pose.bones['hips'].head)
            soles,bottom,_ = ground._world_skin(context,samples,floor)
            if (np.linalg.norm(point-center)>.002 or not np.isfinite(bottom) or bottom<0.
                    or not np.allclose(soles[:,2]-floor.at(soles),.003,atol=.002)):
                return
            body = exposure.evaluated_surface(wearer)
            if (not body or not np.isclose(np.asarray(body[1])[ids,2].min(),level+height+.001,atol=.001)
                    or exposure.overlap(seat,body[0])):
                return
            targets.append((body[0],body[2]))
        for obj in exposure.visible:
            if obj==support or obj==wearer:
                continue
            outer = collision._evaluated_bounds(obj,exposure.graph)
            for tree,box in targets:
                if not collision._touching_bounds(box,outer):
                    continue
                other = exposure.evaluated_surface(obj)
                if other and exposure.overlap(tree,other[0]):
                    return
    return True


def _seat(context,entries,data):
    from . import previs_finish_ground as ground
    from .previs_finish_collision import scan
    from .previs_stage_scene import _new_piece
    from .compat import solid_material
    camera,_,shot,actor = entries[0]
    runs = _runs(entries,shot,data)
    if not runs:
        return
    continuous = len(runs)==1
    if continuous:
        _,ticks,points,raw = runs[0]
        if ticks[0]!=shot['first']+1 or ticks[-1]!=shot['end']:
            return
        scale = _fixed_witness(points,raw,data['fps'],data['height'])
    else:
        scale = _evidence([(p,r) for _,_,p,r in runs],data['fps'],data['height'])
    if not scale:
        return
    scene = context.scene
    size = data['width'],data['height']
    floor = ground._floor(scene,shot['id'],{})
    if not floor.surface:
        return
    sampled = _sample(context,camera,runs,size)
    if sampled is None:
        return
    rotations,roots,matrices,geometry = sampled
    heights = floor.at(roots)
    if not np.isfinite(heights).all() or np.ptp(heights)>.002:
        return
    level = float(np.median(heights))
    bounds = np.cumsum([0]+[len(row[1]) for row in runs])
    windows = [slice(i,j) for i,j in zip(bounds,bounds[1:])]
    result = _fit(np.concatenate([r[2] for r in runs]),np.concatenate([r[3] for r in runs]),
                  rotations,roots,matrices,size,geometry,level,scale,windows,continuous=continuous)
    if result is None:
        return
    error,center,target,height,forward = result
    frames = {str(shot['id']):np.concatenate([r[1] for r in runs])}
    with ExitStack() as stack:
        trials = []
        for (rig,ticks,_,_),span in zip(runs,windows):
            test = stack.enter_context(ground._GroundActionTrials(scene,rig,rig.pose.bones))
            test.bind(test.copy(test.original))
            trials.append(test)
            _write(scene,rig,ticks,target[span],center,continuous=continuous)
        if not _verify(context,entries,runs,center,level,height,forward):
            return
        check = scan(context,entries,data,frames_by_shot=frames)[str(shot['id'])]
        if check.get('unmeasured') or check.get('contacts'):
            return
        bearing = center-.08*forward
        bearing[2] = level+.5*height
        piece = _new_piece(scene,shot,'坐凳','seat',bearing,(.34,.24,height),
                           solid_material('坐凳',(.18,.20,.22,1.)),yaw=float(np.arctan2(-forward[0],forward[1])))
        piece['octap_previs_seat_actor'] = str(actor['id'])
        for trial in trials:
            trial.rig['octap_seated_contact_id'] = piece.name
            trial.commit(trial.animation.action)
    return dict(actor=str(actor['id']),shot=str(shot['id']),seat=piece.name,projected_error_px=error)


def _linked(shot,actors,evidence):
    """Both identity and the background role must agree across every returning run."""
    if len(actors)<2 or any(len(a.get('source_person_ids',()))!=1 for a in actors):
        return False
    sid = str(shot['id'])
    owner = str(actors[0]['id'])
    if any(str(a['id'])!=owner for a in actors):
        return False
    tracks = {str(a['source_person_ids'][0]) for a in actors}
    if len(tracks)!=len(actors) or any(str(p.get('actor'))==owner for p in shot.get('held_props',())):
        return False
    roles = [row for row in (shot.get('stage_roles') or {}).get('actors',())
             if str(row.get('actor'))==owner]
    if (len(roles)!=len(tracks) or any(row.get('role')!='background' for row in roles)
            or {str(t) for row in roles for t in row.get('tracks',())}!=tracks):
        return False
    matched = {i for i,node in enumerate(evidence.get('nodes',()))
               if str(node.get('shot'))==sid and str(node.get('track')) in tracks}
    return len(matched)==len(tracks) and any(matched.issubset(g) for g in evidence.get('groups',()))


def install(context,cast,data,path):
    from pathlib import Path
    from zipfile import BadZipFile
    from .storage import read_json
    if (data.get('motion_profile')!='SIMPLIFIED' or data.get('block_model')!='REFERENCE'
            or any(data.get('cast_signature') or ())):
        return []
    groups = {}
    for row in cast:
        camera,rig,shot,actor = row
        if (len(shot.get('actors',()))<4 or not shot.get('stage_roles') or shot['end']-shot['first']>600
                or any(shot.get(k) for k in ('contact_groups','fixed_support','near_seats','foot_contact_mode',
                                             'hand_detail','detail_proxy','vehicle_view','stack_contact'))):
            continue
        groups.setdefault((str(shot['id']),str(actor['id'])),[]).append(row)
    if not groups:
        return []
    evidence = read_json(Path(path).parent/'cast-evidence.json',{}) or {}
    scene = context.scene
    saved = scene.frame_current,scene.frame_subframe
    results = []
    try:
        for entries in groups.values():
            if len(entries)==1:
                if not _continuous_background(entries[0][2],entries[0][3]):
                    continue
            elif not _linked(entries[0][2],[entry[3] for entry in entries],evidence):
                continue
            try:
                fitted = _seat(context,entries,data)
            except (KeyError,OSError,ValueError,IndexError,BadZipFile,EOFError,np.linalg.LinAlgError):
                continue
            if fitted:
                results.append(fitted)
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
    return results
