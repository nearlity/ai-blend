"""Support a continuously observed seated occupant on its own rigid chair."""
import numpy as np

from .previs_block_motion import align
from .previs_deck_contact import _positions
from .previs_seat_parallax import stationary_elevation, behind_shell


def _place_cushion(roots, shell_offset, hinge, right, forward, width, reach, z, head, cameras):
    bounds = np.array([[-.17*width,.17*width],[.25*reach,.77*reach]])
    axes = np.stack([right,forward])
    base = np.broadcast_to(hinge, roots.shape).copy() - shell_offset
    base[:,2] = z
    uv = (roots-base) @ axes.T
    result = np.clip(uv,bounds[:,0],bounds[:,1])
    if cameras is None:
        return base + result @ axes
    for i,cam in enumerate(cameras):
        ray = head[i]-cam[:3,3]
        depth = -ray @ cam[:3,2]
        if depth < .1:
            continue
        # Within the cushion choose the support nearest the measured head ray.
        # The two ray planes constrain framing; the weak final rows discourage
        # a gratuitous slide along the cushion when the viewing angle is flat.
        planes = cam[:3,:2].T + np.outer((ray @ cam[:3,:2])/depth,cam[:3,2])
        a = np.vstack([planes @ axes.T,.10*np.eye(2)])
        b = np.r_[planes @ (roots[i]-base[i]), .10*uv[i]]
        candidates = [np.clip(np.linalg.lstsq(a,b,rcond=None)[0],bounds[:,0],bounds[:,1])]
        for j in (0,1):
            k = 1-j
            for v in bounds[j]:
                pos = np.empty(2)
                pos[j] = v
                pos[k] = np.clip((a[:,k] @ (b-v*a[:,j]))/(a[:,k] @ a[:,k]), *bounds[k])
                candidates.append(pos)
        result[i] = min(candidates, key=lambda x: np.linalg.norm(a @ x-b))
    return base + result @ axes


def fit(rotations, roots, rest, vertices, groups, hinge, forward, width, reach, floor, fps, cameras=None, fixed_support=False, anchor_xy=None):
    """Keep the upper-body performance and solve the two rigid legs to the support."""
    if len(roots) < max(5, round(.35*fps)):
        return None
    up = np.array([0., 0., 1.])
    forward = np.asarray([*forward[:2], 0.], dtype=float)
    forward /= max(np.linalg.norm(forward), 1.e-9)
    right = np.cross(up, forward)
    neutral = np.column_stack((right, up, forward))
    # A face may project beside a chair in a different row. Require more than
    # an isolated hip near its cushion before imposing a physical support.
    across = (roots-hinge) @ right
    along = (roots-hinge) @ forward
    distance = np.hypot(np.maximum(abs(across)-.5*width, 0.),
                        np.maximum.reduce([-along, along-reach, np.zeros(len(roots))]))
    span = max(width,reach)
    if not fixed_support and (np.quantile(distance,.80) > .73*span or distance.max() > 1.20*span):
        return None
    torso = vertices[groups == 0] - rest[0]
    if not len(torso) or min(np.count_nonzero(groups == j) for j in (4,5)) == 0:
        return None
    shell = np.einsum('tij,vj->tvi', rotations[:,0], torso)
    base_z = shell[:,:,2].min(1)
    if not fixed_support and np.max(abs(roots[:,2]+base_z-hinge[2])) > .58*reach:
        return None
    low = shell[:,:,2] < base_z[:,None]+.055
    bearing = (shell*low[:,:,None]).sum(1) / low.sum(1)[:,None]
    # Keep the sitting surface inside the actual horizontal cushion while
    # allowing small observed weight shifts, independently of camera movement.
    head = _positions(rotations, roots, rest)[:,15]
    placed = _place_cushion(roots,bearing,hinge,right,forward,width,reach,hinge[2]-base_z,head,cameras)
    if fixed_support:
        # Keep the pelvis anchored while its rigid shell rocks on the cushion.
        # Switching between the two lowest shell corners must not move the root.
        axes = np.stack([right[:2],forward[:2]])
        offsets = bearing[:,:2] @ axes.T
        low = np.array([-.45*width,.06*reach])-offsets.min(axis=0)
        high = np.array([.45*width,.94*reach])-offsets.max(axis=0)
        if np.any(low > high):
            return None
        origin = np.median(placed[:,:2],axis=0) if anchor_xy is None else anchor_xy
        median = (origin-hinge[:2]) @ axes.T
        placed[:,:2] = hinge[:2]+np.clip(median,low,high) @ axes
    result = rotations.copy()
    pos = _positions(result, placed, rest)
    for hip,knee,ankle,toe in ((1,4,7,10),(2,5,8,11)):
        shin = neutral @ (rest[ankle]-rest[knee])
        shin_rot = align(shin,-up) @ neutral
        # The reference actor's shoe is modelled into the shin. Read that
        # actual sole, rather than treating the ankle joint as the floor.
        lowest = ((vertices[groups == knee]-rest[knee]) @ shin_rot.T)[:,2].min()
        knee_z = floor - lowest
        upper = rest[knee]-rest[hip]
        length = np.linalg.norm(upper)
        dz = knee_z - pos[:,hip,2]
        if np.max(abs(dz)) > .80*length:
            return None
        horizon = np.sqrt(np.maximum(0., length*length-dz*dz))
        for i, direction in enumerate(horizon[:,None]*forward + dz[:,None]*up):
            result[i,hip] = align(neutral @ upper, direction) @ neutral
        result[:,knee] = shin_rot
        result[:,ankle] = neutral
        result[:,toe] = neutral
    return result, placed


def _body(rig):
    from . import base_bodies, previs_characters
    rest = np.array([rig.data.bones[name].head_local[:] for name in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    with np.load(previs_characters.block_path('REFERENCE'), allow_pickle=False) as body:
        vertices = (body['vertices'] @ base_bodies.MODEL_TO_BODY) * base_bodies.starter_height()
        groups = body['weights'].argmax(1)
    return rest, vertices, groups


def _occupied_support(objects, rows, hinge, forward, width, source, shot_id):
    """Reuse a measured, unoccupied seat at the triangulated position when one exists."""
    candidates = []
    for obj in objects:
        if obj == source or not obj.get('octap_previs_stationary_seat') or obj.get('octap_previs_seat_actor'):
            continue
        mat = np.asarray(obj.matrix_basis)
        if (np.dot(mat[:2,1],forward[:2]) > .80 and abs(mat[2,3]-hinge[2]) < .06
                and abs(obj['octap_seat_width']-width) < .15*width):
            candidates.append((np.linalg.norm(mat[:2,3]-hinge[:2]),obj['octap_previs_seat_id'],obj))
    for row in rows:
        if (str(row.get('shot_id')) != str(shot_id) or not row.get('seat_model') or row.get('seat_occupant')
                or np.dot(row['seat_facing'],forward[:2]) < .80 or abs(row['seat_origin'][2]-hinge[2]) >= .06
                or abs(row['seat_model']['width']-width) >= .15*width):
            continue
        candidates.append((np.linalg.norm(np.asarray(row['seat_origin'][:2])-hinge[:2]),row['id'],row))
    if candidates:
        distance,_,support = min(candidates,key=lambda item:item[:2])
        if distance < .45*width:
            return support
    return None


def _assign_seat(scene, objects, front, support, hinge, actor_id):
    if isinstance(support,dict):
        support['seat_occupant'] = actor_id
        seat_id = support['id']
    else:
        if support is None:
            support = front.copy()
            support.name = front.name+' · 后排坐席'
            scene.collection.objects.link(support)
            objects.add(support)
            support.location = hinge
            support['octap_previs_seat_id'] = front['octap_previs_seat_id']+':occupied'
            del support['octap_previs_seat_track']
            support['octap_previs_seat_evidence'] = 'occupant_behind_measured_shell'
        support['octap_previs_seat_actor'] = actor_id
        seat_id = support['octap_previs_seat_id']
    front['octap_previs_seat_actor'] = ''
    return seat_id


def apply_cast(context, cast, furniture, camera, rigs, blockout, shot, fps, shot_frames):
    from . import previs_scene
    from .previs_seat_occlusion import align_occupied_floor, align_revealing_back
    import json
    from . import blockout_seat
    shot_id = shot['id']
    cabins = {}
    for actor_id, (created, actor, rotations, roots, frames, first, end, cameras) in cast.items():
        seats = [o for o in furniture if o.get('octap_previs_seat_actor') == actor_id]
        if not seats:
            continue
        rig = created['armature']
        seats.sort(key=lambda o:(np.median(np.linalg.norm(roots[:,:2]-np.asarray(o.location)[:2],axis=1)),
                                 o['octap_previs_seat_id']))
        geometry = _body(rig)
        cabins[actor_id] = (seats,geometry,None)
        for seat in seats:
            if (seat.get('octap_previs_seat_evidence') != 'occupant_and_shaped_shell'
                    or seat.get('octap_observed_outlines',0) < 5 or not seat.get('octap_previs_seat_track')):
                continue
            world = np.asarray(seat.matrix_basis)
            hinge, forward = world[:3,3].copy(), world[:3,1]
            width, reach = seat['octap_seat_width'], seat['octap_seat_reach']
            floor = seat['octap_previs_seat_floor_z']
            track = json.loads(seat['octap_previs_seat_track'])
            indices = np.searchsorted(shot_frames,frames)
            anchor = behind_shell(actor['seated_profile'],track,context.scene.render.resolution_x,indices,
                                  rotations,roots,geometry[0],cameras,hinge,width)
            support = None
            if anchor is not None:
                hinge[:2] = anchor-.5*reach*forward[:2]
                support = _occupied_support(furniture,blockout['objects'],hinge,forward,width,seat,shot_id)
                if isinstance(support,dict):
                    hinge = np.asarray(support['seat_origin']).copy()
                    forward = np.array([*support['seat_facing'],0.])
                elif support is not None:
                    mat = np.asarray(support.matrix_basis)
                    hinge,forward = mat[:3,3].copy(),mat[:3,1]
                level = blockout_seat.ground_level(blockout,shot_id,hinge[:2])
                if level is None or abs(level-floor) > .002:
                    continue
            rise = stationary_elevation(actor['seated_profile'],rotations,roots,*geometry,hinge,forward,
                                        width,reach,cameras,anchor)
            if rise is None:
                continue
            if any(str(row.get('shot_id')) == str(shot_id) and row.get('cabin_seat_floor')
                   for row in blockout['objects']):
                if rise > .04:
                    continue
                rise = 0.
            hinge[2] += rise
            proposed = fit(rotations,roots,*geometry,hinge,forward,width,reach,floor+rise,fps,cameras,
                           fixed_support=True,anchor_xy=anchor)
            if proposed is not None and align_occupied_floor(
                    context.scene,blockout,shot_id,furniture,camera,rigs,rig,floor,rise,frames):
                seat_id = seat['octap_previs_seat_id']
                if anchor is not None:
                    seat_id = _assign_seat(context.scene,furniture,seat,support,hinge,actor_id)
                    observation = seat.get('octap_previs_seat_observation_index',-1)
                    if 0 <= observation < len(shot['near_seats']):
                        align_revealing_back(context.scene,camera,seat,shot['near_seats'][observation],
                                             actor['seated_profile'],shot_frames,blockout,shot_id)
                cabins[actor_id] = (seats,geometry,(seat_id,proposed))
                break
    # Calibrate the common support before seating any other occupants on it.
    for actor_id,(seats,geometry,adaptation) in cabins.items():
        created,_,rotations,roots,frames,first,end,cameras = cast[actor_id]
        rig = created['armature']
        if adaptation is None:
            for seat in seats:
                world = np.asarray(seat.matrix_basis)
                adapted = fit(rotations,roots,*geometry,world[:3,3],world[:3,1],
                              seat['octap_seat_width'],seat['octap_seat_reach'],
                              seat['octap_previs_seat_floor_z'],fps,cameras)
                if adapted is not None:
                    adaptation = (seat['octap_previs_seat_id'],adapted)
                    break
        if adaptation is None:
            continue
        seat_id,adapted = adaptation
        previous = rig.animation_data.action
        previs_scene.bake(context,rig,*adapted,frames)
        previs_scene._visibility([rig],first,end)
        rig['octap_seated_contact_id'] = seat_id
        if previous.users == 0:
            import bpy
            bpy.data.actions.remove(previous)
