"""Cast an observed hand insert onto the same editable character as the adjacent shot."""
import numpy as np

from .previs_detail_hand import _align, _axes, _hand_shape, _rig_points, _thumb_roll, _unit


def _directions(delta, depth_fraction, matrices):
    length = np.linalg.norm(delta,axis=1)
    v = np.column_stack((delta[:,0],-delta[:,1],depth_fraction*length))
    v /= np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
    return np.einsum('tij,tj->ti',matrices[:,:3,:3],v)


def fit(rest, verts, weights, side, uv, matrices, ks):
    enter, wrist, palm, fingertip, thumb = np.moveaxis(uv,1,0)
    sh, el, wr, kn = (i+side for i in (16,18,20,22))
    shape = _hand_shape(rest,verts,weights,side)
    if shape['rigid']:
        # Frame the native forearm from the border to the observed palm.
        # Its flat end already serves as the hand on the block character.
        anchor = palm
        end = shape['end']
        span = enter-palm
        measured_length = np.linalg.norm(end-rest[el])
    else:
        tip,thumb_offset = shape['index'],shape['thumb']
        anchor = wrist
        end = rest[wr]
        span = fingertip-wrist
        measured_length = .94*np.linalg.norm(tip)
    # Choose the scale once across the insert. An imprecise finger may move,
    # but must not cause the character or the camera to pump toward the lens.
    pixels = np.linalg.norm(span,axis=1)
    focal = ks[:,0,0]
    distance = float(np.median(measured_length*focal/np.maximum(pixels,1.)))
    screen = (anchor-ks[:,:2,2])/ks[:,[0,1],[0,1]]
    local = np.column_stack((screen[:,0],-screen[:,1],-np.ones(len(screen))))*distance
    goals = matrices[:,:3,3]+np.einsum('tij,tj->ti',matrices[:,:3,:3],local)
    fingers = _directions(fingertip-wrist,.25,matrices)
    thumbs = _directions(thumb-wrist,.52,matrices)
    upstream = _directions(enter-anchor,-.12,matrices)
    count = len(uv)
    rotations = np.empty((count,24,3,3)); roots = np.empty((count,3))
    roll = None
    for i in range(count):
        cam_up, cam_back = matrices[i,:3,1], matrices[i,:3,2]
        side_axis = (-1 if side==0 else 1)*upstream[i]
        upright = cam_up if abs(side_axis@cam_up)<.85 else cam_back
        body = _axes(side_axis,upright)
        arm_forward = -upstream[i]
        shoulder_dir = _unit(upstream[i]-.1*cam_up-.08*cam_back)
        elbow = goals[i]+upstream[i]*np.linalg.norm(rest[el]-end)
        shoulder = elbow+shoulder_dir*np.linalg.norm(rest[sh]-rest[el])
        roots[i] = shoulder-body@(rest[sh]-rest[0])
        rotations[i] = body
        upper = _align(body@(rest[el]-rest[sh]),elbow-shoulder,cam_back)@body
        lower = _align(upper@(end-rest[el]),arm_forward,cam_back)@upper
        rotations[i,sh],rotations[i,el] = upper,lower
        hand = lower
        if not shape['rigid']:
            hand = _axes(fingers[i],thumbs[i])@_axes(tip,thumb_offset).T
            hand,roll = _thumb_roll(hand,goals[i],shape,thumb[i],matrices[i],ks[i],roll)
        rotations[i,wr] = rotations[i,kn] = hand
    return rotations, roots


def camera_context(shot, continuity, blockout, camera):
    """Only an uncalibrated insert without measured subjects or set anchors can be reframed."""
    from .storage import read_json
    sid = str(shot['id'])
    if (shot.get('actors') or shot.get('partials') or shot.get('detail_proxy')
            or shot.get('vehicle_observations') or not shot.get('quality')):
        return None
    detail = shot.get('hand_detail', {})
    if (detail.get('torso_facing') and detail.get('torso_facing_source') not in ('user_confirmed', 'user_reference')):
        return None
    if 'intrinsics_frames' in camera:
        lenses = camera['intrinsics_frames']
        if not np.allclose(lenses, lenses[0], rtol=1.e-5, atol=1.e-5):
            return None
    report = read_json(shot['quality'], {}) or {}
    if (report.get('algorithm') != 'registered-depth-lens-v6' or report.get('metric_scale_known') is not False
            or report.get('intrinsics_policy') != 'constant per shot' or report.get('lens_observations')):
        return None
    view = next((v for v in continuity.get('views', []) if str(v.get('shot')) == sid), {})
    returns = continuity.get('registered_returns') or {}
    if (view.get('visible') or view.get('context_locations') or sid in returns
            or any(str(r.get('owner')) == sid for r in returns.values())):
        return None
    objects = [obj for obj in (blockout or {}).get('objects', [])
               if str(obj.get('shot_id')) in ('None', sid)]
    if any(obj.get('name') not in ('地面', '背景占位') for obj in objects):
        return None
    return {'backdrop': next((obj['location'] for obj in objects if obj.get('name')=='背景占位'), None)}


def _insert_lens(cam, rays, arm_length, shoulder_width, height, backdrop):
    """Choose one lens/distance gauge, keeping the source rotation and motion curves."""
    from .compat import action_curves
    depth = float(np.median([row[2] for row in rays]))
    viewing_axes = np.array([row[0][:3,2] for row in rays])
    if depth > 2.*arm_length or np.min(viewing_axes@viewing_axes[len(rays)//2]) < np.cos(np.deg2rad(15.)):
        return 0., 1., np.zeros(3)
    retreat = arm_length + .5*shoulder_width
    factor = 1. + retreat/depth
    mid = rays[len(rays)//2][0]
    backward = mid[:3,2]
    shift = retreat
    if backdrop is not None:
        bg_depth = (mid[:3,3]-np.asarray(backdrop))@backward
        # A static displacement holds the unmeasured backdrop's projected size.
        # An arbitrarily distant silhouette must not dictate the shot position.
        shift = np.clip((factor-1.)*bg_depth, retreat, retreat+height)
    offset = backward*shift
    cam.delta_location = offset.tolist()
    original = cam.data.lens
    if cam.data.animation_data and cam.data.animation_data.action:
        for curve in action_curves(cam.data.animation_data.action):
            if curve.data_path == 'lens':
                for key in curve.keyframe_points:
                    key.co.y *= factor
                    key.handle_left.y *= factor
                    key.handle_right.y *= factor
                curve.update()
    cam.data.lens = original*factor
    cam['octap_previs_insert_lens_source'] = 'editable monocular framing estimate'
    cam['octap_previs_source_lens_mm'] = original
    cam['octap_previs_insert_lens_factor'] = factor
    cam['octap_previs_insert_dolly'] = shift
    return retreat, factor, offset


def _sheet_color(made, actor, blue):
    """Distinguish the stock arm from neutral props without assigning an identity."""
    rig = made['armature']
    if (actor.get('identity_source') != 'unknown' or actor.get('color_id') is not None
            or actor.get('display_color_id') is not None or rig.get('octap_generated_custom_cast')
            or rig.get('octap_custom_character') or rig.get('octap_block_preset') != 'REFERENCE'):
        return
    meshes = [o for o in made['objects'] if o.type == 'MESH']
    if len(meshes) != 1 or meshes[0].data.users != 1 or not meshes[0].data.materials:
        return
    obj = meshes[0]
    body = obj.data.materials[0]
    neutral = (.45, .48, .52, 1.)
    if (not body or body.users != 1 or not body.node_tree
            or not np.allclose(obj.color, neutral) or not np.allclose(body.diffuse_color, neutral)):
        return
    shaders = [n for n in body.node_tree.nodes if n.type == 'BSDF_PRINCIPLED']
    if len(shaders) != 1:
        return
    base = shaders[0].inputs.get('Base Color')
    if base is None or base.is_linked or not np.allclose(base.default_value, neutral):
        return
    # Slot 0 belongs only to this new block. Leave the light accents untouched.
    obj.color = body.diffuse_color = base.default_value = blue


def _contour_pose(context, cam, data, shot, family, model, camera_fit=None):
    """Frame the selected character's own forearm with ordinary FK and camera rays."""
    from . import previs_characters, previs_project
    from .previs_scene import bake, _visibility

    indices = data['indices']
    outlines, endpoints, wrists, confidence = (np.asarray(data[k], dtype=float) for k in
                                               ('outline_uv', 'axis_uv', 'wrist_uv', 'confidence'))
    size = np.asarray(data['size'], dtype=float)
    n = len(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or n < 2 or np.any(np.diff(indices) != 1)
            or indices[0] < 0 or indices[-1] >= shot['end']-shot['first']
            or size.shape != (2,) or (size <= 0).any()
            or outlines.ndim != 3 or outlines.shape[0] != n or outlines.shape[1] < 6 or outlines.shape[2] != 2
            or endpoints.shape != (n,2,2) or wrists.shape != (n,2) or confidence.shape != (n,)
            or not all(np.isfinite(value).all() for value in (size, outlines, endpoints, wrists, confidence))
            or (np.linalg.norm(endpoints[:,1]-endpoints[:,0],axis=1) < 2).any() or (confidence <= 0).any()):
        raise ValueError('局部前臂轮廓或腕轴无效')

    actor = shot['hand_detail']
    identity = str(actor.get('color_id') or '0')
    kind = actor.get('kind', 'BASE_1')
    if model and family != 'BLOCK':
        kind = 'BASE_2' if model in {'X_BOT', 'BASE_2'} else 'BASE_1'
    made = previs_characters.create(context, family, kind, identity, display_color_id=actor.get('display_color_id'))
    rig = made['armature']
    rest, vertices, weights = _rig_points(made)
    observed_side = actor.get('side')
    side = int(observed_side == 1)
    if observed_side not in (0, 1) and (weights[:,18] > .5).sum() < 3 < (weights[:,19] > .5).sum():
        side = 1
    if (observed_side not in (0,1) and 'grip_indices' in data and family=='BLOCK'
            and not rig.get('octap_custom_character') and (actor.get('prop_insert') or {}).get('mode')=='AUTO'):
        side = int(np.median(endpoints[:,0,0]-endpoints[:,1,0])>0.)
    shoulder, elbow, hand, knuckles = (j+side for j in (16, 18, 20, 22))
    forward = _unit(rest[hand]-rest[elbow])
    arm = weights[:,elbow] > .55
    if arm.sum() >= 3:
        section = vertices[arm]-rest[elbow]
        across = np.linalg.svd(section-np.outer(section@forward,forward), full_matrices=False)[2][0]
        if across[np.argmax(abs(across))] < 0:
            across = -across
        basis = _axes(forward, across)
        # Slightly oblique view of the real cross section retains the block's two faces.
        across = _unit(basis[:,1]*.96 + basis[:,2]*.28)
        basis = _axes(forward, across)
        native_width = float(np.ptp(section@across))
    else:
        # An unweighted limb can still be posed. Preserve the selected cast even
        # if its mesh supplies no reliable width for this shot.
        basis = _axes(forward, np.eye(3)[np.argmin(abs(forward))])
        native_width = .29*np.linalg.norm(rest[hand]-rest[elbow])
    directions = endpoints[:,1]-endpoints[:,0]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    flanks = np.column_stack((-directions[:,1], directions[:,0]))
    widths = []
    for outline, wrist, along, cross in zip(outlines, wrists, directions, flanks):
        xx, yy = (outline-wrist)@along, (outline-wrist)@cross
        # Several nearby sections suppress a crossing finger or held object.
        measures = []
        for q in np.linspace(-.10, .10, 7)*min(size):
            next_x = np.roll(xx,-1)
            hit = (xx>q) != (next_x>q)
            if not hit.any():
                continue
            values = np.sort(yy[hit]+(q-xx[hit])/(next_x[hit]-xx[hit])*(np.roll(yy,-1)[hit]-yy[hit]))
            spans = values[:len(values)//2*2].reshape(-1,2)
            if not len(spans):
                continue
            l, r = min(spans, key=lambda pair: max(pair[0],0.,-pair[1]))
            measures.append(r-l)
        if not measures:
            raise ValueError('无法测量角色前臂取景宽度')
        widths.append(np.median(measures))
    width = max(2., float(np.median(widths)))
    frames = shot['first']+indices+1
    rotations = np.empty((n,24,3,3))
    roots = np.empty((n,3))
    facing = actor.get('torso_facing', 'unknown')
    profile = facing == 'profile'
    low_reach = actor.get('reach_posture') == 'low_outward_reach'
    near_side = actor.get('near_side')
    rest_left = rest[16]-rest[17]
    body_basis = _axes(rest_left, rest[12]-rest[0])
    upright = np.array([0.,0.,1.])
    insert = actor.get('prop_insert') or {}
    track = None
    sheet = (insert.get('kind')=='sheet' and insert.get('mode')=='AUTO' and family=='BLOCK'
             and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_custom_character')
             and arm.sum()==8 and facing=='unknown' and observed_side not in (0,1))
    luggage = insert.get('kind')=='luggage'
    door = insert.get('kind')=='vehicle_door' and insert.get('mode')=='AUTO'
    if door:
        from . import previs_detail_vehicle
        track = previs_detail_vehicle.track(data)
        contact = previs_detail_vehicle.block_contact
    elif (luggage or insert.get('kind')=='umbrella') and insert.get('mode')=='AUTO':
        from . import previs_detail_forearm
        if luggage:
            track = previs_detail_forearm.track_case(data)
            contact = previs_detail_forearm.case_contact
        else:
            track = previs_detail_forearm.track_canopy(data)
            contact = previs_detail_forearm.block_contact
    use_block = track is not None and family=='BLOCK' and arm.sum()>=8 and not rig.get('octap_custom_character')
    rays = []
    for i, frame in enumerate(frames):
        context.scene.frame_set(int(frame))
        world = np.array(cam.matrix_world)
        corners = np.array(cam.data.view_frame(scene=context.scene))
        slopes = corners[:,:2]/-corners[:,2,None]
        left,bottom = slopes.min(0)
        right,top = slopes.max(0)
        focal = size[0]/(right-left)
        along, cross = directions[i], flanks[i]
        if use_block:
            ray,depth,local = contact(
                track,i,indices[i],size,slopes,along,vertices[arm]-rest[hand],forward)
            rays.append((world,ray,depth,world[:3,:3]@local))
            continue
        # Pose the arm toward the lens so the real distal side can widen in
        # perspective. A single shot scale keeps hand placement coherent.
        axis = _unit([along[0], -along[1], .27])
        transverse = np.array([cross[0], -cross[1], 0.])
        local_rotation = _axes(axis, transverse)@basis.T
        rotation = world[:3,:3]@local_rotation
        uv = wrists[i]
        ray = np.array([left+uv[0]/size[0]*(right-left), top-uv[1]/size[1]*(top-bottom), -1.])
        # Use the actual elbow-to-wrist length and perspective projection to
        # keep the elbow beyond the proximal crop, including its broad joint.
        upstream = -along
        edge = np.where(upstream>0.,size-uv,uv)
        margin = np.min(edge/np.maximum(abs(upstream), 1.e-5)) + .45*width
        elbow_offset = local_rotation@(rest[elbow]-rest[hand])
        shift = np.array([focal,-size[1]/(top-bottom)])*(elbow_offset[:2]+ray[:2]*elbow_offset[2])
        elbow_distance = elbow_offset[2]+(shift@upstream)/max(2.,margin)
        depth = max(cam.data.clip_start*1.4+.6*native_width, min(focal*native_width/width, elbow_distance))
        rays.append((world, ray, depth, rotation))
    reach_length = np.linalg.norm(rest[hand]-rest[elbow]) + np.linalg.norm(rest[elbow]-rest[shoulder])
    retreat, factor, offset = 0., 1., np.zeros(3)
    # A lateral, cropped arm can fill a wide-angle estimate even when that
    # lens would be directly in front of the offscreen chest.
    if (not sheet and track is None and camera_fit is not None and facing in ('unknown','profile')
            and np.median(abs(directions[:,0])) > .60 and not cam.get('octap_depth_support_plane')):
        retreat, factor, offset = _insert_lens(cam, rays, reach_length, np.linalg.norm(rest_left),
                                                  np.ptp(vertices[:,1]), camera_fit['backdrop'])
    arm_poses = []
    for world,ray,depth,rotation in rays:
        ray = ray.copy()
        ray[:2] /= factor
        target = world[:3,3]+offset+world[:3,:3]@(ray*(depth+retreat))
        # Register the real wrist to the source wrist. The reference block
        # extends past this pivot to its own square end.
        lower = target - rotation@(rest[hand]-rest[elbow])
        direction = rotation@forward
        up = world[:3,1]
        upper = _unit(direction*.9 - up*.15 + world[:3,2]*.18)
        shoulder_point = lower - upper*np.linalg.norm(rest[elbow]-rest[shoulder])
        # The crop observes the arm. Use the original lens viewing direction
        # for the body staging, as the offscreen shoulder is itself being solved.
        view = world[:3,2].copy()
        view[2] = 0.
        if np.linalg.norm(view) < .05:
            view = world[:3,1].copy()
            view[2] = 0.
        view = _unit(view)
        reach = upper*np.linalg.norm(rest[elbow]-rest[shoulder])+rotation@(rest[hand]-rest[elbow])
        arm_poses.append((rotation, shoulder_point, upper, reach, view, up))

    if near_side in (0, 1):
        framing_near = near_side
    else:
        # Two opposite headings satisfy the same profile observation. If
        # there is no near-side evidence, prefer the pose that reaches in
        # front of the chest. Keep that choice stable throughout the cut.
        scores = [np.cross(view,upright)@(_unit(reach)+upper)
                  for _,_,upper,reach,view,_ in arm_poses]
        framing_near = int(np.median(scores) < 0.)
    for i,(rotation,shoulder_point,upper,reach,view,up) in enumerate(arm_poses):
        if profile or retreat:
            left_axis = view if framing_near == 0 else -view
            if near_side not in (0, 1):
                # A small turn toward the task permits a neutral reach while
                # keeping the actor in profile from the source camera.
                front = np.cross(left_axis, upright)
                yaw = np.arctan2(reach@left_axis, reach@front)
                yaw = np.clip(yaw, -np.deg2rad(12.), np.deg2rad(12.))
                left_axis = left_axis*np.cos(yaw) - front*np.sin(yaw)
        elif facing in ('front','back'):
            chest = view if facing == 'front' else -view
            left_axis = np.cross(upright, chest)
        else:
            # With the torso offscreen, a neutral forward reach is a pose
            # prior. Neither the arm slope nor the selected hand measures yaw.
            left_axis = np.cross(upright,reach)
            if np.linalg.norm(left_axis) < .01*np.linalg.norm(reach):
                left_axis = view if framing_near == 0 else -view
        body = _axes(left_axis, upright) @ body_basis.T
        # The elbow and wrist already have measured placement. The shoulder is
        # offscreen: keep a forward reach on its own side of the chest unless
        # measured shoulder or elbow positions explicitly dictate otherwise.
        outward = _unit(left_axis) * (1. if side == 0 else -1.)
        chest = np.cross(_unit(left_axis), upright)
        length = np.linalg.norm(rest[elbow]-rest[shoulder])
        forearm = rotation@(rest[hand]-rest[elbow])
        room = .36 if low_reach else .28*np.linalg.norm(rest_left)/max(length,1.e-6)
        required = min(.76, max(.28, -forearm@outward/max(length,1.e-6)+room))
        if low_reach or upper@chest > .15:
            elbow_point = shoulder_point + upper*length
            spread = np.clip(max(required, upper@outward), required, .80)
            if low_reach:
                # A supplied pose reference may place the elbow below the
                # shoulder while the filmed forearm rises toward the wrist.
                rise = -np.clip(forearm@upright/max(length,1.e-6)+.17,.35,.68)
            else:
                # Preserve some of the original shoulder's relaxed drop.
                # The observed elbow-to-wrist rise gives the remaining elbow
                # bend without lifting the whole arm above the shoulder.
                rest_drop = max(0., -(body@(rest[elbow]-rest[shoulder]))@upright)
                rise = -(max(0., forearm@upright) + .14*rest_drop)/max(length,1.e-6)
            rise = np.clip(rise, -np.sqrt(.97-spread**2), np.sqrt(.97-spread**2))
            upper = chest*np.sqrt(1.-spread**2-rise**2) + outward*spread + upright*rise
            shoulder_point = elbow_point - upper*length
        if use_block and facing=='unknown':
            # The shoulder is unmeasured. Reach inward from the same edge
            # without moving the camera or cropping the rest of the mesh.
            world = rays[i][0][:3,:3]
            along = _unit(np.median(directions,axis=0))
            inward = world@_unit([along[0],-along[1],0.])
            if luggage or door:
                # At the top of a tall handle the clipped hand supplies
                # little direction. Keep the chest beyond the lateral edge.
                inward = world[:,0]*np.sign(along[0])
                upper = _unit(inward-world[:,1]*.16-world[:,2]*.36)
                left_axis = _unit(inward*.96-world[:,2]*.28)
            else:
                upper = _unit(inward-world[:,1]*.25-world[:,2]*.26)
                left_axis = _unit(inward*.68+world[:,2]*.74)
            target = rays[i][0][:3,3]+world@(rays[i][1]*rays[i][2])
            shoulder_point = target-forearm-upper*length
            left_axis *= 1. if side==0 else -1.
            body = _axes(left_axis,upright)@body_basis.T
        roots[i] = shoulder_point - body@(rest[shoulder]-rest[0])
        rotations[i] = body
        rotations[i,shoulder] = _align(body@(rest[elbow]-rest[shoulder]), upper, up)@body
        rotations[i,elbow] = rotations[i,hand] = rotations[i,knuckles] = rotation

    label = str(actor.get('id') or '手臂')
    rig.name = f"镜头 {shot['id']} · 人物 {label}"
    rig['octap_previs_actor'] = label
    rig['octap_previs_identity'] = identity if identity != '0' else 'unknown:'+rig.name
    rig['octap_previs_character_family'] = 'CUSTOM' if rig.get('octap_custom_character') else family
    rig['octap_previs_character_model'] = (model or kind) if family != 'BLOCK' else 'BLOCK'
    rig['octap_previs_detail_role'] = 'observed_hand_forearm'
    rig['octap_previs_detail_anchor'] = hand
    rig['octap_previs_observed_side'] = ('left','right')[side] if observed_side in (0,1) else 'unknown'
    rig['octap_previs_framing_side'] = ('left','right')[side]
    if low_reach:
        rig['octap_previs_reach_posture'] = 'low_outward_reach'
        rig['octap_previs_reach_source'] = actor.get('reach_posture_source','pose_reference')
    if observed_side in (0, 1):
        rig['octap_previs_hand_side_source'] = actor.get('side_source', 'observation')
    rig['octap_previs_torso_facing'] = facing if facing in ('profile','front','back') else 'unknown'
    rig['octap_previs_torso_facing_source'] = 'forearm_framing_prior' if retreat else 'neutral_forward_reach_prior'
    if facing in ('profile','front','back'):
        rig['octap_previs_torso_facing_source'] = actor.get('torso_facing_source', 'observation')
    if profile or retreat:
        rig['octap_previs_framing_near_side'] = ('left','right')[framing_near]
        rig['octap_previs_near_side_source'] = (actor.get('near_side_source', 'observation')
                                               if near_side in (0,1) else 'neutral_forward_reach_prior')
    if use_block and facing=='unknown' and 'grip_indices' in data:
        paired = previs_detail_forearm.holding_pose(context.scene,cam,data,track,shot['first']+1,
                                                     rest,vertices,weights,side,rays)
        if paired is not None:
            rotations,roots,frames = paired
            rig['octap_previs_observed_grip_samples'] = len(data['grip_indices'])
    if (use_block and not shot.get('actors') and shot.get('rejected_body_tracks')
            and arm.sum()==8 and facing=='unknown' and insert.get('mode')=='AUTO'
            and rig.get('octap_block_preset')=='REFERENCE' and not rig.get('octap_generated_custom_cast')
            and observed_side not in (0,1) and actor.get('identity_source')=='unknown'
            and actor.get('color_id') is None and actor.get('display_color_id') is None):
        _sheet_color(made, actor, previs_characters.PALETTE[0])
        if (door or luggage) and ('border_times' in data or 'arrival_fraction' in data):
            from . import previs_insert_exit
            rotations,roots,frames = previs_insert_exit.finish(
                context.scene,cam,data,rotations,roots,frames,rays,vertices[arm]-rest[hand],slopes,rest,side)
    if sheet:
        from . import previs_sheet_insert
        _sheet_color(made, actor, previs_characters.PALETTE[0])
        rotations,roots,plate_depth = previs_sheet_insert.pose(data,rest,vertices,weights,side,rays,slopes)
    rig[previs_project.PROFILE] = context.scene[previs_project.PROFILE]
    intervals = [(int(frames[0]),int(frames[-1])+1)]
    if sheet and 'reach_indices' in data:
        from . import previs_sheet_reentry
        extra = previs_sheet_reentry.fit(context.scene,cam,data,int(shot['first'])+1,
                                          shot['end']-shot['first'],rest,vertices,weights)
        if extra is not None:
            turns,positions,ticks = extra
            rotations = np.concatenate([rotations,turns])
            roots = np.concatenate([roots,positions])
            frames = np.concatenate([frames,ticks])
            for segment in np.split(ticks,np.flatnonzero(np.diff(ticks)>1)+1):
                intervals.append((int(segment[0]),int(segment[-1])+1))
    bake(context,rig,rotations,roots,frames)
    for first,end in intervals:
        _visibility(made['objects'],first,end)
    rig.show_in_front = False
    if sheet:
        previs_sheet_insert.add_fixture(context,cam,shot,data,plate_depth)
    if track is not None:
        if door:
            previs_detail_vehicle.add_door(context,cam,shot,data,track)
        elif luggage:
            previs_detail_forearm.add_case(context,cam,shot,data,track)
        else:
            previs_detail_forearm.add_canopy(context,cam,shot,data,track)


def add_character(context,shot,camera,family,model, *, shot_camera=None, camera_fit=None):
    from . import previs_characters,previs_project
    from .previs_scene import bake,_visibility

    actor = shot['hand_detail']
    with np.load(actor['observations'],allow_pickle=False) as d:
        if str(d.get('schema','')) == 'octap.visible_limb_contour.v1':
            return _contour_pose(context,shot_camera or context.scene.camera,d,shot,family,model,camera_fit)
        indices, uv, confidence = d['indices'],d['uv'],d['confidence']
        n = int(shot['end']-shot['first'])
        if (str(d['schema'])!='octap.visible_hand.v1' or indices.dtype.kind not in 'iu'
                or indices.ndim!=1 or len(indices)<2 or not np.all(np.diff(indices)==1)
                or indices[0]<0 or indices[-1]>=n or uv.shape!=(len(indices),5,2)
                or not np.isfinite(uv).all() or confidence.shape!=(len(indices),)
                or not np.isfinite(confidence).all()):
            raise ValueError('近景手部观测无效')
    a,b = uv[:,3]-uv[:,1],uv[:,4]-uv[:,1]
    # The visible finger notches are on the dorsal silhouette. Across the
    # hand axis, the projected thumb distinguishes the mirrored orientation.
    signed = np.median(a[:,0]*b[:,1]-a[:,1]*b[:,0])
    side = int(signed<0)
    kind = actor['kind']
    if model and family!='BLOCK':
        kind = 'BASE_2' if model in {'X_BOT','BASE_2'} else 'BASE_1'
    made = previs_characters.create(context,family,kind,actor['color_id'])
    rest,verts,weights = _rig_points(made)
    matrices = camera['camera_to_world'][indices]
    ks = (camera['intrinsics_frames'][indices] if 'intrinsics_frames' in camera
          else np.broadcast_to(camera['intrinsics'],(len(indices),3,3)))
    rotations, roots = fit(rest,verts,weights,side,uv,matrices,ks)
    rig = made['armature']
    rig.name = f"镜头 {shot['id']} · 人物 {actor['id']} · 手部"
    rig['octap_previs_actor'] = actor['id']
    rig['octap_previs_identity'] = actor['color_id']
    rig['octap_previs_character_family'] = 'CUSTOM' if rig.get('octap_custom_character') else family
    rig['octap_previs_character_model'] = (model or kind) if family!='BLOCK' else 'BLOCK'
    rig['octap_previs_detail_role'] = 'hand'
    rig['octap_previs_detail_anchor'] = 20+side
    rig[previs_project.PROFILE] = context.scene[previs_project.PROFILE]
    frames = shot['first']+indices+1
    bake(context,rig,rotations,roots,frames)
    _visibility(made['objects'],int(frames[0]),int(frames[-1])+1)
    rig.show_in_front = False
