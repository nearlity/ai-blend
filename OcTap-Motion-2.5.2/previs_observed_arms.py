"""Refit visible arm motion to source pixels and verify on interleaved exposures."""
import numpy as np

from . import base_bodies, previs_source_joints
from .previs_closeup_arms import _direction, _project
from .previs_deck_contact import _positions, _rotate, _skin
from .previs_temporal_review import reversals


def _fit_arm(positions, targets, cameras, intrinsics, indices, upper_limit):
    upper_turns, fore_turns = [], []
    for t, i in enumerate(indices):
        shoulder, elbow, wrist = positions[i]
        upper, lower = elbow-shoulder, wrist-elbow
        weight = min(1., t/3, (len(indices)-1-t)/3)
        target_elbow, target_hand = targets[t]
        turn = _rotate(upper, _direction(shoulder,elbow,target_elbow,cameras[i],intrinsics[i]), upper_limit*weight)
        new_elbow = shoulder+turn@upper
        rotated = turn@lower
        bend = _rotate(rotated, _direction(new_elbow,new_elbow+rotated,target_hand,cameras[i],intrinsics[i]),1.05*weight)
        end = new_elbow+bend@rotated
        reach = _rotate(end-shoulder, _direction(shoulder,end,target_hand,cameras[i],intrinsics[i]), .50*weight)
        upper_turns.append(reach@turn)
        fore_turns.append(reach@bend@turn)
    return np.array(upper_turns), np.array(fore_turns)


def _surface(rig):
    meshes = [obj for obj in rig.children if obj.type == 'MESH' and obj.find_armature() == rig]
    if len(meshes) != 1:
        return None
    mesh = meshes[0]
    mesh.data.calc_loop_triangles()
    names = base_bodies.NAMES
    transform = rig.matrix_world.inverted_safe() @ mesh.matrix_world
    vertices = np.array([transform @ vertex.co for vertex in mesh.data.vertices]) @ base_bodies.MODEL_TO_BODY
    groups = {group.index: names.index(group.name) for group in mesh.vertex_groups if group.name in names}
    weights = np.zeros((len(vertices), len(names)))
    for vertex in mesh.data.vertices:
        for group in vertex.groups:
            if group.group in groups:
                weights[vertex.index, groups[group.group]] = group.weight
    faces = np.array([tuple(triangle.vertices) for triangle in mesh.data.loop_triangles], dtype=int)
    if not len(faces):
        return None
    return (vertices, weights), faces, weights[faces].sum(axis=1).argmax(axis=1)


def _arm_overlap_test(surface, side):
    from mathutils.bvhtree import BVHTree

    _, faces, owner = surface
    forearm = faces[np.isin(owner, [18 + side, 20 + side, 22 + side])]
    # The moving elbow's own upper arm shares a joint seam. Count only distinct surfaces.
    other = 1 - side
    body = faces[np.isin(owner, [0, 3, 6, 9, 12, 15, 1, 2, 4, 5, 7, 8, 18 + other, 20 + other, 22 + other])]
    if not len(forearm) or not len(body):
        return None
    moving = np.unique(forearm)
    triangles = np.searchsorted(moving, forearm).tolist()

    def intersects(xyz):
        arm = xyz[moving]
        target = xyz[body]
        overlap = (target.max(axis=1) >= arm.min(axis=0)).all(axis=1)
        overlap &= (target.min(axis=1) <= arm.max(axis=0)).all(axis=1)
        if not overlap.any():
            return False
        selected = body[overlap]
        vertices = np.unique(selected)
        solid = BVHTree.FromPolygons(xyz[vertices].tolist(), np.searchsorted(vertices, selected).tolist(), all_triangles=True)
        limb = BVHTree.FromPolygons(arm.tolist(), triangles, all_triangles=True)
        return bool(limb.overlap(solid))

    return intersects


def rest_arm_clearance(rig, rest, rotations, roots, side):
    """Find one quiet arm angle against the actual animated torso and legs."""
    surface = _surface(rig)
    intersects = _arm_overlap_test(surface, side) if surface else None
    neutral = np.eye(3)
    if intersects is None:
        return neutral
    shoulder = 16 + side
    chain = [shoulder, 18 + side, 20 + side, 22 + side]
    sign = np.sign(rest[shoulder, 0] - rest[9, 0])
    best, best_count = neutral, len(rotations) + 1
    for angle in np.deg2rad([0., 3., 6., 9., 12.]) * sign:
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        count = 0
        for start in range(0, len(rotations), 32):
            window = slice(start, start + 32)
            pose = rotations[window].copy()
            pose[:, chain] = pose[:, chain] @ turn
            world = _skin(pose, _positions(pose, roots[window], rest), rest, surface[0])
            count += sum(intersects(xyz) for xyz in world)
            if count >= best_count:
                break
        if count < best_count:
            best, best_count = turn, count
        if not count:
            break
    return best


def _new_arm_contact(surface, rest, old, trial, roots, side):
    skin = surface[0]
    intersects = _arm_overlap_test(surface, side)
    if intersects is None:
        return False
    for start in range(0, len(old), 32):
        window = slice(start, start + 32)
        after = _skin(trial[window], _positions(trial[window], roots[window], rest), rest, skin)
        changed = np.flatnonzero([intersects(xyz) for xyz in after]) + start
        if len(changed):
            before = _skin(old[changed], _positions(old[changed], roots[changed], rest), rest, skin)
            if any(not intersects(xyz) for xyz in before):
                return True
    return False


def refine(rig, actor, shot, data, indices, rotations, roots, cameras, intrinsics):
    if len(indices) < 12 or len(actor.get('source_person_ids', [])) != 1 or np.any(np.diff(indices) != 1):
        return rotations, []
    points = previs_source_joints.observations(shot, actor, [data['width'], data['height']], data['fps'])[indices]
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    positions = _positions(rotations, roots, rest)
    original = _project(positions, cameras, intrinsics)
    height = data['height']
    verify_turns = not shot.get('crowd_face_evidence')
    output = rotations
    surface = None
    reports = []
    for side in range(2):
        arm, fore, hand = 16+side, 18+side, 20+side
        observed = points[:, [5+side, 7+side, 9+side]]
        xy = observed[:,:,:2]
        upper_length = np.linalg.norm(xy[:,1]-xy[:,0], axis=1)
        shoulder_gap = np.linalg.norm(original[:,arm]-xy[:,0], axis=1)
        same_limb = ((shoulder_gap < .20*height) |
                     ((shoulder_gap < np.minimum(.43*height, .85*upper_length)) &
                      (np.linalg.norm(original[:,hand]-xy[:,2], axis=1) < .24*height)))
        valid = ((observed[:,:,2].min(axis=1) > .53) & same_limb
                 & (xy[:,:,1].min(axis=1) > 0) & (xy[:,:,1].max(axis=1) < height-1)
                 & (xy[:,:,0].min(axis=1) > 0) & (xy[:,:,0].max(axis=1) < data['width']-1))
        anchors = np.flatnonzero(valid & (indices % 2 == 0))
        # Separate low-confidence gaps, actor entries and exits. No extrapolation.
        for run in np.split(anchors, np.flatnonzero(np.diff(anchors) > 4)+1):
            if len(run) < max(5, round(.20*data['fps'])):
                continue
            span = np.arange(run[0],run[-1]+1)
            checks = span[valid[span] & (indices[span] % 2 == 1)]
            if len(checks) < 4:
                continue
            before = np.linalg.norm(original[checks][:,[fore,hand]]-xy[checks,1:], axis=2)
            if np.median(before[:,1]) < max(4., .018*height):
                continue
            target = np.stack([np.interp(span,run,column) for column in xy[run,1:].reshape(len(run),4).T],axis=1).reshape(-1,2,2)
            if verify_turns:
                old_motion = original[span][:,[fore,hand]]
                reliable = ((observed[span,1:,2] >= .65)
                            & (xy[span,1:] > 1).all(axis=2)
                            & (xy[span,1:] < np.array([data['width'], height])-1).all(axis=2))
                witness = np.where(reliable[:,:,None], xy[span,1:], old_motion)
                budget = max(1.5, .005*height)
                old_reversal = np.nan_to_num(reversals(witness, old_motion-witness, data['fps']))
            # Choose the elbow freedom on fitting frames only. A poorly placed shoulder can
            # require a wrist-led reach even when the elbow is also visible in the source.
            best_score = np.inf
            original_elbow = np.percentile(np.linalg.norm(original[run,fore]-xy[run,1],axis=1),90)
            for limit in (0., .14, .30, .76):
                upper, lower = _fit_arm(positions[:,[arm,fore,hand]],target,cameras,intrinsics,span,limit)
                candidate = rotations[span].copy()
                candidate[:,arm] = upper@candidate[:,arm]
                for joint in (fore,hand,22+side):
                    candidate[:,joint] = lower@candidate[:,joint]
                projected = _project(_positions(candidate,roots[span],rest),cameras[span],intrinsics[span])
                # Window averages can conceal a jump back to the original pose on its last exposure.
                wrist = observed[span, 2]
                visible = ((wrist[:, 2] >= .65) & (wrist[:, :2] > 1).all(axis=1)
                           & (wrist[:, :2] < [data['width']-1, height-1]).all(axis=1))
                consecutive = visible[1:] & visible[:-1]
                source_step = np.diff(wrist[:, :2], axis=0)
                before_step = np.diff(original[span, hand], axis=0) - source_step
                after_step = np.diff(projected[:, hand], axis=0) - source_step
                tolerance = max(3., .012 * height)
                if np.any(consecutive & (np.linalg.norm(after_step, axis=1)
                                         > np.linalg.norm(before_step, axis=1) + tolerance)):
                    continue
                if verify_turns:
                    new_motion = projected[:,[fore,hand]]
                    new_reversal = reversals(witness, new_motion-witness, data['fps'])
                    if np.any(new_reversal > np.maximum(budget, old_reversal)+1.e-5):
                        continue
                errors = np.linalg.norm(projected[run-span[0]][:,[fore,hand]]-xy[run,1:],axis=2)
                if np.percentile(errors[:,0],90) > original_elbow:
                    continue
                score = np.median(errors,axis=0) @ [.25,1.]
                if score < best_score:
                    best_score,trial,proposed = score,candidate,projected
            if not np.isfinite(best_score):
                continue
            after = np.linalg.norm(proposed[checks-span[0]][:,[fore,hand]]-xy[checks,1:],axis=2)
            if (np.median(after[:,1]) > .88*np.median(before[:,1])
                    or np.any(np.percentile(after,90,axis=0) > np.percentile(before,90,axis=0)+.5)):
                continue
            # Reject a fit that improves stills by adding a temporally incorrect hand reversal.
            continuous = np.flatnonzero(np.diff(checks)==2)
            if len(continuous) >= 3:
                source_v = np.diff(xy[checks,2],axis=0)[continuous]
                old_v = np.diff(original[checks,hand],axis=0)[continuous]
                new_v = np.diff(proposed[checks-span[0],hand],axis=0)[continuous]
                if np.percentile(np.linalg.norm(new_v-source_v,axis=1),90) > np.percentile(np.linalg.norm(old_v-source_v,axis=1),90)+1.:
                    continue
            if surface is None:
                surface = _surface(rig)
            if surface is not None:
                # Previously accepted work on the other arm participates in both checks.
                original_span = output[span]
                combined = original_span.copy()
                for joint in (arm, fore, hand, 22+side):
                    combined[:, joint] = trial[:, joint]
                if _new_arm_contact(surface, rest, original_span, combined, roots[span], side):
                    continue
            if output is rotations:
                output = rotations.copy()
            output[span,arm] = trial[:,arm]
            for joint in (fore,hand,22+side):
                output[span,joint] = trial[:,joint]
            reports.append(dict(side=side, first=int(indices[span[0]]), last=int(indices[span[-1]]),
                                held_out=len(checks), wrist_before=float(np.median(before[:,1])),
                                wrist_after=float(np.median(after[:,1]))))
    return output,reports


def _folded_edge(points, side, height, fps):
    """A wrist locked to the upper arm above a continuously clipped elbow."""
    shoulder,elbow,wrist = points[:,[5+side,7+side,9+side]].transpose(1,0,2)
    arm = elbow[:,:2]-shoulder[:,:2]
    delta = wrist[:,:2]-shoulder[:,:2]
    along = (delta*arm).sum(1)/(arm*arm).sum(1).clip(1.)
    distance = np.linalg.norm(delta-along[:,None]*arm,axis=1)
    clipped = ((shoulder[:,2]>.5)&(elbow[:,2]>.5)&(elbow[:,1]>.90*height)
               &(shoulder[:,1]>.5*height)&(arm[:,1]>.20*height))
    stuck = (clipped&(wrist[:,2]>.5)&(wrist[:,2]<.80)&(along>.05)&(along<.95)&(distance<.10*height))
    if stuck.sum()<max(4,.18*fps):
        return
    window = 2*max(2,round(.16*fps))+1
    close = np.ones(window)
    if np.max(np.convolve(stuck,close,mode='same'))<.6*window:
        return
    # Intervals with a separate, confident hand take precedence.
    independent = (wrist[:,2]>.63)&(~stuck)&(wrist[:,1]<.90*height)
    allowed = np.convolve(independent,close,mode='same')==0
    return allowed & (np.convolve(stuck,close,mode='same')>0)


def clear_edge_fold(rig, shot, actor, points, rotations, roots, rest, cameras, ks, height, fps):
    """Unfold a spurious same-arm wrist only on verified self-contact."""
    if (not 1.5*fps<=len(rotations)<=8.*fps or len(actor.get('source_person_ids',()))!=1
            or any(shot.get(k) for k in ('contact_groups','held_props','grasp_segments','near_seats','detail_view'))
            or any(actor.get(k) for k in ('support','seated_profile','gesture_hands','hand_supports','presence'))):
        return rotations
    if points.shape!=(len(rotations),17,3) or not np.isfinite(points).all():
        return rotations
    candidates = [_folded_edge(points,s,height,fps) for s in range(2)]
    if not any(mask is not None and mask.any() for mask in candidates):
        return rotations
    result = rotations
    for side,suspect in enumerate(candidates):
        opposite = suspect is None or not suspect.any()
        if opposite:
            # A second arm must independently exhibit a downward exit through
            # the same crop, rather than a deliberate two-hand gesture.
            s,e,w = points[:,[5+side,7+side,9+side]].transpose(1,0,2)
            supported = (np.minimum.reduce([s[:,2],e[:,2],w[:,2]])>.50)
            down = supported&(w[:,1]>.93*height)&(e[:,1]>.77*height)&(w[:,1]>e[:,1]+.08*height)
            if down.sum()<max(4,.18*fps):
                continue
            locked = (e[:,2]>.52)&(e[:,1]>.9*height)&(s[:,1]>.5*height)&(w[:,2]<.6)
            exiting = np.convolve(down,np.ones(2*round(.55*fps)+1),mode='same')>0
            suspect = exiting & (np.convolve(down|locked,np.ones(5),mode='same')>0)
        surface = _surface(rig)
        test = _arm_overlap_test(surface,side) if surface else None
        if not test:
            continue
        shoulder,fore,hand = 16+side,18+side,20+side
        chain = [fore,hand,22+side]
        positions = _positions(result,roots,rest)
        projected = _project(positions,cameras,ks)
        hits = np.array([test(v) for v in _skin(result,positions,rest,surface[0])])
        active = hits & suspect & (projected[:,fore,1]>(.76 if opposite else .87)*height)
        if active.sum()<max(3,.12*fps):
            continue
        # The same limb can fold again as the shoulder leaves the frame.
        unseen = points[:,[7+side,9+side],2].max(1)<.40
        if opposite:
            # A clipped elbow at the lateral boundary without a wrist is not
            # an independent terminal gesture either.
            edge = abs(e[:,0]-ks[:,0,2])>.91*ks[:,0,2]
            unseen |= edge & (w[:,2]<.40)
        missing = np.flatnonzero(~unseen)
        end = int(missing[-1])+1 if len(missing) else len(unseen)
        span = np.abs(np.arange(len(active))[:,None]-np.flatnonzero(active)).min(1)
        gain = np.clip(1.-span/max(3.,.27*fps),0.,1.)
        trial = result.copy()
        for i in np.flatnonzero(gain):
            a,b,c = positions[i,[shoulder,fore,hand]]
            outward = np.sign(rest[shoulder,0])*result[i,9,:,0]
            aim = .25*(b-a)+np.array([0.,0.,-.14])+.06*outward+.21*result[i,9,:,2]
            angle = np.arctan2(np.linalg.norm(np.cross(c-b,aim)),(c-b)@aim)
            change = _rotate(c-b,aim,gain[i]*angle)
            trial[i,chain] = change@result[i,chain]
        if (len(unseen)-end>.75*fps and not (points[end:,11:,2]>.52).any()
                and np.any(hits[end:]&(projected[end:,hand,1]<height))):
            from mathutils import Matrix
            from . import previs_portrait_framing
            calm = previs_portrait_framing.hold_unseen_limbs(rig,result,[('arm',side)],False,cameras,None)
            fold = _rotate(rest[hand]-rest[fore],[np.sign(rest[shoulder,0])*.16,-.75,.70],np.pi)
            calm[:,chain] = (calm[:,9]@fold)[:,None]
            twist = rest_arm_clearance(rig,rest,calm[end:],roots[end:],side)
            calm[end:,[shoulder,*chain]] = calm[end:,[shoulder,*chain]]@twist
            weight = np.clip((np.arange(len(unseen))-end)/(.45*fps),0.,1.)
            for i in np.flatnonzero(weight):
                for k in [13+side,shoulder,*chain]:
                    a = Matrix(trial[i,k]).to_quaternion()
                    b = Matrix(calm[i,k]).to_quaternion()
                    trial[i,k] = np.array(a.slerp(b,float(weight[i])).to_matrix())
            gain = np.maximum(gain,weight)
        after = _skin(trial,_positions(trial,roots,rest),rest,surface[0])
        touched = np.flatnonzero(gain)
        remaining = np.array([test(after[i]) for i in touched])
        if np.any(remaining&~hits[touched]) or remaining.sum()>=hits[touched].sum():
            continue
        # A rigid block elbow can open when straightened. Keep the seam joined.
        from mathutils.bvhtree import BVHTree
        faces,labels = surface[1:]
        pieces = [faces[labels==key].tolist() for key in (shoulder,fore)]
        def closed(xyz):
            vertices = xyz.tolist()
            a,b = (BVHTree.FromPolygons(vertices,t,all_triangles=True) for t in pieces)
            return bool(a.overlap(b))
        if all(pieces) and all(closed(after[i]) for i in touched):
            result = trial
    return result
