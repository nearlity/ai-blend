"""Fit rendered soles to an independently observed raised support before FK baking."""
import numpy as np

if __package__:
    from .base_bodies import MODEL_TO_BODY, NAMES
    from .previs_geometry import PARENTS
else:
    from base_bodies import MODEL_TO_BODY, NAMES
    from previs_geometry import PARENTS


def confirmed_surfaces(spec):
    """Ignore decorative hulls, manual props and foreground occluders."""
    objects = {o.get('id'): o for o in spec.get('objects', [])}
    surfaces = {}
    for report in spec.get('reports', []):
        shot = report.get('shot_id')
        for support in report.get('raised_supports', []):
            person = support.get('person_id')
            hits = support.get('surface_samples', 0)
            if not person or hits < 3 or hits < .5 * support.get('tested_samples', 0):
                continue
            row = objects.get(f'shot-{shot}-raised-support-{person}')
            if not row or row.get('kind') != 'HULL' or any(row.get('rotation', [])):
                continue
            verts = np.asarray(row['vertices']) + row['location']
            # Generated hulls have a level bottom, vertical sides and one or
            # two convex top faces with upward normals.
            tops = []
            for face in row['faces']:
                p = verts[face]
                n = np.cross(p[1] - p[0], p[2] - p[0])
                if n[2] > 0 and np.linalg.norm(n[:2]) <= .3 * n[2] and p[:, 2].min() > verts[:, 2].min() + .03:
                    tops.append((p, n))
            if tops:
                surfaces[shot, person] = tops
    return surfaces


def sole_probes(vertices, weights):
    """Keep extremal sole points of each actual skinned shoe or rigid shin."""
    sides = []
    for side in (0, 1):
        ids = np.flatnonzero(weights[:, [4+side, 7+side, 10+side]].sum(1) > .7)
        if not len(ids):
            return []
        ids = ids[vertices[ids, 1] <= vertices[ids, 1].min() + .095]
        if len(ids) > 64:
            # Heel, toes and both edges can become the contact point as the
            # shoe rolls. Keep separate extremal points for heel and toe bones.
            angles = np.arange(12) * (np.pi / 6)
            dirs = np.array([[np.cos(a), h, np.sin(a)] for a in angles for h in (-2., -.5, .5)])
            chosen = []
            for group in np.unique(np.argmax(weights[ids], axis=1)):
                part = ids[np.argmax(weights[ids], axis=1) == group]
                chosen.extend(part[np.argmax(vertices[part] @ dirs.T, axis=0)])
                chosen.append(part[np.argmin(vertices[part, 1])])
            ids = np.unique(chosen)
        sides.append((vertices[ids], weights[ids]))
    return sides


def _positions(rotations, roots, rest):
    pos = np.empty((len(roots), len(rest), 3))
    pos[:, 0] = roots
    for joint, parent in enumerate(PARENTS[1:], 1):
        pos[:, joint] = pos[:, parent] + rotations[:, parent] @ (rest[joint] - rest[parent])
    return pos


def _skin(rotations, pos, rest, probes):
    vert, weights = probes
    world = np.zeros((len(pos), len(vert), 3))
    for j in np.flatnonzero(weights.sum(0) > 1e-7):
        local = np.einsum('fij,vj->fvi', rotations[:, j], vert-rest[j])
        world += (local + pos[:, None, j]) * weights[None, :, j, None]
    return world


def clearance(points, tops):
    gap = np.full(points.shape[:2], np.inf)
    for p, normal in tops:
        xy = points[:, :, :2]
        inside = np.ones(gap.shape, dtype=bool)
        for corner, edge in zip(p, np.roll(p, -1, axis=0) - p):
            inside &= edge[0]*(xy[:, :, 1]-corner[1]) - edge[1]*(xy[:, :, 0]-corner[0]) >= -1e-7
        height = p[0, 2] - ((xy - p[0, :2]) @ normal[:2]) / normal[2]
        gap = np.minimum(gap, np.where(inside, points[:, :, 2] - height, np.inf))
    return gap.min(1)


def _smooth(values, radius):
    kernel = np.arange(1, radius + 2, dtype=float)
    kernel = np.r_[kernel, kernel[-2::-1]]
    return np.convolve(np.pad(values, radius, mode='edge'), kernel/kernel.sum(), mode='valid')


def _rotate(a, b, limit):
    a, b = a / max(np.linalg.norm(a), 1e-8), b / max(np.linalg.norm(b), 1e-8)
    axis = np.cross(a, b)
    sine = np.linalg.norm(axis)
    if sine < 1e-7:
        return np.eye(3)
    x, y, z = axis / sine
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = min(np.arctan2(sine, a @ b), limit)
    return np.eye(3) + np.sin(angle)*skew + (1.-np.cos(angle))*(skew @ skew)


def _ankle_ik(rotations, pos, side, offsets, limit_degrees=12.):
    hip, knee, ankle = (1+side, 4+side, 7+side)
    for f in np.flatnonzero(np.linalg.norm(offsets, axis=1) > .0005):
        h, k, a = pos[f, [hip, knee, ankle]]
        upper, lower = k-h, a-k
        l1, l2 = np.linalg.norm(upper), np.linalg.norm(lower)
        line = a + offsets[f] - h
        axis = line / max(np.linalg.norm(line), 1e-7)
        # Use the existing knee bend plane even as the knee approaches
        # extension. An indeterminate plane cannot justify twisting the leg.
        old_axis = (a-h) / max(np.linalg.norm(a-h), 1e-7)
        bend = upper - old_axis * (upper @ old_axis)
        bend -= axis * (axis @ bend)
        if np.linalg.norm(bend) < .005 or min(l1, l2) < .04:
            continue
        bend /= np.linalg.norm(bend)
        d = np.clip(np.linalg.norm(line), abs(l1-l2)+.0001, l1+l2-.0001)
        u = (l1*l1-l2*l2+d*d) / (2*d)
        new_upper = u*axis + np.sqrt(max(0., l1*l1-u*u))*bend
        new_lower = d*axis - new_upper
        # Scale both rotations together if either link needs a large change.
        # Approaching extension smoothly is preferable to a hard knee snap.
        angles = [np.arctan2(np.linalg.norm(np.cross(v, w)), v @ w)
                  for v, w in ((upper, new_upper), (lower, new_lower))]
        ratio = min(1., np.radians(limit_degrees) / max(*angles, 1e-8))
        for j, v, w, angle in zip((hip, knee), (upper, lower), (new_upper, new_lower), angles):
            rotations[f, j] = _rotate(v, w, angle*ratio) @ rotations[f, j]


def fit(rotations, roots, rest, probes, tops, fps):
    if len(roots) < 6 or not probes or not tops:
        return rotations, roots, {}
    pos = _positions(rotations, roots, rest)
    contact = [_skin(rotations, pos, rest, side) for side in probes]
    gaps = np.stack([clearance(points, tops) for points in contact], axis=1)
    radius = min(max(1, round(.055*fps)), (len(roots)-1)//2)
    # A shared vertical correction keeps the original leg bend on deep
    # penetration; never use the horizontal pelvis channels to lock a foot.
    low = gaps.min(1)
    lift = np.where(np.isfinite(low), np.clip(.002-low, 0., .04), 0.)
    lift = _smooth(lift, radius)
    lift[~np.isfinite(low)] = 0.
    corrected_roots = roots.copy()
    corrected_roots[:, 2] += lift
    result = rotations.copy()
    phase_frames = []
    for side, points in enumerate(contact):
        # Follow the same material patch throughout a stance. Using the
        # currently lowest vertex would confuse natural heel roll with sliding.
        center = points.mean(1)
        speed = np.linalg.norm(np.gradient(center[:, :2], axis=0), axis=1)*fps
        vertical = np.gradient(_smooth(center[:, 2], radius))*fps
        gap = gaps[:, side]
        stance = ((np.abs(gap) < .115) & (low < .055) & (gap <= low + .045)
                  & (_smooth(speed, radius) < .82) & (np.abs(vertical) < .34))
        offsets = np.zeros_like(roots)
        edges = np.flatnonzero(np.diff(np.r_[False, stance, False].astype(int)))
        for start, end in edges.reshape(-1, 2):
            if end - start < max(3, round(.14*fps)):
                stance[start:end] = False
                continue
            delta = np.median(center[start:end, :2], axis=0) - center[start:end, :2]
            # A long, slow deliberate step must not be frozen in place.
            delta *= np.minimum(1., .045 / np.maximum(np.linalg.norm(delta, axis=1), 1e-8))[:, None]
            offsets[start:end, :2] = delta * .85
        residual = np.where(np.isfinite(gap), gap+lift, 0.)
        offsets[:, 2] = np.where(stance, np.clip(-residual, -.055, .07),
                                 np.clip(-residual, 0., .07))
        for axis in range(3):
            offsets[:, axis] = _smooth(offsets[:, axis], radius)
        offsets[~np.isfinite(gap)] = 0.
        _ankle_ik(result, pos, side, offsets)
        phase_frames.append(int(stance.sum()))
    return result, corrected_roots, dict(stance_frames=phase_frames, maximum_lift_m=float(lift.max()))


def rig_soles(created):
    rig = created['armature']
    meshes = [o for o in created['objects'] if o.type == 'MESH' and o.parent == rig]
    if len(meshes) != 1:
        return None, []
    mesh = meshes[0]
    rest = np.array([rig.data.bones[n].head_local[:] for n in NAMES]) @ MODEL_TO_BODY
    verts = np.empty(len(mesh.data.vertices)*3, dtype='f4')
    mesh.data.vertices.foreach_get('co', verts)
    verts = verts.reshape(-1, 3) @ MODEL_TO_BODY
    groups = {g.index: NAMES.index(g.name) for g in mesh.vertex_groups if g.name in NAMES}
    weights = np.zeros((len(verts), len(NAMES)), dtype='f4')
    for v in mesh.data.vertices:
        for group in v.groups:
            if group.group in groups:
                weights[v.index, groups[group.group]] = group.weight
    return rest, sole_probes(verts, weights)


def level_planted_shoes(rotations, roots, rest, probes, fps):
    """Reduce toe-up pitch only on a sustained, low, quiet support foot."""
    count = len(roots)
    minimum = max(4, round(.22*fps))
    if count < minimum or len(probes) != 2:
        return rotations
    pos = _positions(rotations, roots, rest)
    result = rotations.copy()
    for side, (verts, weights) in enumerate(probes):
        hip, knee, ankle, toe = 1+side, 4+side, 7+side, 10+side
        # The ankle-to-toe bone points downward even on a flat planted shoe.
        # Measure the actual skinned heel / forefoot instead of that bone.
        forward = rest[toe]-rest[ankle]
        forward[1] = 0.
        length = verts @ forward
        span = np.ptp(length)
        if span < 1e-6:
            continue
        along = (length-length.min()) / span
        patches = []
        for lo, hi in ((0., .25), (.65, .9)):
            ids = np.flatnonzero((along >= lo) & (along <= hi))
            if not len(ids):
                break
            ids = ids[verts[ids,1] <= np.percentile(verts[ids,1],30)]
            patches.append(_skin(rotations, pos, rest, (verts[ids], weights[ids])).mean(1))
        if len(patches) != 2:
            continue
        direction = patches[1]-patches[0]
        horizontal = np.linalg.norm(direction[:,:2], axis=1)
        pitch = np.arctan2(direction[:,2], horizontal)
        ankles = pos[:,[7,8],2]
        leg = np.linalg.norm(rest[hip]-rest[knee])+np.linalg.norm(rest[knee]-rest[ankle])
        h = ankles[:,side]
        low = np.percentile(ankles.min(1), 20)
        speed = np.linalg.norm(np.gradient(pos[:,ankle], axis=0),axis=1)*fps
        # Exclude swings, flexed/tucked legs, and clear heel/toe gestures.
        stance = ((speed < .48*leg) & (h < low+.12*leg) &
                  (h < ankles.min(1)+.10*leg) & (roots[:,2]-h > .72*leg) &
                  (horizontal > .06*leg))
        spans = np.flatnonzero(np.diff(np.r_[False, stance, False].astype(int)))
        for start, end in spans.reshape(-1,2):
            # An ankle held in place while the shoe rolls up from flat is a
            # real heel pivot, including a possible hold at the end of it.
            roll = pitch[start:end]
            if roll.min() < np.radians(4) and np.ptp(roll) > np.radians(12):
                stance[start:end] = False
        stance &= ((pitch > np.radians(3)) & (pitch < np.radians(32)) &
                   (np.abs(np.gradient(pitch))*fps < np.radians(32)))
        edges = np.flatnonzero(np.diff(np.r_[False, stance, False].astype(int)))
        for start, end in edges.reshape(-1,2):
            if end-start < minimum:
                continue
            # Ease the contact constraint entirely inside its measured span.
            indices = np.arange(start,end)
            envelope = np.ones(end-start)
            ramp = max(2,round(.12*fps))
            if start:
                envelope = np.minimum(envelope,(indices-start)/ramp)
            if end<count:
                envelope = np.minimum(envelope,(end-1-indices)/ramp)
            envelope = envelope**2*(3.-2.*envelope)
            for f, amount in zip(indices,envelope):
                if amount <= 0:
                    continue
                vector = direction[f]
                target = vector.copy()
                target[2] = horizontal[f]*np.tan(np.radians(3))
                turn = _rotate(vector, target, min(pitch[f]-np.radians(3),np.radians(23))*amount)
                # Rotate both segments together about the ankle; retain toe flex.
                result[f, [ankle,toe]] = turn @ rotations[f, [ankle,toe]]
    return result


def adapt_stance(created, rotations, roots, frames, fps, visible=None):
    rig = created['armature']
    if rig.get('octap_previs_character_family') not in {'BASE','BOTS'}:
        return rotations
    valid = np.ones(len(frames),dtype=bool) if visible is None else np.asarray(visible,dtype=bool)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return rotations
    # The camera manifest stores rounded seconds. Converting back to frame
    # numbers can yield 0.99999 or 1.00002 between consecutive samples.
    steps = np.diff(np.asarray(frames)[indices])
    runs = np.split(indices,np.flatnonzero(~np.isclose(steps, 1., rtol=0., atol=1e-3))+1)
    runs = [run for run in runs if len(run) >= max(4, round(.22*fps))]
    if not runs:
        return rotations
    rest, probes = rig_soles(created)
    if not probes:
        return rotations
    result = rotations.copy()
    for run in runs:
        result[run] = level_planted_shoes(rotations[run], roots[run], rest, probes, fps)
    return result


def adapt(created, actor, shot_id, surfaces, indices, rotations, roots, fps):
    people = actor.get('source_person_ids', [])
    if len(people) != 1 or actor.get('support') or actor.get('schematic') or np.any(np.diff(indices) != 1):
        return rotations, roots
    tops = surfaces.get((shot_id, people[0]))
    if not tops:
        return rotations, roots
    rest, probes = rig_soles(created)
    if not probes:
        return rotations, roots
    result, root, report = fit(rotations, roots, rest, probes, tops, fps)
    if report:
        created['armature']['octap_previs_deck_contact'] = report
    return result, root
