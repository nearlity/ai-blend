"""Two fixed grips on an observed crossbar and cropped returns to the same performer.

The worker stores image evidence only. The Blender pass fits the original editable
reference rig in the final camera, after generic floor/close-up corrections.
"""
import json
from pathlib import Path

import numpy as np

if __package__:
    from .previs_prop_fit import smooth, sparse, observe
    from .previs_source_joints import observations
else:
    from previs_prop_fit import smooth, sparse, observe
    from previs_source_joints import observations


def _images(data, shot, ticks, cancel):
    if __package__:
        from .previs_prop_observation import _images as read
    else:
        from previs_prop_observation import _images as read
    return read(data, shot['first'], ticks, cancel)


def _overhead(points, size, fps):
    """Require bilateral contact throughout this cut. Never bridge a release."""
    if points is None or len(points) < max(9, .62*fps):
        return
    width, height = size
    wrists = points[:, 9:11]
    elbows = points[:, 7:9]
    span = wrists[:, 0, 0]-wrists[:, 1, 0]
    good = ((wrists[:, :, 2].min(1) > .55) & (elbows[:, :, 2].min(1) > .44)
            & (span > .19*width) & (span < .79*width)
            & (abs(wrists[:, 0, 1]-wrists[:, 1, 1]) < .16*span)
            & (wrists[:, :, 1].max(1) < .60*height)
            & ((elbows[:, :, 1]-wrists[:, :, 1]).min(1) > .14*span)
            & (wrists[:, 1, 0] > .07*width) & (wrists[:, 0, 0] < .93*width))
    ticks = np.flatnonzero(good)
    if (len(ticks) < .90*len(points) or not good[0] or not good[-1]
            or np.diff(ticks).max() > max(2, fps*.1)):
        return
    ref = np.median(wrists[good, :, :2], axis=0)
    scale = np.median(span[good])
    if (np.linalg.norm(wrists[good, :, :2]-ref, axis=2).max() > .22*scale
            or np.mean(points[:, 15:17, 2].max(1) > .48) > .12):
        return
    # A static overhead stretch or moving both arms together is not a pull-up.
    face = points[:, 0]
    centre = wrists[:, :, :2].mean(1)
    seen = good & (face[:, 2] > .57) & (abs(face[:, 0]-centre[:, 0]) < .33*scale)
    if seen.sum() < .55*len(points):
        return
    high, low = np.percentile((face[:, 1]-centre[:, 1])[seen], [8, 92])
    if low-high < .38*scale or high > .23*scale or low < .32*scale:
        return
    return ticks, seen, scale


def _bar(image, wrists):
    """Find two parallel edges across the gap and beyond both fists.

    A break at each grip supplies an independent x estimate. A single ceiling
    seam or the upper edge of an unrelated sign cannot support the body.
    """
    import cv2
    right, left = wrists
    gap = right[0]-left[0]
    cx, cy = wrists.mean(0)
    top = max(0, int(cy-.29*gap))
    bottom = min(len(image), int(cy+.04*gap))
    if bottom-top < 8:
        return
    gray = cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2GRAY)
    segments = cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return
    edges = []
    for x, y, u, v in segments[:, 0]:
        if abs(u-x) < .15*gap or abs(v-y) > .13*abs(u-x):
            continue
        slope = (v-y)/(u-x)
        y0 = top+y+(cx-x)*slope
        lo, hi = sorted((x, u))
        if lo < cx-.12*gap and hi > cx+.12*gap:
            zone = 0
        elif hi < cx-.26*gap and lo < left[0]-.12*gap:
            zone = -1
        elif lo > cx+.26*gap and hi > right[0]+.12*gap:
            zone = 1
        else:
            continue
        edges.append((zone, y0, slope, lo, hi))
    bands = []
    for zone, y, slope, lo, hi in edges:
        if zone or abs(lo-left[0]) > .23*gap or abs(hi-right[0]) > .23*gap:
            continue
        hits = []
        for side, end, grip in ((-1, lo, left[0]), (1, hi, right[0])):
            options = []
            for z, y1, tilt, a, b in edges:
                tip = b if side < 0 else a
                err = abs(y1+tilt*(grip-cx)-y-slope*(grip-cx))
                if (z == side and err < .013*gap and abs(tilt-slope) < .065
                        and .025*gap < side*(tip-end) < .35*gap):
                    options.append((err, (end+tip)/2))
            if options:
                hits.append(min(options)[1])
        if len(hits) == 2:
            bands.append((y, slope, *hits))
    pairs = [(b[0]-a[0], a, b) for a in bands for b in bands
             if .018*gap < b[0]-a[0] < .115*gap and abs(a[1]-b[1]) < .025
             and .015*gap < cy-(a[0]+b[0])/2 < .24*gap
             and max(abs(a[i]-b[i]) for i in (2, 3)) < .10*gap]
    if pairs:
        diameter, a, b = max(pairs)
        y, slope, l, r = (np.array(a)+b)*.5
        return [l, r, y+slope*((l+r)/2-cx), slope, diameter]


def _front(data, shot, actor, cancel):
    size = data['width'], data['height']
    fps = data['fps']
    points = observations(shot, actor, size, fps)
    result = _overhead(points, size, fps)
    if not result:
        return
    ticks, seen, scale = result
    samples = set(ticks[np.linspace(0, len(ticks)-1, min(32, len(ticks))).astype(int)])
    matches = []
    for i, frame in _images(data, shot, samples, cancel):
        if frame.shape[1::-1] != size:
            return
        row = _bar(frame, points[i, 9:11, :2])
        if row:
            matches.append([i, *row])
    if len(matches) < max(5, .32*len(samples)):
        return
    pos = np.array(matches)
    med = np.median(pos[:, 1:], axis=0)
    clean = (np.abs(pos[:, 1:]-med) < [.11*scale, .11*scale, .095*scale, .04, .043*scale]).all(1)
    pos = pos[clean]
    if len(pos) < max(5, .3*len(samples)) or np.ptp(pos[:, 0]) < .56*len(points):
        return
    x = np.arange(len(points))
    bar = smooth(observe(pos[:, :4], x), .105*fps)
    mid = bar[:, :2].mean(1)
    grip = np.median(pos[:, 2]-pos[:, 1])
    nose = np.column_stack([np.interp(x, x[seen], v[seen]) for v in points[:, 0, :2].T])
    elbows = np.column_stack([np.interp(x, ticks, v[ticks]) for v in points[:, 7:9, :2].reshape(len(x), 4).T])
    # Reconstruct a shoulder only across a clipped portion of the exposure.
    shoulders = points[:, 5:7, :2].mean(1)
    ok = (seen & (points[:, 5:7, 2].min(1) > .55) & (shoulders[:, 1] < .94*size[1])
          & (points[:, 5, 0]-points[:, 6, 0] > .34*scale))
    if ok.sum() < .18*len(points):
        return
    shoulder = nose+np.median(shoulders[ok]-nose[ok], axis=0)
    shoulder[ok] = .55*shoulder[ok]+.45*shoulders[ok]
    body = smooth(np.column_stack((shoulder, elbows)), max(.6, fps*.035))
    values = np.column_stack((mid, bar[:, 2], body))
    return dict(kind='crossbar', actor=actor['id'], measured=len(pos), samples=len(samples),
                span=round(float(grip), 2), diameter=round(float(np.median(pos[:, 5])), 2),
                slope=round(float(np.median(pos[:, 4])), 5),
                keys=[[int(i), *values[i].round(2).tolist()] for i in sparse(values, 1.4)])


def _waist(frame, box):
    """Vertical coordinate of a broad clothing transition, independent of its colour."""
    import cv2
    x, _, u, _ = box
    a, b = np.rint(x+np.array([.14, .59])*(u-x)).astype(int)
    band = cv2.cvtColor(frame[:, max(0, a):b], cv2.COLOR_BGR2GRAY)
    values = np.median(band, axis=1)
    step = max(2, round(.026*len(frame)))
    delta = values[:-2*step]-values[2*step:]
    y = np.argmax(abs(delta))
    return y+step, delta[y]


def _side(data, shot, actor, cancel):
    role = next((r for r in shot.get('stage_roles', {}).get('actors', ())
                 if r['actor'] == actor['id']), {})
    box = role.get('box')
    h = data['height']
    if (not box or box[1] > .035*h or box[3] < .92*h or box[2]-box[0] < .22*data['width']
            or role.get('evidence', {}).get('face_ratio', 1.) > .48):
        return
    pts = observations(shot, actor, (data['width'], h), data['fps'])
    if pts is None or np.mean(pts[:, 0, 2] > .5) > .18:
        return
    marks = []
    for i, frame in _images(data, shot, range(len(pts)), cancel):
        if frame.shape[1::-1] != (data['width'], h):
            return
        y, strength = _waist(frame, box)
        marks.append([i, y, strength])
    if len(marks) != len(pts):
        return
    x, y, strength = np.array(marks).T
    ok = strength*np.sign(np.median(strength)) > 55
    if ok.mean() < .52 or np.ptp(np.percentile(y[ok], [5, 95])) < .35*h:
        return
    valid = np.flatnonzero(ok)
    baseline = np.interp(x, valid, y[ok])
    keep = ok & (abs(baseline-smooth(baseline, .10*data['fps'])) < .13*h)
    if keep.mean() < .50:
        return
    y = smooth(np.interp(x, x[keep], y[keep]), data['fps']*.055)
    return dict(kind='cropped', actor=actor['id'], box=box, measured=int(keep.sum()),
                keys=[[int(i), round(float(y[i]), 2)] for i in sparse(y[:, None], 2.)])


def _downshift(before, after, left, right):
    """Consensus of forward patch matches; preserve duplicate exposures."""
    import cv2
    if cv2.absdiff(before, after).mean() < 1.:
        return np.zeros(2)
    shifts = []
    for x in np.linspace(max(22, left), min(270, right-28), 5).astype(int):
        for y in range(0, 121, 24):
            scores = cv2.matchTemplate(after[y:y+106, x-22:x+50], before[y:y+32, x:x+28],
                                       cv2.TM_CCOEFF_NORMED)
            _, value, _, (u, v) = cv2.minMaxLoc(scores)
            if value > .61 and 4 < v < 73:
                shifts.append([u-22, v])
    if len(shifts) >= 6:
        mid = np.median(shifts, axis=0)
        consistent = np.linalg.norm(shifts-mid, axis=1) < 13
        if consistent.sum() >= 5:
            return np.median(np.asarray(shifts)[consistent], axis=0)


def _exit(data, shot, folder, actor, crop, cancel):
    """A short falling foreground track may be rejected by the full-body solver."""
    import cv2
    source = Path(folder)/f"shot-{int(shot['id']):02d}"
    detection = source/'people-detections.json'
    if not detection.is_file() or not (source/'people.json').is_file() or not shot.get('camera'):
        return
    info = json.loads((source/'people.json').read_bytes())
    if abs(info.get('fps', 0)-data['fps']) > .04:
        return
    rows = json.loads(detection.read_bytes())
    if not rows or not rows[0]:
        return
    width, height = data['width'], data['height']
    side = np.sign(crop['box'][0]+crop['box'][2]-width)
    candidates = [r for r in rows[0] if r['confidence'] > .65 and r['box'][1] < .05*info['height']
                  and r['box'][3] > .91*info['height']
                  and (r['box'][2]-r['box'][0]) > .20*info['width']
                  and side*((r['box'][0]+r['box'][2])/info['width']-1) > .22]
    if len(candidates) != 1:
        return
    hit = candidates[0]
    n = next((i for i, row in enumerate(rows) if not any(r['id'] == hit['id'] for r in row)), len(rows))
    if not 3 <= n <= .45*data['fps'] or n+4 >= len(rows):
        return
    frames = [cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
              for _, image in _images(data, shot, range(n+5), cancel)]
    if len(frames) != n+5:
        return
    a, b = np.array(hit['box'][::2])*320/info['width']
    left, right = max(0, int(a-.22*(b-a))), min(320, int(b))
    area = [np.mean(cv2.absdiff(im[:, left:right], frames[-1][:, left:right]) > 36) for im in frames]
    if min(area[:n]) < .19 or area[n+2] > .10:
        return
    offsets = [np.zeros(2)]
    for i, (before, after) in enumerate(zip(frames, frames[1:])):
        shift = _downshift(before, after, left, right)
        if shift is None or area[i+1] < .12:
            break
        offsets.append(offsets[-1]+shift)
    if len(offsets) < n or offsets[-1][1] < .63*180:
        return
    # Continue only while foreground pixels remain; do not hold a projected
    # figure across the following unobstructed reaction shot.
    offsets = np.array(offsets)*[width/320, height/180]
    count = len(offsets)
    sx = (a+b)*.5*width/320
    keys = [[i, round(sx+x, 2), round(y, 2)] for i, (x, y) in enumerate(offsets)]
    with np.load(shot['camera'], allow_pickle=False) as camera:
        poses = camera['camera_to_world'][:count]
        if len(poses) != count:
            return
        lens = camera['intrinsics'][0, 0]
        relative = np.column_stack([(sx+offsets[:, 0]-.5*width)/lens,
                                    (.5*height-offsets[:, 1]-.77*height)/lens, -np.ones(count)])
        roots = poses[:, :3, 3]+np.einsum('nij,nj->ni', poses[:, :3, :3], relative)
    path = Path(folder)/'presence'/f"shot-{shot['id']}"/'support-exit.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, indices=np.arange(count), root_positions=roots,
                        world_rotations=np.repeat(poses[:, None, :3, :3], 24, axis=1))
    shot['actors'].append(dict(id=actor['id'], kind=actor['kind'], color_id=actor.get('color_id', actor['id']),
                               schematic=True, complete_partial=True, data=str(path), raw=str(detection),
                               source_person_ids=[], presence=dict(visible_range=[0, count]),
                               quality=dict(mode='tracked foreground descent; hidden joints approximate')))
    return dict(kind='release', actor=actor['id'], measured=count, keys=keys, box=crop['box'])


def _cropped_return(data, index, cancel):
    """Reconcile a dialogue split only inside a repeated, measured support view."""
    shots = data['shots']
    if not 0 < index < len(shots)-1:
        return
    before, cut, after = shots[index-1:index+2]
    a, b = before.get('fixed_support', {}), after.get('fixed_support', {})
    if (len(cut['actors']) != 2 or len(before['actors']) != 1 or len(after['actors']) != 1
            or a.get('kind') != 'crossbar' or b.get('kind') != 'crossbar'
            or a['actor'] != b['actor'] or abs(a['span']-b['span']) > .13*a['span']
            or abs(a['slope']-b['slope']) > .05):
        return
    places = {str(v['shot']): v.get('place') for v in
              (data.get('scene_continuity') or {}).get('views', ())}
    place = places.get(str(before['id']))
    if not place or place != places.get(str(after['id'])):
        return
    source = before['actors'][0]
    prior = source.get('dialogue_prior_identity')
    if (not prior or prior == source['id'] or prior != after['actors'][0].get('dialogue_prior_identity')
            or any(p['id'] == source['id'] for p in cut['actors'])):
        return
    possible = [p for p in cut['actors'] if p['id'] == prior]
    if len(possible) != 1:
        return
    actor = possible[0]
    row = _side(data, cut, actor, cancel)
    if not row:
        return
    # A passing foreground occluder can also span the crop. Require a reversal
    # of the waist motion consistent with a pull and subsequent descent.
    y = np.asarray(row['keys'])[:, 1]
    if max(min(y[0], y[-1])-min(y), max(y)-max(y[0], y[-1])) < .24*data['height']:
        return
    actor['fixed_support_prior_identity'] = prior
    actor['id'] = row['actor'] = source['id']
    actor['color_id'] = source.get('color_id', source['id'])
    actor.pop('display_color_id', None)
    for role in cut.get('stage_roles', {}).get('actors', ()):
        if role['actor'] == prior:
            role['actor'], role['color'] = actor['id'], actor['color_id']
            role.pop('display', None)
    if 'stage_review' in data:
        if __package__:
            from .previs_stage_roles import merge_review
        else:
            from previs_stage_roles import merge_review
        merge_review(data, data, None)
    return row


def collect(data, folder, cancel, retake=None):
    if (data.get('block_model') != 'REFERENCE' or data.get('motion_profile') != 'SIMPLIFIED'
            or any(data.get('cast_signature', ())) or not data.get('source')
            or not data.get('include_blockout', True) or data.get('held_prop_mode', 'AUTO') != 'AUTO'):
        return
    shots = data['shots']
    def eligible(shot):
        return (not shot.get('fixed_support') and (retake is None or str(shot['id']) == str(retake))
                and not any(shot.get(k) for k in ('held_props', 'contact_groups', 'grasp_segments', 'vehicle_observations')))
    for shot in shots:
        if not eligible(shot) or len(shot['actors']) != 1:
            continue
        actor = shot['actors'][0]
        if any(actor.get(k) for k in ('schematic', 'hand_supports', 'support', 'complete_partial')):
            continue
        cancel()
        row = _front(data, shot, actor, cancel)
        if row:
            shot['fixed_support'] = row
    if data.get('people_focus') != 'ALL':
        return
    returns = (data.get('scene_continuity') or {}).get('registered_returns', {})
    for i in range(1, len(shots)):
        prev, shot = shots[i-1:i+1]
        bar = prev.get('fixed_support', {})
        if not eligible(shot) or bar.get('kind') != 'crossbar':
            continue
        cancel()
        same = [a for a in shot['actors'] if a['id'] == bar['actor']]
        if len(same) == 1 and len(shot['actors']) == 2:
            row = _side(data, shot, same[0], cancel)
        elif not same and len(shot['actors']) == 2:
            row = _cropped_return(data, i, cancel)
        elif not same and len(shot['actors']) == 1:
            owner = returns.get(str(shot['id']), {}).get('owner')
            donor = next((s for s in shots[:i] if str(s['id']) == str(owner)), None)
            crop = (donor or {}).get('fixed_support', {})
            if (crop.get('kind') != 'cropped' or crop['actor'] != bar['actor']
                    or not any(a['id'] == shot['actors'][0]['id'] for a in donor['actors'])):
                continue
            row = _exit(data, shot, folder, prev['actors'][0], crop, cancel)
        else:
            continue
        if row:
            shot['fixed_support'] = row


def _elbow(shoulder, grip, hint, lengths, side):
    """Two sphere intersection, with a pole from the source elbow."""
    a, b = lengths
    displacement = grip-shoulder
    distance = np.linalg.norm(displacement)
    axis = displacement/distance
    length = (a*a-b*b+distance*distance)/(2*distance)
    center = shoulder+axis*length
    radius = np.sqrt(max(0., a*a-length*length))
    pole = hint-center
    pole[0] = side*max(side*pole[0], .055)
    pole -= axis*np.dot(pole, axis)
    return center+pole*(radius/max(1.e-7, np.linalg.norm(pole)))


def _geometry(row, values, lens, rest, lengths):
    """Solve in a frame centred on the static bar. +Y is camera depth."""
    focal, ox, oy = lens
    mid, level, x, y = values[:, :4].T
    reach = min(sum(pair) for pair in lengths)
    density = max(row['span']/(.71*reach), np.percentile(y-level, 94)/(.978*reach))
    depth = focal/density
    target = np.array([[s*row['span']*.5/density, .0, -s*row['span']*.5*row['slope']/density]
                       for s in (1., -1.)])
    center = np.column_stack(((mid-ox)/density, np.full(len(values), depth), (oy-level)/density))
    # Keep the cranium behind the bar even at the crest. Let the body move
    # nearer to the vertical below both hands during full extension.
    behind = .058+.169*np.clip((.77-(y-level)/(density*reach))/.34, 0., 1.)
    body = np.column_stack(((x-ox)*(depth+behind)/focal-center[:, 0], behind,
                            (oy-y)*(depth+behind)/focal-center[:, 2]))
    for shoulder, grip, pair in zip(rest, target, lengths):
        horizontal = np.linalg.norm(body[:, :2]+shoulder[:2]-grip[:2], axis=1)
        maximum = np.sqrt(np.maximum(0., (.997*sum(pair))**2-horizontal**2))
        body[:, 2] = np.maximum(body[:, 2], grip[2]-maximum-shoulder[2])
    elbows = []
    for k, (shoulder, grip, pair) in enumerate(zip(rest, target, lengths)):
        u, v = values[:, 4+2*k:6+2*k].T
        hints = np.column_stack(((u-mid)/density, behind+.045, (level-v)/density))
        elbows.append([_elbow(c+shoulder, grip, hint, pair, 1 if k == 0 else -1)
                       for c, hint in zip(body, hints)])
    return center, target, body, np.array(elbows).transpose(1, 0, 2), density


def _corners(rig, bone):
    points = []
    for mesh in rig.children:
        if mesh.type != 'MESH' or mesh.find_armature() != rig:
            continue
        group = mesh.vertex_groups.get(bone.name)
        if group:
            transform = rig.matrix_world.inverted() @ mesh.matrix_world
            points.extend(transform @ v.co for v in mesh.data.vertices
                          if any(m.group == group.index and m.weight > .5 for m in v.groups))
    return points


def _cap(rig, bone, blocks=None):
    """The reference mesh includes a hand in the forearm block, past the wrist."""
    points = _corners(rig, bone)
    axis = (bone.tail_local-bone.head_local).normalized()
    points.sort(key=lambda p: axis.dot(p-bone.head_local), reverse=True)
    if blocks is not None and len(points) == 8:
        blocks.append([tuple(p-bone.head_local) for p in points])
    if len(points) < 4:
        return
    cap = sum(points[1:4], points[0].copy())/4
    if 1.15*bone.length < (cap-bone.head_local).length < 1.65*bone.length:
        return cap


def _orient(source, direction, last):
    """Parallel transport prevents a half-turn when the forearm goes vertical."""
    if last is None:
        return source.rotation_difference(direction)
    return (last @ source).rotation_difference(direction) @ last


def _local(bone, rotation, parent):
    rest = bone.matrix_local.to_quaternion()
    return rest.inverted() @ parent.inverted() @ rotation @ rest


def _write(obj, frames, series):
    from .compat import action_curves
    anim = obj.animation_data
    curves = {(c.data_path, c.array_index): c for c in action_curves(anim.action, anim.action_slot)}
    for path, values in series.items():
        if path.endswith('quaternion'):
            for prev, cur in zip(values, values[1:]):
                cur.make_compatible(prev)
        ids = sparse(values, .00025)
        for j in range(len(values[0])):
            c = curves.get((path, j))
            if c is None:
                continue
            for key in reversed(list(c.keyframe_points)):
                if frames[0] <= key.co.x <= frames[-1]:
                    c.keyframe_points.remove(key, fast=True)
            for i in ids:
                k = c.keyframe_points.insert(float(frames[i]), float(values[i][j]), options={'FAST'})
                k.interpolation = 'LINEAR'
            c.update()


def _rod(scene, shot, origin, base, density, row, width):
    import bpy
    from .compat import solid_material
    from .previs_scene_landmarks import _tubes
    from .previs_set_objects import place
    length = width*.90/density
    axis = np.array([1., 0., -row['slope']])*length
    verts, faces = _tubes([(-axis, axis)], .5*row['diameter']/density, 20)
    mesh = bpy.data.meshes.new('固定横杆')
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(solid_material('横杆', (.24, .275, .30, 1.), roughness=.54))
    mesh.update()
    rod = bpy.data.objects.new('固定横杆', mesh)
    rod['octap_previs_shot_id'] = str(shot['id'])
    rod['octap_fixed_support_span'] = row['span']/density
    collection = bpy.data.collections.new('场地 · 横杆')
    scene.collection.children.link(collection)
    collection.objects.link(rod)
    matrix = base.to_matrix().to_4x4()
    matrix.translation = origin
    place(collection, [rod], 'crossbar/'+str(shot['id']), [(shot['id'], shot['first']+1, shot['end']+1, matrix)])


def _crop_range(depth, lens, waist, head, radius):
    """Largest constant camera distance keeping the head sphere above the crop."""
    focal, _, cy = lens
    top = cy + .02*cy
    limit = (focal*head[2]-top*head[1]-radius*np.hypot(focal, top))/(waist+top-cy)
    return max(.80*depth, min(depth, limit))


def _apply(scene, data, shot, row, rig, cam, *, profile=None):
    from mathutils import Matrix, Quaternion, Vector
    from .compat import action_curves
    bones = rig.data.bones
    arms = [(bones.get(side+'_upper_arm'), bones.get(side+'_forearm')) for side in ('left', 'right')]
    if (not bones.get('motion_root') or not all(a and b for a, b in arms)
            or rig.parent or rig.constraints or not rig.animation_data or not rig.animation_data.action
            or any(b.constraints or b.rotation_mode != 'QUATERNION' for b in rig.pose.bones)):
        return
    front = row['kind'] == 'crossbar'
    count = len(row['keys']) if row['kind'] == 'release' else shot['end']-shot['first']
    frames = list(range(shot['first']+1, shot['first']+count+1))
    values = observe(row['keys'], np.arange(count))
    scene.frame_set(frames[0])
    width, height = data['width'], data['height']
    lens = (cam.data.lens*width/cam.data.sensor_width, width*(.5-cam.data.shift_x), height*.5+width*cam.data.shift_y)
    neutral = Quaternion((1., 0., 0.), -np.pi/2)
    base = cam.matrix_world.to_quaternion() @ neutral
    root = bones['motion_root']
    shoulder = (arms[0][0].head_local+arms[1][0].head_local)*.5
    rest = np.array([tuple(a.head_local-shoulder) for a, _ in arms])
    blocks = []
    fitted = None
    tips = [_cap(rig, b, blocks if front else None) for _, b in arms]
    if any(p is None for p in tips):
        return
    # Hidden legs must stay clear of the generated floor. Fit a single
    # relaxed knee bend for the take, avoiding a planted-foot counter-motion.
    ground = [o for o in scene.objects if o.type == 'MESH' and not o.hide_render
              and str(o.get('octap_set_asset', '')).endswith('/ground')]
    floor = max((o.matrix_world @ Vector(v)).z for o in ground for v in o.bound_box) if ground else None
    clearance = []
    tracks = {}
    camera = {}
    previous = {}
    if front:
        if (cam.parent or cam.constraints or cam.rotation_mode != 'QUATERNION'
                or not cam.animation_data or not cam.animation_data.action or cam.delta_rotation_quaternion.angle > .001):
            return
        pairs = [(a.length, (p-b.head_local).length) for (a, b), p in zip(arms, tips)]
        center, grips, body, elbow, density = _geometry(row, values, lens, rest, pairs)
        if (len(blocks) == 2 and rig.get('octap_previs_head_width')
                and rig.get('octap_previs_head_center') is not None):
            from .previs_crossbar_contact import fit
            upper = np.array([tuple(a.tail_local-a.head_local) for a, _ in arms])
            lower = np.array([tuple(p-b.head_local) for (_, b), p in zip(arms, tips)])
            sleeves = [[tuple(p-a.head_local) for p in _corners(rig, a)] for a, _ in arms]
            head = np.asarray(rig['octap_previs_head_center'])-np.asarray(shoulder)
            if all(len(v) == 8 for v in sleeves):
                contact = fit(row, values, center, grips, body, rest, density, upper, lower, np.asarray(blocks),
                              np.asarray(sleeves), head, .5*rig['octap_previs_head_width'], data['fps'])
                if contact is not None:
                    body, fitted = contact
        origin = cam.matrix_world.translation+base @ Vector(center[0])
        camera['rotation_quaternion'] = [cam.rotation_quaternion.copy() for _ in frames]
        camera['location'] = []
    else:
        side = np.sign(row['box'][0]+row['box'][2]-width)
        depth = lens[0]/((row['box'][2]-row['box'][0])*2.31)
        facing = Quaternion((0., 0., 1.), -.83*side)
        if row['kind'] == 'cropped' and rig.get('octap_previs_head_width'):
            bottom = max(values[:, 0])
            tilt = Quaternion((0., 1., 0.), side*(.06+.25*bottom/height))
            head = Vector(rig['octap_previs_head_center'])-bones['hips'].head_local
            depth = _crop_range(depth, lens, bottom, tilt @ facing @ head, rig['octap_previs_head_width']*.5)
            if profile is not None:
                yaw, depth = profile
                facing = Quaternion((0., 0., 1.), -side*yaw)
    def add(bone, rot):
        tracks.setdefault(rig.pose.bones[bone.name].path_from_id('rotation_quaternion'), []).append(rot)
    for i, frame in enumerate(frames):
        scene.frame_set(frame)
        world = rig.matrix_world
        if rig.hide_render or abs(world.to_scale().x-1.) > .001:
            return
        if front:
            if abs(cam.data.lens*width/cam.data.sensor_width-lens[0]) > .025*lens[0]:
                return
            camera['location'].append(origin-base @ Vector(center[i])-cam.delta_location)
            position = origin+base @ Vector(body[i])
            rotation = base
            pivot = shoulder
            directions = [(elbow[i, k]-body[i]-rest[k], grips[k]-elbow[i, k]) for k in range(2)]
        else:
            base = cam.matrix_world.to_quaternion() @ neutral
            if row['kind'] == 'cropped':
                y = values[i, 0]
                x = (row['box'][0]+row['box'][2])/2-side*.135*y
                pivot = bones['hips'].head_local
                lean = .06+.25*y/height
            else:
                x, y = values[i]
                y -= .11*height
                pivot = Vector(rig['octap_previs_head_center'])
                lean = .14-.4*y/height
            position = cam.matrix_world.translation+base @ Vector(((x-lens[1])*depth/lens[0], depth,
                                                                     (lens[2]-y)*depth/lens[0]))
            rotation = base @ Quaternion((0., 1., 0.), side*lean) @ facing
            directions = [((.68*s-.30*side, -.44*s, .88), (-.36*s+.13*side, .28*s, 1.)) for s in (1, -1)]
        local = world.to_quaternion().inverted() @ rotation
        if floor is not None and row['kind'] != 'cropped':
            clearance.append(min((position+rotation @ (bones[s+'_thigh'].head_local-pivot)).z
                                 for s in ('right', 'left'))-floor)
        add(root, _local(root, local, Quaternion()))
        shift = world.inverted() @ position+local @ (root.head_local-pivot)
        tracks.setdefault(rig.pose.bones[root.name].path_from_id('location'), []).append(root.matrix_local.inverted() @ shift)
        for k, ((a, b), p, (up, down)) in enumerate(zip(arms, tips, directions)):
            parent = local
            for bone, source, target in ((a, a.tail_local-a.head_local, up), (b, p-b.head_local, down)):
                if not front and bone == a:
                    # A cropped hang uses a fixed pair of arm directions.
                    # Its hinge must face the lower segment, including on
                    # a mirrored side. Keep the wrist and the grip intact.
                    from .previs_crossbar_contact import _basis
                    rest_pair = _basis(np.asarray(source), [0., -1., 0.])
                    bent = _basis(np.asarray(up), np.asarray(down))
                    q = Matrix(bent@rest_pair.T).to_quaternion()
                elif fitted is None:
                    q = _orient(source, Vector(target), previous.get(bone.name))
                else:
                    q = Matrix(fitted[i, k, int(bone == b)]).to_quaternion()
                previous[bone.name] = q
                goal = world.to_quaternion().inverted() @ base @ q
                add(bone, _local(bone, goal, parent))
                parent = goal
    if clearance:
        available = min(clearance)-.17
        upper = bones['left_thigh'].length
        lower = bones['left_shin'].length
        curl = np.arccos(np.clip((available-upper)/lower, -.42, .95))
        for side in ('left', 'right'):
            parent = Quaternion()
            for name, angle in (('thigh', -.18*curl), ('shin', curl), ('foot', .26*curl)):
                bone = bones[side+'_'+name]
                rot = Quaternion((1., 0., 0.), angle)
                for _ in frames:
                    add(bone, _local(bone, rot, parent))
                parent = rot
    # Omit inherited rotations and translations that would displace the solved
    # shoulders. Only replace this generated segment, leaving visibility intact.
    for b in rig.pose.bones:
        if b.name == 'motion_root':
            continue
        tracks.setdefault(b.path_from_id('rotation_quaternion'), [Quaternion() for _ in frames])
        tracks[b.path_from_id('location')] = [Vector() for _ in frames]
    curves = action_curves(rig.animation_data.action, rig.animation_data.action_slot)
    available = {(c.data_path, c.array_index) for c in curves}
    if any((path, i) not in available for path, seq in tracks.items() for i in range(len(seq[0]))
           if any(abs(v[i]-(1 if path.endswith('quaternion') and i == 0 else 0)) > .0001 for v in seq)):
        return
    if front:
        _rod(scene, shot, origin, base, density, row, width)
        _write(cam, frames, camera)
    _write(rig, frames, tracks)
    rig['octap_fixed_support'] = row['kind']
    return True


def install(scene, data, retake=None):
    from .previs_prop_scene import _camera, _locked
    current, sub = scene.frame_current, scene.frame_subframe
    results = []
    try:
        for shot in data['shots']:
            row = shot.get('fixed_support')
            if not row or (retake is not None and str(shot['id']) != str(retake)):
                continue
            try:
                cam = _camera(scene, shot)
            except ValueError:
                continue
            rigs = [r for r in scene.objects if r.type == 'ARMATURE'
                    and str(r.get('octap_previs_shot_id')) == str(shot['id'])
                    and str(r.get('octap_previs_actor')) == str(row['actor'])
                    and r.get('octap_block_preset') == 'REFERENCE' and not r.get('octap_custom_character')]
            if len(rigs) != 1 or _locked(rigs[0]) or _locked(cam) or rigs[0].get('octap_fixed_support'):
                continue
            if _apply(scene, data, shot, row, rigs[0], cam):
                results.append(dict(shot=shot['id'], actor=row['actor'], kind=row['kind'], measured=row['measured']))
        if not retake and any(r['kind'] in ('cropped', 'release') for r in results):
            import bpy
            from .previs_support_side import finish
            if bpy.context.scene == scene:
                finish(bpy.context, data, results)
    finally:
        scene.frame_set(current, subframe=sub)
    return dict(installed=sum(r['kind'] == 'crossbar' for r in results), changed=bool(results), shots=results)

