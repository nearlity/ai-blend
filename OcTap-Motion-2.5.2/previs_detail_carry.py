"""A shoulder-carried block for a verified rear tracking shot."""

import re

import numpy as np


def _subject(data, shot, opening):
    # Held-item hands are unreliable for a shoulder bag. Only take the noun
    # from the principal's own description, never a bystander's or another cut's.
    if (data.get('held_prop_mode') != 'AUTO' or opening.get('kind') != 'approach'
            or opening.get('reverse') or not opening.get('evidence', {}).get('receding')
            or shot.get('held_props')):
        return None
    review = data.get('scene_continuity', {}).get('performance_candidates') or {}
    rows = [e for s in review.get('shots', ()) if str(s['shot']) == str(shot['id'])
            for e in s.get('entities', ()) if e.get('role') == 'principal']
    if review.get('state') != 'observed' or len(rows) != 1:
        return None
    text = str(rows[0].get('description', '')).lower()
    if (not re.search(r'\b(?:bag|handbag|purse|satchel|tote)\b', text)
            or re.search(r'\b(?:without|no|not|backpack)\b', text)):
        return None
    ids = [p for a in shot['actors'] if str(a['id']) == opening['actor']
           for p in a.get('source_person_ids', ())]
    return int(ids[0]) if len(ids) == 1 else None


def _outline(image, lines):
    """Match a long inner seam, an outward rim and a contrasting base.

    Coordinates run outward from the spine, in hundredths of shoulder span
    and shoulder-to-hip height. The same detector sees both sides.
    """
    seams, rims, bases = [], [], []
    for x, y, u, v in lines:
        if y > v:
            x, y, u, v = u, v, x, y
        if (10 <= y <= 48 and 62 <= v <= 103 and v-y >= 33
                and 3 <= u <= 45 and abs(x-u) < .3*(v-y)):
            seams.append((y, u, v))
        if (15 <= y <= 58 and 62 <= v <= 105 and v-y >= 28
                and 41 <= u <= 84 and .25*(v-y) < u-x < 1.05*(v-y)):
            rims.append((y, u, v))
        if x > u:
            x, y, u, v = u, v, x, y
        if 59 <= y <= 101 and u-x > 18 and x < 53 and u < 91 and -.3*(u-x) < v-y < .85*(u-x):
            cols = np.rint(np.linspace(x+2, u-2, 12)).astype(int)
            rows = np.rint(y+(cols-x)*(v-y)/(u-x)).astype(int)
            if rows.max()+4 >= len(image):
                continue
            contrast = image[rows-4, cols].astype(float) - image[rows+4, cols]
            if abs(np.median(contrast)) > 15:
                bases.append((x, y, u, v))
    for top, inside, bottom in seams:
        for x, y, u, v in bases:
            if abs(inside-x) > 16 or abs(y-bottom) > 12:
                continue
            for start, outside, end in rims:
                if (24 <= outside-inside <= 76 and abs(outside-u) <= 29
                        and abs(end-v) <= 19 and abs(start-top) <= 25):
                    return float((inside+outside)/200)
    return None


def _choose(samples, fps):
    hits = {side: [(i, scale, row[side]) for i, scale, row in samples if side in row]
            for side in ('left', 'right')}
    side = max(hits, key=lambda k: len(hits[k]))
    rows = hits[side]
    # An isolated buckle, a bilateral jacket hem or a stationary sign
    # behind the actor must not become a new object.
    if (len(rows) < max(5, .25*len(samples)) or min(map(len, hits.values())) > 1
            or rows[-1][0]-rows[0][0] < fps or min(r[1] for r in rows) > .84*max(r[1] for r in rows)):
        return None
    center = np.median([x for _, _, x in rows])
    return dict(side=side, samples=len(rows), trace=[
        [i, round(float(np.clip((x-center)*.65, -.075, .075)), 4)] for i, _, x in rows])


def observe(data, shot, directory, opening, cancel):
    person = _subject(data, shot, opening)
    if person is None:
        return
    import cv2
    pose_path = directory / ('person-%d-source-pose.npz' % person)
    if not pose_path.is_file() or not hasattr(cv2, 'createLineSegmentDetector'):
        return
    with np.load(pose_path, allow_pickle=False) as z:
        joints = z['keypoints'][:shot['end']-shot['first']]
    movie = cv2.VideoCapture(str(directory / 'input.mp4'))
    detector = cv2.createLineSegmentDetector()
    fps = float(data['fps'])
    step = max(1, round(fps*.2), len(joints)//48)
    samples = []
    try:
        for i, pose in enumerate(joints):
            if i % 8 == 0:
                cancel()
            if not movie.grab():
                break
            if i % step or not np.all(pose[[5, 6, 7, 8, 11, 12], 2] > .45):
                continue
            shoulder = pose[5:7, :2].mean(0)
            hip = pose[11:13, :2].mean(0)
            height = hip[1]-shoulder[1]
            span = pose[6, 0]-pose[5, 0]
            if not (height > 88 and .45*height < span < 1.15*height
                    and pose[7, 0] < shoulder[0] < pose[8, 0] and pose[11, 0] < pose[12, 0]):
                continue
            ok, frame = movie.retrieve()
            if not ok:
                break
            width = .5*span + .35*height
            if (hip[1] >= frame.shape[0] or min(hip[0], shoulder[0]) < width
                    or max(hip[0], shoulder[0])+width >= frame.shape[1]):
                continue
            row = {}
            for sign, side in ((-1, 'left'), (1, 'right')):
                transform = np.array([[sign*width/100, (hip[0]-shoulder[0])/100, shoulder[0]],
                                      [0, height/100, shoulder[1]]])
                crop = cv2.warpAffine(frame, transform, (100, 120),
                                      flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                lines = detector.detect(gray)[0]
                if lines is not None:
                    center = _outline(gray, lines[:, 0].astype(float))
                    if center is not None:
                        row[side] = center
            samples.append((i, height, row))
    finally:
        movie.release()
    bag = _choose(samples, fps)
    if bag:
        opening['shoulder_bag'] = bag


def _shape(low, high, side):
    """Place the pouch behind the arm's sweep and run a strap over the shoulder."""
    width, depth, height = high-low
    sign = -1 if side == 'right' else 1
    anchor = np.array([.425*width*sign, high[1], high[2]])
    vertices, faces = [], []

    def section(x, y, z, span, dy, dz):
        return [(x*sign*width + a*span*width, (y+b*dy)*depth, (z+b*dz)*height)
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    def loft(rings):
        base = len(vertices)
        vertices.extend(v for ring in rings for v in ring)
        faces.append(tuple(range(base+3, base-1, -1)))
        for j in range(base, len(vertices)-4, 4):
            for k in range(4):
                a, b = j+k, j+(k+1)%4
                faces.append((a, b, b+4, a+4))
        faces.append(tuple(range(len(vertices)-4, len(vertices))))

    # The Y offset keeps the front of the block behind the elbow even
    # when the held arm swings back. Positive local Y is posterior.
    loft([section(.04, .67, -.78, .255, .19, 0), section(0, .67, -.37, .22, .17, 0)])
    loft([section(0, .67, -.375, .042, .04, 0), section(0, .055, .018, .042, .04, .012),
          section(0, -.46, .018, .042, 0, .012)])
    return anchor, vertices, faces


def install(scene, shot, rig, mesh, material):
    import bpy
    from mathutils import Matrix
    from .previs_scene import _visibility

    bag = shot['detail_view']['shoulder_bag']
    torso = {mesh.vertex_groups[n].index for n in ('hips', 'spine', 'chest', 'upper_chest')}
    points = np.array([tuple(mesh.matrix_local @ v.co) for v in mesh.data.vertices
                       if any(g.group in torso and g.weight > .5 for g in v.groups)])
    if not len(points):
        return
    anchor, vertices, faces = _shape(points.min(0), points.max(0), bag['side'])
    geometry = bpy.data.meshes.new('肩包')
    geometry.from_pydata(vertices, [], faces)
    geometry.update()
    geometry.materials.append(material)
    obj = bpy.data.objects.new('肩包', geometry)
    scene.collection.objects.link(obj)
    pivot = bpy.data.objects.new('肩包 · 肩点', None)
    scene.collection.objects.link(pivot)
    pivot.empty_display_size = .02
    for part in (obj, pivot):
        part['octap_previs_shot_id'] = str(shot['id'])
    obj['octap_detail_carry'] = bag['side']
    obj.parent = pivot
    pivot.parent = rig
    pivot.parent_type = 'BONE'
    pivot.parent_bone = 'upper_chest'
    bone = rig.data.bones[pivot.parent_bone]
    rest = bone.matrix_local @ Matrix.Translation((0, bone.length, 0))
    pivot.matrix_parent_inverse = rest.inverted() @ Matrix.Translation(tuple(anchor))
    for i, roll in bag['trace']:
        obj.rotation_euler.y = roll if bag['side'] == 'right' else -roll
        obj.keyframe_insert('rotation_euler', index=1, frame=shot['first']+1+i)
    _visibility([obj, pivot], shot['first']+1, shot['end']+1)
