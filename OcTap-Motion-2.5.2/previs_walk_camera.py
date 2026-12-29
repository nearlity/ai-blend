"""Single, fully observed walkers. Verify a fixed-centre pan against held-out bearings and feet."""
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

KEY = 'walk_background_bearings_v1'


def _ray_rotation(a, b, K):
    def rays(p):
        q = np.column_stack((p, np.ones(len(p)))) @ np.linalg.inv(K).T
        return q/np.linalg.norm(q, axis=1, keepdims=True)

    # Leave alternate features out of every fitting step. Re-evaluate their
    # directions after trimming outliers among the training points only.
    x, y = rays(a), rays(b)
    train = np.arange(len(a)) % 2 == 0
    keep = train.copy()
    for threshold in (.013, .006, .003, .002, .0015, .0013):
        if keep.sum() < 24:
            return None
        u, _, vt = np.linalg.svd(y[keep].T @ x[keep])
        rotation = u @ np.diag([1., 1., np.linalg.det(u@vt)]) @ vt
        prediction = x @ rotation.T @ K.T
        error = np.linalg.norm(prediction[:, :2]/prediction[:, 2, None]-b, axis=1)
        keep = train & (error <= threshold*2*K[0, 2])
    return rotation, error[~train], ~train


def _pair(first, features, image, mask, K, relative):
    import cv2
    options = dict(winSize=(21, 21), maxLevel=3)
    b, good, err = cv2.calcOpticalFlowPyrLK(first, image, features, None, **options)
    if b is None:
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(image, first, b, None, **options)
    if back is None:
        return None
    h, w = image.shape
    ok = ((good[:, 0] > 0) & (reverse[:, 0] > 0) & (err[:, 0] < 22.)
          & (np.linalg.norm(back[:, 0]-features[:, 0], axis=1) < .75)
          & (b[:, 0] > 3).all(1) & (b[:, 0] < [w-4, h-4]).all(1))
    x, y = np.rint(b[ok, 0]).astype(int).T
    ok[ok] = mask[y, x] > 0
    if ok.sum() < 100:
        return None
    a, b = features[ok, 0].astype(float), b[ok, 0].astype(float)
    fitted = _ray_rotation(a, b, K)
    if fitted is None:
        return None
    rotation, err, test = fitted
    if np.median(err) > .0017*w or np.percentile(err, 90) > .006*w:
        return None
    # A true depth-dependent translation must explain held-out matches along
    # their epipolar lines. Check independent cells on both sides of the frame.
    a, b = a[test], b[test]
    inv = np.linalg.inv(K)
    rays = np.column_stack((a, np.ones(len(a)))) @ inv.T
    line = np.cross(rays @ relative[:3, :3].T, relative[:3, 3]) @ inv
    dist = np.abs((np.column_stack((b, np.ones(len(b))))*line).sum(1))
    ep = dist/np.maximum(1.e-9, np.linalg.norm(line[:, :2], axis=1))
    bins = np.floor(a/[w, h]*[4, 3]).astype(int)
    cells, opposed = [], []
    for cell in np.unique(bins, axis=0):
        region = (bins == cell).all(1)
        if region.sum() >= 4 and np.median(err[region]) < .002*w:
            cells.append(cell)
            if np.median(ep[region]) > .003*w:
                opposed.append(cell)
    if (len(cells) < 5 or np.ptp(np.asarray(cells)[:, 0]) < 2 or np.ptp(np.asarray(cells)[:, 1]) < 1):
        return None
    contradiction = bool(len(opposed) >= 4 and np.ptp(np.asarray(opposed)[:, 0]) >= 2
                         and np.ptp(np.asarray(opposed)[:, 1]) >= 1 and np.median(ep) > .003*w)
    return rotation, dict(samples=len(err), median_px=float(np.median(err)), regions=len(cells),
                          epipolar_px=float(np.median(ep)), contradiction=contradiction)


def _possible(people, report, fps, E):
    return (max(60, round(2*fps)) <= len(E) <= 360 and len(people.get('tracks', ())) == 1
            and report.get('supported_frames', 0) >= .95*len(E)
            and len(report.get('registered_depth_anchors', ())) >= 5
            and 'focal_px' not in report
            and not any(report.get(k) for k in ('rotation_only', 'verified_rotation_gaps_v1',
                                                 'verified_pan_tilt_tail_v1', 'fixed_focal_pan_tail_v2')))


def _weak_parallax(video, E):
    try:
        with np.load(Path(video).parent/'da3-raw.npz', allow_pickle=False) as archive:
            indices = archive['indices'].astype(int)
            raw = archive['extrinsics']
            depth = archive['depth'][:, ::12, ::12]
    except (BadZipFile, OSError, KeyError, ValueError, IndexError):
        return False
    if (indices.ndim != 1 or len(indices) < 6 or indices[0] != 0 or np.any(np.diff(indices) <= 0)
            or not .9*(len(E)-1) < indices[-1] < len(E) or raw.shape != (len(indices), 3, 4)):
        return False
    depths = depth[np.isfinite(depth) & (depth > 0.)]
    if not depths.size:
        return False
    distance = np.median(depths)

    def span(pose):
        positions = -np.einsum('nji,nj->ni', pose[:, :3, :3], pose[:, :3, 3])
        return np.ptp(positions, axis=0)/distance

    estimate = span(E[indices])
    measured = np.linalg.norm(span(raw))
    return bool(measured < .02 and estimate[1] > .035
                and np.linalg.norm(estimate) > max(.09, 8.*measured))


def measure(video, people, K, E, report, fps, cancel):
    """Worker hook. Store evidence alone. Never change the original camera or actor solve."""
    import cv2
    if __package__:
        from . import previs_background as background
    else:
        import previs_background as background

    report.pop(KEY, None)
    if (not _possible(people, report, fps, E) or np.shape(E) != (len(E), 4, 4)
            or np.shape(K) != (3, 3) or not np.isfinite(K).all() or not np.isfinite(E).all()
            or min(K[0, 0], K[1, 1]) <= 0. or abs(K[0, 0]-K[1, 1]) > .5
            or not _weak_parallax(video, E)):
        return
    cap = cv2.VideoCapture(str(video))
    rotations, checks = [], []
    try:
        ref = np.linalg.inv(E[0])
        for i in range(len(E)):
            cancel()
            ok, image = cap.read()
            if not ok:
                return
            h, w = image.shape[:2]
            sw = min(720, w)
            sh = round(h*sw/w)
            gray = cv2.cvtColor(cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            mask = background.background_mask(people, i, fps, sw, sh, source=(w, h), pad=15, margin=.15)
            if not i:
                if abs(K[0, 2]-w*.5) > .5 or abs(K[1, 2]-h*.5) > .5:
                    return
                scaled = np.diag([sw/w, sh/h, 1.]) @ K
                first = gray
                features = cv2.goodFeaturesToTrack(gray, 600, .005, 5, mask=mask, blockSize=5)
                if features is None or len(features) < 100:
                    return
                rotations.append(np.eye(3))
                continue
            match = _pair(first, features, gray, mask, scaled, E[i]@ref)
            if match is None:
                return
            rotations.append(match[0])
            checks.append(match[1])
    except (cv2.error, np.linalg.LinAlgError):
        return
    finally:
        cap.release()
    if sum(row['contradiction'] for row in checks) < max(5, round(fps*.18)):
        return
    report[KEY] = dict(rotations=np.round(rotations, 9).tolist(), checks=checks,
                       focal_px=float(K[0, 0]), dimensions=[w, h])

def _local(view, points):
    return points @ view[:, :3, :3].transpose(0, 2, 1)+view[:, None, :3, 3]


def _uv(view, points, K):
    local = _local(view, points)
    if np.any(local[..., 2] >= -.1):
        return None
    pixel = (local*[1., -1., -1.]) @ K.T
    return pixel[..., :2]/pixel[..., 2, None]


def _restore(view, hips, target):
    """Keep the original horizontal image coordinate and camera depth on a level floor."""
    diff = target-_local(view, hips[:, None])[:, 0]
    basis = view[:, [0, 2], :2]
    if np.min(np.abs(np.linalg.det(basis))) < .8:
        return None
    offset = np.zeros_like(hips, dtype=float)
    offset[:, :2] = (np.linalg.inv(basis) @ diff[:, [0, 2], None])[:, :, 0]
    return offset


def _plan(camera, rotations, K, sample, fps):
    source = sample['source'][0][:, 11:]
    n = len(camera)
    if (rotations.shape != (n, 3, 3) or not np.isfinite(rotations).all()
            or not np.allclose(np.linalg.det(rotations), 1., atol=1.e-5)
            or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1.e-5)):
        return None
    legs = sample['legs']
    hips = legs[:, :, 0].mean(1)
    anchors = (sample['foot_gap'] < .012) & (source[:, 4:, 2] > .70)
    train = anchors & (np.arange(n)[:, None] % 2 == 0)
    test = anchors & ~train
    if (min(train.sum(), test.sum()) < .20*n or np.min(anchors.sum(0)) < .14*n
            or np.ptp(camera[:, 2, 3]) < .24):
        return None
    # Camera bearings come only from the background. A single height is fit
    # to even stance samples. Hold all odd exposures out of the height solve.
    old = np.linalg.inv(camera)
    target = _local(old, hips[:, None])[:, 0]
    axis = np.diag([1., -1., -1.])
    trial = camera.copy().astype(float)
    trial[:, :3, :3] = camera[0, :3, :3] @ axis @ rotations.transpose(0, 2, 1) @ axis
    trial[:, :3, 3] = camera[0, :3, 3]
    feet = legs[:, :, 2]
    plane = sample['soles'][..., 2]-sample['foot_gap']
    if not np.isfinite(plane).all() or np.ptp(plane) > .001:
        return None
    floor = float(np.median(plane))

    def evaluate(h):
        trial[:, 2, 3] = floor+h
        view = np.linalg.inv(trial)
        delta = _restore(view, hips, target)
        pixels = _uv(view, feet+delta[:, None], K) if delta is not None else None
        return pixels, delta

    a, _ = evaluate(.75)
    b, _ = evaluate(1.75)
    if a is None or b is None:
        return None
    coefficient = (b-a)[..., 1]
    if np.min(coefficient[train]) < 1.:
        return None
    values = .75+(source[:, 4:, 1]-a[..., 1])[train]/coefficient[train]
    height = float(np.median(values))
    if not .6 < height < 2.2 or np.median(np.abs(values-height)) > .085:
        return None
    fit, delta = evaluate(height)
    original = _uv(old, feet, K)
    if fit is None or original is None or np.max(np.linalg.norm(delta, axis=1)) > 1.:
        return None
    metrics = []
    pairs = anchors[1:] & anchors[:-1]
    if pairs.sum() < .3*n:
        return None
    for projection, world in ((original, feet), (fit, feet+delta[:, None])):
        error = np.linalg.norm(projection-source[:, 4:, :2], axis=2)[test]
        step = np.linalg.norm(np.diff(world[..., :2], axis=0), axis=2)[pairs]
        metrics.append([np.median(error), np.percentile(error, 90), np.percentile(step, 95)])
    previous, proposed = np.asarray(metrics)
    if (np.any(proposed > previous*[.75, .8, .85]) or previous[0]-proposed[0] < .012*K[0, 2]
            or np.max(np.linalg.norm(np.diff(delta, axis=0), axis=1))*fps > 2.5):
        return None
    return trial, delta, dict(height=height, holdout=int(test.sum()), old=previous.tolist(), new=proposed.tolist())


def _room(scene, rig, floor, path):
    """Avoid changing a binding to an observed near object, wall, seat or moving prop."""
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.parent == rig:
            continue
        if obj.parent or obj.constraints:
            return False
        corners = np.asarray(obj.bound_box)
        world = np.asarray(obj.matrix_world)
        bounds = corners @ world[:3, :3].T+world[:3, 3]
        if bounds[:, 2].max() <= floor+.002:
            continue
        low, high = bounds[:, :2].min(0), bounds[:, :2].max(0)
        distance = np.maximum(np.maximum(low-path, path-high), 0.)
        if np.min(np.linalg.norm(distance, axis=1)) < 1.25:
            return False
    return True


def finish(context, entry, data, blockout):
    """Blender hook for a new, fully visible single walker. Trial both actions together."""
    from mathutils import Matrix, Vector
    from . import previs_finish_ground as ground
    from .previs_finish_camera import _capture
    from .previs_finish_ground_smoothing import _hinge_failures

    camera, rig, shot, actor = entry
    scene = context.scene
    if (len(data['shots']) != 1 or len(shot.get('actors', ())) != 1 or not shot.get('quality')
            or not rig.get('octap_walk_support') or rig.get('octap_walk_exit') or rig.get('octap_walk_camera')
            or rig.get('octap_walk_opening')
            or rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character')
            or any(shot.get(k) for k in ('held_props', 'contact_groups', 'detail_view', 'vehicle_view'))
            or camera.rotation_mode != 'QUATERNION' or camera.data.type != 'PERSP'
            or any(obj.parent or obj.constraints or not obj.animation_data or not obj.animation_data.action
                   or obj.animation_data.nla_tracks or obj.animation_data.drivers for obj in (camera, rig))):
        return False
    try:
        quality = json.loads(Path(shot['quality']).read_text(encoding='utf-8-sig'))
        report = quality.get(KEY)
        if (not report or report['dimensions'] != [data['width'], data['height']]
                or quality.get('rotation_only') or 'focal_px' in quality):
            return False
        rotations = np.asarray(report['rotations'], dtype=float)
        focal = float(report['focal_px'])
        K = np.array([[focal, 0., data['width']*.5], [0., focal, data['height']*.5], [0., 0., 1.]])
        fps = data['fps']
        sample = ground._collect(context, *entry, data, blockout)
        if (not sample or not sample['present'].all() or not sample['ground_editable'].all()
                or sample['contact_ground_owned'] or sample['posture_exempt'].any()
                or sample['floor'].source != 'evaluated_ground_mesh' or sample['gait'].mean() < .4):
            return False
        frames = sample['frames']
        (original, lens, local, intrinsics), _ = _capture(scene, camera, frames)
        expected = np.array([focal/data['width'], focal/data['height'], .5, .5])
        if np.ptp(lens) > .001 or np.max(np.abs(intrinsics-expected)) > .001:
            return False
        # Require the full original camera action so rebinding a discarded
        # trial also restores every initial local transform channel.
        anim = camera.animation_data
        keyed = {(curve.data_path, curve.array_index) for curve in ground.action_curves(anim.action, anim.action_slot)
                 if not curve.mute and len(curve.keyframe_points) >= len(frames)}
        if any((key, i) not in keyed for key, n in (('location', 3), ('rotation_quaternion', 4))
               for i in range(n)):
            return False
        planned = _plan(original, rotations, K, sample, fps)
    except (KeyError, OSError, ValueError, TypeError, np.linalg.LinAlgError):
        return False
    if planned is None:
        return False
    target, delta, evidence = planned
    path = sample['joints'][:, 0, :2]+delta[:, :2]
    floor = np.median(sample['soles'][..., 2]-sample['foot_gap'])
    if not _room(scene, rig, floor, path):
        return False
    before = ground._metrics(sample)
    prior = _hinge_failures(scene, entry, fps)
    keys = []
    last = None
    for i, frame in enumerate(frames):
        scene.frame_set(int(frame))
        rotation = Matrix(target[i, :3, :3]).to_quaternion()
        rotation.make_compatible(last if last is not None else camera.rotation_quaternion)
        last = rotation
        # Respect any existing static camera delta left by the initial solve.
        location = local[i]+target[i, :3, 3]-original[i, :3, 3]
        keys.append((int(frame), rotation, Vector(location), rig.delta_location.copy()+Vector(delta[i])))
    with (ground._GroundActionTrials(scene, rig, ()) as motion,
          ground._GroundActionTrials(scene, camera, ()) as framing):
        body = motion.copy(motion.original)
        view = framing.copy(framing.original)
        motion.bind(body)
        framing.bind(view)
        for frame, rotation, location, root in keys:
            camera.rotation_quaternion = rotation
            camera.location = location
            camera.keyframe_insert('location', frame=frame)
            camera.keyframe_insert('rotation_quaternion', frame=frame)
            rig.delta_location = root
            rig.keyframe_insert('delta_location', frame=frame)
        (actual, _, _, _), _ = _capture(scene, camera, frames)
        result = ground._collect(context, *entry, data, blockout, source=sample['source'], floor=sample['floor'])
        after = ground._metrics(result)
        if (np.max(np.abs(actual-target)) > .0001
                or np.max(np.abs(result['joints']-sample['joints']-delta[:, None])) > .0001
                or before['source_median_px'] is None or after['source_median_px'] is None
                or after['source_median_px'] > .85*before['source_median_px']
                or after['ground_failures'] or after['knee_failures']
                or not ground._preserves_ground_samples(sample, sample, result)
                or ground._added_root_spikes(sample, result).any()
                or not _hinge_failures(scene, entry, fps) <= prior):
            return False
        motion.commit(body)
        framing.commit(view)
    rig['octap_walk_camera'] = json.dumps(evidence)
    return True

