"""Resolve ambiguous crowd depth and cut-edge visibility using shot evidence."""
import copy
from pathlib import Path

import numpy as np

try:
    from .storage import read_json
except ImportError:
    from storage import read_json


def observed_boxes(track, indices, detector_fps, fps):
    """Sample only this actor's detector hits. Never extrapolate a missing edge."""
    frames = np.floor(indices * detector_fps / fps + .5).astype(int)
    boxes = np.full((len(frames), 4), np.nan)
    for run in track['runs']:
        slots = np.flatnonzero((frames >= run['first']) & (frames < run['end']))
        offsets = frames[slots] - run['first']
        if 'observed' in run:
            slots = slots[np.asarray(run['observed'], bool)[offsets]]
            offsets = frames[slots] - run['first']
        boxes[slots] = np.asarray(run['boxes'])[offsets, :4]
    return boxes


def stationary_depth(roots, boxes, cameras, intrinsics, size, fps):
    """Damp spurious range changes on a stable bearing without moving the image root."""
    good = np.all(np.isfinite(boxes), axis=1)
    if good.sum() < max(8, .8 * fps, .72 * len(boxes)):
        return None
    b = boxes[good]
    width, height = size
    extent = b[:, 3] - b[:, 1]
    h = float(np.median(extent))
    if not .14 * height <= h <= .52 * height:
        return None
    interior = ((b[:, 0] > .01 * width) & (b[:, 2] < .99 * width) &
                (b[:, 1] > .02 * height) & (b[:, 3] < .96 * height))
    if interior.mean() < .9:
        return None
    evidence = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3], extent]
    span = np.ptp(np.percentile(evidence, [5, 95], axis=0), axis=0)
    # Test the ends too: a brief real entrance/exit must not disappear into
    # robust percentiles used to reject isolated noisy intermediate boxes.
    edge_count = max(1, round(.12 * fps))
    edge = abs(np.median(evidence[:edge_count], axis=0) -
               np.median(evidence[-edge_count:], axis=0))
    if np.any(np.maximum(span, edge) > h * np.array([.22, .12, .18])):
        return None
    basis = cameras[:, :3, :3] @ np.diag([1., -1., -1.])
    centers = cameras[:, :3, 3]
    pivot = np.median(roots[good], axis=0)
    projected = np.einsum('tji,tj->ti', basis, pivot - centers)
    if projected[:, 2].min() <= .2:
        return None
    pixels = (projected[:, :2] / projected[:, 2:] * intrinsics[:, [0, 1], [0, 1]]
              + intrinsics[:, [0, 1], 2])
    # A tracking camera can keep a walking actor centred. Only a near-static
    # camera may use the fixed-location hypothesis.
    if (np.max(np.linalg.norm(pixels - np.median(pixels, axis=0), axis=1)) > .12 * h
            or np.linalg.norm(np.ptp(centers, axis=0)) > .12
            or np.ptp(intrinsics[:, 0, 0]) > .025 * np.median(intrinsics[:, 0, 0])):
        return None
    normal = np.median(basis[:, :, 2], axis=0)
    normal /= np.linalg.norm(normal)
    rays = roots - centers
    depth = rays @ normal
    if depth.min() <= .3:
        return None
    target = np.median(roots[good] @ normal) - centers @ normal
    if np.max(abs(target / depth - 1)) > .42:
        return None
    # Preserve image-plane articulation and a small amount of true sway.
    residual = depth - target
    corrected = roots + rays * ((np.clip(residual, -.06, .06) - residual) / depth)[:, None]
    return corrected


def occluded_depth(roots, boxes, others, cameras, intrinsics, size, fps):
    """Bridge a depth overshoot only when a larger tracked figure actually covers an interior gap."""
    visible = np.all(np.isfinite(boxes), axis=1)
    gaps = np.flatnonzero(np.diff(np.r_[False, ~visible, False].astype(int))).reshape(-1, 2)
    margin = max(3, round(.28 * fps))
    anchors = max(3, round(.17 * fps))
    width, height = size
    corrected = None
    windows = []
    for i, (first, end) in enumerate(gaps):
        if not max(3, .12*fps) <= end-first <= .7*fps:
            continue
        lo, hi = first-margin, end+margin-1
        if i:
            lo = max(lo, (gaps[i-1,1]+first)//2)
        if i+1 < len(gaps):
            hi = min(hi, (end+gaps[i+1,0])//2)
        if lo < 0 or hi >= len(roots) or not visible[lo:first].all() or not visible[end:hi+1].all():
            continue
        if min(first-lo, hi+1-end) < anchors:
            continue
        before = np.median(boxes[lo:lo+anchors], axis=0)
        after = np.median(boxes[hi-anchors+1:hi+1], axis=0)
        edges = np.stack((before, after))
        sizes = edges[:, 3] - edges[:, 1]
        h = np.mean(sizes)
        centers_x = np.mean(edges[:, [0,2]], axis=1)
        if (not .14*height <= h <= .55*height or min(edges[:,0]) < .015*width
                or max(edges[:,2]) > .985*width or min(edges[:,1]) < .02*height
                or max(edges[:,3]) > .97*height or np.ptp(centers_x) > .13*h
                or np.ptp(edges[:,1]) > .12*h or np.ptp(sizes) > .22*h):
            continue
        box = np.mean(edges, axis=0)
        area = (box[2]-box[0]) * (box[3]-box[1])
        if area <= 0:
            continue
        covered = False
        for b in others:
            b = b[first:end]
            overlap = np.maximum(0, np.minimum(b[:,2:],box[2:])-np.maximum(b[:,:2],box[:2]))
            if np.mean((np.prod(overlap, axis=1) >= .6*area) & (b[:,3]-b[:,1] >= 1.45*h)) >= .65:
                covered = True
                break
        if not covered:
            continue
        span = slice(lo, hi+1)
        centers = cameras[span,:3,3]
        normals = -cameras[span,:3,2]
        f = intrinsics[span,0,0]
        if (np.linalg.norm(np.ptp(centers, axis=0)) > .12 or np.ptp(f) > .025*np.median(f)
                or np.max(np.linalg.norm(normals-normals[0], axis=1))*np.median(f) > .12*h):
            continue
        rays = roots[span] - centers
        depths = np.sum(rays*normals, axis=1)
        if not np.all(np.isfinite(depths)) or depths.min() <= .3:
            continue
        left, right = np.median(depths[:anchors]), np.median(depths[-anchors:])
        hidden = depths[first-lo:end-lo]
        tolerance = max(.24, .028*min(left,right))
        if max(np.mean(hidden > max(left,right)+tolerance),
               np.mean(hidden < min(left,right)-tolerance)) < .4:
            continue
        # Clamp excursions around the observed entry/exit depths. Adjust
        # along the viewing ray to preserve the original pelvis projection.
        chord = np.linspace(depths[0], depths[-1], len(depths))
        delta = chord + np.clip(depths-chord, -.065, .065) - depths
        if np.max(abs(delta)/depths) > .35:
            continue
        if corrected is None:
            corrected = roots.copy()
        corrected[span] = roots[span] + rays * (delta/depths)[:,None]
        windows.append([int(first), int(end)])
    return corrected, windows


def confirmed_prefix(images, box):
    """Test a stationary person's textured interior against *each* earlier frame."""
    import cv2
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    x0, y0, x1, y1 = np.round([x + .21*w, y + .04*h, right - .21*w, bottom - .32*h]).astype(int)
    height, width = images[-1].shape
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        return False
    template = images[-1][y0:y1, x0:x1]
    if min(template.shape) < 10 or np.std(template) < 12:
        return False
    margin = int(np.clip(w * .1, 2, 8))
    for image in images[:-1]:
        patch = image[max(0,y0-margin):y1+margin, max(0,x0-margin):x1+margin]
        if cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED).max() < .87:
            return False
    return True


def _first_frames(path, count):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        for _ in range(count):
            ok, image = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    return frames


def refine(data, output, cancel=lambda: None):
    if data.get('people_focus') != 'KEY':
        return data
    result = copy.deepcopy(data)
    fps = data['fps']
    for shot in result['shots']:
        cancel()
        folder = Path(shot.get('unrefined_camera', shot['camera'])).parent.parent
        manifest = read_json(folder / 'people.json', {})
        tracks = {track['id']: track for track in manifest.get('tracks', [])}
        try:
            from . import previs_crop_evidence
        except ImportError:
            import previs_crop_evidence
        previs_crop_evidence.filter_shared_faces(shot, manifest, fps)
        if len(tracks) < 3 or not shot['actors']:
            continue
        n = shot['end'] - shot['first']
        frames = np.arange(n)
        boxes = {i: observed_boxes(track, frames, manifest['fps'], fps) for i, track in tracks.items()}
        concurrent = np.sum([np.isfinite(b[:, 0]) for b in boxes.values()], axis=0)
        if np.count_nonzero(concurrent >= 3) < max(3, .25 * fps):
            continue
        focus = read_json(folder / 'people-focus.json', {})
        focused_portrait = (len(shot['actors']) == 1
                            and 'defocused_portrait_background' in focus.get('reasons', {}).values())
        with np.load(shot['camera'], allow_pickle=False) as camera:
            C = camera['camera_to_world']
            K = camera['intrinsics_frames'] if 'intrinsics_frames' in camera else np.broadcast_to(camera['intrinsics'], (n,3,3))
        prefix = None
        for actor in shot['actors']:
            cancel()
            origins = actor.get('source_person_ids', [])
            if (len(origins) != 1 or origins[0] not in boxes or actor.get('schematic')
                    or actor.get('support') or actor.get('presence') or actor.get('complete_partial')):
                continue
            source = Path(actor['data'])
            with np.load(source, allow_pickle=False) as archive:
                ix = archive['indices']
                b = boxes[origins[0]]
                # Look at the relevant source interval only: one local track
                # can have several independent runs separated by a long gap.
                observed = np.flatnonzero(np.isfinite(b[:, 0]) & (frames >= ix[0]) & (frames <= ix[-1]))
                if not len(observed):
                    continue
                first, last = int(observed[0]), int(observed[-1])
                roots = archive['root_positions']
                stable = None
                if np.mean(concurrent[ix] >= 3) >= .5:
                    stable = stationary_depth(roots, b[ix], C[ix], K[ix], (manifest['width'], manifest['height']), fps)
                row = {}
                stationary = stable is not None
                if not stationary and np.all(np.diff(ix) == 1) and not np.isfinite(b[ix, 0]).all():
                    others = [other[ix[0]:ix[-1]+1] for i, other in boxes.items() if i != origins[0]]
                    stable, gaps = occluded_depth(roots, b[ix], others, C[ix], K[ix],
                                                  (manifest['width'], manifest['height']), fps)
                    if gaps:
                        row['occluded_depth_ranges'] = [[int(ix[i]), int(ix[j-1])+1] for i,j in gaps]
                if stable is not None:
                    offset = stable - roots
                    max_offset = float(np.max(np.linalg.norm(offset, axis=1)))
                    if max_offset > .02:
                        path = Path(output) / f"shot-{int(shot['id']):02d}" / source.name
                        if path.resolve() == source.resolve():
                            raise ValueError('入场修正需要独立输出目录')
                        pose = {k: archive[k] for k in archive.files if k != 'root_positions'}
                        pose['root_positions'] = stable
                        if 'block_root_positions' in pose:
                            pose['block_root_positions'] = pose['block_root_positions'] + offset
                        path.parent.mkdir(exist_ok=True, parents=True)
                        np.savez_compressed(path, **pose)
                        actor['data'] = str(path)
                        row.update(source=str(source), depth_adjustment=max_offset)
                    if stationary and 0 < first <= round(.45 * fps):
                        if prefix is None:
                            prefix = _first_frames(folder/'input.mp4', min(n, round(.45 * fps) + 1))
                        if len(prefix) > first and confirmed_prefix(prefix[:first+1], b[first]):
                            row['confirmed_cut_prefix'] = first
                            first = 0
                # Preserve interior occlusion completion. Bound only outer
                # visibility; a late entrant must not borrow another face in
                # an extrapolated detector crop before their first hit.
                row['visible_range'] = [first, last+1]
                actor['presence'] = row
                if stable is None and first and actor.get('raw'):
                    try:from . import previs_cut_portrait
                    except ImportError:import previs_cut_portrait
                    portrait=previs_cut_portrait.restore(archive,actor,tracks[origins[0]],folder,b,
                            C,K,fps,(manifest['width'],manifest['height']),manifest['fps'])
                    if portrait is not None:
                        pose,evidence=portrait
                        path=Path(output)/f"shot-{int(shot['id']):02d}"/'portrait'/source.name
                        if path.resolve()==source.resolve():raise ValueError('入场修正需要独立输出目录')
                        path.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(path,**pose)
                        actor['data']=str(path)
                        row.update(source=str(source),visible_range=[0,last+1],portrait=evidence)
                if focused_portrait and stable is None and 'portrait' not in row:
                    try:
                        from . import previs_portrait_framing
                    except ImportError:
                        import previs_portrait_framing
                    portrait = previs_portrait_framing.restore(
                        archive, actor, tracks[origins[0]], b, C, K, fps,
                        (manifest['width'], manifest['height']), manifest['fps'])
                    if portrait is not None:
                        pose, evidence = portrait
                        path = Path(output) / f"shot-{int(shot['id']):02d}" / 'frontal' / source.name
                        if path.resolve() == source.resolve():
                            raise ValueError('特写修正需要独立输出目录')
                        path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(path, **pose)
                        actor['data'] = str(path)
                        row.update(source=str(source), visible_range=[0,last+1], frontal_portrait=evidence)
    return result
