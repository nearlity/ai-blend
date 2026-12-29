"""Measure a visible narrow object beside a sustained, independently observed grasp."""
from collections import defaultdict
from pathlib import Path
import sys
import tempfile

import numpy as np


FINGERS = (5, 9, 13, 17)
TIPS = (4, 8, 12, 16, 20)


def closed_palm(row):
    if row.get('method') != 'mediapipe_palm' or row.get('crop_votes', 0) < 2 or not row.get('flow_neighbors'):
        return None
    points = np.asarray(row.get('landmarks', ()), float)
    if points.shape != (21, 2) or not np.isfinite(points).all():
        return None
    size = np.array([row['width'], row['height']])
    if np.any(points < 1) or np.any(points >= size-1):
        return None
    grip = np.median(points[[5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]], axis=0)
    span = np.linalg.norm(points[0]-grip)
    if span < max(9, .017*size[1]) or row.get('crop_wrist_spread_px', np.inf) > .19*span:
        return None
    curled = 0
    for joint in FINGERS:
        finger = points[joint:joint+4]
        links = np.diff(finger, axis=0)
        if links[0] @ links[-1] < 0 and np.linalg.norm(finger[-1]-finger[0]) < .74*np.linalg.norm(links, axis=1).sum():
            curled += 1
    return (grip, span) if curled >= 3 else None


def supported_groups(rows, fps):
    by_hand = defaultdict(list)
    breaks = set()
    for row in sorted(rows, key=lambda r: r['frame']):
        key = str(row['track_id']), row['run'], row['joint']
        hand = closed_palm(row)
        if hand is None:
            breaks.add(key)
            continue
        groups = by_hand[key]
        if (not groups or key in breaks or row['frame']-groups[-1][-1][0]['frame'] > max(3, .16*fps)
                or np.linalg.norm(hand[0]-groups[-1][0][1]) > .5*hand[1]):
            groups.append([])
            breaks.discard(key)
        groups[-1].append((row, *hand))
    for key, groups in by_hand.items():
        for group in groups:
            if len(group) < 4 or group[-1][0]['frame']-group[0][0]['frame'] < max(4, .15*fps):
                continue
            # The expensive segmentation and depth observations need distinct
            # exposures spread across the grasp. Leave intervening frames untouched.
            parts = int(np.ceil(len(group)/max(8, round(fps))))
            for chunk in np.array_split(np.arange(len(group)), parts):
                indices = np.linspace(chunk[0], chunk[-1], min(7, len(chunk))).round().astype(int)
                yield key, [group[i][0] for i in indices]


def _axis(mask, points, span):
    import cv2
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    body = labels == 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    y, x = np.where(body)
    pixels = np.column_stack((x, y))
    if len(pixels) < 45:
        return None
    origin = np.median(pixels, axis=0)
    _, _, axes = np.linalg.svd((pixels-origin)/np.sqrt(len(pixels)), full_matrices=False)
    u, v = ((pixels-origin) @ axes.T).T
    steps = np.linspace(*np.percentile(u, [2, 98]), 10)
    centers, widths = [], []
    for low, high in zip(steps, steps[1:]):
        take = (u >= low) & (u <= high)
        if take.sum() < 5:
            return None
        a, b = np.percentile(v[take], [5, 95])
        centers.append(np.array([np.median(u[take]), (a+b)/2]) @ axes+origin)
        widths.append(b-a)
    width = np.median(widths)
    if (not .08 < width/span < .65 or np.ptp(u) < 3*width
            or np.ptp(np.percentile(widths, [15, 85])) > .65*width):
        return None
    axis = np.asarray(centers)
    ends = np.linalg.norm(axis[[0, -1], None]-points[list(TIPS)], axis=2).min(axis=1)
    if ends.min() >= .45*span:
        return None
    if ends[0] > ends[1]:
        axis = axis[::-1]
    directions = np.diff(axis, axis=0)
    directions /= np.maximum(.001, np.linalg.norm(directions, axis=1, keepdims=True))
    if np.sum(directions[:-1]*directions[1:], axis=1).min() <= .72:
        return None
    distance = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
    xy = np.clip(np.rint(points).astype(int), [0, 0], [body.shape[1]-1, body.shape[0]-1])
    d = distance[xy[:, 1], xy[:, 0]]
    if np.percentile(d[list(TIPS)], 40)+.13*span >= np.median(d[list(FINGERS)]):
        return None
    return axis, width


def segment(image, row, predictor, cancel=lambda: None):
    import cv2
    grip, span = closed_palm(row)
    h, w = image.shape[:2]
    if [w, h] != [row['width'], row['height']]:
        return None
    scale = min(1., 800/max(h, w))
    size = np.maximum(2, np.rint(np.array([w, h])*scale)).astype(int)
    ratio = size/[w, h]
    points = np.asarray(row['landmarks'])*ratio
    span *= ratio.mean()
    grip = grip*ratio
    rgb = cv2.cvtColor(cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    predictor.set_image(rgb)
    palm = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(palm, cv2.convexHull(np.rint(points).astype(np.int32)), 1)
    clear = cv2.distanceTransform(1-palm, cv2.DIST_L2, 5)
    candidates = []
    for angle in np.deg2rad(np.arange(0, 360, 30)):
        cancel()
        for fraction in (.68, 1., 1.4):
            seed = grip+fraction*span*np.array([np.cos(angle), np.sin(angle)])
            x, y = np.rint(seed).astype(int)
            if not (0 < x < size[0]-1 and 0 < y < size[1]-1 and clear[y, x] > 1):
                continue
            masks, scores, _ = predictor.predict(point_coords=np.float32([seed, grip, points[0], points[9]]),
                point_labels=np.array([1, 0, 0, 0]), multimask_output=True)
            for mask, score in zip(masks, scores):
                area = int(mask.sum())
                if score < .48 or not .42*span**2 < area < .14*size.prod():
                    continue
                shape = mask.astype(bool)
                if np.count_nonzero(shape & (palm != 0)) > .17*palm.sum() or clear[shape].min() > .35*span:
                    continue
                outline, _ = cv2.findContours(shape.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                contour = max(outline, key=cv2.contourArea)
                if max(cv2.boundingRect(contour)[2:]) < 1.3*span or 2*area > .85*span*cv2.arcLength(contour, True):
                    continue
                for previous, seeds in candidates:
                    if np.count_nonzero(previous & shape) > .86*np.count_nonzero(previous | shape):
                        seeds.add((x, y))
                        break
                else:
                    candidates.append((shape, {(x, y)}))
    matches = []
    for mask, seeds in candidates:
        if len(seeds) < 2:
            continue
        shape = _axis(mask.astype(np.uint8), points, span)
        if shape is not None:
            axis, width = shape
            matches.append(dict(frame=row['frame'], axis=(axis/ratio).round(3).tolist(),
                width=round(float(width/ratio.mean()), 3), palm=row['landmarks'], seeds=len(seeds)))
    return matches[0] if len(matches) == 1 else None


def _depth_ratio(sample, points, size):
    h, w = sample.shape
    if min(h, w) < 5:
        return None
    p = np.rint(np.asarray(points)*[w, h]/size).astype(int)
    if (p < 2).any() or (p > [w-3, h-3]).any():
        return None
    values = []
    for x, y in p:
        neighborhood = sample[y-2:y+3, x-2:x+3]
        valid = neighborhood[np.isfinite(neighborhood) & (neighborhood > 1e-4)]
        if len(valid) < 12:
            return None
        values.append(np.median(valid))
    base = np.median(values[:5])
    ratios = np.array(values[5:])/base
    return ratios.round(5).tolist() if np.all(np.abs(ratios-1.) < .30) else None


def collect(data, folder, cancel):
    """Look for a physical prop only after sustained palm evidence on a real track."""
    try:
        from . import interaction_runtime, previs_model
        from .storage import file_hash
    except ImportError:
        import interaction_runtime, previs_model
        from storage import file_hash
    size = np.asarray([data['width'], data['height']])
    candidate_groups = [(shot, key, rows) for shot in data['shots']
                        for key, rows in supported_groups(shot.get('verified_hands', []), data['fps'])]
    report = dict(eligible=len(candidate_groups), segmented=0, measured=0)
    if not candidate_groups:
        return report
    import cv2
    import torch
    try:
        component = interaction_runtime.locate()
    except (OSError, ValueError, IndexError):
        return dict(report, state='no_segmentation_resource')
    resource = previs_model.locate()
    if resource is None or not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 3*1024**3:
        return dict(report, state='depth_or_vram_unavailable')
    checkpoint = component/'models/sam2.pt'
    manifest = interaction_runtime.validate_manifest(component)
    if file_hash(checkpoint) != manifest['files']['models/sam2.pt']['sha256']:
        return dict(report, state='invalid_segmentation_model')
    for name in ('deps', 'deps-warp', 'sam2'):
        location = str(component/name)
        if location not in sys.path:
            sys.path.insert(0, location)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    observations = []
    predictor = depth_model = None
    try:
        predictor = SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_b+.yaml', str(checkpoint), device='cuda'))
        for shot, key, rows in candidate_groups:
            source = Path(shot['camera']).parent.parent/'input.mp4'
            cap = cv2.VideoCapture(str(source))
            accepted = []
            try:
                for row in rows:
                    cancel()
                    cap.set(cv2.CAP_PROP_POS_FRAMES, row['frame'])
                    ok, image = cap.read()
                    if not ok:
                        continue
                    with torch.inference_mode():
                        found = segment(image, row, predictor, cancel)
                    if found:
                        accepted.append(found)
            finally:
                cap.release()
            # A rejected exposure separates two possible objects or an occlusion.
            for run in _runs(rows, accepted):
                observations.append((shot, key, source, run))
        del predictor
        predictor = None
        torch.cuda.empty_cache()
        if not observations:
            return report
        depth_model = previs_model.load_model(resource, cancel)
        for shot, key, source, run in observations:
            cancel()
            indices = [r['frame'] for r in run]
            report['segmented'] += len(indices)
            with tempfile.TemporaryDirectory(prefix='grasp-depth-', dir=folder) as temp:
                destination = Path(temp)/'observed.npz'
                previs_model.infer_with_model(source, destination, depth_model, cancel, indices=indices)
                with np.load(destination, allow_pickle=False) as depth:
                    if not np.array_equal(depth['indices'], indices) or not np.array_equal(depth['original_hw'], size[::-1]):
                        continue
                    for value, sample in zip(run, depth['depth']):
                        palm = np.asarray(value['palm'])[[0, *FINGERS]]
                        value['relative_depth'] = _depth_ratio(sample, np.vstack((palm, value['axis'])), size)
            if all(v['relative_depth'] is not None for v in run):
                shot.setdefault('grasp_segments', []).append(dict(track=key[0], run=key[1], joint=key[2], views=run))
                report['measured'] += len(run)
    except torch.cuda.OutOfMemoryError:
        report['state'] = 'insufficient_vram'
    finally:
        del predictor, depth_model
        torch.cuda.empty_cache()
    try:
        from .previs_grasp_track import connect
    except ImportError:
        from previs_grasp_track import connect
    for shot in data['shots']:
        sections = shot.get('grasp_segments')
        if sections:
            source = Path(shot['camera']).parent.parent/'input.mp4'
            shot['grasp_paths'] = connect(source, sections, data['fps'], cancel)
    return report


def _runs(sampled, accepted):
    by_frame = {value['frame']: value for value in accepted}
    chain = []
    for row in sampled:
        value = by_frame.get(row['frame'])
        if value is None:
            if len(chain) >= 4:
                yield chain
            chain = []
        else:
            chain.append(value)
    if len(chain) >= 4:
        yield chain
