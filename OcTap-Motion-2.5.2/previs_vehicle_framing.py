"""Register an editable stock vehicle to segmented exterior views, including frame-edge crops."""
import math
import re

import numpy as np

VEHICLE_PROMPT = (
    'Inspect the main road vehicle visible FROM OUTSIDE in these frames. Return {} if there is none. '
    'Return JSON fields body (pickup/sedan/suv/van/truck/bus/unknown), livery (police/ambulance/fire/ordinary/unknown), '
    'near_end (rear/front/side/unknown), nose_side (left/right/center/unknown), door (opening/closing/open/closed/unknown), '
    'travel (parked/moving/unknown). '
    'Pickup means a pickup truck with a cargo bed, truck means a large freight vehicle. Use rear for a view from behind '
    'the vehicle and front when looking towards its grille. Nose_side describes the image direction towards the hood. '
    'Use unknown for details outside the frame. Return exactly one JSON object following this example: '
    '{"body":"unknown","livery":"ordinary","near_end":"side","nose_side":"right","door":"closed","travel":"parked"}.'
)
_FIELDS = {'body': ('pickup','sedan','suv','van','truck','bus'),
           'livery': ('police','ambulance','fire','ordinary'),
           'near_end': ('rear','front','side'), 'nose_side': ('left','right','center'),
           'door': ('opening','closing','open','closed'), 'travel': ('parked','moving')}


def mentions_vehicle(row):
    descriptions = [e['description'] for e in row.get('entities', ())]
    descriptions.extend(row.get('layout', {}).get('landmarks', ()))
    descriptions.extend(a for p in row.get('subjects', ()) for a in p.get('actions', ()))
    return bool(re.search(r'\b(car|cars|truck|vehicle|van|bus|suv|pickup|sedan|automobile)\b',
                          ' '.join(descriptions), re.I))


def read_vehicle_view(value):
    if isinstance(value,list) and len(value)==1:value=value[0]
    if not isinstance(value, dict):
        return {}
    aliases={'pickup truck':'pickup','police car':'police',"sheriff":'police','police vehicle':'police',
             'back':'rear','stationary':'parked','shut':'closed','large truck':'truck'}
    cleaned={k:aliases.get(v.lower().strip(),v.lower().strip()) for k,v in value.items() if isinstance(v,str)}
    return {k:v for k,v in cleaned.items() if k in _FIELDS and v in _FIELDS[k]}


def shot_vehicle_view(observations, shot_id, tracks=None):
    row = observations.get(str(shot_id), {})
    view = dict(row.get('vehicle_view', {}))
    text=' '.join([e.get('description','') for e in row.get('entities',())]+
                  [a for s in row.get('subjects',()) for a in s.get('actions',())]).lower()
    if mentions_vehicle(row) and re.search(r"\b(police|sheriff|patrol car)\b",text):
        view.setdefault('livery','police')
    if not view.get('door') and ('close car door' in text or 'closing the car door' in text):
        view['door']='closing'
    # A marked service fleet may contain multiple vehicle types. Only borrow
    # a specific body when every explicitly classified matching exterior agrees.
    livery = view.get('livery')
    if not view.get('body') and livery in ('police','ambulance','fire'):
        kinds = {r['vehicle_view']['body'] for r in observations.values()
                 if r.get('vehicle_view', {}).get('livery') == livery and r['vehicle_view'].get('body')
                 and abs(int(r['shot'])-int(shot_id))<=6}
        if len(kinds)==1 and tracks:
            current=tracks.get(str(shot_id),[])
            refs=[t for k,ts in tracks.items() for t in ts if k!=str(shot_id)
                  and observations.get(k,{}).get('vehicle_view',{}).get('body') in kinds
                  and observations.get(k,{}).get('vehicle_view',{}).get('livery')==livery
                  and abs(int(k)-int(shot_id))<=6 and len(ts)==1]
            def paint(t):
                colors=[v['appearance']['body_paint'] for v in t['views'] if 'body_paint' in v.get('appearance',{})]
                return np.median(colors,axis=0) if colors else None
            if len(current)==1 and refs:
                sample=paint(current[0])
                if sample is not None and any(col is not None and max(abs(col-sample))<.19 for col in map(paint,refs)):
                    view['body']=next(iter(kinds))
    return view


def _mask(outline, size, shape):
    import cv2
    target = np.zeros(shape, np.uint8)
    contour = np.asarray(outline)*[shape[1]/size[0], shape[0]/size[1]]
    cv2.fillPoly(target, [np.rint(contour).astype(np.int32)], 1)
    return target


def _overlap(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def _angle(cam, heading):
    look = -cam[:2,2]
    right = cam[:2,0]
    front = math.cos(heading)*look / max(.01, np.linalg.norm(look))
    front += math.sin(heading)*right / max(.01, np.linalg.norm(right))
    return math.atan2(-front[0], front[1])


def _world(cam, lens, size, params):
    u,v,log_depth,heading = params
    depth = math.exp(log_depth)
    local = np.array([(u*size[0]-lens[0,2])/lens[0,0],
                      (lens[1,2]-v*size[1])/lens[1,1],-1.])
    return cam[:3,3]+depth*(cam[:3,:3]@local), _angle(cam, heading)


def _project(points, cam, lens):
    p = (points-cam[:3,3])@cam[:3,:3]
    z = np.maximum(.025,-p[:,2])
    return np.column_stack((lens[0,2]+lens[0,0]*p[:,0]/z, lens[1,2]-lens[1,1]*p[:,1]/z))


def _rotate(vertices, yaw):
    c,s = math.cos(yaw),math.sin(yaw)
    return vertices@np.array([[c,s,0],[-s,c,0],[0,0,1]])


def cover_vehicle_path(road, dimensions, poses):
    """Keep the horizontal road under both axles as a vehicle passes the camera."""
    rotation=road.get('rotation',(0.,0.,0.))
    if not poses or road['kind']!='BOX' or any(abs(a)>1e-5 for a in rotation[:2]):
        return
    w,length=dimensions[:2]
    hull=np.array([[x*w/2,y*length/2,0.] for x in (-1,1) for y in (-1,1)])
    origin=np.asarray(road['location'])
    angle=rotation[2]
    seen=np.vstack([_rotate(_rotate(hull,yaw)+pos-origin,-angle)[:,:2] for _,pos,yaw in poses])
    half=np.asarray(road['size'][:2])/2
    low=np.minimum(-half,seen.min(axis=0)-.05)
    high=np.maximum(half,seen.max(axis=0)+.05)
    offset=_rotate(np.r_[(low+high)/2,0.],angle)
    road['location']=(origin+offset).tolist()
    road['size']=[*(high-low),road['size'][2]]


def _silhouette(parts, center, yaw, cam, lens, size, shape, scale=1.):
    import cv2
    image = np.zeros(shape, np.uint8)
    factor = [shape[1]/size[0], shape[0]/size[1]]
    for part in parts:
        world = center+scale*_rotate(part,yaw)
        if np.all((world-cam[:3,3])@cam[:3,2] >= 0):
            continue
        pix = _project(world,cam,lens)*factor
        polygon = cv2.convexHull(np.rint(pix.clip(-30000,30000)).astype(np.int32))
        cv2.fillConvexPoly(image,polygon,1)
    return image


def _outer_wheel_contact(mask, box, size, side):
    """Lowest uncut silhouette at the nose-side edge of an exterior vehicle."""
    height, width = mask.shape
    left, right = np.clip(np.rint(np.array(box)[[0, 2]] * width / size[0]).astype(int), 0, width)
    span = max(1, round(.085 * (right - left)))
    cols = np.arange(left, min(right, left + span)) if side < 0 else np.arange(max(left, right - span), right)
    if len(cols) < 5 or (left == 0 if side < 0 else right == width):
        return None
    bottom = height - 1 - np.argmax(mask[::-1, cols], axis=0)
    visible = (bottom < height - 2) & (mask[:, cols].sum(0) > 3)
    if visible.sum() < max(4, .60 * len(cols)):
        return None
    level = np.percentile(bottom[visible], 78)
    patch = visible & (bottom >= level - 1)
    return ((np.array([np.median(cols[patch]), np.median(bottom[patch])]) + .5)
            * np.array(size) / [width, height])


def fit_moving_vehicle_road(track, profile, cameras, intrinsics, floor, size, fps, scale=1.):
    """Recover a rigid road vehicle’s planar travel from cropped exterior masks and wheel contact."""
    from scipy.optimize import minimize
    if __package__:
        from .set_parts import catalog
    else:
        from set_parts import catalog
    part = 'vehicle.' + profile.get('body', '')
    asset = catalog().get(part)
    end, nose = profile.get('near_end'), profile.get('nose_side')
    if not asset or end not in ('rear', 'front') or nose not in ('left', 'right') or not .85 <= scale <= 1.25:
        return None
    rows = sorted((r for r in track.get('views', ()) if len(r.get('outline', ())) >= 3
                   and 0 <= r['frame'] < len(cameras)), key=lambda r: r['frame'])
    if len(rows) < 5 or np.median([r['box'][3] / size[1] for r in rows]) < .96:
        return None
    gaps = np.diff([r['frame'] for r in rows])
    if np.min(gaps) < 1 or np.median(gaps) > max(3, .6*fps):
        return None
    dims = np.array(asset['dimensions']) * scale
    parts = [np.asarray(m['vertices']) * scale - [0, 0, dims[2]/2] for m in asset['meshes']]
    tires = [v[np.abs(v[:, 2] - v[:, 2].min()) < .001].mean(0) for v in parts
             if len(v) > 15 and abs(v[:, 2].min() + dims[2]/2) < .02 and np.ptp(v[:, 2]) < dims[2]*.63]
    if len(tires) != 4:
        return None
    tires = np.array(tires)
    side = -1 if nose == 'left' else 1
    far_axle = tires[tires[:, 1] > 0 if end == 'rear' else tires[:, 1] < 0]
    near_axle = tires[tires[:, 1] < 0 if end == 'rear' else tires[:, 1] > 0]
    w, h = size
    shape = (120, max(48, round(120*w/h)))
    lenses = np.broadcast_to(intrinsics, (len(cameras), 3, 3))
    selected = np.unique(np.round(np.linspace(0, len(rows)-1, min(20, len(rows)))).astype(int))
    observations = []
    for i in selected:
        row = rows[i]
        mask = _mask(row['outline'], size, shape)
        contact = _outer_wheel_contact(mask, row['box'], size, side)
        observations.append((row, mask, contact))
    if sum(contact is not None for _, _, contact in observations) < 3:
        return None

    def solve(observation, ground=None, previous=None):
        row, mask, contact = observation
        frame = row['frame']
        cam, lens = cameras[frame], lenses[frame]
        eye = cam[:3, 3]
        right = cam[:2, 0] / max(.01, np.linalg.norm(cam[:2, 0]))
        forward = -cam[:2, 2] / max(.01, np.linalg.norm(cam[:2, 2]))
        box = np.asarray(row['box']) / np.tile(size, 2)
        depth = np.clip(lens[1, 1]*dims[2] / max(1, h*(box[3]-box[1])), 3., 40.)

        def pose(x):
            lateral, distance, turn = x[:3]
            xy = eye[:2] + lateral*right + distance*forward
            z = eye[2] - x[3] if ground is None else ground
            heading = side*turn if end == 'rear' else side*(math.pi-turn)
            return np.r_[xy, z+dims[2]/2], _angle(cam, heading)

        def score(x):
            if (not -.35 < x[2] < 1.7 or not .55*dims[1] < x[1] < 100 or abs(x[0]) > x[1]
                    or (ground is None and not .35*scale < x[3] < 2.9*scale)):
                return 4.
            center, yaw = pose(x)
            silhouette = _silhouette(parts, center, yaw, cam, lens, size, shape)
            loss = 1. - _overlap(mask, silhouette)
            if contact is not None:
                far = _project(center + _rotate(far_axle, yaw), cam, lens)
                wheel = far[np.argmax(far[:, 0]*side)]
                loss += 3.2*np.linalg.norm((wheel-contact) / size)
            elif box[3] >= .98:
                # A cropped rear/front axle supplies lower bounds, not measured contact pixels.
                near = _project(center + _rotate(near_axle, yaw), cam, lens)
                for px, py in near:
                    col = int(np.clip(px/w*shape[1], 0, shape[1]-1))
                    if 0 <= px < w and mask[-2, col]:
                        loss += max(0., 1.-py/h)
            if previous is not None:
                loss += .045*abs(math.sin(yaw-previous[1]))
            return loss

        seeds = []
        heights = (1.05*scale, 1.55*scale, 1.95*scale) if ground is None else (None,)
        for turn in (.04, .42, .85, 1.25):
            for distance in (.85*depth, 1.25*depth, 1.7*depth):
                lateral = ((box[0]+box[2])*.5*w - lens[0, 2])*distance/lens[0, 0]
                for height in heights:
                    seeds.append([lateral, distance, turn] + ([] if height is None else [height]))
            if contact is not None:
                ray = cam[:3, :3] @ [(contact[0]-lens[0, 2])/lens[0, 0],
                                      (lens[1, 2]-contact[1])/lens[1, 1], -1.]
                if ray[2] < -.01:
                    yaw = _angle(cam, side*(turn if end == 'rear' else math.pi-turn))
                    for height in heights:
                        eye_height = eye[2]-ground if height is None else height
                        for tire in _rotate(far_axle, yaw):
                            delta = -eye_height*ray[:2]/ray[2] - tire[:2]
                            seeds.append([delta @ right, delta @ forward, turn]
                                         + ([] if height is None else [height]))
        if previous is not None:
            delta = previous[0][:2]-eye[:2]
            # Use the last translation with fresh orientation seeds, including through angle wrap.
            for turn in (.04, .42, .85):
                seeds.append([delta @ right, delta @ forward, turn])
        step = [.20*scale, .37*scale, .14] + ([.13*scale] if ground is None else [])
        fits = []
        for seed in sorted(seeds, key=score)[:3]:
            simplex = np.vstack([seed, np.array(seed)+np.diag(step)])
            result = minimize(score, seed, method='Nelder-Mead',
                              options=dict(initial_simplex=simplex, maxiter=105, xatol=.001, fatol=.001))
            fits.append(result)
        best = min(fits, key=lambda r: r.fun)
        center, yaw = pose(best.x)
        return center, yaw, float(best.fun)

    raw = [solve(obs) for obs in observations]
    levels = [pos[2]-dims[2]/2 for (_, _, c), (pos, _, loss) in zip(observations, raw)
              if c is not None and loss < .38]
    if len(levels) < 3 or np.percentile(levels, 75)-np.percentile(levels, 25) > .45*scale:
        return None
    # Repeated near-identical views often dominate the last seconds of a stop.
    # Give early and late camera positions comparable weight within the central support.
    ground = float((np.percentile(levels, 25)+np.percentile(levels, 75))*.5)
    if abs(ground-floor) < .04:
        ground = float(floor)
    fitted = []
    for observation in observations:
        fitted.append(solve(observation, ground, fitted[-1] if fitted else None))
    if np.median([r[2] for r in fitted]) > .31:
        return None
    coords = np.array([r[0] for r in fitted])
    angles = np.unwrap([r[1] for r in fitted])
    frames = np.array([r['frame'] for r, _, _ in observations])
    fraction = (frames[1:-1]-frames[:-2])/(frames[2:]-frames[:-2])
    coords[1:-1] = .65*coords[1:-1] + .35*(coords[:-2]+fraction[:, None]*(coords[2:]-coords[:-2]))
    angles[1:-1] = .65*angles[1:-1] + .35*(angles[:-2]+fraction*(angles[2:]-angles[:-2]))
    return dict(track=track['id'], part=part, scale=float(scale), ground=ground,
                observed_wheel_frames=[r['frame'] for r, _, c in observations if c is not None],
                poses=[[int(f), xyz.tolist(), float(yaw)] for f, xyz, yaw in zip(frames, coords, angles)])


def _cropped_tire_stripe(image, mask, side):
    """Measure dark tread visible across the lower image when the near wheel is cut off."""
    import cv2
    h, w = mask.shape
    _, xx = np.nonzero(mask)
    if not len(xx):
        return None
    left, right = xx.min(), xx.max()
    span = min(.25*w, .71*(right-left))
    columns = np.arange(w)
    outer = columns < left+span if side < 0 else columns > right-span
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = (gray < 83) & (np.ptp(image, axis=2) < 37)
    dark &= image[:, :, 0].astype(float) < image[:, :, 2]*1.55+16
    region = dark & (mask != 0) & outer & (np.arange(h)[:, None] > .56*h)
    region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(region)
    scan = round(h*.94)
    candidates = []
    for index, (x, y, width, height, _) in enumerate(stats[1:], 1):
        if y+height < h-3 or width < .015*w or height < .08*h:
            continue
        span = np.flatnonzero(labels[scan] == index)
        if len(span) >= .012*w:
            edge = abs(x-left) if side < 0 else abs(x+width-right)
            candidates.append((edge, np.median(span), scan))
    return min(candidates)[1:] if candidates else None


def _exit_color_model(pixels):
    """Give GrabCut a repeatable first assignment, local to this side of the mask."""
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    colors = colors.astype(float)
    # Start with the observed color farthest from the mean, then cover the
    # remaining color range, including small patches of contrasting paint.
    mean = np.average(colors, axis=0, weights=counts)
    centers = [colors[np.argmax(((colors-mean)**2).sum(1))]]
    nearest = np.full(len(colors), np.inf)
    k = min(5, len(colors))
    while len(centers) < k:
        nearest = np.minimum(nearest, ((colors-centers[-1])**2).sum(1))
        centers.append(colors[np.argmax(nearest)])
    # OpenCV's five-component model packs weights, BGR means, then covariances.
    # Equal isotropic covariances give nearest-color labels. GC_EVAL learns
    # the actual covariance of each component before its first graph cut.
    model = np.zeros((1, 65), np.float64)
    model[0, :k] = 1./k
    model[0, 5:20].reshape(5, 3)[:k] = centers
    model[0, 20:].reshape(5, 3, 3)[:k] = 255.**2*np.eye(3)
    return model


def _cut_exit_patch(image, labels):
    import cv2
    foreground = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    if foreground.any() and not foreground.all():
        bg = _exit_color_model(image[~foreground])
        fg = _exit_color_model(image[foreground])
        cv2.grabCut(image, labels, None, bg, fg, 2, cv2.GC_EVAL)
    return np.uint8(labels % 2)*255


def _observe_cropped_exit(video, rows, count, size, side, fps):
    import cv2
    width, height = size
    small = (min(640, width), max(8, round(height*min(640, width)/width)))
    factor = np.array(size) / small
    cap = cv2.VideoCapture(str(video))
    measured = []

    def add(frame, image, mask):
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            return False
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 8:
            return False
        contour = cv2.approxPolyDP(contour, max(.6, .002*cv2.arcLength(contour, True)), True)
        outline = contour[:, 0] * factor
        cue = _cropped_tire_stripe(image, mask, side)
        measured.append(dict(frame=frame, outline=outline.tolist(),
                             box=[*outline.min(0), *outline.max(0)],
                             stripe=None if cue is None else np.asarray(cue)*factor))
        return True

    try:
        for row in rows:
            cap.set(cv2.CAP_PROP_POS_FRAMES, row['frame'])
            ok, image = cap.read()
            if not ok:
                return []
            image = cv2.resize(image, small)
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.rint(np.asarray(row['outline'])/factor).astype(np.int32)], 255)
            if not add(row['frame'], image, mask):
                return []
        last = rows[-1]['frame']
        velocity = None
        fallback = 0
        for frame in range(last+1, min(count, last+1+round(fps))):
            ok, next_image = cap.read()
            if not ok:
                break
            next_image = cv2.resize(next_image, small)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            next_gray = cv2.cvtColor(next_image, cv2.COLOR_BGR2GRAY)
            corners = cv2.goodFeaturesToTrack(gray, 150, .008, 3, mask=cv2.erode(mask, np.ones((3,3), np.uint8)))
            transform = None
            if corners is not None and len(corners) >= 4:
                new, good, _ = cv2.calcOpticalFlowPyrLK(gray, next_gray, corners, None)
                back, valid, _ = cv2.calcOpticalFlowPyrLK(next_gray, gray, new, None)
                keep = (good.ravel() & valid.ravel()).astype(bool) & (np.linalg.norm((back-corners)[:, 0], axis=1) < 1.5)
                if keep.sum() >= 4:
                    transform, inliers = cv2.estimateAffinePartial2D(corners[keep], new[keep], ransacReprojThreshold=1.7)
                    if transform is None or inliers.sum() < 4 or not .90 < np.linalg.norm(transform[0, :2]) < 1.11:
                        transform = None
                    else:
                        displacement = np.median((new[keep]-corners[keep])[:, 0][inliers.ravel().astype(bool)], axis=0)
                        if displacement[0]*-side > .5:
                            velocity = displacement
            if transform is None:
                if velocity is None or fallback >= 2:
                    break
                transform = np.array([[1.,0.,velocity[0]], [0.,1.,velocity[1]]])
                fallback += 1
            else:
                fallback = 0
            proposed = cv2.warpAffine(mask, transform, small, flags=cv2.INTER_NEAREST)
            survived = proposed != 0
            if survived.sum() < 15:
                break
            warped = cv2.warpAffine(image, transform, small)
            error = np.abs(warped[survived].astype(float)-next_image[survived]).mean(1)
            if np.mean(error < 22) < .62:
                break
            # Reacquire a narrowing edge in the current image. Repeatedly warping a clipped
            # mask otherwise loses the last strip of paint long before it leaves the picture.
            x, y, mw, mh = cv2.boundingRect(proposed)
            observed = proposed
            if 3 < mw < .095*small[0] and mh > 6:
                pad = max(7, round(.06*small[0]))
                roi = np.s_[max(0,y-pad):min(small[1],y+mh+pad),
                            max(0,x-pad):min(small[0],x+mw+pad)]
                patch = proposed[roi].copy()
                labels = np.full(patch.shape, cv2.GC_PR_BGD, np.uint8)
                labels[patch != 0] = cv2.GC_PR_FGD
                seed = cv2.erode(patch, np.ones((3,3), np.uint8)) != 0
                labels[seed] = cv2.GC_FGD
                outer_edge = slice(0, 2) if side < 0 else slice(-2, None)
                labels[:, outer_edge] = cv2.GC_BGD
                if seed.any() and np.any(labels == cv2.GC_BGD):
                    refined = _cut_exit_patch(next_image[roi].copy(), labels)
                    ratio = np.count_nonzero(refined)/survived.sum()
                    if .55 <= ratio <= 4.5 and cv2.boundingRect(refined)[2] <= mw+.045*small[0]:
                        observed = proposed.copy()
                        observed[roi] = refined
            if not add(frame, next_image, observed):
                break
            mask, image = proposed, next_image
    finally:
        cap.release()
    return measured


def _join_exit_depth(knots, train, last_outline, cameras, lenses, size, side, parts, tires, yaw):
    """Reconcile a depth discontinuity at the change from tire to hood tracking."""
    tail = [r for r in train if r['frame'] >= last_outline]
    indices = [r['frame'] for r in tail]
    if (len(tail) < 6 or indices[0] != last_outline or np.any(np.diff(indices) != 1)
            or [t for t, _ in knots[-len(tail):]] != indices):
        return knots
    switch = next((i for i, row in enumerate(tail) if row['stripe'] is None), len(tail))
    if switch < 3 or switch+2 >= len(tail) or any(r['stripe'] is not None for r in tail[switch:]):
        return knots
    # Keep the last measured outline and a subsequent hood location fixed.
    start = len(knots)-len(tail)
    tail = tail[:switch+3]
    n = len(tail)
    points = np.array([p for _, p in knots[start:start+n]], dtype=float)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cut = switch-1
    direction = cameras[indices[switch], :3, 0].copy()
    direction[2] = 0.
    if (np.linalg.norm(direction) < .95 or np.argmax(steps) != cut
            or steps[cut] < max(.55*np.ptp(parts[0][:, 0]), 4.*np.median(steps))):
        return knots
    direction /= np.linalg.norm(direction)
    forward = np.array([-math.sin(yaw), math.cos(yaw)])
    jump = points[switch, :2]-points[cut, :2]
    if abs(jump @ direction[:2]) > .5*steps[cut]:
        return knots
    # Interpolate position on the support plane, then recover lateral motion
    # from projected nose edges. The stripe still bounds the near wheel.
    alpha = np.minimum(1., np.arange(n)/switch)
    base = points.copy()
    base[:switch] = points[0]+alpha[:switch, None]*(points[switch]-points[0])
    front = _rotate(parts[0], yaw)
    wheels = [_rotate(v, yaw) for v in tires]
    edge = 0 if side < 0 else 2
    shifts = np.zeros(n)
    maximum = np.full(n, np.inf)
    for i, row in enumerate(tail):
        t = row['frame']
        cam, lens = cameras[t], lenses[t]
        relative = base[i]-cam[:3, 3]
        if (not np.isfinite(relative).all() or lens[0, 0] <= 0
                or cam[:3, 0] @ direction < .95):
            return knots
        fitted = side*np.max(side*_project(front+points[i], cam, lens)[:, 0])
        observed = row['box'][edge]
        blend = alpha[i] if i <= switch else .5
        def offset(vertices, column):
            normal = cam[:3, 0]+cam[:3, 2]*((column-lens[0, 2])/lens[0, 0])
            # Positive displacements go toward the cropped edge on either side.
            denominator = normal @ direction
            if denominator < .2:
                return np.nan
            return np.max(side*((relative+vertices) @ normal)) / denominator
        shifts[i] = offset(front, fitted+blend*(observed-fitted))
        if row['stripe'] is not None:
            tire = min(wheels, key=lambda v: np.linalg.norm(relative+v.mean(0)))
            cue = row['stripe'][0]
            maximum[i] = offset(tire, cue-side*abs(cue-observed))

    # Fit only the interior keys. Penalize lateral acceleration, including that
    # of the depth interpolation, while retaining all visible wheel bounds.
    from scipy.optimize import lsq_linear
    if not np.isfinite(shifts).all() or np.isnan(maximum).any():
        return knots
    direction *= -side
    second = np.diff(np.eye(n), n=2, axis=0)*np.sqrt(.1)
    matrix = np.vstack([np.eye(n), second])[:, 1:-1]
    target = np.r_[shifts, -second @ (base @ direction)]
    fit = lsq_linear(matrix, target, bounds=(-np.inf, maximum[1:-1]), method='bvls')
    if not fit.success:
        return knots
    candidate = base.copy()
    candidate[1:-1] += fit.x[:, None]*direction
    if np.linalg.norm(np.diff(candidate, axis=0), axis=1).max() >= .5*steps[cut]:
        return knots

    # Accept only simultaneous improvement in the original camera. Keep the
    # holdouts, both endpoints and the complete view/heading checks unchanged.
    import cv2
    w, h = size
    shape = (180, max(32, round(180*w/h)))
    masks = [_mask(r['outline'], size, shape) for r in tail]
    def center(mask):
        m = cv2.moments(mask, binaryImage=True)
        return np.array([m['m10'], m['m01']])/max(1., m['m00'])
    def measure(path):
        overlaps, residuals = [], []
        for t, p, mask in zip(indices, path, masks):
            cam = cameras[t]
            toward = p[:2]-cam[:2, 3]
            if not -.12 <= forward @ toward/max(.01, np.linalg.norm(toward)) <= .57:
                return
            projected = _silhouette(parts, p, yaw, cam, lenses[t], size, shape)
            if not projected.any() or not mask.any():
                return
            overlaps.append(_overlap(mask, projected))
            residuals.append(center(projected)-center(mask))
        return (np.mean(overlaps), min(overlaps), np.linalg.norm(residuals, axis=1).mean(),
                np.linalg.norm(np.diff(residuals, axis=0), axis=1).max())
    before, after = measure(points), measure(candidate)
    if (not before or not after or before[3] < .10*shape[0] or after[3] >= before[3]
            or after[0] <= before[0] or after[1] < before[1] or after[2] >= before[2]):
        return knots
    return knots[:start]+[[t, p.tolist()] for t, p in zip(indices, candidate)]+knots[start+n:]


def refine_cropped_side_exit(body, track, profile, cameras, intrinsics, floor, size, fps, video):
    """Fit a reversing side view to its visible front tire and follow its shrinking edge to the cut."""
    if __package__:
        from .set_parts import catalog
    else:
        from set_parts import catalog
    from scipy.optimize import minimize
    import cv2
    rows = [r for r in track['views'] if len(r.get('outline', ())) >= 3]
    if (not video or len(rows) < 4 or profile.get('door') in ('opening','closing')
            or profile.get('near_end') == 'rear'):
        return body, {}
    w, h = size
    boxes = np.array([r['box'] for r in rows])
    right_crop = np.all(boxes[:, 2] > .98*w)
    left_crop = np.all(boxes[:, 0] < .02*w)
    if right_crop == left_crop:
        return body, {}
    side = -1 if right_crop else 1
    nose = profile.get('nose_side')
    if nose in ('left','right') and (nose == 'left') != (side < 0):
        return body, {}
    explicit = profile.get('near_end') == 'side'
    if not explicit:
        cues = [r.get('appearance', {}) for r in rows]
        striped = sum('blue_paint' in c and 'body_paint' in c for c in cues)
        if (profile.get('livery') != 'police' or striped < max(3,.67*len(rows))
                or sum(c.get('front_profile',False) for c in cues) > .34*len(rows)
                or sum('rear_light' in c for c in cues) > 1):
            return body, {}
    widths = boxes[:, 2]-boxes[:, 0]
    if (np.median(boxes[:, 3]) < .97*h
            or widths[-1] > .75*max(widths) or rows[-1]['frame'] >= len(cameras)-2):
        return body, {}
    measured = _observe_cropped_exit(video, rows, len(cameras), size, side, fps)
    if (not measured or measured[-1]['frame'] <= rows[-1]['frame']
            or measured[-1]['box'][2]-measured[-1]['box'][0] > .06*w
            or sum(m['stripe'] is not None for m in measured[:len(rows)]) < 3):
        return body, {}
    asset = catalog()[body['set_part']['id']]
    dims = np.array(asset['dimensions'])
    scale = body['size'][2]/dims[2]
    parts = [(np.array(m['vertices'])-[0,0,dims[2]/2])*scale for m in asset['meshes']]
    tires = [v for v in parts if len(v) > 15 and v[:,1].mean() > 0 and v[:,2].min() < -.45*dims[2]*scale]
    if len(tires) != 2:
        return body, {}
    shape = (90, max(32, round(90*w/h)))
    lenses = np.broadcast_to(intrinsics, (len(cameras), 3, 3))
    z = floor+body['size'][2]/2

    def fit(row, angle=None, prior=None):
        frame = row['frame']
        cam, lens = cameras[frame], lenses[frame]
        eye = cam[:3, 3]
        mask = _mask(row['outline'], size, shape)
        cue = row['stripe']
        box = row['box']
        scan_rows = (np.array([.46,.62,.77,.90,.97])*shape[0]).astype(int)
        def edge(silhouette):
            lines = silhouette[scan_rows] if side < 0 else silhouette[scan_rows, ::-1]
            return np.where(lines.any(1), lines.argmax(1), shape[1])
        observed_edge = edge(mask)
        def loss(x):
            center = np.r_[x[:2], z]
            yaw = x[2] if angle is None else angle
            toward = center[:2]-eye[:2]
            axial = np.dot([-math.sin(yaw), math.cos(yaw)], toward)/max(.01, np.linalg.norm(toward))
            if not -.12 <= axial <= .57:
                return 4.5
            projected = _silhouette(parts, center, yaw, cam, lens, size, shape)
            if not projected.any():
                return 4.
            cost = 1.-_overlap(mask, projected)
            width = max(shape[1]*.08, (box[2]-box[0])*shape[1]/w)
            cost += .48*np.mean(np.abs(edge(projected)-observed_edge))/width
            if cue is not None:
                wheels = [center+_rotate(t, yaw) for t in tires]
                visible = min(wheels, key=lambda t: np.linalg.norm(t.mean(0)-eye))
                poly = cv2.convexHull(_project(visible, cam, lens).astype(np.float32))[:, 0]
                scan = np.clip(cue[1], poly[:,1].min()+.01, poly[:,1].max()-.01)
                ends = np.roll(poly, 1, axis=0)
                crosses = (poly[:,1] < scan) != (ends[:,1] < scan)
                a, b = poly[crosses], ends[crosses]
                if len(a) >= 2:
                    hits = a[:,0]+(scan-a[:,1])*(b[:,0]-a[:,0])/(b[:,1]-a[:,1])
                    cost += 3.6*abs((hits.min()+hits.max())*.5-cue[0])/w + 1.2*abs(scan-cue[1])/h
            elif prior is not None:
                # Once the wheel leaves the picture, the hood edge still measures lateral travel.
                cost += .06*abs(np.dot(center[:2]-prior, cam[:2,2]))
                cost += .5*(1.-np.count_nonzero(mask & projected)/max(1, mask.sum()))
            return cost
        yaws = [angle] if angle is not None else [_angle(cam, side*a) for a in (.25,.5,.8,1.05,1.3,1.55)]
        target = cue if cue is not None else [(box[0]+.14*w if side<0 else box[2]-.14*w), .92*h]
        ray = cam[:3,:3] @ [(target[0]-lens[0,2])/lens[0,0], (lens[1,2]-target[1])/lens[1,1], -1.]
        seeds = []
        for yaw in yaws:
            seeds.append([*(body['location'][:2] if prior is None else prior), yaw])
            if ray[2] < -.02:
                for up in (.14,.33,.51):
                    anchor = eye+ray*(floor+up*scale-eye[2])/ray[2]
                    for tire in tires:
                        seeds.append([*(anchor-_rotate(tire,yaw).mean(0))[:2], yaw])
            if cue is None and prior is not None:
                # A wheel may already be outside the crop while the hood still crosses the road.
                # Fit the visible body corners at their actual heights instead of extrapolating the tire.
                front = parts[0][parts[0][:,1] >= parts[0][:,1].max()-.02]
                px = box[0]+.19*(box[2]-box[0]) if side < 0 else box[2]-.19*(box[2]-box[0])
                for py in (box[1]+.20*(box[3]-box[1]), box[1]+.72*(box[3]-box[1])):
                    body_ray = cam[:3,:3] @ [(px-lens[0,2])/lens[0,0], (lens[1,2]-py)/lens[1,1], -1.]
                    if body_ray[2] < -.02:
                        for corner in _rotate(front, yaw):
                            vertex = eye+body_ray*(z+corner[2]-eye[2])/body_ray[2]
                            seeds.append([*(vertex-corner)[:2], yaw])
        if angle is not None:
            seeds = [s[:2] for s in seeds]
        step = [.18,.21]+([.12] if angle is None else [])
        fits = []
        for seed in sorted(seeds, key=loss)[:3]:
            simplex = np.vstack([seed, seed+np.diag(step)])
            fits.append(minimize(loss, seed, method='Nelder-Mead',
                                 options=dict(initial_simplex=simplex, maxiter=72, xatol=.001, fatol=.001)))
        best = min(fits, key=lambda f: f.fun)
        return best.x, best.fun

    held = {r['frame'] for r in rows[1:-1:3]}
    train = [v for v in measured if v['frame'] not in held]
    anchor = [fit(v) for v in train if v['frame'] <= rows[-1]['frame'] and v['stripe'] is not None]
    yaws = [v[2] for v, cost in anchor if cost < .53]
    if len(yaws) < 3:
        return body, {}
    yaw = float(np.median(np.unwrap(yaws)))
    knots = []
    for row in train:
        prior = np.array(knots[-1][1][:2]) if knots else None
        xy, cost = fit(row, yaw, prior)
        if cost >= 4.:
            return body, {}
        knots.append([row['frame'], [*xy, z]])
    end = measured[-1]['frame']+1
    knots = _join_exit_depth(knots, train, rows[-1]['frame'], cameras, lenses, size, side, parts, tires, yaw)
    times, positions = zip(*knots)
    scores = []
    for row in measured:
        frame = row['frame']
        if frame in held:
            center = np.array([np.interp(frame, times, axis) for axis in np.asarray(positions).T])
            projected = _silhouette(parts, center, yaw, cameras[frame], lenses[frame], size, shape)
            scores.append(_overlap(_mask(row['outline'], size, shape), projected))
    if not scores or min(scores) < .48:
        return body, {}
    result = dict(body, rotation=[0., 0., yaw], location=knots[0][1], sample_vehicle_locations=knots,
                  sample_range=[body.get('sample_range', [0])[0], end])
    report = dict(placement='observed_side_exit', last_visible=end-1,
                    heldout_iou=round(float(np.median(scores)),3), checked_frames=sorted(held),
                    side_view_evidence='exterior_side_and_clipped_tire' if explicit else 'paint_stripe_clipped_tire_and_edge_flow',
                    wheel_frames=[v['frame'] for v in measured if v['stripe'] is not None])
    try:
        if __package__:
            from . import previs_vehicle_exit
        else:
            import previs_vehicle_exit
        revision = previs_vehicle_exit.refine(
            result, profile, measured, cameras, lenses, size, fps, held, parts, video, side,
            _mask, _silhouette, _overlap, np.median(scores))
    except (ImportError, OSError, cv2.error, ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError):
        revision = None
    if revision:
        result, evidence = revision
        report.update(evidence)
    return result, report


def fit_vehicle(track, view, cameras, intrinsics, floor, size, people=None, fps=30, *, video=None):
    """Use held-out silhouette agreement before accepting a catalog mesh."""
    import cv2
    from scipy.optimize import minimize
    if __package__:
        from .set_parts import catalog
        from .blockout_library_fit import part_row
    else:
        from set_parts import catalog
        from blockout_library_fit import part_row
    rows = [v for v in track['views'] if len(v.get('outline', ()))>=3]
    if len(rows)<4:
        return None, {'reason':'insufficient_segmented_views'}
    vehicle = view.get('body') or {'car':'sedan','motor vehicle':'sedan','vehicle':'sedan',
                                  'pickup truck':'pickup','truck':'truck','van':'van','bus':'bus',
                                  'suv':'suv'}.get(track.get('label'))
    catalog_id = 'vehicle.'+vehicle if vehicle else ''
    asset = catalog().get(catalog_id)
    if not asset:
        return None, {'reason':'unconfirmed_vehicle_class'}
    sw,sh = size
    dims = np.array(asset['dimensions'])
    parts = [np.asarray(m['vertices'])-[0,0,dims[2]/2] for m in asset['meshes']]
    shape = (max(36,round(112*sh/sw)),112)
    lenses = np.broadcast_to(intrinsics,(len(cameras),3,3))
    masks = [_mask(v['outline'],size,shape) for v in rows]
    known=[]
    for obs,mask in zip(rows,masks):
        visible=np.ones(shape,np.uint8)
        if people:
            f=round(obs['frame']*people.get('fps',fps)/fps)
            for actor in people.get('tracks',()):
                for run in actor.get('runs',()):
                    if not run['first']<=f<run['end']:continue
                    box=np.asarray(run['boxes'][f-run['first']])[:4]*np.tile([shape[1]/sw,shape[0]/sh],2)
                    x,y,xx,yy=np.rint(box).astype(int)
                    cv2.rectangle(visible,(x,y),(xx,yy),0,-1)
        known.append(visible|mask)
    widths = np.asarray([(r['box'][2]-r['box'][0])/sw for r in rows])
    heights = np.asarray([(r['box'][3]-r['box'][1])/sh for r in rows])
    if np.median(widths)<.055 or np.median(heights)<.06:
        return None, {'reason':'vehicle_too_small_for_mask_fit'}
    held = np.arange(len(rows))%3 == 1
    train = np.where(~held)[0]
    door = view.get('door') in ('closing','opening') and np.median(heights)>.65
    anchor = (train[np.argmin(widths[train])] if door else
              train[np.argmin(abs(widths[train]-np.median(widths[train])))])
    sample = rows[anchor]
    frame = sample['frame']; cam = cameras[frame]; lens = lenses[frame]
    box = np.array(sample['box'])/np.tile(size,2)
    u,v = (box[:2]+box[2:])/2
    z = max(1.,lens[1,1]*dims[2]/max(1.,heights[anchor]*sh))
    cropped = (box[:2]<.012).astype(int).sum()+(box[2:]>.988).astype(int).sum()
    side = view.get('nose_side')
    sign = [1] if side=='right' else [-1] if side=='left' else [-1,1]
    end = view.get('near_end')
    if not end and sum('rear_light' in row.get('appearance',{}) for row in rows)>=max(2,len(rows)*.35):
        end='rear'
    magnitudes = {'rear':(.22,.74), 'front':(2.45,2.93), 'side':(1.25,1.88)}.get(end,(.38,1.25,2.64))
    angles = [s*a for s in sign for a in magnitudes]
    def constrain(x):
        return (-1.1<x[0]<2.1 and -1.1<x[1]<2.1 and math.log(.75)<x[2]<math.log(140)
                and (side not in ('left','right') or math.sin(x[3])*sign[0]>=.20)
                and (end!='rear' or math.cos(x[3])>-.08) and (end!='front' or math.cos(x[3])<.08))
    fit_views=[anchor] if door else np.unique(np.append(anchor,train[np.linspace(0,len(train)-1,min(3,len(train)),dtype=int)])).tolist()
    def objective(x):
        if not constrain(x):return 2.
        center,yaw=_world(cam,lens,size,x)
        scores=[]
        for i in fit_views:
            f=rows[i]['frame']
            coverage=_silhouette(parts,center,yaw,cameras[f],lenses[f],size,shape)
            scores.append(_overlap(masks[i],coverage & known[i]))
        return 1.-np.mean(scores) + .009*abs(x[2]-math.log(z))
    seeds=[]
    dx = (.16 if box[2]>.985 else -.16 if box[0]<.015 else 0.)
    dy = (.045 if box[3]>.985 else 0.)
    for a in angles:
        for step in ((0.,1.) ,(1.,.85),(2.,.70)) if cropped>=2 else ((0.,1.),):
            x=np.array([u+step[0]*dx,v+step[0]*dy,math.log(max(.85,z*step[1])) ,a])
            seeds.append((objective(x),x))
    fits=[]
    for _,x in sorted(seeds,key=lambda pair:pair[0])[:4]:
        simplex = np.vstack((x,x+np.diag([.045,.043,.13,.16])))
        res=minimize(objective,x,method='Nelder-Mead',options={'initial_simplex':simplex,'maxiter':115,'xatol':.0018,'fatol':.0015})
        fits.append((res.fun,res.x))
    _,params=min(fits,key=lambda pair:pair[0])
    center,yaw=_world(cam,lens,size,params)
    # Resolve monocular scale against the existing ground plane when it gives a
    # plausible stock length. The reference projection is invariant to this scaling.
    scale=1.
    bottom=center[2]-dims[2]/2
    if abs(bottom-cam[2,3])>.05:
        ground_scale=(floor-cam[2,3])/(bottom-cam[2,3])
        if .6<=ground_scale<=1.65:
            scale=float(ground_scale)
            center=cam[:3,3]+scale*(center-cam[:3,3])
    # An opening leaf changes just the outer side of the visible mask.
    # Compare the body to the stable intersection when a moving door is corroborated.
    stable=np.mean([masks[i] for i in train],axis=0)>=.78 if door else None
    checks=[]
    for i in np.where(held)[0]:
        f=rows[i]['frame']
        observed=masks[i]
        projected=_silhouette(parts,center,yaw,cameras[f],lenses[f],size,shape,scale)
        body_mask=observed & stable if door else observed
        checks.append(_overlap(body_mask,projected & known[i]))
    quality=float(np.median(checks))
    locations=[]
    if not door and len(train)>=3 and (np.ptp(widths)>.12 or np.ptp(heights)>.15):
        # An imperfect estimated camera can leave a parked vehicle drifting on
        # screen. Fit only planar translations at non-holdout observations.
        knots=[]
        for i in train:
            f=rows[i]['frame'];c=cameras[f]
            axes=c[:2,[0,2]].T.copy()
            axes/=np.maximum(.01,np.linalg.norm(axes,axis=1,keepdims=True))
            distance=max(.8,float(-(center-c[:3,3])@c[:3,2]))
            axes*=distance
            def shifted(offset):
                delta=offset@axes
                return center+[delta[0],delta[1],0.]
            def cost(offset):
                if abs(offset[0])>.9 or abs(offset[1])>.8:return 2.
                p=_silhouette(parts,shifted(offset),yaw,c,lenses[f],size,shape,scale)
                return 1.-_overlap(masks[i],p & known[i])+.04*np.linalg.norm(offset)
            seed=min(([a,b] for a in (-.25,0.,.25) for b in (-.4,0.,.4)),key=cost)
            simplex=np.vstack((seed,seed+np.diag([.055,.09])))
            opt=minimize(cost,seed,method='Nelder-Mead',options={'initial_simplex':simplex,'maxiter':65,'xatol':.002})
            knots.append(shifted(opt.x))
        ts=np.array([rows[i]['frame'] for i in train]);knots=np.array(knots)
        scores=[]
        for i in np.where(held)[0]:
            f=rows[i]['frame'];pos=np.array([np.interp(f,ts,col) for col in knots.T])
            cover=_silhouette(parts,pos,yaw,cameras[f],lenses[f],size,shape,scale)
            scores.append(_overlap(masks[i],cover&known[i]))
        if np.mean(scores)>np.mean(checks)+.06 and np.min(scores)>min(.50,np.min(checks)):
            quality=float(np.median(scores))
            locations=[[int(t),pos.tolist()] for t,pos in zip(ts,knots)]
    result=dict(requested=catalog_id, heldout_iou=round(quality,3),
                checked_frames=[rows[i]['frame'] for i in np.where(held)[0]],
                heading_evidence='exterior_view' if end else 'silhouette_estimate',
                ground_aligned=bool(abs(center[2]-.5*scale*dims[2]-floor)<.015))
    if quality < (.56 if cropped>=2 else .48):
        return None,dict(result,reason='heldout_vehicle_mask_disagrees')
    colors=[r['appearance']['color'] for r in rows if r.get('appearance',{}).get('color')]
    row=part_row(catalog_id,'vehicle-'+str(track['id']),center,yaw,scale,
                 np.median(colors,axis=0).tolist() if colors else (.48,.49,.50))
    row.update(source='stock_vehicle_mask_fit',heading_evidence=result['heading_evidence'])
    if locations:
        row['sample_vehicle_locations']=locations
        result['placement']='ground_plane_screen_registration'
    last=rows[-1]['frame']
    if last<len(cameras)-max(4,.12*len(cameras)):
        boxes_last=np.array(rows[-1]['box'])/np.tile(size,2)
        if (boxes_last[0]<.015 or boxes_last[2]>.985) and widths[-1]<.65*np.max(widths):
            row['sample_range']=[0,min(len(cameras),last+max(2,round(np.median(np.diff([v['frame'] for v in rows])))))]
    if door:
        result['moving_door']=True
    if video:
        row, exit_review = refine_cropped_side_exit(row, track, view, cameras, intrinsics, floor, size, fps, video)
        result.update(exit_review)
    return row,dict(result,adopted=catalog_id)


def vehicle_door(track, profile, body, cameras, intrinsics, size):
    """Place a hinged, open-window door at the near side of a stock vehicle."""
    if profile.get('door') not in ('opening','closing'):
        return None
    views=[v for v in track['views'] if len(v.get('outline',()))>=3]
    if len(views)<4:return None
    frames=np.asarray([v['frame'] for v in views])
    boxes=np.asarray([v['box'] for v in views])/np.tile(size,2)
    if np.median(boxes[:,3]-boxes[:,1])<.65:return None
    # The leaf sweeps one side of a cropped car while the other stays fixed.
    spans=np.ptp(boxes[:,[0,2]],axis=0)
    edge=int(np.argmax(spans))
    if spans[edge]<.11 or spans[1-edge]>.085:return None
    side_screen=-1 if edge==0 else 1
    uu=[]
    for v in views:
        mask=_mask(v['outline'],size,(120,192))
        edges=[]
        for line in mask[48:94:3]:
            xx=np.flatnonzero(line)
            if len(xx):edges.append(xx[0 if edge==0 else -1]/192)
        if not edges:return None
        uu.append(np.median(edges))
    travel=side_screen*(np.median(uu[-2:])-np.median(uu[:2]))
    if (profile['door']=='closing' and travel>-.10) or (profile['door']=='opening' and travel<.10):
        return None
    dims=np.array(body['size']);center=np.array(body['location']);yaw=body['rotation'][2]
    cam=cameras[frames[len(frames)//2]]
    right=_rotate(np.eye(3),yaw)[0]
    near_side=1. if (cam[:3,3]-center)@right>0 else -1.
    hinge=center+_rotate(np.array([near_side*.505*dims[0],.245*dims[1],0.]),yaw)
    length=.255*dims[1]
    lenses=np.broadcast_to(intrinsics,(len(cameras),3,3))
    choices=np.arange(0.,91.,1.)
    def axis(angle):
        a=math.radians(angle)
        return _rotate(np.array([near_side*math.sin(a),-math.cos(a),0.]),yaw)
    free=hinge+np.array([axis(a) for a in choices])*length
    angles=[]
    for frame,measured in zip(frames,uu):
        uv=_project(free,cameras[frame],lenses[frame])[:,0]/size[0]
        angles.append(float(choices[np.argmin(abs(uv-measured))]))
    if max(angles)-min(angles)<12:return None
    # The car body and window frame merge in the closed view. Its silhouette
    # then includes the side mirror beyond the closed door edge.
    closed=float(np.median(uu[-2:] if profile['door']=='closing' else uu[:2]))
    extent=side_screen*(np.array(uu)-closed)
    fraction=np.clip(extent/max(.01,np.max(extent)),0.,1.)
    angles=fraction*max(angles)
    if profile['door']=='closing':
        peak=int(np.argmax(angles));angles[peak:]=np.minimum.accumulate(angles[peak:]);angles[-1]=0.
    else:
        angles=np.maximum.accumulate(angles);angles[0]=0.
    # Anchor to the visible top of the FREE window pillar in the open views.
    # This also accommodates different roof heights for a partially seen cab.
    opened=np.argsort(angles)[-max(2,len(angles)//3):]
    tops=[]
    for i in opened:
        f=frames[i];m=_mask(views[i]['outline'],size,(120,192))
        x=int(np.clip(uu[i]*192,0,191));band=m[:,max(0,x-3):min(192,x+4)]
        yy=np.flatnonzero(np.any(band,axis=1))
        if not len(yy):continue
        tip=hinge+axis(angles[i])*length
        mat=cameras[f];lens=lenses[f];p=(tip-mat[:3,3])@mat[:3,:3]
        v=(yy[0]/120*size[1]-lens[1,2])/lens[1,1]
        dz=(v*p[2]-p[1])/(mat[2,1]-v*mat[2,2]) if abs(mat[2,1]-v*mat[2,2])>.1 else 0
        tops.append(dz)
    top=float(np.clip(np.median(tops) if tops else .48*dims[2],.36*dims[2],.75*dims[2]))
    bottom=-.36*dims[2];belt=top-.43*dims[2];rail=.030*dims[2]
    verts=[];faces=[]
    def bar(x0,x1,z0,z1):
        off=len(verts)
        verts.extend([[x,y,z] for y in (-rail/2,rail/2)
                      for x,z in ((x0,z0),(x1,z0),(x1,z1),(x0,z1))])
        faces.extend([[off+j for j in face] for face in ((0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0))])
    bar(0.,length,bottom,belt)
    bar(0.,rail,belt,top);bar(length-rail,length,belt,top);bar(0.,length,top-rail,top)
    headings=[math.atan2(axis(a)[1],axis(a)[0]) for a in angles]
    keys=[[int(f),float(a)] for f,a in zip(frames,np.unwrap(headings))]
    return dict(id=body['id']+'-door',name='车辆活动车门',kind='HULL',source='observed_vehicle_door',
                vertices=verts,faces=faces,location=hinge.tolist(),size=[length,rail,top-bottom],
                rotation=[0.,0.,keys[0][1]],color=[.11,.14,.15],sample_door_angles=keys)


def clear_vehicle_view(rows, track, body, cameras, intrinsics, size):
    """Move only unclassified backdrop proxies behind a measured foreground vehicle."""
    import cv2
    from scipy.spatial.transform import Rotation
    views=[v for v in track['views'] if len(v.get('outline',()))>=3]
    if not views:return []
    frames=[v['frame'] for v in views]
    lenses=np.broadcast_to(intrinsics,(len(cameras),3,3))
    moved=[]
    shape=(54,96)
    for row in rows:
        if row['kind']!='HULL' or row['name'] not in ('背景占位','远景轮廓') or row.get('set_part') or row.get('cleared_for_stock_vehicle'):
            continue
        origin=np.asarray(row['location'])
        vertices=np.asarray(row['vertices'])
        points=Rotation.from_euler('xyz',row.get('rotation',[0.,0.,0.])).apply(vertices)+origin
        scales=[]
        for v in views[::max(1,len(views)//6)]:
            f=v['frame'];cam=cameras[f];eye=cam[:3,3]
            depth=-(points-eye)@cam[:3,2]
            if depth.max()<.06:continue
            far=-(np.asarray(body['location'])-eye)@cam[:3,2]+np.linalg.norm(body['size'][:2])*.50
            if np.percentile(depth,20)>far:continue
            hull=cv2.convexHull(np.rint((_project(points,cam,lenses[f])*[shape[1]/size[0],shape[0]/size[1]]).clip(-5000,5000)).astype(np.int32))
            mask=np.zeros(shape,np.uint8);cv2.fillConvexPoly(mask,hull,1)
            vehicle=_mask(v['outline'],size,shape)
            if (mask&vehicle).sum()<.14*vehicle.sum():continue
            positive=depth[depth>.03]
            scales.append(float((far+.5)/max(.05,np.min(positive))))
        if not scales:continue
        factor=max(scales)
        if not 1.<factor<80:continue
        eye=cameras[frames[len(frames)//2],:3,3]
        row.update(location=(eye+factor*(origin-eye)).tolist(),vertices=(vertices*factor).tolist(),
                   cleared_for_stock_vehicle=True)
        if 'size' in row:row['size']=(np.array(row['size'])*factor).tolist()
        moved.append(row['id'])
    return moved


def pickup_trim(body, track):
    """Keep the library body mesh intact and add editable pickup exterior details."""
    if body.get('set_part',{}).get('id')!='vehicle.pickup':
        return []
    width,length,height=body['size']
    # All dimensions and offsets are fractions of this catalog body's bounds,
    # with local +Y pointing toward the front and Z centered on the body.
    def pieces(name, color, boxes):
        vertices=[];faces=[]
        for cx,cy,cz,dx,dy,dz in boxes:
            start=len(vertices)
            for y in (-.5,.5):
                for x,z in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)):
                    vertices.append([(cx+x*dx)*width,(cy+y*dy)*length,(cz+z*dz-.5)*height])
            faces.extend([[start+j for j in f] for f in ((0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0))])
        row=dict(id=body['id']+'-'+name,name=name,kind='HULL',source='stock_pickup_trim',vertices=vertices,faces=faces,
                 location=body['location'],rotation=body['rotation'],size=body['size'],color=color)
        for key in ('sample_vehicle_locations','sample_vehicle_headings','sample_range'):
            if key in body:row[key]=body[key]
        return row
    mirror_z=.805 if body.get('vehicle_livery')=='police' else .68
    rows=[
        pieces('尾灯',[.57,.024,.022],[(side*.445,-.501,.565,.082,.018,.27) for side in (-1,1)]),
        pieces('保险杠与灯框',[.15,.17,.18],[(0,-.506,.269,.94,.034,.075),(0,-.506,.424,.18,.022,.09),
            *[(side*.542,.21,mirror_z,.103,.044,.098) for side in (-1,1)]]),
        pieces('前灯',[.78,.76,.63],[(side*.364,.501,.443,.19,.011,.093) for side in (-1,1)])]
    blues=[v['appearance']['blue_paint'] for v in track['views'] if 'blue_paint' in v.get('appearance',{})]
    if len(blues)>=max(2,len(track['views'])*.28):
        rgb=np.median(blues,axis=0)
        if body.get('vehicle_livery')=='police':
            # A shaded side and a sunlit tail can show the same fleet stripe.
            # Use the observed hue at one exposure for this editable paint.
            rgb=np.clip(rgb*(.62/max(.01,float(np.max(rgb)))),0,1)
        boxes=[(side*.503,-.01,.443,.009,.89,.081) for side in (-1,1)]
        if body.get('vehicle_livery')=='police':
            boxes=[(side*.502,.075,.551,.006,.646,.16) for side in (-1,1)]
            boxes.extend((side*.502,y,.551,.006,.017,.16) for side in (-1,1) for y in (-.28,-.324,-.368))
        stripe=pieces('侧面色带',(rgb**2.2).tolist(),boxes)
        if body.get('vehicle_livery')=='police':
            for x in stripe['vertices'][16:]:
                x[1]+=(x[2]/height-.051)*length*.12
        rows.append(stripe)
    return rows

