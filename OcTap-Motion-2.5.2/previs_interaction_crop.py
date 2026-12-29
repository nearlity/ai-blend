"""Source-image head observations for an overlapping pair at the frame edge."""
import numpy as np


def _candidates(image, box, scale, model, clahe, cancel):
    import cv2

    height, width = image.shape[:2]
    left, top, right, bottom = box * np.tile(scale, 2)
    bw, bh = right-left, bottom-top
    x, y = max(0, int(left-.08*bw)), max(0, int(top-.12*bh))
    r, b = min(width, int(right+.08*bw)), min(height, int(top+.59*bh))
    if min(r-x, b-y) < 16:
        return []
    # Tonal contrast matters for the small visible patch of a turned face.
    lab = cv2.cvtColor(image[y:b, x:r], cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    patch = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    found = []
    for target in (544, 864):
        resize = target / (r-x)
        small = cv2.resize(patch, None, fx=resize, fy=resize, interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        center = np.array([w, h]) * .5
        for roll in (0, -30, 30, -60, 60, -90, 90, -120, 120):
            cancel()
            matrix = cv2.getRotationMatrix2D(tuple(center), roll, 1.)
            extent = np.ceil(np.abs(matrix[:, :2]) @ [w, h] / 32).astype(int) * 32
            matrix[:, 2] += extent * .5-center
            dim = tuple(map(int, extent))
            rotated = cv2.warpAffine(small, matrix, dim)
            model.setInputSize(dim)
            hits = model.detect(rotated)[1]
            if hits is None:
                continue
            inverse = cv2.invertAffineTransform(matrix)
            for row in hits:
                fw, fh = row[2:4]
                if not .036 * bh < fw/resize < .24 * bh:
                    continue
                eyes = row[4:8].reshape(2, 2)
                nose = row[8:10]
                mouth = row[10:14].reshape(2, 2).mean(0)
                eye = eyes.mean(0)
                axis = eyes[1]-eyes[0]
                gap = np.linalg.norm(axis)
                if not .13*fw < gap < .75*fw or mouth[1] < eye[1]+.12*fh:
                    continue
                axis /= gap
                # A turning nose moves toward the visible cheek. The centre
                # of the cranium sits behind that cheek, around the eye line.
                skull = eye - axis*np.clip(np.dot(nose-eye, axis), -.30*fw, .30*fw)
                skull[1] -= .07*fh
                p = np.vstack((skull, nose, eyes[1], eyes[0])) @ inverse[:, :2].T + inverse[:, 2]
                p = (p / resize + [x, y]) / scale
                found.append((p, fw / (resize*np.mean(scale)), float(row[-1])))
    return found


def _cost(points, face_width, keypoints):
    # Compare nose to nose and eyes to eyes. A nearby shoulder or detector
    # box alone cannot assign an observed face to one of two touching people.
    known = keypoints[:3]
    valid = np.isfinite(known).all(1) & (known[:, 2] >= .32)
    if not valid.any():
        return np.inf
    distance = np.linalg.norm(points[1:][valid] - known[valid, :2], axis=1) / face_width
    confidence = known[valid, 2]
    return np.average(distance, weights=confidence) + .28*(1-np.mean(confidence))


def _profile_center(points, width, pose):
    """Place the cropped profile's skull behind its independently measured face."""
    centre=points[0].copy()
    # Near the top edge the facial landmarks can all be visible on one cheek
    # while the back of the head occupies the other half of the silhouette.
    # Compare like landmarks before borrowing an ear from the body estimator.
    if centre[1] > 1.7*width or pose[0,2]<.55:
        return centre
    face=pose[:3]
    match=(face[:,2]>=.52)&(np.linalg.norm(face[:,:2]-points[1:],axis=1)<.52*width)
    if not match[0] or match.sum()<2:
        return centre
    ears=pose[3:5]
    usable=(ears[:,2]>=.58)&(np.linalg.norm(ears[:,:2]-points[1],axis=1)<1.25*width)
    if not usable.any():
        return centre
    # Use the visible ear in profile. Opposite, well-separated ears indicate
    # a frontal head whose centre is already measured by the face model.
    visible=ears[usable]
    offsets=visible[:,0]-points[1,0]
    if np.min(np.abs(offsets))<.12*width or np.min(offsets)*np.max(offsets)<=0:
        return centre
    ear=visible[np.argmax(visible[:,2])]
    dx=ear[0]-centre[0]
    if abs(dx)<.2*width or abs(dx)<.68*abs(ear[1]-centre[1]):
        return centre
    centre[0]+=.78*np.clip(dx,-.60*width,.60*width)
    return centre


def _associate(candidates, poses, *, anchors=None):
    groups = []
    for points, width, score in sorted(candidates, key=lambda row: -row[2]):
        group = next((g for g in groups if np.linalg.norm(g[0][0][0]-points[0]) <
                      .55*min(width, g[0][1])), None)
        if group is None:
            group = []
            groups.append(group)
        group.append((points, width, score))
    choices = [[], []]
    for group in groups:
        if len(group) < 2 or max(hit[2] for hit in group) < .63:
            continue
        points = np.median([hit[0] for hit in group], axis=0)
        width = np.median([hit[1] for hit in group])
        costs = [_cost(points, width, kp) for kp in poses]
        actor = int(np.argmin(costs))
        strong = costs[actor] < 1.12 and costs[1-actor] > costs[actor]+.17
        # At a crop edge the pose model can put the nose on a sleeve. Only
        # relax its location if multiple image votes agree with a *different*
        # exposure on which the actor's ID was independently resolved.
        corroborated = (anchors is not None and costs[actor] < 2.1
                        and costs[1-actor] > costs[actor]+.32
                        and len(group) >= 2 and max(hit[2] for hit in group) >= .72
                        and any(np.linalg.norm(points[0]-p) < (.8 + 7*seconds)*min(width, w)
                                for p, w, seconds in anchors[actor]))
        if strong or corroborated:
            choices[actor].append((costs[actor], points[0], width))
    result = []
    for choices_for_actor in choices:
        choices_for_actor.sort(key=lambda v: v[0])
        if len(choices_for_actor) > 1 and choices_for_actor[1][0] < choices_for_actor[0][0]+.20:
            result.append(None)
        else:
            result.append(choices_for_actor[0][1:] if choices_for_actor else None)
    return result


def head_centres(images, boxes, primary_k, partner_k, fps, scale, cancel, *, direct=None):
    """Return source-pixel centres only where the two performers can be distinguished."""
    import cv2
    try:
        from . import previs_dim_faces
    except ImportError:
        import previs_dim_faces

    centers = np.full((len(primary_k), 2, 2), np.nan)
    if direct is not None:
        direct[:] = np.nan
    if not images or not previs_dim_faces.MODEL.is_file() or not hasattr(cv2, 'FaceDetectorYN'):
        return centers
    scale = np.broadcast_to(np.asarray(scale, dtype=float), (2,))
    model = previs_dim_faces._face_detector()
    model.setScoreThreshold(.48)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    # A face can turn into view for only one exposure between a sleeve and
    # the edge of frame. Keep each native exposure up to 24 samples/s.
    stride = max(1, round(fps/24))
    samples = sorted(images)
    detections = {}
    strong = {}
    for i in dict.fromkeys([*samples[::stride], samples[-1]]):
        box = np.asarray(boxes[i], dtype=float)
        if not np.isfinite(box).all():
            continue
        detections[i] = _candidates(images[i], box, scale, model, clahe, cancel)
        strong[i] = _associate(detections[i], (primary_k[i], partner_k[i]))
    window = max(1, round(.25 * fps))
    resolved = {}
    for i, hits in detections.items():
        anchors = [[(*strong[j][a], abs(i-j)/fps) for j in range(max(0, i-window), i+window+1)
                    if j != i and j in strong and strong[j][a] is not None] for a in (0, 1)]
        resolved[i] = _associate(hits, (primary_k[i], partner_k[i]), anchors=anchors)
    last = [-1, -1]
    widths = [0., 0.]
    for i, values in resolved.items():
        assigned = list(values)
        for actor in range(2):
            if assigned[actor] is not None:
                continue
            left = next((j for j in range(i-1, max(-1,i-window-1),-1) if j in resolved and resolved[j][actor] is not None), None)
            right = next((j for j in range(i+1,i+window+1) if j in resolved and resolved[j][actor] is not None), None)
            if left is None or right is None or right-left > window:
                continue
            a, aw = resolved[left][actor]
            b, bw = resolved[right][actor]
            expected = a + (b-a)*((i-left)/(right-left))
            # Between two confirmed faces a single native-resolution view can
            # verify a profile. Both its trajectory and actor ID must agree.
            poses = (primary_k[i],partner_k[i])
            nearby = [(pts[0], w) for pts,w,score in detections[i] if score >= .72
                      and np.linalg.norm(pts[0]-expected) <= .65*min(w,aw,bw)
                      and _cost(pts,w,poses[actor])+.32 < min(2.45,_cost(pts,w,poses[1-actor]))]
            if len(nearby) == 1:
                assigned[actor] = nearby[0]
        for actor, assignment in enumerate(assigned):
            if assignment is None:
                continue
            point, width = assignment
            if direct is not None:
                direct[i,actor] = point
            group=[pts for pts,w,score in detections[i] if score>=.58
                   and np.linalg.norm(pts[0]-point)<.45*min(width,w)]
            if group:
                features=np.median(group,axis=0)
                point=point+(_profile_center(features,width,(primary_k[i],partner_k[i])[actor])-features[0])
            lo = last[actor]
            centers[i, actor] = point
            if (lo >= 0 and 1 < i-lo <= max(2, round(.18*fps))
                    and np.linalg.norm(point-centers[lo,actor]) < 1.8*min(width, widths[actor])):
                centers[lo:i+1, actor] = np.linspace(centers[lo, actor], point, i-lo+1)
            last[actor], widths[actor] = i, width
    return centers
