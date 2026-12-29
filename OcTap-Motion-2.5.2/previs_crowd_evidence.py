"""Locate sustained groups of source faces that exceed the entire reconstructed cast."""
import numpy as np


def _persistent(tracks, anchor, first, width, height):
    regions = []
    for track in tracks:
        at_anchor = next((p for frame, p in track if frame == anchor), None)
        if at_anchor is None or len(track) < 4 or np.median([p[-1] for _, p in track]) < .78:
            continue
        x, y, diameter = at_anchor[:3]
        area = np.array([x-.60*diameter, y-.62*diameter, x+.60*diameter, y+.95*diameter])
        area = np.clip(area / [width, height, width, height], 0., 1.)
        regions.append(dict(face_box=area.round(6).tolist(), first=first+track[0][0]+1,
                            last=first+track[-1][0]+1, observations=len(track)))
    return regions


def spatial_group(evidence):
    """Describe the measured group without turning a face count into a cast count."""
    if not evidence or not evidence.get('regions'):
        return None
    bounds = np.asarray([r['face_box'] for r in evidence['regions']], dtype=float)
    heights = bounds[:, 3] - bounds[:, 1]
    centers = (bounds[:, 0] + bounds[:, 2]) * .5
    # Comparable faces can be an ensemble of leads on one plane. Call a group
    # background only when a distinctly larger face and a spread of small faces coexist.
    smaller = heights < heights.max() * .62
    background = (smaller.sum() >= 5 and np.ptp(centers[smaller]) >= .32
                  and np.median(heights[smaller]) <= .15)
    return dict(frame=evidence['frame'], persistent_faces=len(bounds),
                smaller_faces=int(smaller.sum()) if background else 0,
                layer='background_candidate' if background else 'unresolved',
                regions=evidence['regions'])


def measure(source, shot, fps, cancel):
    import cv2
    try:
        from . import previs_dim_faces as faces
    except ImportError:
        import previs_dim_faces as faces

    first = int(shot['first'])
    count = int(shot['end']) - first
    stride = max(1, round(.12*fps))
    if count < 4*stride+1 or not faces.MODEL.is_file() or not hasattr(cv2, 'FaceDetectorYN'):
        return None
    # Count all generated segments, even ones hidden at this exposure. This
    # conservative upper bound also works with split identities and retakes.
    actors = len(shot.get('actors', ()))
    minimum = max(6, actors+2)
    cap = cv2.VideoCapture(str(source))
    samples = {}
    try:
        if not cap.isOpened():
            return None
        width, height = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if min(width, height) <= 0:
            return None
        detector = faces._face_detector()

        def read(local):
            if local not in samples:
                cancel()
                cap.set(cv2.CAP_PROP_POS_FRAMES, first+local)
                ok, frame = cap.read()
                if not ok:
                    samples[local] = ([], None)
                else:
                    rows = [p for p in faces._detect(detector, frame) if p[-1] >= .70]
                    thumbnail = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 40),
                                           interpolation=cv2.INTER_AREA)
                    samples[local] = (rows, thumbnail)
            return samples[local]

        anchors = sorted(set(int(np.clip(round((count-1)*fraction), 2*stride, count-1-2*stride))
                             for fraction in (.22, .55, .80)))
        anchor = max(anchors, key=lambda index: len(read(index)[0]))
        if len(read(anchor)[0]) < minimum:
            return None
        tracks = []
        thumbnails = []
        for index in range(anchor-2*stride, anchor+2*stride+1, stride):
            rows, thumbnail = read(index)
            if thumbnail is not None:
                thumbnails.append(thumbnail)
            faces._link(tracks, index, rows, stride+1)
        if len(thumbnails) < 4 or all(np.abs(t.astype(float)-thumbnails[0]).mean() < 1.3 for t in thumbnails):
            return None
        regions = _persistent(tracks, anchor, first, width, height)
        if len(regions) < minimum:
            return None
        return dict(frame=first+anchor+1, source_faces=len(regions),
                    generated_segments=actors, regions=regions)
    except (OSError, cv2.error):
        # An unavailable auxiliary model must not discard the completed body solve.
        return None
    finally:
        cap.release()
