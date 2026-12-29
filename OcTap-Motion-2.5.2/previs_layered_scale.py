"""Estimate independently separated near/far head references and leave insufficient evidence unknown."""

import numpy as np


def match_faces(faces, tracks, height):
    chosen = {}
    for face in faces:
        x, y, width, roll, yaw, conf = face
        if conf < 0.63 or width < 0.06 * height:
            continue
        proposals = []
        for actor, values in tracks.items():
            k = np.asarray(values["coco"])
            box = np.asarray(values["box"])
            face_points = k[:3]
            good = face_points[:, 2] > 0.43
            if good.sum() < 2 or not (box[0] - 0.10 * width < x < box[2] + 0.1 * width):
                continue
            observed = np.average(face_points[good, :2], axis=0, weights=face_points[good, 2] ** 2)
            errs = np.linalg.norm((observed - [x, y]) / [width, width])
            reference = []
            if k[1:3, 2].min() > 0.48:
                reference.append(2.4 * np.linalg.norm(k[1, :2] - k[2, :2]))
            if k[3:5, 2].min() > 0.44:
                reference.append(np.linalg.norm(k[3, :2] - k[4, :2]))
            if reference:
                ratio = np.median(reference) / width
                if not 0.46 < ratio < 1.95:
                    continue
                errs += 0.26 * abs(np.log(ratio))
            if errs < 0.78:
                proposals.append((errs, actor))
        proposals.sort()
        if not proposals or (len(proposals) > 1 and proposals[1][0] - proposals[0][0] < 0.22):
            continue
        cost, actor = proposals[0]
        if actor in chosen and chosen[actor][0] <= cost:
            continue
        k = np.array(tracks[actor]["coco"])
        ear = k[3:5]
        eye = k[1:3]
        if ear[:, 2].min() > 0.43 and eye[:, 2].min() > 0.40:
            ear_mid = ear[:, :2].mean(0)
            span = np.linalg.norm(ear[0, :2] - ear[1, :2])
            if 0.57 * width < span < 1.87 * width:
                skull_width = np.clip(
                    max(1.12 * width, 1.12 * span + 0.7 * max(0, y - ear_mid[1])), 1.04 * width, 1.78 * width
                )
                center = np.array(
                    [
                        0.76 * ear_mid[0] + 0.24 * x,
                        ear_mid[1] + 0.08 * skull_width - 0.35 * max(0, y - ear_mid[1]),
                    ]
                )
            else:
                skull_width = 1.28 * width
                center = np.array([x, y - 0.13 * skull_width])
        else:
            skull_width = 1.28 * width
            center = np.array([x, y - 0.13 * skull_width])
        chosen[actor] = (cost, np.r_[center, skull_width], np.asarray(face))
    return chosen


def controls(rows, fps, height):
    if not rows:
        return {}
    count = len(rows)
    stride = max(1, round(fps * 0.1))
    samples = {}
    pairs = {}
    for i in sorted(set(range(0, count, stride)) | {count - 1}):
        row = rows[i]
        match = match_faces(row["faces"], row["actors"], height)
        for a, (cost, head, f) in match.items():
            samples.setdefault(a, []).append((i, head, f))
            for b, (cost2, head2, f2) in match.items():
                if a == b:
                    continue
                if (
                    f[2] > 0.235 * height
                    and f2[2] < 0.49 * f[2]
                    and np.linalg.norm(f[:2] - f2[:2]) > 0.88 * f[2]
                ):
                    pairs[(a, b)] = pairs.get((a, b), 0) + 1
    if not pairs:
        return {}
    (near, far), support = max(pairs.items(), key=lambda x: x[1])
    if support < max(7, 0.2 * count / stride):
        return {}
    result = {}
    for actor in (near, far):
        records = samples[actor]
        anchors = [r for r in records if r[2][-1] >= 0.73]
        records = [
            r
            for r in records
            if r[2][-1] >= 0.73
            or any(
                abs(a[0] - r[0]) <= 0.32 * fps
                and np.linalg.norm((a[1][:2] - r[1][:2]) / max(1, r[1][2])) < 0.50
                and 0.62 < a[1][2] / r[1][2] < 1.5
                for a in anchors
            )
        ]
        if len(records) < max(7, 0.22 * count / stride):
            continue
        ix = np.array([r[0] for r in records])
        values = np.array([r[1] for r in records])
        if actor == near and np.median(values[:, 2]) < 0.245 * height:
            continue
        out = np.full((count, 3), np.nan)
        split = np.split(np.arange(len(ix)), np.where(np.diff(ix) > max(2 * stride, 0.40 * fps))[0] + 1)
        for group in split:
            if len(group) < 3:
                continue
            tt = ix[group]
            vv = values[group]
            for axis in range(3):
                # Remove occasional isolated landmarks only. Keep the original continuous camera tilt.
                v = vv[:, axis].copy()
                windows = np.lib.stride_tricks.sliding_window_view(np.pad(v, 1, mode="edge"), 3)
                med = np.median(windows, axis=1)
                bad = abs(v - med) > 0.19 * vv[:, 2]
                v[bad] = med[bad]
                out[tt[0] : tt[-1] + 1, axis] = np.interp(np.arange(tt[0], tt[-1] + 1), tt, v)
        # Propagate a short boundary only when both ears and independent shoulders remain in this actor's track.
        observed = np.flatnonzero(np.isfinite(out[:, 0]))

        def ears(i):
            row = rows[i]["actors"].get(actor)
            if not row:
                return None
            k = np.array(row["coco"])
            ea = k[3:5]
            if ea[:, 2].min() < 0.43 or k[5:7, 2].max() < 0.54:
                return None
            width = np.linalg.norm(ea[0, :2] - ea[1, :2])
            return (ea[:, :2].mean(axis=0), width) if width > 0.055 * height else None

        for i in np.flatnonzero(~np.isfinite(out[:, 0])):
            if not len(observed):
                continue
            j = observed[np.argmin(abs(observed - i))]
            if abs(i - j) > 0.30 * fps:
                continue
            a, b = ears(i), ears(j)
            if a is None or b is None or not 0.78 < a[1] / b[1] < 1.28:
                continue
            scale = a[1] / b[1]
            out[i, :2] = a[0] + (out[j, :2] - b[0]) * scale
            out[i, 2] = out[j, 2] * scale
        # Bridge isolated missing source samples between two distinct, concordant observations.
        good = np.flatnonzero(np.isfinite(out[:, 0]))
        for a, b in zip(good[:-1], good[1:]):
            if 1 < b - a <= stride and np.linalg.norm(out[a, :2] - out[b, :2]) < 0.28 * out[a, 2]:
                out[a + 1 : b] = np.linspace(out[a], out[b], b - a + 1)[1:-1]
        for i in range(len(out)):
            if (
                np.isfinite(out[i, 0])
                and actor in rows[i].get("top_contact", ())
                and out[i, 1] > 0.43 * out[i, 2]
            ):
                out[i, 1] = min(out[i, 1], 0.43 * out[i, 2])
        result[actor] = dict(reference=out, independent_views=support, near=(actor == near), stride=stride)
    return result


def _head_reaches_top(image, head):
    import cv2

    height, width = image.shape[:2]
    x, y, diameter = head
    if y < 0 or y > 0.76 * diameter:
        return False
    bottom = max(2, min(height - 2, round(y - 0.24 * diameter)))
    radius = max(2, round(0.018 * diameter))
    lab = cv2.cvtColor(image[: bottom + 1], cv2.COLOR_BGR2LAB)
    matches = []
    for column in np.linspace(x - 0.23 * diameter, x + 0.23 * diameter, 7):
        c = round(column)
        if not radius <= c < width - radius:
            continue
        colors = np.median(lab[:, c - radius : c + radius + 1], axis=1)
        top = np.median(colors[: max(2, round(0.06 * diameter))], axis=0)
        low = np.median(colors[-max(2, round(0.07 * diameter)) :], axis=0)
        step = max(2, round(0.045 * diameter))
        edge = np.linalg.norm(colors[step:] - colors[:-step], axis=1).max() if len(colors) > step else 0.0
        matches.append(np.linalg.norm(top - low) < 29 and edge < 43 and top[0] < 145)
    return len(matches) >= 4 and np.mean(matches) >= 0.65


def _track_evidence(actors, folder, count, fps):
    import json
    from pathlib import Path
    from zipfile import BadZipFile

    def load(filename):
        path = folder / filename
        try:
            return json.loads(path.read_text("utf-8-sig"))
        except (OSError, ValueError):
            return {}

    tracks = load("people.json")
    results = load("people-result.json").get("results", [])
    indexed = {str(t["id"]): t for t in tracks.get("tracks", [])}
    if not indexed or not tracks.get("fps"):
        return {}
    timeline = np.rint(np.arange(count) * float(tracks["fps"]) / fps).astype(int)
    out = {}
    for actor in actors:
        person = _source_actor(actor)
        if person is None or person not in indexed or person in out:
            continue
        k = np.zeros((count, 17, 3))
        b = np.zeros((count, 4))
        for row in results:
            if str(row.get("person_id")) != person or not row.get("review_data_path"):
                continue
            file = Path(row["review_data_path"]) / "projection-data.npz"
            if not file.is_file():
                continue
            try:
                with np.load(file, allow_pickle=False) as doc:
                    points = doc["keypoints"]
            except (OSError, KeyError, ValueError):
                continue
            if points.ndim != 3 or points.shape[1:] != (17, 3):
                continue
            for run in indexed[person]["runs"]:
                j = timeline - row["first"]
                ix = timeline - run["first"]
                boxes = np.asarray(run["boxes"])
                if boxes.ndim != 2 or boxes.shape[1] < 4:
                    continue
                take = (j >= 0) & (j < len(points)) & (ix >= 0) & (ix < len(boxes)) & (timeline < run["end"])
                k[take] = points[j[take]]
                b[take] = boxes[ix[take], :4]
        if np.max(k[:, :, 2]) > 0.45:
            out[person] = (k, b)
        elif indexed[person].get('pose_observations'):
            # Merged body runs can lack a review export but still have the
            # detector's original full-frame joints on the people.json clock.
            try:
                with np.load(indexed[person]['pose_observations'], allow_pickle=False) as doc:
                    points = doc['keypoints']
                    if points.shape[1:] != (17,3) or timeline[-1] >= len(points):
                        continue
                    for run in indexed[person]['runs']:
                        at = timeline-run['first']
                        boxes = np.asarray(run['boxes'])
                        take = (at>=0) & (at<len(boxes)) & (timeline<run['end'])
                        k[take], b[take] = points[timeline[take]], boxes[at[take],:4]
                if np.max(k[:,:,2]) > .45:
                    out[person] = (k,b)
            except (OSError, ValueError, KeyError, IndexError, BadZipFile):
                continue
    return out


def _source_actor(actor):
    if any(
        actor.get(k)
        for k in (
            "schematic",
            "support",
            "deck_contact",
            "seated_profile",
            "interaction_heads",
            "occluded_faces",
            "foreground_pass",
        )
    ):
        return None
    ids = actor.get("source_person_ids", [actor.get("id")])
    if not isinstance(ids, (list, tuple)) or len(ids) != 1 or ids[0] is None:
        return None
    return str(ids[0])


def _local_layer(video, first, rows, frames, fps, height, cancel):
    """Use a separately identified pair to measure the near head where face landmarks overlap."""
    import cv2
    try:
        from . import previs_dim_faces, previs_footwear
    except ImportError:
        import previs_dim_faces, previs_footwear
    evidence, pairs, face_tracks = {}, {}, []
    for i in sorted(frames):
        faces = rows[i]['faces']
        previs_dim_faces._link(face_tracks,i,faces,.40*fps)
        matched = sorted(match_faces(faces,rows[i]['actors'],height).items(),key=lambda x:-x[1][2][2])
        if len(matched)!=2:
            continue
        (near,(_,_,a)),(far,(_,_,b)) = matched
        if min(a[5],b[5])>=.73 and a[2]>.24*height and b[2]<.60*a[2] and abs(a[0]-b[0])>.55*a[2]:
            pairs.setdefault((near,far),{})[i]=(a,b)
    supported = [(pair,hits) for pair,hits in pairs.items() if len(hits)>=3]
    if len(supported)!=1:
        return {}
    (near,_), anchors = supported[0]
    matches = [track for track in face_tracks if sum(i in anchors and np.array_equal(p,anchors[i][1]) for i,p in track)>=3]
    if len(matches)!=1 or len(matches[0]) > 240:
        return {}
    try:
        model = previs_footwear._model({'head','hair'})
    except (OSError, ImportError, ValueError, RuntimeError):
        return {}
    if model is None:
        return {}
    cap = cv2.VideoCapture(str(video))
    try:
        for i,far in matches[0]:
            cancel()
            cap.set(cv2.CAP_PROP_POS_FRAMES,first+i)
            ok,im = cap.read()
            if not ok:continue
            scale = min(1.,640/im.shape[1])
            im = cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            try:
                prediction = model.predict(im,imgsz=640,conf=.035,iou=.6,device='cpu',verbose=False,max_det=12)[0]
            except (OSError, ValueError, RuntimeError, cv2.error):
                return {}
            viable = []
            for x,y,r,b in prediction.boxes.xyxy.cpu().numpy()/scale:
                w = r-x
                if x <= far[0] <= r or w <= 1.5*far[2] or b-y < .30*w:
                    continue
                if i in anchors and not x <= anchors[i][0][0] <= r:
                    continue
                center = (x+r)/2
                if all(abs(c[0]-center) > .3*w for c in viable):
                    viable.append((center,b,w))
            if len(viable)==1:
                evidence[i] = np.asarray(viable[0])
    finally:
        cap.release()
    known = sorted(set(anchors)&set(evidence))
    if len(known)<3:
        return {}
    # Learn the face bearing within this performer's observed outline. The
    # bearing remains measurable from the lower edge when the crown is cropped.
    offset = np.median([(anchors[i][0][:2]-evidence[i][:2])/evidence[i][2] for i in known],axis=0)
    out = np.full((len(rows),3),np.nan)
    for group in np.split(sorted(evidence),np.flatnonzero(np.diff(sorted(evidence))>.30*fps)+1):
        if len(group)<3:continue
        values = np.array([evidence[i] for i in group]);values[:,:2] += values[:,2:]*offset
        for j,i in enumerate(group):
            if i in anchors:values[j,:2]=anchors[i][0][:2]
        ticks=np.arange(group[0],group[-1]+1)
        out[ticks]=np.column_stack([np.interp(ticks,group,c) for c in values.T])
    return {near:dict(reference=out,measured_overlap=True)} if np.isfinite(out).any() else {}


def prepare(video, shot, actors, folder, fps, size, output, cancel):
    from pathlib import Path

    try:
        from . import previs_dim_faces
    except ImportError:
        import previs_dim_faces
    import cv2

    width, height = size
    count = shot["end"] - shot["first"]
    if fps <= 0 or min(size) <= 0 or count < 0.9 * fps:
        return {}
    timeline = _track_evidence(actors, Path(folder), count, fps)
    if len(timeline) < 2:
        return {}
    close = False
    for k, b in timeline.values():
        candidate = (
            (np.linalg.norm(k[:, 1, :2] - k[:, 2, :2], axis=1) * 2.4 > 0.19 * height)
            & (k[:, 1:3, 2].min(1) > 0.44)
            & ((b[:, 2] - b[:, 0]) > 0.39 * width)
        )
        if np.count_nonzero(candidate) > max(6, 0.20 * count):
            close = True
            break
    if not close:
        return {}
    detector = previs_dim_faces._face_detector()
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, shot["first"])
    stride = max(1, round(0.1 * fps))
    frames = set(range(0, count, stride)) | {count - 1}
    rows = []
    try:
        for i in range(count):
            if i % stride == 0:
                cancel()
            row = dict(actors={}, faces=[], top_contact=[])
            rows.append(row)
            for ai, (k, b) in timeline.items():
                if k[i, :5, 2].max() > 0.3:
                    row["actors"][ai] = dict(coco=k[i], box=b[i])
            if i not in frames:
                if not cap.grab():
                    break
                continue
            ok, im = cap.read()
            if not ok:
                break
            row["faces"] = previs_dim_faces._detect(detector, im)
            for ai, (_, head, face) in match_faces(row["faces"], row["actors"], height).items():
                if head[2] > 0.22 * height and _head_reaches_top(im, head):
                    row["top_contact"].append(ai)
    finally:
        cap.release()
    if len(rows) != count:
        return {}
    # Only a run of independently observed top contacts can constrain the crown.
    for ai in timeline:
        contact = sorted(i for i in frames if ai in rows[i]["top_contact"])
        for a, b in zip(contact, contact[1:]):
            if b - a <= stride:
                for i in range(a + 1, b):
                    rows[i]["top_contact"].append(ai)
    observed = controls(rows, fps, height)
    if not observed:
        observed = _local_layer(video, shot['first'], rows, frames, fps, height, cancel)
    for index, actor in enumerate(actors):
        key = _source_actor(actor)
        if key not in observed:
            continue
        values = observed[key]
        path = Path(output) / ("layered-face-" + str(index) + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, reference=values["reference"].astype("f4"), measured_overlap=values.get('measured_overlap',False))
        actor["layered_face_reference"] = str(path)
    return observed
