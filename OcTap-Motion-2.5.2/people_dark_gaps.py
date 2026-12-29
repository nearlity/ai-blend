"""Confirm performers in uncovered intervals of a partially tracked dark shot."""
import numpy as np


def vacant_frames(people, count):
    free = np.ones(count, bool)
    for person in people:
        for run in person['runs']:
            free[run['first']:run['end']] = False
    return free


def proposals(people, recovered, count):
    free = vacant_frames(people, count)
    runs = [(person, run) for person in recovered for run in person['runs']
            if free[run['first']:run['end']].all() and run['end'] - run['first'] >= 15]
    # A reflection, overlapping proposals, or a fragment of a retained actor
    # needs identity evidence. Two spatially distinct boxes alone cannot decide.
    return [(person, run) for person, run in runs if all(
        other is run or other['end'] <= run['first'] or other['first'] >= run['end']
        for candidate in recovered for other in candidate['runs'])]


def confirmation(first_pose, second_pose, box):
    """Compare anatomy in original image coordinates under independent estimators."""
    a, b = np.asarray(first_pose), np.asarray(second_pose)
    size = np.subtract(box[2:], box[:2])
    inside = ((b[:, :2] >= box[:2]) & (b[:, :2] <= box[2:])).all(axis=1)
    agree = ((a[:, 2] >= .35) & (b[:, 2] >= .45) & inside
             & (np.linalg.norm(a[:, :2] - b[:, :2], axis=1) <= max(3., .055 * max(size))))
    face = b[:5, :2][agree[:5]]
    if len(face) < 3 or np.ptp(face[:, 0]) < max(4., .035 * size[0]):
        return None
    return face.mean(axis=0), bool(agree[5:11].any()), np.flatnonzero(agree).tolist()


def accepted_interval(run, samples):
    if len(samples) < 3 or samples[-1][0] - samples[0][0] < 6:
        return None
    if sum(row[2] for row in samples) < 2:
        return None
    centers = np.stack([s[1] for s in samples])
    if float(np.linalg.norm(np.ptp(centers, axis=0))) < 3.:
        return None
    anchors = [run['first'] + i for i, seen in enumerate(run['observed']) if seen]
    # Retain only observed bounds next to the independent checks; an isolated
    # positive at either end cannot bridge a long unsupported interval.
    if any(b[0]-a[0] > 10 for a, b in zip(samples, samples[1:])):
        return None
    first = next((f for f in anchors if f >= samples[0][0] - 3), None)
    last = next((f for f in reversed(anchors) if f <= samples[-1][0] + 3), None)
    if first is None or last is None or last-first < 12:
        return None
    return first, last + 1


def _verify(prepared, choices, checkpoint, cancel, native_fps):
    import cv2
    import torch
    from gvhmr.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from gvhmr.utils.preproc.vitfeat_extractor import get_batch
    from gvhmr.utils.preproc.vitpose import VitPoseExtractor
    from interaction_runtime import POSE_SHA256
    from storage import file_hash

    if file_hash(checkpoint) != POSE_SHA256:
        return [], 'invalid_pose_weights'
    model = VitPoseExtractor(ckpt_path=str(checkpoint), batch_size=1, tqdm_leave=False)
    capture = cv2.VideoCapture(str(prepared))
    verified = []
    try:
        for person, run in choices:
            with np.load(person['pose_observations'], allow_pickle=False) as src:
                measured = src['keypoints']
            offsets = np.flatnonzero(~np.asarray(run['observed'], bool))
            # Detector seeds are on phase zero. Phase one verifies the proposal;
            # phase two is never used to decide which interval to include.
            offsets = offsets[(run['first'] + offsets) % 3 == 1]
            selected = offsets[np.linspace(0, len(offsets)-1, min(12, len(offsets)), dtype=int)]
            samples = []
            source_frames = set()
            for index in selected:
                cancel()
                frame = run['first'] + int(index)
                native_frame = round(frame * native_fps / 30)
                if native_frame in source_frames:
                    continue
                source_frames.add(native_frame)
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError('低照度补段复核解码不完整')
                box = run['boxes'][index]
                xy = get_bbx_xys_from_xyxy(torch.tensor([box], dtype=torch.float32), base_enlarge=1.2)
                # Search used brightened images. Confirm on untreated pixels.
                imgs, info = get_batch(bgr[None, ..., ::-1].copy(), xy, img_ds=1, path_type='np')
                vit = model.extract(imgs, info, img_ds=1).cpu().numpy()[0]
                result = confirmation(measured[frame], vit, box)
                if result is not None:
                    samples.append((frame, *result))
            bounds = accepted_interval(run, samples)
            if bounds:
                verified.append((person, run, bounds, {f: joints for f, _, _, joints in samples}))
    finally:
        capture.release()
    return verified, 'checked'


def supplement(prepared, people, history, detector, device, runtime, cancel, native_fps):
    import people_low_light
    from interaction_runtime import pose_model
    if device != 0 or any(person.get('role_type') for person in people):
        return {}
    free = vacant_frames(people, len(history))
    blank = np.flatnonzero(np.diff(np.r_[False, free, False])).reshape(-1, 2)
    if not len(blank) or max(end-start for start, end in blank) < 15:
        return {}
    checkpoint = pose_model(runtime)
    if checkpoint is None:
        return {}
    recovered, rows, evidence = people_low_light.recover(
        prepared, history, detector, device, runtime, cancel, native_fps, extend_edges=False)
    if not evidence:
        return {}
    choices = proposals(people, recovered, len(history))
    if choices:
        from previs_dim_camera import inner_cuts
        cuts = inner_cuts(prepared, cancel)
        choices = [(person, run) for person, run in choices if not any(
            run['first'] < boundary < run['end'] for boundary in cuts)]
    if not choices:
        return dict(state='no_unambiguous_gap')
    import torch
    if torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        return dict(state='pose_memory_unavailable')
    try:
        verified, state = _verify(prepared, choices, checkpoint, cancel, native_fps)
    except torch.cuda.OutOfMemoryError:
        return dict(state='pose_memory_unavailable')
    next_id = max([int(p['id']) for p in people] + [int(d['id']) for ds in history for d in ds]) + 1
    accepted = []
    for person, run, (first, end), witnesses in verified:
        lo, hi = first-run['first'], end-run['first']
        kept = dict(first=first, end=end, boxes=run['boxes'][lo:hi], observed=run['observed'][lo:hi])
        for f in range(first, end):
            history[f].extend(dict(row, id=next_id) for row in rows[f] if str(row['id']) == person['id'])
        people.append(dict(person, id=str(next_id), source_ids=[str(next_id)], runs=[kept],
                           first=first, end=end, observed_frames=sum(kept['observed']), dark_gap_confirmed=True))
        accepted.append(dict(native_id=next_id, first=first, end=end, joint_agreement=witnesses))
        next_id += 1
    return dict(state=state, verifier='vitpose_h_raw', accepted=accepted)
