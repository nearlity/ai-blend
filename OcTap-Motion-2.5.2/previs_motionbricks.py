"""Use a SOMA arm transition only when the original actor's elbow and wrist support it."""
import numpy as np

from . import base_bodies, motion_asset, motionbricks_client, previs_source_joints, text_adapter
from .previs_deck_contact import _positions


def _project(positions, cameras, intrinsics):
    rays = np.einsum('fji,fpj->fpi', cameras[:, :3, :3], positions - cameras[:, None, :3, 3])
    rays *= [1., -1., -1.]
    uv = np.einsum('fij,fpj->fpi', intrinsics, rays)
    return np.divide(uv[..., :2], uv[..., 2:], out=np.full_like(uv[..., :2], np.nan),
                     where=uv[..., 2:] > .01)


def _soma(rotations):
    from mathutils import Matrix
    names = base_bodies.NAMES
    skeleton, offsets, _, _ = text_adapter._load_skeleton()
    mapped = {skeleton['names'].index(s): names.index(n)
              for s, n in zip(text_adapter.SOMA_BODY, motion_asset.JOINTS[:22])}
    world = np.empty((len(rotations), 30, 3, 3))
    local = np.empty_like(world)
    for j, parent in enumerate(skeleton['parents']):
        world[:, j] = (base_bodies.MODEL_TO_BODY.T @ rotations[:, mapped[j]]
                       if j in mapped else world[:, parent])
        local[:, j] = world[:, j] if parent < 0 else world[:, parent].transpose(0, 2, 1) @ world[:, j]
    quats = np.array([tuple(Matrix(m.tolist()).to_quaternion()) for m in local.reshape(-1, 3, 3)])
    return quats.reshape(-1, 30, 4)[..., [1, 2, 3, 0]], skeleton, offsets, mapped


def _window(errors, visible, length, context, threshold):
    # Screening only sees every other source exposure. All inference inputs
    # come from outside the hidden interval. Keep the interleaved rows for QA.
    step = max(1, length // 4)
    choices = []
    for a in range(context, len(errors) - length - context, step):
        b = a + length
        if not (visible[a] and visible[b]):
            continue
        rows = np.arange(a + 1, b, 2)
        supported = rows[visible[rows]]
        if len(supported) < max(3, len(rows)//2):
            continue
        residual = float(np.median(errors[supported]))
        if residual > threshold:
            choices.append((residual, a, b))
    return max(choices) if choices else None


def _wins(before, after, mask, first, last):
    groups = []
    for parity in (0, 1):
        rows = np.arange(first + 1 + parity, last, 2)
        rows = rows[mask[rows]]
        if len(rows) < 3 or not np.isfinite(after[rows]).all():
            return None
        a, b = before[rows], after[rows]
        # Both wrist and elbow must be protected, including their upper error tail.
        if (np.median(a) - np.median(b) <= max(1., .12*np.median(a))
                or np.any(np.mean(b, axis=0) > np.mean(a, axis=0) + .5)
                or np.percentile(b, 90) > np.percentile(a, 90) + .5):
            return None
        groups.append(dict(frames=len(rows), before_px=round(float(np.mean(a)), 3),
                           after_px=round(float(np.mean(b)), 3)))
    return groups


def _visible_wrist(evidence, side, hand_frames, indices):
    """A confident body detector can place a hidden wrist on the torso outline."""
    torso = evidence[:, [5, 6, 12, 11]]
    vertices = torso[..., :2]
    wrist = evidence[:, 9+side, :2]
    edges = np.roll(vertices, -1, axis=1) - vertices
    ray = wrist[:, None] - vertices
    cross = edges[..., 0]*ray[..., 1] - edges[..., 1]*ray[..., 0]
    outside = (cross > 0).any(axis=1) & (cross < 0).any(axis=1)
    length2 = np.maximum(1., (edges*edges).sum(axis=2))
    weight = np.clip((edges*ray).sum(axis=2)/length2, 0., 1.)
    distance = np.linalg.norm(ray - weight[..., None]*edges, axis=2).min(axis=1)
    scale = np.linalg.norm(vertices[:, 0]-vertices[:, 2], axis=1)
    supported = (torso[..., 2].min(axis=1) >= .55) & outside & (distance > np.maximum(3., .10*scale))
    return supported | np.isin(indices, hand_frames)


def refine(rig, actor, shot, data, indices, rotations, roots, cameras, intrinsics, *, config=None, adopt=True):
    """Operate on one contiguous new actor track. Root, head and other limbs keep their source motion."""
    fps = data['fps']
    pad, length = int(np.ceil(fps/10)), round(fps)
    if (len(indices) < length + pad*2 + 1 or (np.diff(indices) != 1).any()
            or len(actor.get('source_person_ids', [])) != 1 or actor.get('schematic')
            or actor.get('role_type')):
        return rotations, [dict(state='track_ineligible', invoked=False, applied=False)]
    config = motionbricks_client.status() if config is None else config
    if not config['ready']:
        return rotations, [dict(state='model_unavailable', invoked=False, applied=False)]
    size = [data['width'], data['height']]
    evidence = previs_source_joints.observations(shot, actor, size, fps)[indices]
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    baseline = _project(_positions(rotations, roots, rest), cameras, intrinsics)
    result, report = rotations, []
    for side in (0, 1):
        coco = np.array([7, 9]) + side
        joints = np.array([18, 20]) + side
        valid = (evidence[:, coco, 2] >= .70).all(1) & np.isfinite(baseline[:, joints]).all((1, 2))
        palms = [h['frame'] for h in shot.get('verified_hands', ())
                 if h.get('method')=='mediapipe_palm' and h.get('joint')==9+side
                 and str(h.get('track_id'))==str(actor['source_person_ids'][0])
                 and h.get('confidence',0)>=.70]
        valid &= _visible_wrist(evidence, side, palms, indices)
        truth = evidence[:, coco, :2]
        before = np.linalg.norm(baseline[:, joints] - truth, axis=2)
        choice = _window(before, valid, length, pad, max(5., .018*size[1]))
        if not choice:
            continue
        _, a, b = choice
        sl = slice(a-pad, b+pad+1)
        local, skeleton, offsets, mapping = _soma(rotations[sl])
        root = (roots[sl] - roots[a]) @ base_bodies.MODEL_TO_BODY + offsets[0]
        # Preserve actual root travel and condition the model on estimated standing height.
        projected = _positions(rotations[sl], roots[sl], rest)
        ends = np.r_[0:pad+1, len(projected)-pad-1:len(projected)]
        height = np.median(roots[sl, 2][ends] - projected[ends][:, [7, 8], 2].min(axis=1))
        root[:, 1] += height - offsets[0, 1]
        exposure = dict(side=('left', 'right')[side], first=shot['first'] + int(indices[a]) + 1,
                        last=shot['first'] + int(indices[b]) + 1, invoked=True)
        try:
            prediction = motionbricks_client.refine_motion(root, local, fps, pad, pad+b-a, config=config)
        except (RuntimeError, ValueError, OSError) as error:
            report.append(dict(exposure, state='inference_failed', applied=False, message=str(error)))
            continue
        predicted = prediction['local_quaternions'][..., [3, 0, 1, 2]]
        world, _ = text_adapter._fk(predicted, root, skeleton['parents'], offsets)
        from .text_authoring import quaternion_matrices
        proposal = rotations.copy()
        span = slice(a+1, b)
        for j, target in mapping.items():
            if target in (16 + side, 18 + side):
                proposal[span, target] = base_bodies.MODEL_TO_BODY @ quaternion_matrices(
                    world[pad+1:pad+b-a, j])
        xy = _project(_positions(proposal, roots, rest), cameras, intrinsics)
        after = np.linalg.norm(xy[:, joints] - truth, axis=2)
        scores = _wins(before, after, valid, a, b)
        state = 'candidate_rejected' if not scores else 'applied' if adopt else 'observe_only'
        record = dict(exposure, state=state, applied=bool(scores and adopt))
        if scores:
            record['source_checks'] = scores
        if record['applied']:
            result = result.copy()
            for j in (16 + side, 18 + side):
                result[span, j] = proposal[span, j]
        report.append(record)
    return result, report or [dict(state='no_candidate_window', invoked=False, applied=False)]
