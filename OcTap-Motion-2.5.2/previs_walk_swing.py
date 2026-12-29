"""Undo brief measured shin contacts without disturbing a weight-bearing leg."""
import numpy as np


def _witness(sample, fps, width):
    """Require an observed passing step, not crossed poses or both feet on the floor."""
    gap = sample['foot_gap']
    support = sample['support']
    moving = (~support & support[:, ::-1] & sample['gait'][:, None]
              & (gap > .020) & (gap[:, ::-1] < .012))
    valid = (moving & sample['seen'].all(1)[:, None] & (sample['angles'] > 25.)
             & (sample['source_bend'] > 16.))
    ankle = sample['source'][0][:, 15:17]
    seen = (ankle[..., 2] > .5).all(1)
    distance = ankle[:, 0, 0]-ankle[:, 1, 0]
    radius = max(3, round(.20*fps))
    for i in np.flatnonzero(valid.any(1)):
        window = slice(max(0, i-radius), i+radius+1)
        separation = distance[window][seen[window]]
        if (not len(separation) or separation.min() > -.01*width or separation.max() < .01*width):
            valid[i] = False
    return valid, moving


def _faces(mesh, probes):
    mesh.data.calc_loop_triangles()
    faces = []
    for indices, _ in probes:
        mapping = {v: i for i, v in enumerate(indices)}
        cells = [[mapping[v] for v in t.vertices] for t in mesh.data.loop_triangles
                 if all(v in mapping for v in t.vertices)]
        if not cells:
            return None
        faces.append(cells)
    return faces


def _angles(sample, fps, width, faces):
    from .previs_walk_support import _unit, _turn, _opposite_legs
    from .previs_finish_ground_smoothing import _bounded_curve

    valid, moving = _witness(sample, fps, width)
    if not valid.any():
        return None
    hips = sample['legs'][:, :, 0]
    across = hips-hips[:, ::-1]
    across[:, :, 2] = 0.
    across = _unit(across)
    side = np.abs((_unit(sample['camera']-hips.mean(1))*across[:, 0]).sum(1)) > .75
    axes = np.cross([0., 0., -1.], across)
    required = np.zeros_like(valid, dtype=float)
    limit = .035
    for i, k in zip(*np.nonzero(valid & side[:, None])):
        points = [shin for shin, _ in sample['shells'][i]]
        pivot = hips[i, k]

        def blocked(angle):
            posed = points.copy()
            posed[k] = (posed[k]-pivot) @ _turn(axes[i, k]*angle).T+pivot
            return _opposite_legs(posed, faces)

        if not blocked(0.) or blocked(limit):
            continue
        lo, hi = 0., limit
        for _ in range(9):
            mid = .5*(lo+hi)
            if blocked(mid):
                lo = mid
            else:
                hi = mid
        required[i, k] = min(limit, hi+.002)
    if not required.any():
        return None
    # The same world turn on both segments preserves flexion. Smooth the
    # corrections within swing only, with exact zeros at support samples.
    amount = np.zeros_like(required)
    radius = max(3, round(.20*fps))
    for k in (0, 1):
        hit = np.flatnonzero(required[:, k])
        if not len(hit):
            continue
        distance = np.abs(np.arange(len(hips))[:, None]-hit)
        fade = .5+.5*np.cos(np.pi*np.minimum(1., distance/radius))
        low = (fade*required[hit, k]).max(1)
        active = moving[:, k] & side & (low > 0.)
        amount[:, k] = _bounded_curve(np.where(active, low, 0.), active*limit, 25.*(fps/30.)**4)
    if np.max(np.abs(np.diff(amount, axis=0)))*fps > .26:
        return None
    rotation = _turn(axes*amount[..., None])
    return np.stack([rotation, rotation], axis=2), amount, required


def finish(context, entry, data, blockout, sample=None):
    """Try only after an accepted ordinary walk. Discard any unsafe change."""
    from . import previs_finish_ground as ground
    from .previs_finish_ground_smoothing import _hinge_failures
    from .previs_walk_support import _keys, _ordinary, _opposite_legs, eligible

    camera, rig, shot, actor = entry
    fps, scene = data['fps'], context.scene
    if (not rig.get('octap_walk_support') or not eligible(shot, actor)
            or rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character')
            or rig.get('octap_walk_opening') or rig.get('octap_walk_exit') or rig.get('octap_walk_swing')):
        return False
    if sample is None:
        sample = ground._collect(context, *entry, data, blockout)
    if (not sample or not sample['present'].all() or not _ordinary(sample, fps)
            or len(sample['meshes']) != 1 or sample['floor'].source != 'evaluated_ground_mesh'):
        return False
    mesh, probes = sample['meshes'][0]
    if any(len(shin) != len(probes[k][0]) for row in sample['shells'] for k, (shin, _) in enumerate(row)):
        return False
    faces = _faces(mesh, probes)
    if not faces:
        return False
    plan = _angles(sample, fps, data['width'], faces)
    if plan is None:
        return False
    rotation, amount, required = plan
    active = amount > 0.
    keys = _keys(scene, rig, sample, rotation, np.zeros(len(amount)))
    changes = [(f, d, [(bone, v) for j, (bone, v) in enumerate(values) if use[j//3]])
               for (f, d, values), use in zip(keys, active) if use.any()]
    prior = _hinge_failures(scene, entry, fps)
    with ground._GroundActionTrials(scene, rig, sample['bones'][4:]) as actions:
        trial = actions.copy(actions.original)
        actions.bind(trial)
        ground._insert(rig, changes, write_root=False)
        result = ground._collect(context, *entry, data, blockout, source=sample['source'], floor=sample['floor'])
        after = ground._metrics(result)
        if (after['knee_failures'] or after['ground_failures']
                or np.max(np.abs(sample['angles']-result['angles'])) > .02
                or np.max(np.abs(sample['legs'][~active]-result['legs'][~active])) > .0001
                or np.nanmax(result['errors']-sample['errors']) > .0035*data['width']
                or not ground._preserves_ground_samples(sample, sample, result)
                or np.any(ground._leg_shake(result) > 1.5*ground._leg_shake(sample)+.1)
                or not _hinge_failures(scene, entry, fps) <= prior
                or any(_opposite_legs([shin for shin, _ in result['shells'][i]], faces)
                       for i in np.flatnonzero(active.any(1)))
                or ground._contact_regression(context, [entry], data, shot, sample, actions.original,
                                              trial, actions.bind).any()):
            return False
        actions.commit(trial)
    rig['octap_walk_swing'] = int(np.count_nonzero(required))
    return True

