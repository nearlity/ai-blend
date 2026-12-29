"""Ground simplified FK characters against their shot's stationary support surfaces."""
from pathlib import Path
import zipfile

import numpy as np

from . import previs_deck_contact as deck
from .base_bodies import MODEL_TO_BODY
from .blockout_spec import mesh_parts
from .storage import read_json


def ground_faces(blockout, shot_id):
    faces = []
    for obj in blockout.get('objects', []):
        if str(obj.get('shot_id')) != str(shot_id) or obj.get('name') != '地面':
            continue
        x,y,z = obj.get('rotation', (0.,0.,0.))
        cx,cy,cz = np.cos([x,y,z])
        sx,sy,sz = np.sin([x,y,z])
        rotation = np.array([[cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],
                             [sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],[-sy,cy*sx,cy*cx]])
        for _, vertices, polygons in mesh_parts(obj):
            vertices = np.asarray(vertices) @ rotation.T + obj['location']
            for polygon in polygons:
                p = vertices[list(polygon)]
                normal = np.cross(p[1] - p[0], p[2] - p[0])
                if normal[2] > 1e-8 and np.linalg.norm(normal[:2]) < .65 * normal[2]:
                    faces.append((p, normal))
    return faces


def observations(summary, actor, indices, fps):
    """The worker already exports four foot-static probabilities per observed frame."""
    confidence = np.full(len(indices), np.nan)
    ids = set(map(str, actor.get('source_person_ids', [])))
    rate = float(summary.get('fps', 30))
    for row in summary.get('results', []):
        if str(row.get('person_id')) not in ids:
            continue
        detail = row.get('metadata', {}).get('motion_processing', {}).get('target_contact_evidence', {})
        probabilities = np.asarray(detail.get('probabilities', []))
        times = np.asarray(detail.get('timestamps_s', []))
        if (not detail.get('available') or probabilities.shape != (len(times), 4) or not len(times)
                or not np.isfinite(times).all() or not np.isfinite(probabilities).all()):
            continue
        t = indices/fps - row['first']/rate
        valid = (t >= -.5/rate) & (t <= times[-1]+.5/rate) & (indices/fps < row['end']/rate)
        scores = probabilities.reshape(-1, 2, 2).mean(2).max(1)
        confidence[valid] = np.fmax(confidence[valid], np.interp(t[valid], times, scores))
    return confidence


def _contact_points(kind, rotations, roots, preset='CLASSIC', *, with_joints=False, height_scale=1.):
    # The block has rigid segments and no separate toes. On a bent leg the
    # top of the shin or the knee can touch first. Include hands for prone poses.
    from . import base_bodies
    height = base_bodies.starter_height()*height_scale
    from .previs_characters import block_path
    with np.load(block_path(preset), allow_pickle=False) as block:
        rest = block['joints'] @ MODEL_TO_BODY * height
        vertices = block['vertices'] @ MODEL_TO_BODY * height
        weights = block['weights'].argmax(1)
    pos = deck._positions(rotations, roots, rest)
    all_points, joints = [], []
    for joint in np.unique(weights):
        verts = vertices[weights == joint]
        if len(verts) > 64:
            # Include the rigid head's extremal vertices in all world directions.
            angles = np.arange(18)*np.pi/9
            directions = np.array([[np.cos(a)*np.sin(b),np.cos(b),np.sin(a)*np.sin(b)]
                                   for a in angles for b in np.linspace(0,np.pi,9)])
            verts = verts[np.unique(np.argmax(verts @ directions.T, axis=0))]
        all_points.append(np.einsum('tij,vj->tvi', rotations[:,joint], verts-rest[joint])+pos[:,joint,None])
        joints.extend([joint] * len(verts))
    points = np.concatenate(all_points, axis=1)
    return (points, pos, np.asarray(joints)) if with_joints else (points, pos)


def settle_folded_closeup(kind, rig, rotations, roots, cameras, intrinsics, width, height, faces):
    """Lift a visible kneeling support along its viewing ray as the camera pans down."""
    if not faces:
        return roots
    from .previs_height import rig_scale
    points, joints = _contact_points(kind, rotations, roots, rig['octap_block_preset'],
                                    height_scale=rig_scale(rig))
    lowest = points[np.arange(len(points)), points[:, :, 2].argmin(1)]
    gap = deck.clearance(lowest[:, None], faces)
    toward_camera = cameras[:, :3, 3] - lowest
    local = np.einsum('ti,tij->tj', -toward_camera, cameras[:, :3, :3])
    depth = np.maximum(.01, -local[:, 2])
    x = (intrinsics[:, 0, 2] + intrinsics[:, 0, 0] * local[:, 0] / depth) / width
    y = (intrinsics[:, 1, 2] - intrinsics[:, 1, 1] * local[:, 1] / depth) / height
    # At an image edge, taper to the unobserved solution over a four-percent margin.
    screen = np.clip(np.minimum.reduce((x, 1-x, y, 1-y)) / .04 + .5, 0., 1.)
    # As the camera rises to the face, preserve its measured framing. Adjust
    # the knee only once the centre of the head has passed above the picture.
    head_offset = (np.array(rig['octap_previs_head_center']) - rig.data.bones['head'].head_local[:]) @ MODEL_TO_BODY
    head = joints[:, 15] + rotations[:, 15] @ head_offset
    head_view = np.einsum('ti,tij->tj', head - cameras[:, :3, 3], cameras[:, :3, :3])
    head_y = (intrinsics[:, 1, 2] - intrinsics[:, 1, 1] * head_view[:, 1] / np.maximum(.01, -head_view[:, 2])) / height
    outside = np.clip(-head_y / .11, 0., 1.)
    screen *= outside**2 * (3. - 2.*outside)
    near_gap = deck.clearance((lowest + .01*toward_camera)[:, None], faces)
    supported = (local[:, 2] < -.15) & (screen > 0) & (gap < .002)
    supported &= np.isfinite(gap) & np.isfinite(near_gap)
    amount = np.zeros(len(roots))
    ids = np.flatnonzero(supported)
    slope = (near_gap[ids] - gap[ids]) * 100.
    # A grazing ray or a support behind the camera cannot establish depth.
    usable = slope > .12 * np.linalg.norm(toward_camera[ids], axis=1)
    ids = ids[usable]
    if len(ids):
        # The support can cross from one floor face to another as it moves.
        # Solve against the entire posed mesh at the new location.
        start = np.zeros(len(ids))
        end = np.full(len(ids), .35)
        for _ in range(12):
            mid = (start + end) * .5
            moved = points[ids] + (toward_camera[ids] * mid[:, None])[:, None]
            remaining = deck.clearance(moved, faces)
            below = np.isfinite(remaining) & (remaining < .002)
            start = np.where(below, mid, start)
            end = np.where(below, end, mid)
        resolved = deck.clearance(points[ids] + (toward_camera[ids] * end[:, None])[:, None], faces)
        amount[ids] = np.where(np.isfinite(resolved), end * screen[ids], 0.)
    return roots + toward_camera * amount[:, None]


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)


def _hand_support(summary, actor, indices, fps, height, inverted):
    support = np.zeros(len(indices), dtype=bool)
    if inverted.sum()<3:
        return support
    for row in summary.get('results', []):
        if row.get('person_id') not in actor.get('source_person_ids',[]) or not row.get('review_data_path'):
            continue
        try:
            with np.load(Path(row['review_data_path'])/'projection-data.npz',allow_pickle=False) as data:
                points = data['keypoints']
        except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):
            continue
        if points.ndim!=3 or points.shape[1:]!=(17,3) or len(points)<3:
            continue
        samples = np.rint(indices*summary.get('fps',30)/fps).astype(int)-row['first']
        valid = inverted & (samples>=0) & (samples<len(points))
        points = points[samples.clip(0,len(points)-1)]
        hands = points[:,[9,10]]
        shoulders = points[:,[5,6],1].mean(1)
        hips = points[:,[11,12],1].mean(1)
        palm_y = hands[:,:,1].mean(1)
        support |= (valid & (hands[:,:,2].min(1)>.5) & (palm_y-shoulders>.10*height)
                    & (shoulders-hips>.07*height) & (np.abs(np.gradient(palm_y))<.025*height))
    return support


def _source_ankles_unconfirmed(summary, actor):
    source_ids = {str(key) for key in actor.get('source_person_ids', ())}
    confidence = []
    for row in summary.get('results', []):
        if str(row.get('person_id')) not in source_ids or not row.get('review_data_path'):
            continue
        try:
            with np.load(Path(row['review_data_path']) / 'projection-data.npz', allow_pickle=False) as data:
                points = data['keypoints']
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            continue
        if points.ndim == 3 and points.shape[1:] == (17, 3):
            scores = points[:, [15, 16], 2].max(axis=1)
            confidence.extend(scores[np.isfinite(scores)])
    return len(confidence) >= 4 and max(confidence) < .5


SUPPORT_JOINTS = (
    (11,12), (11,), (12,), (11,12), (13,), (14,), (5,6), (15,), (16,),
    (5,6), (15,), (16,), (0,3,4), (5,), (6,), (0,3,4),
    (5,), (6,), (7,), (8,), (9,), (10,), (9,), (10,),
)


def observed_points(points, width, height, confidence=.5, margin=.02):
    return ((points[..., 2] >= confidence) & np.isfinite(points).all(-1)
            & (points[..., 0] >= 0) & (points[..., 0] < width)
            & (points[..., 1] >= 0) & (points[..., 1] < height*(1-margin)))


def _measure(entry, faces, summary, cameras, intrinsics, width, height, fps, prone=False, *, evidence=None):
    created, actor, indices, rotations, roots = entry
    if actor.get('support') or actor.get('schematic') or actor.get('complete_partial') or len(indices) < 3:
        return None
    if created['armature'].get('octap_custom_character'):return None
    # Clothing can locate the body behind a seat even when its inferred feet
    # have no source support. Those feet cannot calibrate a shared floor.
    if actor.get('source_exposed_entry') and _source_ankles_unconfirmed(summary, actor):
        return None
    preset = created['armature'].get('octap_block_preset', 'CLASSIC')
    if evidence is None:
        points, pos = _contact_points(actor['kind'], rotations, roots, preset,
                                      height_scale=float(actor.get('height_scale',1.)))
    else:
        points, pos, ownership = _contact_points(actor['kind'], rotations, roots, preset, with_joints=True,
                                                 height_scale=float(actor.get('height_scale',1.)))
    camera = cameras[indices]
    K = intrinsics[indices]
    if evidence is not None:
        from .previs_step_guard import _project
        uv = _project(points, camera, K)
        source = observed_points(evidence, width, height, confidence=.65)
        tracked = np.column_stack([source[:, group].any(1) for group in SUPPORT_JOINTS])
        rows = np.arange(len(points))
        lowest = points[:,:,2].argmin(1)
        low = points[rows,lowest]
        pixels = uv[rows,lowest]
        qualified = (tracked[rows,ownership[lowest]] & np.isfinite(pixels).all(1)
                     & (pixels >= 0).all(1) & (pixels < [width,.98*height]).all(1))
        gap = np.where(qualified, deck.clearance(low[:,None], faces), np.inf)
    else:
        gap = deck.clearance(points, faces)
        low = points[np.arange(len(points)), points[:,:,2].argmin(1)]
    view = np.einsum('ti,tij->tj', low-camera[:,:3,3], camera[:,:3,:3])
    depth = -view[:,2]
    x = K[:,0,2] + K[:,0,0]*view[:,0]/np.maximum(.01,depth)
    y = K[:,1,2] - K[:,1,1]*view[:,1]/np.maximum(.01,depth)
    visible = (depth>.15)&(x>-.04*width)&(x<1.04*width)&(y>-.03*height)&(y<1.04*height)
    if evidence is not None:
        visible = qualified & (depth>.15)
    confidence = observations(summary, actor, indices, fps)
    lower = pos[:,[7,8],2].min(1)
    upright = (pos[:,0,2]-lower>.33) & (pos[:,15,2]-pos[:,0,2]>.22)
    speed = np.linalg.norm(np.gradient(low, axis=0), axis=1)*fps
    # Quiet hands and knees can bear weight where the ankles are moving.
    horizontal_torso = np.abs(pos[:,15,2]-pos[:,0,2]) < .27
    folded = (pos[:,[4,5],2].min(1)-lower<.13) & (pos[:,0,2]-lower<.55)
    supported = (confidence>.64) | ((confidence>.43) & upright & (speed<.60))
    supported |= ((horizontal_torso | folded) & (speed<.46)
                  & ((confidence>.35) | ~np.isfinite(confidence)))
    # Portable, older scenes can lack the optional worker contact estimates.
    supported |= ~np.isfinite(confidence) & upright & (speed<.34) & (np.abs(gap)<.55)
    wrists = pos[:,[20,21],2].mean(1)
    shoulders = pos[:,[16,17],2].mean(1)
    inverted = (pos[:,0,2]-shoulders>.13) & (shoulders-wrists>.16) & (lower-wrists>.42)
    supported |= _hand_support(summary, actor, indices, fps, height, inverted)
    if prone:
        supported[:] = True
    supported &= visible & np.isfinite(gap) & (gap>-.75) & (gap<1.25)
    for first, end in _runs(supported):
        if end-first < max(3,round(.12*fps)):
            supported[first:end] = False
    return gap, supported, K[:,1,1]/np.maximum(.1,depth)


def relative_offsets(gap, supported, initial, pixels_per_m, height, fps):
    """Correct on support; interpolate the baseline through flight without tracking either foot."""
    anchors = np.flatnonzero(supported)
    if not len(anchors):
        return np.zeros(len(gap))
    radius = max(1, round(.05*fps))
    values = np.interp(np.arange(len(gap)), anchors, gap[anchors])
    smoothed = deck._smooth(values, radius)
    target = initial - smoothed[anchors] + .002
    # A close-up with a different person's ground estimate must not leave the shot.
    limit = np.minimum(.8, .15*height/np.maximum(pixels_per_m[anchors],1.))
    delta = np.interp(np.arange(len(gap)), anchors, np.clip(target, -limit, limit))
    # Do not attract an unobserved swing or jump to the floor. A bounded
    # common translation across short unsupported intervals preserves its arc.
    fade = max(3,round(.40*fps))
    for first, end in _runs(~supported):
        if first>0 and end<len(gap) and end-first<1.2*fps:
            continue
        t = np.arange(first,end)
        distance = np.minimum(t-first+1 if first else np.inf, end-t if end<len(gap) else np.inf)
        weight = np.clip(1-distance/fade,0,1)
        delta[t] *= weight*weight*(3-2*weight)
    return delta


def general_support(shot, blockout, layout=None):
    report = next((r for r in blockout.get('reports', []) if r.get('shot_id')==shot['id']), {})
    layout = report.get('room_layout') or report.get('layout') or layout or {}
    return not (report.get('raised_supports') or report.get('entrance_door') or report.get('seated_supports')
                or report.get('cabin_context') or layout.get('space') == 'vehicle'
                or shot.get('partials') or shot.get('detail_proxy') or shot.get('hand_detail')
                or shot.get('footwear_detail') or any(a.get('support') for a in shot['actors']))


def settle(entries, shot, blockout, camera_data, width, height, fps, floor_frame=None, *, source=None, fixed_floor=False):
    """Return a static camera/actor gauge and body corrections for this shot."""
    faces = ground_faces(blockout, shot['id'])
    if not faces or not entries:
        return 0., {}
    report = next((r for r in blockout.get('reports', []) if r.get('shot_id')==shot['id']), {})
    if (report.get('raised_supports') or report.get('entrance_door') or shot.get('partials')
            or shot.get('detail_proxy') or shot.get('hand_detail') or any(e[1].get('support') for e in entries)):
        return 0., {}
    summary = read_json(Path(shot['camera']).parent.parent/'people-result.json', {}) or {}
    cams = camera_data['camera_to_world']
    if floor_frame is not None:
        cams = floor_frame @ cams
    Ks = camera_data['intrinsics_frames'] if 'intrinsics_frames' in camera_data else np.broadcast_to(camera_data['intrinsics'],(len(cams),3,3))
    measures = {}
    for i, entry in enumerate(entries):
        evidence = {} if source is None else {'evidence': source[entry[0]['armature'].name][entry[2]]}
        m = _measure(entry, faces, summary, cams, Ks, width, height, fps, prone=floor_frame is not None, **evidence)
        if m is not None:
            measures[i] = m
    if not any(mask.any() for _,mask,_ in measures.values()):
        return 0., {}
    samples = np.concatenate([gap[mask] for gap,mask,ppm in measures.values()])
    # Preserve the most visible actor's composition. A single translation for
    # camera and all actors is equivalent to moving the static set as a unit.
    weights = np.concatenate([ppm[mask]**2 for gap,mask,ppm in measures.values()])
    order = np.argsort(samples)
    centre = float(np.interp(.5*weights.sum(), np.cumsum(weights[order]), samples[order]))
    centre = 0. if fixed_floor else float(np.clip(centre, -.40, .64))
    offsets = {}
    for i,(gap,mask,ppm) in measures.items():
        offsets[i] = relative_offsets(gap,mask,centre,ppm,height,fps)
        # The shared camera calibration may put a second, already planted
        # actor below the floor. Never introduce or deepen that penetration.
        finite = np.isfinite(gap) if source is None else mask & np.isfinite(gap)
        lower_bound = centre + np.minimum(0., .002 - gap[finite])
        # Recover mild below-floor overlap without displacing heavily occluded close-ups.
        depth = gap[finite]
        recovery = np.minimum(np.clip(.002-depth,0.,.12), np.clip((depth+.33)*.74,0.,.12))
        lower_bound += np.minimum(recovery,.075*height/np.maximum(ppm[finite],1.))
        offsets[i][finite] = np.maximum(offsets[i][finite], lower_bound)
        rig = entries[i][0]['armature']
        rig['octap_planted_frames'] = int(mask.sum())
        if mask.any():
            rig['octap_planted_gap_before_m'] = float(np.median(np.abs(gap[mask])))
            rig['octap_planted_gap_after_m'] = float(np.median(np.abs(gap[mask]-centre+offsets[i][mask])))
    if source is not None:
        # All actors receive the same world translation as the camera, even
        # when they have no eligible support. Their individual offsets are
        # evaluated separately against the visible root budget.
        for i in range(len(entries)):
            offsets.setdefault(i, np.zeros(len(entries[i][2])))
    return centre, offsets
