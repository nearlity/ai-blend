"""Conservative, derived-only completion of bounded gaps in one person's motion.

No extrapolation at entry/exit, no cross-person evidence, no invented confidence
or contacts. Original assets are immutable; every edited interval is recorded.
"""
from __future__ import annotations

import copy
from pathlib import Path
import numpy as np

try:
    from . import motion_asset as asset, text_adapter as quat
except ImportError:
    import motion_asset as asset, text_adapter as quat

POLICY = 'bounded-completion-1'
SHORT_FRAMES = 30
AI_FRAMES = 120
IDENTITY_BRIDGE_FRAMES = 150


def leg_length(points):
    lengths=[np.linalg.norm(points[b]-points[a])+np.linalg.norm(points[d]-points[b])
             for a,b,d in ((14,15,16),(18,19,20))]
    return sum(lengths)/2


def slerp(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = np.sum(a*b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.clip(np.abs(dot), 0, 1)
    angle = np.arccos(dot)
    t = np.asarray(t, float)
    while t.ndim < a.ndim:
        t = t[..., None]
    sine = np.sin(angle)
    value = np.where(sine > 1.e-6,
                     (np.sin((1-t)*angle)*a + np.sin(t*angle)*b)/np.maximum(sine, 1.e-6),
                     (1-t)*a+t*b)
    return value/np.linalg.norm(value, axis=-1, keepdims=True)


def _positions(arrays):
    """Rigid FK, preserving the source reference lengths for generated samples."""
    q = arrays['delta_world_quat']
    ref = arrays['reference_positions_m']
    points = np.zeros(q.shape[:-1]+(3,), np.float32)
    points[:, 0] = arrays['root_position_m']
    for joint, parent in enumerate(asset.PARENTS[1:], 1):
        if arrays['reference_valid'][joint]:
            points[:, joint] = points[:, parent]+quat._rotate(q[:, parent], ref[joint]-ref[parent])
    return points


def _mark_estimated(arrays, first, end, joints=None):
    ids = np.arange(52) if joints is None else np.asarray(joints)
    arrays['confidence'][first:end, ids] = 0
    arrays['confidence_valid'][first:end, ids] = False
    arrays['foot_contacts'][first:end] = -1
    arrays['foot_anchors_m'][first:end] = 0
    arrays['foot_anchor_valid'][first:end] = False
    if 'joints_world_m' in arrays:
        arrays['joints_world_m'][first:end] = _positions(arrays)[first:end]


def interpolate(arrays, first, end, joints=None, root=True):
    """Fill [first,end), anchored on existing frames; endpoints stay untouched."""
    n = len(arrays['timestamps_s'])
    if not 0 < first < end < n:
        raise ValueError('补全需要前后有效姿态，不能外推入画或出画')
    ids = np.arange(52) if joints is None else np.asarray(joints)
    valid = arrays['rotation_valid'][first-1, ids] & arrays['rotation_valid'][end, ids]
    ids = ids[valid]
    t = (np.arange(end-first)+1)/(end-first+1)
    arrays['delta_world_quat'][first:end, ids] = slerp(
        arrays['delta_world_quat'][first-1, ids][None],
        arrays['delta_world_quat'][end, ids][None], t[:, None, None])
    arrays['rotation_valid'][first:end, ids] = True
    if root:
        if not (arrays['root_valid'][first-1] and arrays['root_valid'][end]):
            raise ValueError('补全两端缺少身体位置')
        # Cubic Hermite with bounded, one-sided velocities. Clamp tangents to
        # the endpoint displacement to prevent overshoot on stationary roots.
        p, r = arrays['root_position_m'][first-1], arrays['root_position_m'][end]
        steps = end-first+1
        v0 = (p-arrays['root_position_m'][max(0, first-4)])/min(3, first-1 or 1)
        v1 = (arrays['root_position_m'][min(n-1, end+3)]-r)/max(1, min(3, n-1-end))
        d = r-p
        tangents = []
        for v in (v0*steps, v1*steps):
            tangents.append(np.where(v*d > 0, np.sign(d)*np.minimum(np.abs(v), 3*np.abs(d)), 0))
        u = t[:, None]
        arrays['root_position_m'][first:end] = ((2*u**3-3*u**2+1)*p +
            (u**3-2*u**2+u)*tangents[0] + (-2*u**3+3*u**2)*r + (u**3-u**2)*tangents[1])
        arrays['root_valid'][first:end] = True
    _mark_estimated(arrays, first, end, ids)


def _append(left, right, gap):
    """Append same-person runs with an explicit translation-only placement estimate."""
    a, b = left, {k:v.copy() for k,v in right.items()}
    if not np.array_equal(a['reference_valid'], b['reference_valid']):
        raise ValueError('片段骨骼覆盖不一致，保留原动作')
    n, m = len(a['timestamps_s']), len(b['timestamps_s'])
    # Different runs can estimate different body proportions. Match the same
    # leg-length normalization used by Blender retargeting, so observed root
    # displacement/height retain their prior meaning on the target character.
    length_a,length_b=leg_length(a['reference_positions_m']),leg_length(b['reference_positions_m'])
    scale=length_a/length_b if min(length_a,length_b)>1.e-8 else 1.
    ref_a,ref_b=a['reference_positions_m'][0],b['reference_positions_m'][0]
    b['root_position_m'][b['root_valid']] = (b['root_position_m'][b['root_valid']]-ref_b)*scale+ref_a
    if 'joints_world_m' in b:
        b['joints_world_m'][:,b['reference_valid']] = (b['joints_world_m'][:,b['reference_valid']]-ref_b)*scale+ref_a
    b['foot_anchors_m'][b['foot_anchor_valid']] = (b['foot_anchors_m'][b['foot_anchor_valid']]-ref_b)*scale+ref_a
    offset = np.zeros(3)
    v0 = np.median(np.diff(a['root_position_m'][max(0,n-6):,:2],axis=0),axis=0) if n>1 else np.zeros(2)
    v1 = np.median(np.diff(b['root_position_m'][:min(m,6),:2],axis=0),axis=0) if m>1 else np.zeros(2)
    speeds=np.linalg.norm(v0),np.linalg.norm(v1)
    agreement=float(np.dot(v0,v1))/max(1.e-8,speeds[0]*speeds[1])
    # Per-run translation is not shared world reconstruction. Extrapolate only
    # slow, agreeing endpoint velocities; otherwise connect in place.
    stable=(max(speeds)<=.02 and agreement>.8 and max(speeds)<=2*max(1.e-8,min(speeds)))
    velocity = (v0+v1)*.5 if stable else np.zeros(2)
    offset[:2] = a['root_position_m'][-1,:2]+velocity*(gap+1)-b['root_position_m'][0,:2]
    b['root_position_m'][b['root_valid']] += offset
    if 'joints_world_m' in b:
        b['joints_world_m'][:,b['reference_valid']] += offset
    b['foot_anchors_m'][b['foot_anchor_valid']] += offset
    out = {}
    for key, value in a.items():
        if key.startswith('reference_'):
            out[key] = value.copy()
        elif key == 'timestamps_s':
            out[key] = np.arange(n+gap+m,dtype=np.float64)/30
        elif key in b:
            empty = np.zeros((gap,)+value.shape[1:],dtype=value.dtype)
            if key == 'delta_world_quat': empty[...,0] = 1
            if key == 'foot_contacts': empty[:] = -1
            out[key] = np.concatenate((value,empty,b[key]))
    # Rotation signs are equivalent orientations. Normalize the second run's
    # sign convention without ever mutating its source asset.
    for i in range(n+gap, len(out['timestamps_s'])):
        previous = n-1 if i==n+gap else i-1
        flip = np.sum(out['delta_world_quat'][i]*out['delta_world_quat'][previous],axis=-1)<0
        out['delta_world_quat'][i,flip] *= -1
    return out, dict(next_run_translation_m=offset.tolist(),next_run_proportion_scale=float(scale))


def kimodo_request(arrays, first, end, prompt, seed=42):
    """Sparse reliable context; crop to <=10s and use SOMA proportions for root height."""
    try:
        from . import text_authoring as author
    except ImportError:
        import text_authoring as author
    lo, hi = max(0,first-15), min(len(arrays['timestamps_s']),end+16)
    if hi-lo<30 or hi-lo>300:
        raise ValueError('AI 补全窗口须为 1–10 秒')
    frames = sorted(set([lo, max(lo,first-8),first-1,end,min(hi-1,end+7),hi-1]))
    constraints = []
    skeleton,offsets,rest,_=quat._load_skeleton();soma_height=offsets[0,1]
    _,points=quat._fk(rest[None],offsets[0][None],skeleton['parents'],offsets)
    ids=[skeleton['names'].index(name) for name in quat.SOMA_BODY]
    source_length=leg_length(arrays['reference_positions_m'])
    scale=leg_length(points[0,ids])/source_length if source_length>1.e-8 else 1.
    for frame in frames:
        if not arrays['rotation_valid'][frame,:22].all() or not arrays['root_valid'][frame]:
            raise ValueError('AI 补全缺少完整的前后姿态')
        root = arrays['root_position_m'][frame].astype(float).copy()
        root[:2] = (root[:2]-arrays['root_position_m'][lo,:2])*scale
        root[2] = (root[2]-arrays['reference_positions_m'][0,2])*scale+soma_height
        pose = author.pose_from_canonical(arrays['delta_world_quat'][frame,:22],root @ quat.SOURCE_TO_CANONICAL)
        constraints.append(dict(kind='FULL',time=(frame-lo)/30,pose=pose.tolist()))
        # FULL constrains joint positions, not axial twist. Endpoint hands/feet
        # also need the model's supported orientation conditions.
        if frame in (first-1,end):
            constraints.extend(dict(kind=kind,time=(frame-lo)/30,pose=pose.tolist())
                               for kind in ('LEFT_HAND','RIGHT_HAND','LEFT_FOOT','RIGHT_FOOT'))
    request = dict(seed=seed,authoring=dict(contract=author.CONTRACT,preserve_root=True,
        segments=[dict(prompt=prompt.strip(),duration=(hi-lo)/30)],constraints=constraints))
    author.plan(request)
    return request, lo, hi


def apply_candidate(arrays, first, end, candidate, lo):
    """Use candidate only inside the gap, correcting soft constraints at each seam."""
    q = arrays['delta_world_quat']
    c = candidate['delta_world_quat'][:,:22].astype(float)
    l, r = first-1-lo, end-lo
    errors = [quat._multiply(q[frame,:22],quat._inverse(c[index])) for frame,index in ((first-1,l),(end,r))]
    generated = c[l+1:r].copy()
    t = (np.arange(end-first)+1)/(end-first+1)
    correction = slerp(errors[0][None],errors[1][None],t[:,None,None])
    generated = quat._multiply(correction, generated)
    # Large pose mismatch means model conditioning failed: keep the gap open.
    degrees = [np.rad2deg(2*np.arccos(np.clip(np.abs(e[:,0]),0,1))) for e in errors]
    endpoint_error = float(np.max(degrees))
    if endpoint_error>100:
        raise ValueError(f'AI 端点姿态偏差过大（{endpoint_error:.0f}°），保留原动作')
    arrays['delta_world_quat'][first:end,:22] = generated
    arrays['rotation_valid'][first:end,:22] = True
    # Root path remains the conservative endpoint bridge, not model drift.
    _mark_estimated(arrays,first,end)
    # Consistent signs including the right endpoint; only representation changes.
    for index in range(first,len(q)):
        flip=np.sum(q[index]*q[index-1],axis=-1)<0
        q[index,flip]*=-1
    return dict(endpoint_error_deg=endpoint_error,root='bounded-hermite',constraints='soft-with-seam-correction')


def complete_summary(summary, manifest, output, *, mode='BRIDGE', prompt='', ai=None, cancel=lambda:None):
    """Write new per-person assets and a derived result. An AI rejection never bridges that gap."""
    if mode not in {'BRIDGE','AI'}: raise ValueError('补全模式无效')
    if mode=='AI' and (not prompt.strip() or ai is None): raise ValueError('AI 补全需要动作描述和已连接的文字模型')
    if summary.get('fps')!=30 or manifest.get('fps')!=30: raise ValueError('补全需要 30 FPS 动作')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    result=copy.deepcopy(summary);result['results']=[]
    report=[];tracks={p['id']:p for p in manifest['tracks']}
    cut_frames = manifest.get('cut_frames') or manifest.get('tracking', {}).get('camera_cuts', ())
    for ident in dict.fromkeys(r['person_id'] for r in summary['results']):
        if ident not in tracks:raise ValueError('动作与人物清单不一致')
        rows=sorted([r for r in summary['results'] if r['person_id']==ident],key=lambda r:r['first'])
        cluster=None
        def publish():
            if cluster is None:return
            first_row,meta,arrays,changes,sources=cluster
            if not changes:
                result['results'].append(first_row);return
            for i in range(1,len(arrays['timestamps_s'])):
                flip=np.sum(arrays['delta_world_quat'][i]*arrays['delta_world_quat'][i-1],axis=-1)<0
                arrays['delta_world_quat'][i,flip]*=-1
            meta=copy.deepcopy(meta);meta['reference_hash']=asset.reference_hash(arrays)
            meta['processing']['occlusion_completion']=dict(policy=POLICY,mode=mode,edits=changes,sources=sources,
                limits='Estimated hidden motion; per-run translation alignment, no shared camera/world recovery')
            target=output/f"person-{ident}-{first_row['first']}"
            asset.write_asset(target,meta,arrays)
            result['results'].append(dict(first_row,motion_asset=str(target),end=first_row['first']+len(arrays['timestamps_s']),
                motion_identity=POLICY+':'+str(target),review_data_path='',completion=True))
        for row in rows:
            cancel();meta,arrays=asset.read_asset(row['motion_asset'])
            if len(arrays['timestamps_s'])!=row['end']-row['first']:raise ValueError('动作帧数与片段范围不一致')
            # Existing samples, including imperfect occluded poses, are evidence.
            # This operation fills absent run intervals only; no pose cleanup.
            changes=[]
            if cluster is None:
                cluster=[row,meta,arrays,changes,[row['motion_asset']]];continue
            first_row,previous_meta,previous,edits,sources=cluster
            finish=first_row['first']+len(previous['timestamps_s']);gap=row['first']-finish
            if gap<0:raise ValueError('同一人物的动作片段重叠')
            if gap==0 and not edits:
                publish();cluster=[row,meta,arrays,changes,[row['motion_asset']]];continue
            # A multi-fragment identity confirmed by appearance can carry a
            # bounded five-second continuity estimate. This is not recovered
            # observation: interpolation retains zero confidence and no contacts.
            limit=IDENTITY_BRIDGE_FRAMES if mode=='BRIDGE' and len(tracks[ident].get('source_ids',[]))>1 else AI_FRAMES
            if any(finish<=cut<=row['first'] for cut in cut_frames):
                report.append(dict(person_id=ident,first=finish,end=row['first'],state='skipped',reason='shot-boundary'))
                publish();cluster=[row,meta,arrays,changes,[row['motion_asset']]];continue
            if gap>limit:
                report.append(dict(person_id=ident,first=finish,end=row['first'],state='skipped',reason='gap-too-long'))
                publish();cluster=[row,meta,arrays,changes,[row['motion_asset']]];continue
            if gap and any(run['first'] < row['first'] and run['end'] > finish for run in tracks[ident]['runs']):
                # A missing generated run is a failed visible segment, not occlusion.
                report.append(dict(person_id=ident,first=finish,end=row['first'],state='skipped',reason='missing-generation-result'))
                publish();cluster=[row,meta,arrays,changes,[row['motion_asset']]];continue
            merged,alignment=_append(previous,arrays,gap)
            begin=len(previous['timestamps_s'])
            detail={}
            if gap:
                interpolate(merged,begin,begin+gap)
                if mode=='AI' and gap>SHORT_FRAMES:
                    try:
                        candidate,lo=ai(merged,begin,begin+gap,ident)
                        detail=apply_candidate(merged,begin,begin+gap,candidate,lo)
                    except InterruptedError:raise
                    except (ValueError,RuntimeError,OSError) as exc:
                        report.append(dict(person_id=ident,first=finish,end=row['first'],state='rejected',reason=str(exc)))
                        publish();cluster=[row,meta,arrays,changes,[row['motion_asset']]];continue
            edit=dict(person_id=ident,first=finish,end=row['first'],method=('kimodo' if mode=='AI' and gap>SHORT_FRAMES else 'bounded-interpolation') if gap else 'placement-alignment',
                      **alignment,**detail)
            report.append(dict(edit,state='completed'))
            cluster=[first_row,previous_meta,merged,edits+[edit]+changes,sources+[row['motion_asset']]]
        publish()
    result['completion']=dict(policy=POLICY,mode=mode,report=report)
    return result
