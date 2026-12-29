"""Join identity-validated source runs without stretching the first raw cache."""
import numpy as np


def _blend_handoff(first, second, indices, roots, rotations):
    from scipy.spatial.transform import Rotation

    shared, a, b = np.intersect1d(first['indices'], second['indices'], return_indices=True)
    if len(shared) < 2:
        return
    target = np.searchsorted(indices, shared)
    weight = (shared - shared[0]) / float(shared[-1] - shared[0])
    weight = weight * weight * (3. - 2. * weight)
    roots[target] = first['roots'][a] * (1. - weight[:, None]) + second['roots'][b] * weight[:, None]
    shape = first['rotations'][a].shape
    old = Rotation.from_matrix(first['rotations'][a].reshape(-1, 3, 3))
    new = Rotation.from_matrix(second['rotations'][b].reshape(-1, 3, 3))
    delta = (old.inv() * new).as_rotvec().reshape(len(shared), -1, 3)
    step = Rotation.from_rotvec((delta * weight[:, None, None]).reshape(-1, 3))
    rotations[target] = (old * step).as_matrix().reshape(shape)


def combine(prepared, summary, fps):
    try:from . import previs_geometry as geo
    except ImportError:import previs_geometry as geo
    output=[];used=set()
    for complete in summary.get('results',[]):
        if not complete.get('completion'):continue
        parts=[(i,p) for i,p in enumerate(prepared) if i not in used and p['person_id']==complete['person_id'] and p['indices'][0]/fps>=complete['first']/30-.05 and p['indices'][-1]/fps<complete['end']/30+.05]
        parts.sort(key=lambda x:x[1]['indices'][0])
        if len(parts)<2:continue
        # Completion is authorized by the existing identity/occlusion pipeline;
        # never bridge arbitrary tracks or intervals longer than that policy.
        if any(b[1]['indices'][0]-a[1]['indices'][-1]>5*fps+1 for a,b in zip(parts,parts[1:])):continue
        ix=np.concatenate([p['indices'] for _,p in parts]);order=np.argsort(ix,kind='stable');ix=ix[order]
        unique=np.r_[True,np.diff(ix)>0];ix=ix[unique];order=order[unique]
        roots=np.concatenate([p['roots'] for _,p in parts])[order];rots=np.concatenate([p['rotations'] for _,p in parts])[order]
        target=np.arange(ix[0],ix[-1]+1);merged=dict(parts[0][1])
        report=dict(merged['report'])
        report['median_error_px']=[v for _,p in parts for v in p['report']['median_error_px']]
        report['visible_joints']=[v for _,p in parts for v in p['report']['visible_joints']]+[0]*(len(target)-len(ix))
        report['gap_frames']=int(len(target)-len(ix));report['source_runs']=len(parts)
        merged.update(indices=target,roots=geo.sample_vectors(ix,roots,target),rotations=geo.sample_rotations(ix,rots,target),report=report,
                      raw_segments=[dict(path=p['raw_path'],sha256=p['raw_hash']) for _,p in parts])
        output.append(merged);used.update(i for i,_ in parts)
    return output+[p for i,p in enumerate(prepared) if i not in used]


def combine_identities(rows,fps):
    """Merge only globally associated, nearby fragments; retain source records."""
    try:from . import previs_geometry as geo
    except ImportError:import previs_geometry as geo
    groups={}
    for row in rows:groups.setdefault(row['identity'],[]).append(row)
    output=[]
    for parts in groups.values():
        parts.sort(key=lambda p:p['indices'][0]);chains=[]
        for part in parts:
            if not chains:chains.append([part]);continue
            last=chains[-1][-1];gap=part['indices'][0]-last['indices'][-1]
            handoff=last.get('handoff_to')==part['person_id'] and gap<=0
            if handoff or (gap<=fps*.5 and np.linalg.norm(part['roots'][0]-last['roots'][-1])<2.):chains[-1].append(part)
            else:chains.append([part])
        for chain in chains:
            if len(chain)==1:output.extend(chain);continue
            ix=np.concatenate([p['indices'] for p in chain]);order=np.argsort(ix,kind='stable');sorted_ix=ix[order];unique=np.r_[True,np.diff(sorted_ix)>0];order=order[unique];ix=ix[order]
            roots=np.concatenate([p['roots'] for p in chain])[order];R=np.concatenate([p['rotations'] for p in chain])[order];target=np.arange(ix[0],ix[-1]+1)
            handoffs=[]
            for first,second in zip(chain,chain[1:]):
                if first.get('handoff_to')==second['person_id']:
                    _blend_handoff(first,second,ix,roots,R)
                    handoffs.append(dict(previous=first['person_id'],following=second['person_id'],
                        switch_frame=int((second['indices'][0]+first['indices'][-1]+1)//2)))
            row=dict(chain[0]);report=dict(row['report']);report['source_runs']=len(chain);report['gap_frames']=len(target)-len(ix)
            if handoffs:row['track_handoffs']=handoffs
            sources={}
            for part in chain:
                for source in part.get('raw_segments') or [dict(path=part['raw_path'],sha256=part['raw_hash'])]:
                    sources.setdefault(source['path'],source)
            row.update(indices=target,roots=geo.sample_vectors(ix,roots,target),rotations=geo.sample_rotations(ix,R,target),report=report,
                       raw_segments=list(sources.values()))
            output.append(row)
    return output


def playback_groups(shot_id, segments, cast_evidence, fps):
    """Group disjoint playback segments backed by the same measured identity."""
    nodes = cast_evidence.get('nodes', [])
    identities = {}
    for identity, group in enumerate(cast_evidence.get('groups', []), 1):
        for index in group:
            if 0 <= index < len(nodes) and str(nodes[index]['shot']) == str(shot_id):
                identities[str(nodes[index]['track'])] = str(identity)
    grouped = {}
    for segment, actor, first, last, start_root, end_root in segments:
        identity = str(actor['id'])
        origins = actor.get('source_person_ids', [])
        if not origins or any(identities.get(str(track)) != identity for track in origins):
            continue
        appearance = (identity, actor['kind'], str(actor.get('color_id',identity)), actor.get('display_color_id'))
        grouped.setdefault(appearance, []).append((segment,first,last,start_root,end_root))
    result = []
    for items in grouped.values():
        items.sort(key=lambda row: (row[1],row[0]))
        if any(right[1] <= left[2] for left,right in zip(items,items[1:])):
            continue
        chain = []
        for segment, first, last, start_root, end_root in items:
            if chain:
                elapsed = (first-chain[-1][2])/fps
                distance = np.linalg.norm(np.asarray(start_root)-chain[-1][4])
                if not np.isfinite(distance) or distance > 3.*elapsed:
                    if len(chain) > 1:
                        result.append([row[0] for row in chain])
                    chain = []
            chain.append((segment,first,last,start_root,np.asarray(end_root)))
        if len(chain) > 1:
            result.append([row[0] for row in chain])
    return result
