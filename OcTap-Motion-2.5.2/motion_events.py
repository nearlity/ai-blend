"""Controller-local event evidence, independent of Blender and inference cadence."""
import json
import numpy as np

SCHEMA = 'octap-motion-events-1'


def _spans(active):
    return np.diff(np.r_[False, active, False].astype(np.int8)).nonzero()[0].reshape(-1, 2)


def _moving_pause(v, times, low, high):
    intervals = np.diff(times)
    if len(v) < 4 or (intervals <= 0).any():
        return []
    raw = np.linalg.norm(np.diff(v,axis=0),axis=1)/intervals
    speed = np.median(np.stack((np.r_[raw[0],raw[:-1]],raw,np.r_[raw[1:],raw[-1]])),axis=0)
    return [(a,b) for a,b in _spans(speed < low) if times[b]-times[a] >= .12 and
            (np.any(speed[max(0,a-5):a]>high) or np.any(speed[b:b+5]>high))]


def analyze(joints, names, times, *, contacts=None, indices=None, groups=()):
    """Detect holds in shoulder space, stance in world space, and turns at the root."""
    times = np.asarray(times,dtype=float)
    frames = np.arange(len(times)) if indices is None else np.asarray(indices)
    by_name = {name:joints[:,i] for i,name in enumerate(names) if i < joints.shape[1]}
    result = []
    def put(kind, target, a, b, source):
        if b < a or frames[b]-frames[a] != b-a:
            return
        result.append(dict(kind=kind,control=target,first=int(frames[a]),last=int(frames[b]),
                           start_s=round(float(times[a]),5),end_s=round(float(times[b]),5),source=source))
    if not len(times):return result
    for side_i,side in enumerate(('left','right')):
        hand,shoulder,foot = [side+'_'+n for n in ('hand','upper_arm','foot')]
        if hand in by_name and shoulder in by_name:
            for a,b in _moving_pause(by_name[hand]-by_name[shoulder],times,.095,.28):
                put('hold',hand,a,b,'relative_velocity')
        if foot in by_name:
            contact = None if contacts is None else np.asarray(contacts)[:,side_i*2:side_i*2+2]
            if contact is not None and (contact==1).any():
                for a,b in _spans((contact==1).any(1)):
                    if times[b-1]-times[a] >= .08:put('plant',foot,a,b-1,'contact_estimate')
            else:
                for a,b in _moving_pause(by_name[foot],times,.12,.35):
                    put('still',foot,a,b,'velocity_only')
    if 'hips' in by_name:
        for a,b in _moving_pause(by_name['hips'],times,.06,.24):
            put('pause','hips',a,b,'root_velocity')
    if 'left_thigh' in by_name and 'right_thigh' in by_name and len(times)>2:
        axis=by_name['left_thigh'][:,:2]-by_name['right_thigh'][:,:2]
        yaw=np.unwrap(np.arctan2(axis[:,1],axis[:,0]))
        for a,b in _spans(np.abs(np.diff(yaw))>np.diff(times)*.46):
            if abs(yaw[b]-yaw[a])>.42 and times[b]-times[a]>.08:
                put('turn','hips',a,b,'pelvis_axis')
    for start,stop in groups:
        active=np.flatnonzero((frames>=start)&(frames<stop))
        if len(active):
            for target in ('hips','left_hand','right_hand'):
                put('interaction',target,active[0],active[-1],'contact_group')
    return sorted(result,key=lambda item:(item['first'],item['control']))


def asset_events(metadata,arrays):
    if __package__:
        from .motion_asset import JOINTS
    else:
        from motion_asset import JOINTS
    entries=analyze(arrays['joints_world_m'],JOINTS,arrays['timestamps_s'],contacts=arrays['foot_contacts'])
    source=metadata['source'].get('sha256')
    provenance=metadata.get('producer',{}).get('inference_provenance') or {}
    video=provenance.get('input_sha256') if isinstance(provenance,dict) else None
    return dict(schema=SCHEMA,source_sha256=video or source,clock='asset_sample_zero',
                reconstruction_sha256=source,video_sha256=video,
                entries=entries[:4096],truncated=len(entries)>4096)


def attach(rig, data, shot, actor, indices, positions, names):
    spans=[span for g in shot.get('contact_groups',()) if str(actor['id']) in map(str,g['members'])
           for span in g.get('construction_ranges',())]
    rows=analyze(positions,names,indices/data['fps'],indices=indices,groups=spans)
    for item in rows:
        for key in ('first','last'):
            item[key]+=int(shot['first'])+1
    rig['octap_motion_events']=json.dumps(dict(schema=SCHEMA,clock='scene_frame',time_origin='shot',
        source_sha256=data.get('source_sha256'),actor=str(actor['id']),shot=shot['id'],
        entries=rows[:4096],truncated=len(rows)>4096),separators=(',',':'))


def pinned_events(rig):
    try:
        values = json.loads(rig.get('octap_motion_events','{}'))
    except (ValueError,TypeError):
        return {}
    pins={}
    if not isinstance(values,dict) or values.get('schema')!=SCHEMA or values.get('clock')!='scene_frame':
        return pins
    entries=values.get('entries',[])
    if not isinstance(entries,list):return {}
    for row in entries:
        if not isinstance(row,dict) or not isinstance(row.get('control'),str):continue
        if any(type(row.get(k)) is not int for k in ('first','last')):continue
        target = row['control']
        if target.endswith('_hand'):
            related = (target,target.replace('_hand','_forearm'),target.replace('_hand','_upper_arm'))
        elif target.endswith('_foot'):
            related = (target,target.replace('_foot','_shin'),target.replace('_foot','_thigh'))
        else:
            related=(target,'motion_root')
        for name in related:
            pins.setdefault(name,set()).update((int(row['first']),int(row['last'])))
    return pins
