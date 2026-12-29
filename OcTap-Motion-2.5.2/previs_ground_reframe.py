"""Resolve the common vertical gauge when a low camera reveals multiple standing subjects."""
from contextlib import ExitStack
import numpy as np


def _transition(points, visible, height, fps):
    count = len(points)
    if count < 2 * fps:
        return False
    feet = (points[:,15:17,2]>.5) & (points[:,15:17,1]>.3*height) & (points[:,15:17,1]<height)
    upper = (points[:,5:7,2]>.5) & (points[:,5:7,1]>0)
    hips = (points[:,11:13,2]>.55) & (points[:,11:13,1]>0)
    seen = feet.any(1) & visible
    cropped = seen & ~upper.any(1) & ~hips.any(1)
    body = seen & upper.any(1) & hips.any(1)
    n = min(round(.45*count),count//2)
    minimum = max(6, round(.45*fps))
    return bool(seen.sum()>=.25*count and (
        (cropped[:n].sum()>=minimum and body[-n:].sum()>=minimum) or
        (cropped[-n:].sum()>=minimum and body[:n].sum()>=minimum)))


def _clearance(gaps, present, fps):
    # Preserve lift-offs. Only use a positive common floor envelope at actual penetrations.
    radius = max(2, round(fps*.12))
    need = np.where(present & np.isfinite(gaps) & (gaps<-.0005), .001-gaps, 0.)
    if need.max()>.65:
        return
    kernel = .5+.5*np.cos(np.arange(-radius,radius+1)*np.pi/radius)
    spans = np.lib.stride_tricks.sliding_window_view(np.pad(need,radius),len(kernel))
    return np.max(spans*kernel,axis=1)


def _change(context, cast, data, blockout):
    from . import previs_finish_ground as g, previs_support_evidence as evidence
    from . import previs_finish_collision as collision
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    scene = context.scene
    camera, _, shot, _ = cast[0]
    if (not camera or camera.get('octap_walk_rate') or camera.parent or camera.constraints or camera.data.type!='PERSP'
            or not camera.animation_data or not camera.animation_data.action
            or camera.animation_data.drivers or camera.animation_data.nla_tracks):
        return
    candidates = []
    fps = float(data['fps'])
    roles = {str(r['actor']): r.get('role') for r in (shot.get('stage_roles') or {}).get('actors',())}
    for row in cast:
        cam, rig, _, actor = row
        if roles.get(str(actor['id']))=='background':
            continue
        if (cam!=camera or not evidence._independent(shot,actor,rig) or not rig.animation_data
                or not rig.animation_data.action or rig.animation_data.drivers or rig.animation_data.nla_tracks
                or rig.constraints or rig.get('octap_previs_actor_segments')):
            return
        source = g._source(shot,actor,data)
        if not _transition(source[0], np.ones(len(source[0]),bool), data['height'], fps):
            return
        sample = g._collect(context,*row,data,blockout,source=source)
        if (not sample or sample['constructed'].any() or sample['floor'].source!='evaluated_ground_mesh'
                or np.any(sample['external']) or not _transition(sample['source'][0],sample['present'],data['height'],fps)):
            return
        motion=sample['camera'][sample['present']]
        if not len(motion) or np.ptp(motion,axis=0).max()>.08:
            return
        shift = _clearance(sample['gaps'],sample['present'],fps)
        if shift is None:
            return
        candidates.append((row,sample,shift))
    if len(candidates)<2 or len(candidates)>4:
        return
    frames=candidates[0][1]['frames']
    if not all(np.array_equal(s['frames'],frames) for _,s,_ in candidates):
        return
    moved = np.max([shift for _,_,shift in candidates],axis=0)
    if np.sum(moved>.002)<max(5,.25*fps):
        return
    affected = {str(shot['id']):set(map(int,frames[moved>0]))}
    baseline = collision.scan(context,cast,data,frames_by_shot=affected)
    prior=collision._contacts_at(baseline,affected)
    before_missing=collision._missing_at(baseline,affected)
    for attempt in range(2):
        with ExitStack() as stack:
            trials=[]
            for (_,rig,_,_),s,shift in candidates:
                trial=stack.enter_context(g._GroundActionTrials(scene,rig,()))
                temp=trial.copy(trial.original)
                trial.bind(temp)
                evidence._offset(scene,rig,frames,shift)
                trials.append((trial,temp))
            current=collision.scan(context,cast,data,frames_by_shot=affected)
            contact=collision._contacts_at(current,affected)
            problem={k[2] for k,d in contact.items() if k not in prior or d>prior[k]+.001}
            if collision._missing_at(current,affected)-before_missing:
                return
            if problem:
                if attempt:
                    return
                # When in contact retain the pair's relative elevation.
                locked=np.isin(frames,list(problem))
                for start,stop in evidence._runs(moved>0):
                    if locked[start:stop].any():
                        for _,_,shift in candidates:
                            shift[start:stop]=moved[start:stop]
                continue
            # Derive one constant vertical camera correction from confident, visible
            # source samples. Never transfer per-frame foot noise into camera motion.
            offsets=[]
            for row,s,shift in candidates:
                for i in np.where(s['visible_ankles'].any(1))[0][::3]:
                    scene.frame_set(int(frames[i]))
                    for idx,joint in ((6,15),(9,16),(2,5),(3,6)):
                        x,y,c=s['source'][0][i,joint,:3]
                        if c<.65 or not 0<y<data['height']:
                            continue
                        base=Vector(s['joints'][i,idx])
                        base.z+=float(shift[i])
                        p=world_to_camera_view(scene,camera,base)
                        base.z-=.1
                        delta=world_to_camera_view(scene,camera,base).y-p.y
                        if p.z>0 and delta<-.005:
                            offsets.append(.1*(1-y/data['height']-p.y)/delta)
            if len(offsets)<fps:
                return
            height = float(np.clip(np.median(offsets),0.,.15))
            if height>.002:
                trial=stack.enter_context(g._GroundActionTrials(scene,camera,()))
                temp=trial.copy(trial.original)
                trial.bind(temp)
                evidence._offset(scene,camera,frames,np.full(len(frames),height))
                trials.append((trial,temp))
            assessment=[]
            for row,s,shift in candidates:
                check=g._collect(context,*row,data,blockout,source=s['source'],floor=s['floor'],external=s['external'])
                if not check or np.nanmin(check['gaps'])<-.001:
                    return
                mask=np.isfinite(check['errors']) & np.isfinite(s['errors'])
                delta=check['errors'][mask]-s['errors'][mask]
                if (not len(delta) or np.median(delta)>.025*data['height']
                        or np.percentile(delta,95)>.10*data['height']):
                    return
                assessment.append(dict(actor=str(row[3]['id']),shifted=int(np.sum(shift>0)),
                                       median_change_px=float(np.median(delta))))
            for trial,temp in trials:
                trial.commit(temp)
            return dict(shot=str(shot['id']),grounded=assessment,camera_offset=height)


def finish(context,cast,data,blockout):
    groups={}
    for entry in cast:
        groups.setdefault(str(entry[2]['id']),[]).append(entry)
    return [result for group in groups.values() if 2<=len(group)<=6
            if not any(x[0]==group[0][0] and x[2]['id']!=group[0][2]['id'] for x in cast)
            if (result:=_change(context,group,data,blockout))]
