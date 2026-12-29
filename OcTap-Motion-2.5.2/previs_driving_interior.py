"""Recognize a cropped driving interior from the enclosing vehicle and two independent human tracks."""
import json
from pathlib import Path

import numpy as np

from . import previs_source_joints


def _enclosure(shot, size):
    wh=np.asarray(size,dtype=float)
    if wh.shape!=(2,) or not np.isfinite(wh).all() or min(wh)<=0:return None
    tracks=shot.get('vehicle_observations')
    if not isinstance(tracks,(tuple,list)):return None
    for track in tracks:
        if not isinstance(track,dict) or track.get('id') is None:continue
        views=track.get('views')
        if not isinstance(views,(tuple,list)):continue
        valid=[]
        for view in views:
            try:
                box=np.asarray(view['box'],dtype=float)
            except (TypeError,KeyError,ValueError):continue
            if box.shape==(4,) and np.isfinite(box).all() and np.all(box[2:]>box[:2]):
                valid.append(box)
        if len(valid)<5:continue
        boxes=np.asarray(valid)/np.tile(wh,2)
        area=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
        edges=np.column_stack((boxes[:,:2]<.045,boxes[:,2:]>.955)).sum(1)
        if np.median(area)>.88 and np.mean(edges>=3)>.60:
            return str(track['id'])
    return None


def prepare(shot, data, layout):
    track_id=_enclosure(shot,(data['width'],data['height']))
    if track_id is None or len(shot['actors'])<2 or not shot.get('camera'):
        return None
    width,height=data['width'],data['height']
    measured={}
    for actor in shot['actors']:
        p=previs_source_joints.observations(shot,actor,(width,height),data['fps'])
        measured[str(actor['id'])]=p
    driver=None
    for aid,p in measured.items():
        for side in (0,1):
            shoulder,wrist=p[:,5+side],p[:,9+side]
            ok=(shoulder[:,2]>.5)&(wrist[:,2]>.5)
            if ok.mean()<.50:continue
            dx=np.median(wrist[ok,0]-shoulder[ok,0])/width
            lower=np.median(wrist[ok,1])/height
            if abs(dx)>.25 and lower>.61 and np.median(wrist[ok,1]-shoulder[ok,1])>.12*height:
                if driver is None or abs(dx)>driver[0]:
                    driver=(abs(dx),aid,side,float(np.sign(dx)))
    if driver is None:return None
    _,aid,side,sign=driver
    others=[]
    for pid,p in measured.items():
        if pid==aid:continue
        shoulder=p[:,5:7];nose=p[:,0]
        good=(shoulder[:,:,2].min(1)>.5)&(nose[:,2]>.5)
        if good.mean()<.30:continue
        if np.median(shoulder[good,:,1].mean(1)-nose[good,1])<.08*height:continue
        others.append(pid)
    if len(others)!=1:return None
    if layout and layout.get('space') not in ('vehicle','unknown',None):
        return None
    path=Path(shot['camera']).parent.parent/'people.json'
    try:
        manifest=json.loads(path.read_text(encoding='utf8'))
        tracks={str(t['id']):t for t in manifest['tracks']}
    except (OSError,ValueError,KeyError,TypeError):
        return None
    def rectangles(actor):
        origins=actor.get('source_person_ids',())
        if len(origins)!=1:return {}
        out={}
        runs=tracks.get(str(origins[0]),{}).get('runs')
        if not isinstance(runs,list):return out
        for row in runs:
            if not isinstance(row,dict) or type(row.get('first')) is not int:continue
            boxes,visible=row.get('boxes'),row.get('observed')
            if not isinstance(boxes,list) or not isinstance(visible,list) or len(visible)!=len(boxes):continue
            for i,(box,seen) in enumerate(zip(boxes,visible)):
                if seen is not True:continue
                try:b=np.asarray(box,dtype=float)
                except (ValueError,TypeError):continue
                if b.shape==(4,) and np.isfinite(b).all() and np.all(b[2:]>b[:2]):
                    out[row['first']+i]=b
        return out
    active=next(a for a in shot['actors'] if str(a['id'])==aid)
    driver_boxes=rectangles(active)
    removed=[]
    for a in shot['actors']:
        id_=str(a['id'])
        if id_ in (aid,others[0]):continue
        poses=measured[id_]
        if (poses[:,:5,2].max(1)>.5).any():continue
        small=rectangles(a)
        if not small or len(small)>.4*(shot['end']-shot['first']):continue
        from .people_wrist_fragments import has_independent_body
        if any(has_independent_body(tracks.get(str(i), {}), manifest)
               for i in a.get('source_person_ids', ())):
            continue
        overlaps=[]
        for f,b in small.items():
            if f not in driver_boxes:continue
            c=driver_boxes[f]
            inter=np.maximum(np.minimum(c[2:],b[2:])-np.maximum(c[:2],b[:2]),0)
            lower=(b[1]-c[1])/max(c[3]-c[1],1)
            overlaps.append(lower>.48 and np.prod(inter)>.88*np.prod(b[2:]-b[:2]))
        if len(overlaps)>=.9*len(small) and np.mean(overlaps)>.9:removed.append(id_)
    state=dict(vehicle=track_id,driver=aid,outside=others[0],side=side,sign=sign,removed=removed)
    from .previs_driving_cabin import window_lines
    from .previs_cabin_wall import eligible
    if eligible(shot, layout):
        state['window']=window_lines(data['source'],shot,sign,wall_probe=(measured[others[0]], width))
    else:
        state['window']=window_lines(data['source'],shot,sign)
    if not state['window']:
        semantic=(data.get('scene_continuity') or {}).get('performance_candidates') or {}
        witnesses=[subject for entry in semantic.get('shots',()) if str(entry.get('shot'))==str(shot['id'])
                   for subject in entry.get('subjects',())]
        controls=any(subject.get('posture')=='seated' and any(
            phrase in str(action).lower() for action in subject.get('actions',())
            for phrase in ('driving','steering wheel')) for subject in witnesses)
        if not controls or not layout or layout.get('space')!='vehicle':return None
    fragment = None
    if not removed and len(shot['actors']) == 2 and len(active.get('source_person_ids', ())) == 1:
        owner = str(active['source_person_ids'][0])
        auxiliary = tracks.get(owner, {}).get('nested_wrist_observations')
        if isinstance(auxiliary, dict) and str(auxiliary.get('owner')) == owner:
            raw = auxiliary.get('track')
            if isinstance(raw, dict) and raw.get('id') and str(raw['id']) not in tracks:
                fragment = str(raw['id'])
    # Limit the second read to a proved cabin, one discarded crop and one unambiguous driver.
    if (state['window'] and (len(removed)==1 or fragment) and len(active.get('source_person_ids',()))==1
            and active.get('raw') and not active.get('raw_segments') and not active.get('continuity_segments')
            and not shot.get('verified_hands')):
        crop = None if fragment else next(a for a in shot['actors'] if str(a['id']) == removed[0])
        ids = [fragment] if fragment else list(map(str, crop.get('source_person_ids', ())))
        if (len(ids)==1 and not (crop or {}).get('inferred_partner_range') and not (crop or {}).get('continuity_segments')
                and not any(ids[0] in map(str,a.get('source_person_ids',())) for a in shot['actors'] if a is not crop)):
            reread=previs_source_joints.observations(shot,active,(width,height),data['fps'],wrist_fragment=ids[0])
            hands=measured[aid][:,9:11]
            recover=(hands[:,:,2]<=.5)&(reread[:,9:11,2]>.5)
            hands[recover]=reread[:,9:11][recover]
            if recover.any():
                state['nested_wrist_source']=ids[0]
    if removed:shot['actors']=[a for a in shot['actors'] if str(a['id']) not in removed]
    shot['driving_interior']=state.copy()
    return dict(state,points=measured)


def _face_offset(points, projected_x, size):
    """Find a persistent horizontal framing error from observed eyes and ears."""
    face = points[:, 1:5]
    xy = face[:, :, :2]
    visible = ((face[:, :, 2] > .55) & np.isfinite(face).all(2)
               & (xy >= 0).all(2) & (xy < np.asarray(size)).all(2))
    left = np.where(visible, xy[:, :, 0], np.inf).min(1)
    right = np.where(visible, xy[:, :, 0], -np.inf).max(1)
    good = (visible[:, :2].all(1) & visible[:, 2:].any(1) & np.isfinite(projected_x)
            & (right-left >= 3) & (right-left < .4*size[0]))
    count = int(good.sum())
    if count < max(6, .3*len(points)):
        return 0., count
    residual = (left[good]+right[good])*.5 - projected_x[good]
    offset = float(np.median(residual))
    if (abs(offset) < 1. or abs(offset) > np.median(right[good]-left[good])
            or np.mean(np.sign(residual) == np.sign(offset)) < .8):
        return 0., count
    return offset, count


def fit(rig, state, actor, shot, indices, rotations, roots, cameras, ks, size, fps):
    from .previs_deck_contact import _positions
    from . import previs_supported_profile as profile,previs_seated_contact
    aid=str(actor['id'])
    if aid not in (state['driver'],state['outside']):return rotations,roots
    p=state['points'][aid][indices]
    if aid==state['driver']:
        result,moved=profile.fit(rig,shot,actor,indices,p,rotations,roots,cameras,ks,size,fps,
                                  measured_profile=(state['side'],state['sign']))
        rest,verts,groups=previs_seated_contact._body(rig)
        forward=state['sign']*np.median(cameras[:,:3,0],axis=0);forward[2]=0
        length=np.linalg.norm(forward)
        if length<.45:return rotations,roots
        forward/=length
        chair=np.median(moved,axis=0)
        shell=verts[groups==0]-rest[0]
        chair[2]=np.median(moved[:,2]+np.einsum('tij,vj->tvi',result[:,0],shell)[:,:,2].min(1))
        hinge=chair-.22*forward
        seat=previs_seated_contact.fit(result,moved,rest,verts,groups,hinge,forward,.56,.44,chair[2]-.42,fps,cameras,fixed_support=True)
        if seat is not None:result,moved=seat
        positions=_positions(result,moved,rest)
        from .base_bodies import NAMES,MODEL_TO_BODY
        from .previs_driving_cabin import hand_surfaces
        state.update(chair=chair,forward=forward,wrists=positions[:,[20,21]],cameras=cameras,ks=ks,
                     grip_shells=hand_surfaces(rig,state['side'],positions,result,rest,NAMES,MODEL_TO_BODY))

        rig['octap_driving_interior_role']='driver'
        return result,moved
    from .previs_closeup_arms import _project
    rest,verts,groups=previs_seated_contact._body(rig)
    pos=_positions(rotations,roots,rest)
    mid=(pos[:,16]+pos[:,17])*.5
    uv=_project(mid[:,None],cameras,ks)[:,0]
    observed=np.zeros((len(p),3))
    observed[:,:2]=p[:,5:7,:2].mean(1);observed[:,2]=p[:,5:7,2].min(1)
    shoulder=profile._track(observed,uv,fps)
    good=(observed[:,2]>.50)&(p[:,0,2]>.50)
    if not good.any():return rotations,roots
    face_span=np.median((shoulder[good,1]-p[good,0,1])/ks[good,1,1])
    if face_span<=0:return rotations,roots
    # Anatomical face lies above the head joint; both shoulders are visible in this upright profile.
    metric=rest[15,1]+.09-(rest[16,1]+rest[17,1])*.5
    depth=np.clip(metric/face_span,.8,12.)
    xy=(shoulder-ks[:,:2,2])/np.stack((ks[:,0,0],ks[:,1,1]),axis=1)
    ray=cameras[:,:3,0]*xy[:,:1]-cameras[:,:3,1]*xy[:,1:]-cameras[:,:3,2]
    target=cameras[:,:3,3]+depth*ray
    rig['octap_driving_interior_role']='outside'
    state['outside_depth']=float(depth)
    shift=target-mid
    shell=verts[groups==15]
    if len(shell):
        head_center=.5*(shell.max(0)+shell.min(0))
        head=pos[:,15]+shift+rotations[:,15]@(head_center-rest[15])
        head_depth=np.sum((cameras[:,:3,3]-head)*cameras[:,:3,2],axis=1)
        if (head_depth>.1).all() and (ks[:,0,0]>0).all():
            pixels=_project(head[:,None],cameras,ks)[:,0,0]
            offset,count=_face_offset(p,pixels,size)
            if offset:
                shift=shift+cameras[:,:3,0]*(offset*head_depth/ks[:,0,0])[:,None]
                rig['octap_window_face_offset_px']=offset
                rig['octap_window_face_observations']=count
    return rotations,roots+shift
