"""Reject a static spectator accidentally attached to a bent entrant's track."""
import numpy as np


def _identity_change(row,source,origin,fps,height):
    if (row.get('role')!='supporting' or row.get('support')!='deck' or
            row.get('bridge') or row.get('exit') or row.get('persistence') or
            row.get('covered_by') is not None or not row.get('keys')):
        return None
    first,last=row['first']-origin,row['last']-origin
    if first<=0 or first>1.1*fps or last-first<fps:
        return None
    xy=source['screen'][:,:2]
    inlier=source['valid']
    d=float(row['keys'][0][3])
    if not .026*height<d<.13*height:
        return None
    jumps=np.flatnonzero(np.linalg.norm(np.diff(xy[first:last+1],axis=0),axis=1)>max(3.5*d,.22*height))
    if len(jumps)!=1:
        return None
    jump=int(jumps[0]+first+1)
    if (jump-first<max(5,.22*fps) or jump>1.7*fps or last-jump<.75*fps or
            np.ptp(xy[first:jump],axis=0).max()>1.18*d):
        return None
    hits=row['evidence'].get('face_frames',())
    if sum(t<origin+jump for t in hits)<2:
        return None
    # Check that the new torso is leaning over its support, that the new body
    # is larger, and that it subsequently rises in the SAME track.
    n=max(4,round(.28*fps))
    joints=source['joints']
    shoulders=joints[jump:jump+n,5:7,:2].mean(1)
    hips=joints[jump:jump+n,11:13,:2].mean(1)
    delta=hips-shoulders
    reliable=(joints[jump:jump+n,[5,6,11,12],2].min(1)>.32)
    if (not np.all(inlier[jump-1:jump+n]) or reliable.sum()<.64*n or
            abs(np.median(delta[:,0]))<max(1.9*d,1.30*abs(np.median(delta[:,1]))) or
            np.median(source['width'][jump:jump+n])<1.37*np.median(source['width'][first:jump])):
        return None
    anchor=jump+max(2,round(.12*fps))
    rising=np.flatnonzero(xy[anchor:last+1,1]<xy[anchor,1]-.24*height)
    if not len(rising) or rising[0]<.26*fps:
        return None
    return jump,anchor,anchor+int(rising[0])


def _follow(row,source,origin,change,images,scale,tracker,cv2):
    jump,anchor,rise=change
    xy=source['screen'][:,:2]
    # Confirm both people coexist. Without that independent witness a fast
    # movement by one performer must never be interpreted as a track swap.
    d=row['keys'][0][3]
    witness=tracker(images,list(range(jump-1,jump+6)),xy[jump-1]*scale,d*scale,cv2)
    if len(witness)<4 or np.linalg.norm(witness[3][1]/scale-xy[jump-1])>.5*d:
        return None
    diameter=float(np.median(source['curve'][anchor:anchor+3,2]))
    tracks=[]
    for ratio in (.72,.98):
        p=xy[jump+1]*scale
        points={jump+1:p/scale}
        for f in range(jump+1,0,-1):
            step=tracker(images,[f,f-1],p,diameter*ratio*scale,cv2)
            if not step or step[0][2]<.79:
                break
            p=step[0][1]
            points[f-1]=p/scale
        tracks.append(points)
    early=min(tracks[0])
    overlap=max(early,min(tracks[1]))
    if overlap>=row['first']-origin or jump-overlap<10:
        return None
    disagreement=[np.linalg.norm(tracks[0][i]-tracks[1][i]) for i in range(overlap,jump+1)]
    if max(disagreement)>.28*diameter:
        return None
    return tracks[0],_record(jump,anchor,rise,early,origin,diameter)


def _record(jump,anchor,rise,early,origin,diameter):
    return dict(switch=origin+jump,anchor=origin+anchor,recovered=origin+early,
                rise=origin+rise,diameter=round(diameter,3))


def _compose(shot,row,source,tracks,record,fps,width):
    origin=shot['first']+1
    early=record['recovered']-origin
    diameter=record['diameter']
    if early>.48*fps:
        return
    # Only extrapolate the unobserved head to an immediately adjacent larger
    # body at the same shot boundary. A free-standing entry is left alone.
    path=np.array([tracks[i] for i in sorted(tracks)])
    if early:
        vel=np.median(np.diff(path[:4],axis=0),axis=0)
        predicted=path[0]-vel*early
        targets=[]
        for other in shot['stage_roles']['actors']:
            if (other.get('role')!='principal' or other['first']!=origin or not other.get('keys')):
                continue
            _,x,y,size,_=other['keys'][0]
            mid=np.array([x,y+size])
            if size>diameter and np.linalg.norm(predicted-mid)<1.65*size:
                targets.append((x,y,size))
        if len(targets)!=1:
            return
        x,y,size=targets[0]
        side=np.sign(path[0,0]-x)
        start=np.array([x+side*max(.98*size,abs(predicted[0]-x)),predicted[1]])
        path=np.vstack((np.linspace(start,path[0],early+1)[:-1],path))
    if np.min(path[:,0])<diameter or np.max(path[:,0])>width-diameter:
        return
    # Preserve all trusted evidence after the recovery anchor.
    anchor=record['anchor']
    tail=[k for k in row['keys'] if k[0]>=anchor]
    if not tail:
        return
    if tail[0][0]!=anchor:
        curve=source['curve'][anchor-origin]
        tail.insert(0,[anchor,*np.round(curve,3).tolist()])
    stride=max(1,round(fps/8))
    keys=[[origin+i,*np.round(path[i],3).tolist(),diameter,tail[0][4]]
          for i in range(0,len(path),stride) if origin+i<anchor]
    record.update(previous_first=row['first'],reason='two_simultaneous_faces_at_pose_discontinuity')
    row['keys']=keys+tail
    row['first']=origin
    row['entry_recovery']=record
    ev=row['evidence']
    ev['rejected_face_frames']=[f for f in ev['face_frames'] if f<record['switch']]
    ev['face_frames']=[f for f in ev['face_frames'] if f>=record['switch']]


def recover(shot,members,folder,width,height,fps,cancel):
    stage=shot.get('stage_roles') or {}
    if stage.get('view')!='overhead' or stage.get('kind')!='ring' or stage.get('status')!='ok':
        return
    origins=shot['first']+1
    sources={m['segment']:m for m in members}
    for row in stage['actors']:
        source=sources.get(row['segment'])
        if (not source or not source.get('actor_data') or
                shot['actors'][row['segment']].get('presence')):
            continue
        change=_identity_change(row,source,origins,fps,height)
        if not change:
            continue
        if sum(r.get('actor')==row['actor'] for r in stage['actors'])!=1:
            continue
        try:
            import cv2
        except ImportError:
            return
        try:
            try:
                from .previs_stage_persistence import _frames,_track
            except ImportError:
                from previs_stage_persistence import _frames,_track
            needed=set(range(change[0]+6))
            images,scale=_frames(folder,needed,width,cancel,cv2)
            if not needed.issubset(images):
                continue
            result=_follow(row,source,origins,change,images,scale,_track,cv2)
            if result:
                _compose(shot,row,source,*result,fps,width)
        except (OSError,cv2.error):
            continue


def restore(scene,rig,row,curves,visible):
    """Reuse this rig's measured low and rising poses, never a pose from the spectator."""
    info=row.get('entry_recovery')
    if not info:
        return
    start,anchor,rise=row['first'],info['anchor'],info['rise']
    from mathutils import Quaternion
    keys=[k for k in row['keys'] if k[0]<=anchor]
    high=next((k[2] for k in row['keys'] if k[0]>=rise),None)
    if high is None or len(keys)<3 or anchor!=keys[-1][0]:
        return
    groups={}
    for curve in curves(rig):
        if curve.data_path in ('pose.bones["hips"].location','pose.bones["motion_root"].location'):
            value=curve.evaluate(anchor)
            for k in list(curve.keyframe_points)[::-1]:
                if start-.01<=k.co.x<=anchor+.01:
                    curve.keyframe_points.remove(k,fast=True)
            for f in (start,anchor):
                point=curve.keyframe_points.insert(float(f),value,options={'FAST'})
                point.interpolation='LINEAR'
            curve.update()
        if curve.data_path.startswith('pose.bones[') and curve.data_path.endswith('.rotation_quaternion'):
            groups.setdefault(curve.data_path,{})[curve.array_index]=curve
    visible(rig,start,row['last'])
    lower=keys[-1][2]
    for path,parts in groups.items():
        if set(parts)!=set(range(4)):
            continue
        low=Quaternion([parts[i].evaluate(anchor) for i in range(4)]).normalized()
        upper=Quaternion([parts[i].evaluate(rise) for i in range(4)]).normalized()
        upper.make_compatible(low)
        for curve in parts.values():
            for k in list(curve.keyframe_points)[::-1]:
                if start-.01<=k.co.x<=anchor+.01:
                    curve.keyframe_points.remove(k,fast=True)
        for f,x,y,size,yaw in keys:
            t=float(np.clip((lower-y)/max(1.,lower-high),0.,1.))
            q=low.slerp(upper,t)
            for i,curve in parts.items():
                point=curve.keyframe_points.insert(float(f),q[i],options={'FAST'})
                point.interpolation='LINEAR'
        for c in parts.values():
            c.update()
