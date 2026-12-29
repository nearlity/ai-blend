"""Detect a late tracker crop which alternates between two independently seen faces."""
import numpy as np


def _face_distance(first, second, width, height):
    def reliable(p):
        return ((p[...,2]>.45)&(p[...,0]>1)&(p[...,0]<width-1)&
                (p[...,1]>1)&(p[...,1]<height-1))
    valid=reliable(first)&reliable(second)
    distances=np.linalg.norm(first[...,:2]-second[...,:2],axis=-1)
    # The median of at least three corresponding visible landmarks.
    ordered=np.sort(np.where(valid,distances,np.inf),axis=1)
    counts=valid.sum(axis=1)
    rows=np.arange(len(first))
    return np.where(counts>=3,(ordered[rows,(np.maximum(counts,1)-1)//2]+ordered[rows,counts//2])*.5,np.inf)


def find_handoff(rows, tracks, identities, keypoints, width, height):
    """Return only the verified suffix of a shared crop that outlives one subject."""
    if len(rows)!=3 or len(tracks)!=3 or len(set(identities.values()))!=3:
        return None
    if any(len(t.get('runs',[]))!=1 or t.get('role_type')=='anthropomorphic' for t in tracks.values()):
        return None
    ordered=sorted(rows,key=lambda row:row['first'])
    new=ordered[-1]
    ending,other=sorted(ordered[:2],key=lambda row:row['end'])
    begin,end=new['first'],ending['end']
    length=end-begin
    if (not 12<=length<=60 or not 3<=new['end']-end<=12 or other['end']<new['end']
            or begin-max(ending['first'],other['first'])<length*2):
        return None
    def samples(row,first,last):
        run=tracks[row['person_id']]['runs'][0]
        if run['first']>first or run['end']<last:
            return None
        observed=run.get('observed',[])[first-run['first']:last-run['first']]
        if len(observed)!=last-first or np.mean(observed)<.5:
            return None
        pose=np.asarray(keypoints(row))[first-row['first']:last-row['first'],:5]
        return pose if len(pose)==last-first and pose.shape[1:]==(5,3) else None

    a=samples(ending,begin,end)
    b=samples(other,begin,new['end'])
    c=samples(new,begin,new['end'])
    if a is None or b is None or c is None:
        return None
    separation=_face_distance(a,b[:length],width,height)
    distinct=np.isfinite(separation)&(separation>.12*width)
    tolerance=np.minimum(.035*width,.18*separation)
    first=distinct&(_face_distance(a,c[:length],width,height)<tolerance)
    second=distinct&(_face_distance(b[:length],c[:length],width,height)<tolerance)
    if np.mean(first|second)<.85 or second.sum()<max(5,length*.25):
        return None
    # Look for a decisive switch directly between separate measured faces, and
    # a sustained final match to the subject whose old ID is ending.
    last_other=np.flatnonzero(second)
    suffix=length
    while suffix and first[suffix-1]:
        suffix-=1
    if length-suffix<4 or last_other[-1]<suffix-3:
        return None
    tail=c[length:]
    rival_distance=_face_distance(tail,b[length:],width,height)
    successive=_face_distance(c[length-1:-1],tail,width,height)
    if not (np.all(np.isfinite(rival_distance)&(rival_distance>.12*width)) and
            np.all(successive<.05*width)):
        return None
    return dict(previous=ending['person_id'],following=new['person_id'],
                first=begin+suffix,end=end,overlap_frames=length,
                previous_face_frames=int(first.sum()),other_face_frames=int(second.sum()))
