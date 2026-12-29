"""Conservative full-body completion for a discarded foreground insert.

This is an explicit adjacent-pose approximation, never a new measured HMR pose.
Requires a separate foreground detection and an already established identity.
"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
try:
    from . import previs_geometry as g,previs_support as support,person_identity,previs_identity
except ImportError:
    import previs_geometry as g,previs_support as support,person_identity,previs_identity

def identity(actor):return str(actor.get('color_id',actor['id']))

def recover_fragment(data,si,shot,obs,meta,out,bodies,cancel):
    n=shot['end']-shot['first'];fps=data['fps']
    if si==0 or si+1>=len(data['shots']) or n/fps>1. or not shot['actors']:return None
    previous=data['shots'][si-1];following=data['shots'][si+1]
    before={identity(a):a for a in previous['actors']};after={identity(a):a for a in following['actors']}
    missing=set(before)&set(after)-{identity(a) for a in shot['actors']}
    if not missing or person_identity.locate() is None:return None
    source=Path(shot['camera']).parent.parent
    manifest=json.loads((source/'people.json').read_text('utf8'));history=json.loads((source/'people-detections.json').read_text('utf8'))[:int(np.ceil(n/fps*30))]
    represented={str(i) for t in manifest['tracks'] for i in t.get('source_ids',[t['id']])}
    discarded={str(row['id']) for rows in history for row in rows}-represented
    candidates=[]
    for ident in sorted(discarded):
        samples=[(f,r) for f,rows in enumerate(history) for r in rows if str(r['id'])==ident and r.get('confidence',0)>.6]
        if len(samples)<4:continue
        boxes=np.array([r['box'] for _,r in samples]);median=np.median(boxes,axis=0)
        # A large boundary-cropped insert, with substantial pixels outside all
        # accepted tracks, is not merely a duplicate detector box.
        if median[1]>np.median(obs['bounds'][:,0])+data['height']*.15:continue
        occupied=np.median(obs['boxes'],axis=1);areas=np.prod(np.maximum(0,boxes[:,2:]-boxes[:,:2]),axis=1)
        overlap=np.zeros(len(boxes))
        for b in occupied:overlap+=np.prod(np.maximum(0,np.minimum(boxes[:,2:],b[2:])-np.maximum(boxes[:,:2],b[:2])),axis=1)
        if np.median(1-overlap/np.maximum(areas,1))<.28:continue
        candidates.append((ident,samples))
    if not candidates:return None
    # Remove the accepted person's pixels before comparing a cropped fragment.
    # A full overlapping detector box can mostly describe the wrong person.
    import copy
    exclusive=copy.deepcopy(history)
    for f,rows in enumerate(exclusive):
        t=min(n-1,round(f/30*fps))
        for row in rows:
            if str(row['id']) not in discarded:continue
            x,y,r,b=row['box']
            for other in obs['boxes'][:,t]:
                if x+r<other[0]+other[2]:r=min(r,other[0])
                else:x=max(x,other[2])
            if r-x<32:row['confidence']=0
            row['box']=[x,max(y,obs['bounds'][t,0]),r,min(b,obs['bounds'][t,1])]
    cached=out/'fragment-exclusive-appearance.json'
    if cached.exists():banks=json.loads(cached.read_text('utf8'))
    else:
        banks=person_identity.extract(source/'people-input.mp4',exclusive,[dict(id=i) for i,_ in candidates],person_identity.locate(),cancel)
        cached.write_text(json.dumps(banks),'utf8')
    pool={}
    for s in data['shots']:
        file=Path(s['camera']).with_name('appearance.json')
        if not file.exists():continue
        bank=json.loads(file.read_text('utf8'))
        for a in s['actors']:
            name=Path(a['data']).stem
            if name.startswith('actor-'):pool.setdefault(identity(a),[]).extend(r['vector'] for r in bank.get(name.split('-')[1],[]))
    for rawid,samples in candidates:
        vectors=np.array([r['vector'] for r in banks.get(rawid,[])])
        # Co-visible known actors are negatives; never add another copy of
        # them. Missing identities require both neighbouring shots and a bank.
        scores=sorted([(previs_identity.similarity(vectors,np.array(pool.get(i,[]))),i) for i in missing],reverse=True)
        if not scores or scores[0][0]<.55 or (len(scores)>1 and scores[0][0]-scores[1][0]<.04):continue
        present={identity(a) for a in shot['actors']}
        negative=max((previs_identity.similarity(vectors,np.array(pool.get(i,[]))) for i in present),default=0.)
        # Partial legs alone can have ambiguous appearance. Reject a clear
        # competing identity; a close score still needs both adjacent shots
        # and a spatially separate foreground detection, checked above.
        if negative>scores[0][0]+.05:continue
        score,ident=scores[0];a=before[ident];b=after[ident]
        cam=np.load(shot['camera']);C=cam['camera_to_world'];Ks=cam['intrinsics_frames']
        poses=[]
        for parent,actor,index in [(previous,a,-1),(following,b,0)]:
            p=np.load(actor['data']);pc=np.load(parent['camera'])['camera_to_world'][p['indices'][index]]
            poses.append((pc[:3,:3]@np.diag([1.,-1.,-1.])).T@p['world_rotations'][index])
        R=g.sample_rotations([0,n-1],np.array(poses),np.arange(n));rest=bodies['joints'][0 if a['kind']=='BASE_1' else 1]@g.MODEL_TO_BODY
        relative=support.joint_positions(R,np.zeros((n,3)),rest)
        frames=np.array([f for f,_ in samples])/30*fps;boxes=np.array([r['box'] for _,r in samples])
        box=np.stack([np.interp(np.arange(n),frames,boxes[:,j]) for j in range(4)],1)
        # Exclude the tracked background person. Fit the retained visible
        # lower-body extent, while keeping a complete articulated upper body.
        for occupied in obs['boxes']:
            centre=(box[:,0]+box[:,2])/2;other=(occupied[:,0]+occupied[:,2])/2
            left=centre<other
            box[left,2]=np.maximum(box[left,0]+data['width']*.18,np.minimum(box[left,2],occupied[left,0]))
            box[~left,0]=np.minimum(box[~left,2]-data['width']*.18,np.maximum(box[~left,0],occupied[~left,2]))
        box=gaussian_filter1d(box,1.,axis=0,mode='nearest');legs=relative[:,[0,1,2,4,5,7,8]]
        span=np.ptp(legs[:,:,1],axis=1);depth=Ks[:,1,1]*np.maximum(span,.6)/np.maximum(100,box[:,3]-box[:,1]);depth=np.clip(depth,.7,8)
        centre=(box[:,:2]+box[:,2:])/2;limbcentre=(legs.min(1)+legs.max(1))/2
        cv=np.c_[(centre[:,0]-Ks[:,0,2])*depth/Ks[:,0,0],(centre[:,1]-Ks[:,1,2])*depth/Ks[:,1,1],depth]-limbcentre
        roots=np.einsum('tij,tj->ti',C[:,:3,:3],cv*[1,-1,-1])+C[:,:3,3]
        world=(C[:,:3,:3]@np.diag([1.,-1.,-1.]))[:,None]@R
        path=out/f'foreground-completed-{ident}.npz';np.savez_compressed(path,indices=np.arange(n),world_rotations=world,root_positions=roots)
        shot['actors'].append(dict(id=ident,color_id=ident,kind=a['kind'],data=str(path),raw=str(source/'people-detections.json'),schematic=True,complete_partial=True,quality=dict(mode='foreground detection + neighbouring identity; approximate adjacent pose',appearance_score=score,competing_appearance_score=negative,unobserved_frames=n)))
        shot['limitations'].append('occluded foreground pose completed approximately; no measured hidden joints')
        return dict(foreground_completed=ident,appearance_score=score,source_track=rawid,frames=n)
    return None
