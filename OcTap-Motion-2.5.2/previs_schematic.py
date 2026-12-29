"""Bounded, explicitly schematic paths for short partial-person inserts."""
import numpy as np

def partial(history,n,fps,K,rest,video=None,*,review=None):
    try:from . import previs_geometry as geo
    except ImportError:import previs_geometry as geo
    # Only fill a short insert without an inferred body. This cannot create
    # additional identities in ordinary multi-person scenes.
    if n/fps>1.2:return None
    observations=[]
    previous_id=None
    for frame,rows in enumerate(history):
        if frame/30>=n/fps:break
        valid=[r for r in rows if r.get('confidence',0)>=.6]
        if not valid:continue
        row=max(valid,key=lambda r:(r['box'][2]-r['box'][0])*(r['box'][3]-r['box'][1]))
        box=np.asarray(row['box'])
        identity=row.get('id')
        if observations and previous_id is not None and identity is not None and previous_id!=identity:
            previous_time, previous_box=observations[-1]
            area=np.prod(np.maximum(0.,box[2:]-box[:2]))
            previous_area=np.prod(np.maximum(0.,previous_box[2:]-previous_box[:2]))
            common=np.prod(np.maximum(0.,np.minimum(box[2:],previous_box[2:])-np.maximum(box[:2],previous_box[:2])))
            # A new detector ID after a gap may cover an entirely different
            # surface. Interpolating between those boxes creates a false body.
            if frame/30-previous_time>.24 and common/max(1.,area+previous_area-common)<.18:
                if review is not None:
                    review.update(reason='disconnected person detections', track_ids=[previous_id,identity],
                                  detector_frames_30fps=[round(previous_time*30),frame])
                return None
        observations.append((frame/30,box))
        previous_id=identity
    if len(observations)<2:return None
    first_detection=observations[0][0]
    # Within the same very short insert, follow foreground residual flow back
    # into the cropped feet. This is a schematic continuation, not joint
    # inference, and is never used to create a counted person identity.
    if video and first_detection>.1:
        import cv2
        cap=cv2.VideoCapture(str(video));ok,previous=cap.read();early=[]
        if ok:
            h,w=previous.shape[:2];previous=cv2.cvtColor(cv2.resize(previous,(384,216)),cv2.COLOR_BGR2GRAY)
            for i in range(1,min(n,int(first_detection*fps)+1)):
                ok,image=cap.read()
                if not ok:break
                gray=cv2.cvtColor(cv2.resize(image,(384,216)),cv2.COLOR_BGR2GRAY)
                flow=cv2.calcOpticalFlowFarneback(previous,gray,None,.5,3,21,3,5,1.2,0);previous=gray
                residual=flow-np.median(flow.reshape(-1,2),axis=0);magnitude=np.linalg.norm(residual,axis=2)
                mask=(magnitude>max(1.3,np.quantile(magnitude,.82))).astype('uint8')*255
                mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),'uint8'))
                count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask)
                if count<2:continue
                j=1+np.argmax(stats[1:,4]);x,y,bw,bh,area=stats[j]
                if area<300:continue
                box=np.array([x,y,x+bw,y+bh])*[w/384,h/216,w/384,h/216]
                early.append(((i-1)/fps,box))
        cap.release()
        observations=early+observations
    ts=np.array([r[0] for r in observations]);boxes=np.array([r[1] for r in observations])
    ix=np.flatnonzero((np.arange(n)/fps>=ts[0]-.5/fps)&(np.arange(n)/fps<=ts[-1]+.5/fps))
    if not len(ix):return None
    boxes=geo.sample_vectors(ts,boxes,ix/fps);center=(boxes[:,:2]+boxes[:,2:])/2
    # One depth for the whole sweep. Box changes alter neither depth nor scale.
    height=np.median(boxes[:,3]-boxes[:,1]);z=np.clip(K[1,1]*1.45/max(height,80),1.,12.)
    roots=np.c_[(center[:,0]-K[0,2])*z/K[0,0],(center[:,1]-K[1,2])*z/K[1,1],np.full(len(ix),z)]
    if video:
        # During the cropped-foot portion align feet to the observed sweep;
        # blend into the later partial-body detection across 0.15 seconds.
        feet_height=float(rest[0,1]-min(rest[7,1],rest[8,1]))
        roots[:,1]-=feet_height*np.clip((first_detection-ix/fps)/.15,0,1)
    local=np.tile(np.eye(3),(len(ix),24,1,1));local[:,0]=np.diag([1.,-1.,-1.])
    from scipy.spatial.transform import Rotation
    local[:,16]=Rotation.from_rotvec([0,0,-1.1]).as_matrix();local[:,17]=Rotation.from_rotvec([0,0,1.1]).as_matrix()
    mode='partial detection path; articulation not reconstructed'
    observed=np.array([r[1] for r in observations if r[0]>=first_detection])
    aspect=(observed[:,2]-observed[:,0])/np.maximum(1,observed[:,3]-observed[:,1])
    if video and first_detection>.1 and np.count_nonzero(aspect>1.35)>=2:
        # Strongly horizontal late body detections after cropped feet suggest a
        # flying insert. Use a conservative side-on tuck, explicitly schematic.
        # No full-body joint recovery or named-person identity is inferred here.
        tilt=np.clip(np.degrees(np.arctan((boxes[:,2]-boxes[:,0])/np.maximum(1,boxes[:,3]-boxes[:,1]))),25,70)
        blend=np.clip((ix/fps-.08)/.22,0,1)
        roll=Rotation.from_euler('z',(-tilt*blend)[:,None],degrees=True).as_matrix()
        local[:,0]=roll@Rotation.from_euler('y',90,degrees=True).as_matrix()@np.diag([1.,-1.,-1.])
        for joint,angle in ((1,-65),(2,-90),(4,100),(5,120),(18,-70),(19,70)):
            local[:,joint]=Rotation.from_euler('x' if joint<6 else 'y',(angle*blend)[:,None],degrees=True).as_matrix()
        mode='side-on tucked sweep from wide partial detections; schematic'
    rotations,_=geo.fk(local,rest,np.zeros_like(roots))
    return dict(indices=ix,roots=roots,rotations=rotations,mode=mode)
