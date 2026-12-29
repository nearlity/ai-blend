"""Continuous pan/zoom observations; never assign a zoom to actor depth."""
import numpy as np

if __package__:
    from . import previs_background as background
else:
    import previs_background as background


def pan_observation(a, b, center, focal):
    """Return a candidate yaw and whether rotation or image translation fits better."""
    x, y = ((a-center)/focal).T
    dest_x = (b[:, 0]-center[0])/focal
    angles = np.arctan(dest_x)-np.arctan(x)
    low, high = np.percentile(x, [30, 70])
    turn = float(np.median(angles))
    if abs(np.median(angles[x<=low])-np.median(angles[x>=high]))*focal > 1.6:
        return None,0
    z = np.cos(turn)-x*np.sin(turn)
    prediction = np.c_[(x*np.cos(turn)+np.sin(turn))/z, y/z]*focal+center
    rotation_error=np.percentile(np.linalg.norm(prediction-b, axis=1),70)
    if rotation_error>2.8:
        return None,0
    flow=b-a
    shift_error=np.percentile(np.linalg.norm(flow-np.median(flow,axis=0),axis=1),70)
    # At small angles many narrow fields also fit a planar truck or a 2D crop.
    # Do not claim positive evidence unless the advantage exceeds both margins.
    vote=int(shift_error>1.22*rotation_error+.12)-int(rotation_error>1.22*shift_error+.12)
    return turn,vote


def horizontal_step(a, b, center, focal):
    """Return a single-frame yaw only when it is distinguishable from translation."""
    angle,vote=pan_observation(a,b,center,focal)
    return angle if vote>0 else None


def track(video, people, K, count, fps, cancel=lambda: None, *, pan_steps=None, pan_votes=None, pan_only=False):
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from scipy.ndimage import gaussian_filter1d
    cap=cv2.VideoCapture(str(video));w=int(cap.get(3));h=int(cap.get(4))
    sw=min(768,w);sh=round(h*sw/w);base=float(K[0,0]*sw/w);center=np.array([sw/2,sh/2])
    previous=None;points=None;R=np.eye(3);f=base;rotations=[];focals=[];quality=[]
    people = background.camera_input(video, people, count, fps)
    def mask(index):
        m = background.background_mask(people,index,fps,sw,sh,source=(w,h),pad=12,margin=.12)
        # Letterboxing is not a scene feature.
        m[:round(sh*.06)]=0;m[-round(sh*.06):]=0
        return m
    try:
        for i in range(count):
            cancel();ok,im=cap.read()
            if not ok:raise ValueError('镜头帧解码不完整')
            gray=cv2.cvtColor(cv2.resize(im,(sw,sh)),cv2.COLOR_BGR2GRAY);m=mask(i);row={}
            if previous is not None and points is not None and len(points)>30:
                dest,st,_=cv2.calcOpticalFlowPyrLK(previous,gray,points,None,winSize=(31,31),maxLevel=4)
                back,st2,_=cv2.calcOpticalFlowPyrLK(gray,previous,dest,None,winSize=(31,31),maxLevel=4)
                a=points[:,0];b=dest[:,0];pix=np.rint(b).astype(int)
                valid=(st[:,0]>0)&(st2[:,0]>0)&(np.linalg.norm(back[:,0]-a,axis=1)<1.2)
                inside=(pix[:,0]>=0)&(pix[:,0]<sw)&(pix[:,1]>=0)&(pix[:,1]<sh)
                valid&=inside;valid[inside]&=m[pix[inside,1],pix[inside,0]]>0;a,b=a[valid],b[valid]
                if len(a)>30:
                    selected = background.distributed_support(a,b,(sw,sh))
                    if selected is not None:
                        a,b = a[selected],b[selected]
                    H,inliers=cv2.findHomography(a,b,cv2.RANSAC,1.6)
                    if H is not None:
                        a,b=a[inliers[:,0]>0],b[inliers[:,0]>0]
                        coverage=np.ptp(a,axis=0)/[sw,sh]
                        spread=len(a)>=25 and min(coverage)>.22
                        if spread and pan_steps is not None:
                            angle,vote=pan_observation(a,b,center,base)
                            pan_steps[i]=angle
                            if pan_votes is not None:
                                pan_votes[i]=vote
                        if spread and not pan_only:
                            rays=np.c_[(a-center)/f,np.ones(len(a))]
                            def residual(x):
                                v=rays@Rotation.from_rotvec(x[:3]).as_matrix().T
                                uv=v[:,:2]/v[:,2,None]*(f*np.exp(x[3]))+center
                                return np.r_[(uv-b).ravel(),x[3]*3.]
                            fit=least_squares(residual,np.zeros(4),loss='soft_l1',f_scale=1.5,bounds=([-.3]*3+[-.15],[.3]*3+[.15]),max_nfev=30)
                            err=float(np.median(np.linalg.norm(residual(fit.x)[:-1].reshape(-1,2),axis=1)))
                            if err<1.5 and .18*sw<f*np.exp(fit.x[3])<5*sw:
                                R=Rotation.from_rotvec(fit.x[:3]).as_matrix()@R;f*=np.exp(fit.x[3])
                                row=dict(inliers=len(a),error_px=err*w/sw,coverage=coverage.tolist())
                                if selected is not None:
                                    row['excluded_local_matches'] = int((~selected).sum())
            if not pan_only:
                rotations.append(R.copy());focals.append(f*w/sw);quality.append(row)
            previous=gray;points=cv2.goodFeaturesToTrack(gray,1400,.005,7,mask=m,blockSize=5)
    finally:cap.release()
    if pan_only:
        return
    q=Rotation.from_matrix(np.array(rotations)).as_quat()
    for i in range(1,len(q)):
        if q[i]@q[i-1]<0:q[i]*=-1
    q=gaussian_filter1d(q,max(.6,fps*.04),axis=0,mode='nearest');q/=np.linalg.norm(q,axis=1,keepdims=True)
    R=Rotation.from_quat(q).as_matrix();R=R@R[0].T
    focal=np.exp(gaussian_filter1d(np.log(focals),max(.6,fps*.04),mode='nearest'))
    return R,focal,quality
