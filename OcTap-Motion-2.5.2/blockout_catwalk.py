"""Coarse open catwalk from repeated rail evidence, with actor clearance."""
import numpy as np


def paired_rails(mask, lines, boxes=()):
    """Look for paired strips at actor height; overhead eaves are not walkway rails."""
    rails=[]
    for x,y,a,b in lines:
        along=np.linspace(0.,1.,40)
        xx=np.rint(x+(a-x)*along).astype(int)
        yy=np.rint(y+(b-y)*along).astype(int)
        band=mask[np.clip(yy+np.arange(-13,14)[:,None],0,mask.shape[0]-1),xx]>0
        above=np.cumprod(band[12::-1],axis=0).sum(axis=0)
        below=np.cumprod(band[14:],axis=0).sum(axis=0)
        narrow=band[13]&(above+below+1<=12)
        if narrow.mean()<.55:
            continue
        slope=(b-y)/(a-x)
        height=y+slope*(mask.shape[1]/2-x)
        for other_slope,other_height,x0,x1 in rails:
            if abs(slope-other_slope)>=.12 or not 12<abs(height-other_height)<100:continue
            left=max(min(x,a),x0);right=min(max(x,a),x1)
            if right-left<mask.shape[1]*.15:continue
            # An ornate lintel also produces multiple long warm strips. A rail
            # in front of these actors must overlap the lower part of a body.
            for bx,by,ex,ey in boxes:
                mid=(max(left,bx)+min(right,ex))/2
                if min(right,ex)-max(left,bx) <= .1*(ex-bx):continue
                low=max(height+slope*(mid-mask.shape[1]/2),
                        other_height+other_slope*(mid-mask.shape[1]/2))
                if by+.30*(ey-by)<=low<=ey+.12*(ey-by):return True
            if not len(boxes) and max(height,other_height)>.36*mask.shape[0]:return True
        rails.append((slope,height,min(x,a),max(x,a)))
    return False


def evidence(video, cabin_check=None):
    import cv2
    import json
    from pathlib import Path
    cap=cv2.VideoCapture(str(video));count=int(cap.get(7));scores=[];directions=[];pairs=[]
    tracks_path=Path(video).with_name('people.json')
    tracks=json.loads(tracks_path.read_text('utf8')) if tracks_path.is_file() else {}
    rate=cap.get(cv2.CAP_PROP_FPS)
    cabin_hits=0
    try:
        for frame in np.unique(np.linspace(0,max(0,count-1),5).astype(int)):
            cap.set(1,int(frame));ok,image=cap.read()
            if not ok:continue
            ih,iw=image.shape[:2];boxes=[]
            if cabin_check is not None:
                cabin_hits+=int(cabin_check(image))
            if rate>0:
                sample=round(frame*tracks.get('fps',rate)/rate)
                for track in tracks.get('tracks',[]):
                    for run in track['runs']:
                        i=sample-run['first']
                        if not 0<=i<len(run['boxes']) or ('observed' in run and not run['observed'][i]):continue
                        box=np.asarray(run['boxes'][i])[:4]*[640/iw,360/ih,640/iw,360/ih]
                        if box[3]-box[1]>.22*360:boxes.append(box)
            image=cv2.resize(image,(640,360));hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            warm=((hsv[:,:,0]<29)&(hsv[:,:,1]>65)&(hsv[:,:,2]>55)).astype('uint8')*255
            warm[:40]=0;warm[-40:]=0
            lines=cv2.HoughLinesP(warm,1,np.pi/180,45,minLineLength=170,maxLineGap=25)
            accepted=[]
            for x,y,a,b in ([] if lines is None else lines[:,0]):
                if abs(a-x)<160 or abs(b-y)>abs(a-x)*.8:continue
                accepted.append((x,y,a,b));directions.append((b-y)/(a-x))
            scores.append(len(accepted)>=3 and np.ptp([(y+b)/2 for x,y,a,b in accepted])>25)
            pairs.append(paired_rails(warm,accepted,boxes))
    finally:cap.release()
    return dict(rail_fraction=float(np.mean(scores)) if scores else 0.,
                paired_fraction=float(np.mean(pairs)) if pairs else 0., cabin_hits=cabin_hits,
                slope=float(np.median(directions)) if directions else 0.)


def geometry(points,cameras,floor,ground_name='地面',*,direction=None):
    """Sweep-safe support: fit full animated extent, not one midpoint frame."""
    try:from .blockout_spec import primitive
    except ImportError:from blockout_spec import primitive
    xy=np.asarray(points)[:,:2];center=np.median(xy,axis=0)
    # Stable horizontal basis; PCA only if actors supply a clear long axis.
    spread=xy-center;_,singular,axes=np.linalg.svd(spread,full_matrices=False)
    axis=axes[0] if len(singular)>1 and singular[0]>singular[1]*2 else cameras[len(cameras)//2,:2,0]
    if direction is not None:
        axis=np.asarray(direction,float)
    axis=axis/max(np.linalg.norm(axis),1e-8);side=np.array([-axis[1],axis[0]])
    projected=np.c_[spread@axis,spread@side];lo=projected.min(0)-[1.7,.85];hi=projected.max(0)+[1.7,.85]
    size=np.maximum(hi-lo,[6.,2.8]);mid=(hi+lo)/2;center+=axis*mid[0]+side*mid[1]
    angle=float(np.arctan2(axis[1],axis[0]));rot=[0,0,angle]
    rows=[primitive('BOX',ground_name,location=[*center,floor-.10],rotation=rot,size=[*size,.20],color=[.29,.32,.34])]
    cube=np.array([[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]])
    faces=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
    # Each rail and its supports form one grounded mesh; open space stays open.
    for sign in [-1,1]:
        vertices=[];polygons=[];height=.93;length=size[0]
        parts=[([length,.035,.045],[0,0,height]),([length,.03,.035],[0,0,height*.5])]
        parts += [([.045,.045,height],[x,0,height/2]) for x in np.linspace(-length/2,length/2,7)]
        for dims,at in parts:
            offset=len(vertices);vertices.extend((cube*dims+at).tolist());polygons.extend([[k+offset for k in face] for face in faces])
        at=center+side*sign*size[1]/2
        rows.append(primitive('HULL','钢桥栏杆',location=[*at,floor],rotation=rot,vertices=vertices,faces=polygons,color=[.57,.48,.36]))
    return rows
