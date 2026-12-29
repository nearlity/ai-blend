"""Measure the second crown and visible surface order during an already verified overlap."""
import numpy as np

try:
    from .people_contact_identity import _at, _patch, _color_model
except ImportError:
    from people_contact_identity import _at, _patch, _color_model


def _response(lab,model):
    return model[lab[:,:,0]*12//256,np.clip((lab[:,:,1]-96)//2,0,31),np.clip((lab[:,:,2]-96)//2,0,31)]


def _crown(cv2, mask, box, near, previous):
    x,y,r,b = box
    w,h = r-x,b-y
    radius = np.clip(.95*near[2],3,min(.25*w,.27*h))
    xa,ya = max(0,int(x-.04*w)),max(0,int(y-1.7*radius))
    xb,yb = min(mask.shape[1],int(r+.04*w)+1),min(mask.shape[0],int(y+2.6*radius)+1)
    cut = cv2.morphologyEx(mask[ya:yb,xa:xb],cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
    n,labels,stats,_ = cv2.connectedComponentsWithStats(cut)
    previous = previous[:2] if previous is not None else np.array([(x+r)/2,y+radius])
    options = []
    for j in range(1,n):
        _,_,width,height,area = stats[j]
        if min(width,height)<max(2,radius*.42) or area<max(7,radius**2*.22):
            continue
        ys,xs = np.where(labels==j)
        cap = ys<=np.percentile(ys,1)+radius*.45
        apex = np.percentile(ys,2)
        cx = np.median(xs[cap])
        spans = []
        for level in np.linspace(apex+.32*radius,apex+.85*radius,6).astype(int):
            positions = xs[(ys==level)&(abs(xs-cx)<2.6*radius)]
            if len(positions)<max(4,.28*radius):
                continue
            spans.append(np.ptp(positions)+1)
        breadth = np.median(spans) if spans else 2*radius
        measured = .61*breadth
        extent = np.clip(measured,.62*radius,1.65*radius)
        witnessed = bool(len(spans)>=3 and .62*radius < measured < 1.65*radius)
        center = np.array([cx+xa,apex+ya+.72*radius+.28*extent])
        cost = np.linalg.norm(center-previous)/max(5,2*radius)+.35*abs(center[1]-radius-y)/radius
        options.append((cost,j,center,extent,measured if spans else np.nan,witnessed))
    if not options:
        return None
    _,_,center,extent,measured,reliable = min(options,key=lambda o:o[0])
    return np.r_[center,extent], measured, reliable


def measure(video, opening, other, evidence, count, fps, cancel):
    import cv2
    cap = cv2.VideoCapture(str(video))
    scale = min(1.,512/max(1,cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    pos,neg = [[],[]],[[],[]]
    frames, heads, order, radii, reliable, front_confidence = [], [], [], [], [], []
    previous = None
    first = min(evidence)
    try:
        for f in range(count):
            cancel(); ok,im = cap.read()
            if not ok:
                return {}
            if f<max(opening['first'],other['first']):
                continue
            im = cv2.resize(im,None,fx=scale,fy=scale)
            lab = cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
            if f<first:
                if (f-opening['first'])%3:
                    continue
                a,b = _at(opening,f)*scale,_at(other,f)*scale
                if min(a[2],b[2])>max(a[0],b[0]):
                    continue
                for i,(own,rival) in enumerate(((a,b),(b,a))):
                    x,y,r,down = own.astype(int)
                    pos[i].append(_patch(lab,own))
                    if i==0:
                        outside = lab[:,:x] if own[0]<rival[0] else lab[:,r:]
                        negatives = (lab[(y+down)//2:down,x:r].reshape(-1,3)[::3],outside.reshape(-1,3)[::31])
                    else:
                        negatives = (lab[:y,max(0,x-10):r+10].reshape(-1,3)[::7],
                                     lab[:y,x:r].reshape(-1,3)[::9])
                    neg[i].extend((_patch(lab,rival),*negatives))
                continue
            if f==first:
                if min(map(len,pos))<5:
                    return {}
                models = [_color_model(p,n) for p,n in zip(pos,neg)]
                if any(m is None for m in models):
                    return {}
            if f not in evidence:
                continue
            near = evidence[f]*scale
            pixel = lab.astype(int)
            pa,pb = [_response(pixel,m) for m in models]
            sky = np.median(lab[:max(5,round(lab.shape[0]*.08)),:,0])
            # A dark silhouette remains measurable against the opening backdrop;
            # otherwise retain only the learned appearance.
            dark = np.median(np.vstack(pos[1])[:,0]) < .54*sky
            mask = ((pb>.43)|((lab[:,:,0]<.50*sky)&dark)).astype('uint8')
            cv2.circle(mask,np.rint(near[:2]).astype(int),round(near[2]*.72),0,-1)
            candidate = _crown(cv2,mask,_at(other,f)*scale,near,previous)
            if candidate is None:
                previous = None
                continue
            companion, raw_radius, radius_witnessed = candidate
            previous = companion
            # Within the shared outline, classify visible pixels only where the
            # opening samples distinguish the two performers. An undecided
            # overlap must not request a change of depth order.
            r=near[2];s=companion[2]
            x0=max(0,int(near[0]-1.4*r));x1=min(im.shape[1],int(near[0]+1.4*r)+1)
            y0=max(0,int(near[1]-1.4*r));y1=min(im.shape[0],int(near[1]+1.4*r)+1)
            yy,xx=np.ogrid[y0:y1,x0:x1]
            da=np.hypot(xx-near[0],yy-near[1])/r
            db=np.hypot(xx-companion[0],yy-companion[1])/s
            p,q=pa[y0:y1,x0:x1],pb[y0:y1,x0:x1]
            # Split merged hair/face/hand areas using independently measured
            # dark crown as a negative before calculating the light crown centre.
            if np.linalg.norm(near[:2]-companion[:2])<1.8*r:
                own = (da<1.18)&(db>.93)&(p>.77)&(q<.32)
                if own.sum()>.18*r*r:
                    ny,nx=np.where(own)
                    near=near.copy()
                    near[:2]=.24*near[:2]+.76*np.array([x0+np.median(nx),y0+np.median(ny)])
            overlap=(da<1.05)&(db<1.05)
            votes_a=np.sum(overlap&(p>.74)&(q<.37))
            votes_b=np.sum(overlap&(q>.67)&(p<.40))
            votes=votes_a+votes_b
            ownership=(votes_a-votes_b)/votes if votes>max(12,.18*overlap.sum(),.07*r*r) else 0.
            # A crown patch is above the anatomical centre of the head.
            near[1]+=.14*near[2]
            frames.append(f)
            heads.append(np.array([near,companion])/scale)
            order.append(ownership)
            radii.append(np.array([r,raw_radius])/scale)
            reliable.append([np.isfinite(r) and r>2.,radius_witnessed])
            front_confidence.append(min(1.,votes/max(12.,.5*overlap.sum())) if ownership else 0.)
    finally:
        cap.release()
    if len(frames)<.85*len(evidence):
        return {}
    return dict(pair_frames=np.asarray(frames),pair_heads=np.asarray(heads),pair_order=np.asarray(order),
                pair_radii_raw=np.asarray(radii),pair_radii_unclamped=np.asarray(reliable,dtype=bool),
                pair_order_confidence=np.asarray(front_confidence))
