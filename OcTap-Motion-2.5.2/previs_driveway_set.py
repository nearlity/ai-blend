"""Register a paired garage facade observed from two sides of a residential cut."""
import itertools
import re

import numpy as np


def _panes(image,individual=False):
    """Locate level runs of three shallow dark windows above a light neutral panel."""
    import cv2
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    boxes=[]
    for level in (20,26,35,44,54,66,76):
        contours,_=cv2.findContours((gray<level).astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x,y,bw,bh=cv2.boundingRect(c)
            if not (.012*w<bw<.13*w and .005*h<bh<.075*h and 1.7<bw/bh<5.6 and y+2*bh+2<h):
                continue
            if cv2.contourArea(c)<.67*bw*bh:
                continue
            panel=gray[y+bh+2:y+2*bh+2,x:x+bw]
            window=gray[y+bh//3:y+2*bh//3+1,x+bw//5:x+4*bw//5]
            if panel.mean()-window.mean()<13:
                continue
            box=np.array([x+bw/2,y+bh/2,bw,bh])
            if not any(max(abs(b[:2]-box[:2]))<min(bw,bh)*.45 for b in boxes):
                boxes.append(box)
    if individual:
        return boxes
    # Only nearby, similarly sized windows can share a door. A textured wall can
    # have hundreds of unrelated dark contours.
    def triples():
        ordered=sorted(boxes,key=lambda p:p[0])
        for i,a in enumerate(ordered):
            nearby=[]
            for b in ordered[i+1:]:
                if b[0]-a[0]>4.2*a[2]:break
                if abs(b[1]-a[1])<a[3]*.65 and .7<b[2]/a[2]<1.45:nearby.append(b)
            for b,c in itertools.combinations(nearby,2):
                yield a,b,c
    runs=[]
    for a,b,c in triples():
        group=np.array([a,b,c]);bw,bh=group[:,2:].mean(0)
        pitch=b[0]-a[0]
        if (.92*bw<pitch<1.65*bw and abs(c[0]-b[0]-pitch)<.17*pitch
                and np.ptp(group[:,1])<.45*bh and np.ptp(group[:,2])<.24*bw and np.ptp(group[:,3])<.4*bh):
            center=group.mean(0)
            runs.append((center,(c[0]-a[0])/2))
    return runs


def _read(cap, frame):
    import cv2
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,image=cap.read()
    if not ok:
        return None
    return cv2.resize(image,(min(1280,image.shape[1]),round(image.shape[0]*min(1.,1280/image.shape[1]))),interpolation=cv2.INTER_AREA)


def _blue_siding(image,x,y,pitch):
    """Require repeated horizontal lap siding and a measurable blue/cyan wall pigment."""
    import cv2
    h,w=image.shape[:2]
    u,v=np.ogrid[:h,:w]
    roi=(u>y-2.2*pitch)&(u<y-.35*pitch)&(abs(v-x)<2.2*pitch)
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    color=roi&(hsv[:,:,0]>85)&(hsv[:,:,0]<114)&(hsv[:,:,1]>18)&(hsv[:,:,1]<135)
    if color.sum()<max(60,.13*roi.sum()):
        return None
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(float)
    dx=np.abs(np.gradient(gray,axis=1));dy=np.abs(np.gradient(gray,axis=0))
    if np.mean(dy[color])<1.05*np.mean(dx[color]):
        return None
    return np.median(image[color],axis=0)[::-1]/255


def _pair(runs):
    for (a,p),(b,q) in itertools.combinations(sorted(runs,key=lambda r:r[0][0]),2):
        distance=(b[0]-a[0])/((p+q)*.5)
        if 3.5<distance<4.9 and .88<p/q<1.14 and abs(b[1]-a[1])<.17*(b[0]-a[0]):
            return a,b,(p+q)*.5
    return None


def _partner_score(image,cx,cy,pitch,occluders=()):
    """Evaluate the other row of panes where some panes are obscured by a tree or a car."""
    h,w=image.shape[:2];gray=image.mean(axis=2);votes=[]
    for x in cx+pitch*np.array([-1.,0.,1.]):
        x,y=int(x),int(cy);r=max(1,int(.14*pitch))
        if any(x0<=x<=x1 and y0<=y<=y1 for x0,y0,x1,y1 in occluders):continue
        if x-r<0 or x+r>=w or y-r<0 or y+3*r>=h:
            continue
        votes.append(float(gray[y+2*r:y+3*r+1,x-r:x+r+1].mean()-gray[y-r:y+r+1,x-r:x+r+1].mean()))
    return max(votes,default=-99.)


def _exposures(shot):
    count=shot['end']-shot['first']
    return sorted(set([0,min(count-1,2),count-1,*np.linspace(0,count-1,min(16,count),dtype=int).tolist()])) if count>0 else []


def _scene_words(obs):
    layout=obs.get('layout',{})
    text=' '.join(layout.get('landmarks',[])+[o.get('description','') for o in obs.get('entities',[])])
    return set(re.findall(r'[a-z]+',text.lower())) if layout.get('setting')=='outdoor' else set()


def _observe(cap,shot,cancel):
    out=[]
    for f in _exposures(shot):
        cancel()
        im=_read(cap,shot['first']+f)
        if im is None:continue
        runs=_panes(im)
        for c,pitch in runs:
            paint=_blue_siding(im,*c[:2],pitch)
            if paint is not None:
                out.append((f,c,pitch,paint,_pair(runs),im))
    return out


def _tree_trunks(im):
    import cv2
    h,w=im.shape[:2]
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    pigment=(hsv[:,:,0]<29)&(hsv[:,:,1]>26)&(hsv[:,:,1]<180)&(hsv[:,:,2]>21)&(hsv[:,:,2]<170)
    line=pigment[:h//2].mean(axis=0)>.54
    edges=np.diff(np.r_[0,line,0].astype(int))
    return [[(a+b)/2,b-a] for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)) if .009*w<b-a<.08*w]


def _house(im,center,pitch):
    """Measure the broad facade and its repeated shutter-and-sill pattern in the wider view."""
    import cv2
    h,w=im.shape[:2];x,y=center
    hue,sat,val=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
    band=(hue>85)&(hue<114)&(sat>20)&(sat<125)
    cut=band[max(0,int(y-4*pitch)):max(1,int(y-.5*pitch))]
    columns=np.flatnonzero(cut.mean(axis=0)>.22) if len(cut) else []
    if len(columns)>5*pitch:
        left,right=np.percentile(columns,[2,98]);extent=np.clip([(left-x)/pitch,(right-x)/pitch],[-24,4],[-4,10])
    else:extent=[-5.,5.]
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32);probes=[]
    for ratio in (1.55,1.75,1.95):
        hh=round(pitch*ratio);ww=max(5,round(hh*1.04))
        if hh<8 or hh>=h or ww>=w:continue
        t=np.zeros((hh,ww),np.float32)
        t[:,:ww//5]=t[:,-ww//5:]=.7
        t[:,ww//5:ww//3]=t[:,-ww//3:-ww//5]=.9
        t[-3:,ww//5:-ww//5]=1.;t[hh//2-1:hh//2+1,ww//3:-ww//3]=.5
        score=cv2.matchTemplate(g,t,cv2.TM_CCOEFF_NORMED)
        local=cv2.dilate(score,np.ones((max(5,int(.8*pitch)),max(5,int(pitch))),np.uint8))
        ys,xs=np.where((score>=local)&(score>.34))
        for xx,yy in zip(xs,ys):
            u,v=(xx+ww/2-x)/pitch,(yy+hh/2-y)/pitch
            if extent[0]+.55<u<extent[1]-.55 and -5.5<v<-2.1:
                probes.append((float(score[yy,xx]),float(u),float(v),float(ww/pitch)))
    windows=[]
    if probes:
        anchor=max(probes)
        for _,u,v,bw in sorted(probes,reverse=True):
            if abs(v-anchor[2])<.65 and all(abs(u-a[0])>1.75 for a in windows):
                windows.append([u,v,bw])
    return list(map(float,extent)),sorted(windows)


def _yard(image,windows,center,pitch):
    """Recover open sky colour and editable volumes for actual overhead foliage."""
    import cv2
    h,w=image.shape[:2]
    hue,sat,val=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    sky=(sat[:h//3]<72)&(val[:h//3]>115)
    sky_color=np.median(image[:h//3][sky],axis=0)[::-1]/255 if sky.sum()>.01*w*h else None
    small=cv2.resize(image,(160,round(160*h/w)),interpolation=cv2.INTER_AREA)
    b,g,r=cv2.split(small.astype(float))
    greenery=((g>r*1.025)&(g>b*1.018)&(g<125)&(g>15)).astype('uint8')
    ys,xs=greenery.shape
    greenery[int(.57*ys):]=0
    green=greenery.copy()
    near_green=cv2.dilate(green,np.ones((7,7),np.uint8))
    dark=(np.maximum.reduce([b,g,r])<91)&(g>.94*r)&(b<1.23*g)&(g>10)
    dark[int(.40*ys):]=False
    greenery=np.maximum(green,(dark&near_green.astype(bool)).astype('uint8'))
    # Projected upper window trim gives positive visibility, and sampled neutral
    # glazing often shares the green cast of the trees reflected in it.
    for u,v,span in windows:
        x,y=(center+np.array([u,v])*pitch)*[xs/w,ys/h]
        rx,ry=span*pitch*xs/w*.47,span*pitch*ys/h*.45
        yy,xx=np.ogrid[:ys,:xs]
        greenery[((xx-x)/rx)**4+((yy-y)/ry)**4<=1]=0
    # The neutral roof occasionally takes the same green cast. Preserve its light
    # shingles under a canopy; only dense, dark foliage occludes the roof plane.
    yy,xx=np.ogrid[:ys,:xs]
    xnorm=(xx*w/xs-center[0])/pitch
    ynorm=(yy*h/ys-center[1])/pitch
    roof=(xnorm>-19)&(xnorm<7)&(ynorm<-4.7)&(ynorm>-8.25)
    greenery[roof&(g>56)&((g-r)<11)]=0
    if greenery.sum()<.14*xs*ys:
        return sky_color,[]
    # Capture a single contour field so no grid seam can appear in the tree canopy.
    this_rgb=np.median(small[greenery.astype(bool)],axis=0)[::-1]/255
    cells=np.transpose(np.nonzero(greenery))[:,::-1]
    return sky_color,dict(grid=[xs,ys],cells=cells.tolist(),rgb=this_rgb.tolist())


def _shrubs(image):
    import cv2
    h,w=image.shape[:2]
    hue,sat,val=cv2.split(cv2.cvtColor(cv2.resize(image,(192,round(192*h/w)),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2HSV))
    hh,ww=hue.shape
    green=((hue>=28)&(hue<=72)&(sat>47)&(val>23)&(val<139)).astype('uint8')
    green[:int(hh*.61)]=0
    green[int(hh*.92):]=0
    mask=cv2.morphologyEx(green,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    out=[]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,bw,bh=cv2.boundingRect(c)
        if .07*ww<bw<.30*ww and .09*hh<bh<.33*hh and cv2.contourArea(c)>.30*bw*bh:
            out.append([(x+bw*.5)/ww,(y+bh*.5)/hh,bw/ww,bh/hh])
    return out


def _canopy_meshes(canopy,cam,lens,size,depth,key):
    """Build shallow crown volumes along actual camera rays, retaining the holes between branches."""
    import cv2
    from scipy.spatial import Delaunay
    dims=np.asarray(canopy['grid']);cells=np.asarray(canopy['cells'])
    binary=np.zeros((dims[1],dims[0]),np.uint8)
    binary[cells[:,1],cells[:,0]]=255
    large=cv2.resize(binary,None,fx=3,fy=3,interpolation=cv2.INTER_LINEAR)
    loops,_=cv2.findContours((large>=124).astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    samples=[cv2.approxPolyDP(loop,1.12,True).reshape(-1,2) for loop in loops if cv2.contourArea(loop)>3]
    samples.append(cells[(cells[:,0]%5==2)&(cells[:,1]%5==2)]*3+1)
    points=np.unique(np.vstack(samples),axis=0)
    if len(points)<3 or np.linalg.matrix_rank(points-points[0])<2:return []
    tri=Delaunay(points).simplices
    verts2=points[tri]
    test=np.concatenate([verts2.mean(1,keepdims=True),(verts2+np.roll(verts2,1,axis=1))*.5],axis=1)
    valid=(large[np.rint(test[:,:,1]).astype(int),np.rint(test[:,:,0]).astype(int)]>=95).all(1)
    front=[tuple(map(int,t)) for t in tri[valid]]
    if not front:return []
    # Count borders on the full canopy before splitting into editable meshes.
    outer=set()
    for a,b,c in front:
        for e in ((a,b),(b,c),(c,a)):
            rev=(e[1],e[0])
            if rev in outer:outer.remove(rev)
            else:outer.add(e)
    uv=(points+.5)/(3*dims)
    px=uv*np.asarray(size)
    rays=np.stack(((px[:,0]-lens[0,2])/lens[0,0],(lens[1,2]-px[:,1])/lens[1,1],-np.ones(len(px))),axis=1)@cam[:3,:3].T
    fraction=.76+.008*np.sin(uv[:,0]*8+uv[:,1]*5)+.006*np.cos(uv[:,1]*8)
    layer1=cam[:3,3]+rays*(depth*fraction)[:,None]
    layer2=cam[:3,3]+rays*(depth*fraction+.13)[:,None]
    centers=points[np.asarray(front)].mean(1)
    order=np.lexsort((centers[:,0],(centers[:,1]/15).astype(int)))
    result=[];batch=[];indices=set()
    def emit():
        pts=sorted(indices);index={v:j for j,v in enumerate(pts)};n=len(pts)
        faces=[]
        for a,b,c in batch:
            ia,ib,ic=index[a],index[b],index[c]
            faces.extend([[ia,ib,ic],[ic+n,ib+n,ia+n]])
            for l,r in ((a,b),(b,c),(c,a)):
                if (l,r) in outer:
                    il,ir=index[l],index[r];faces.append([il,il+n,ir+n,ir])
        xyz=np.vstack([layer1[pts],layer2[pts]]);pos=xyz.mean(0)
        slug='driveway-bough-'+str(len(result))
        result.append(dict(id=slug,kind='HULL',name='庭院 · 松枝树荫',source='paired_residential_facade',
                           size=np.maximum(np.ptp(xyz,axis=0),.01).tolist(),location=pos.tolist(),
                           vertices=(xyz-pos).tolist(),faces=faces,
                           color=np.maximum(.022,np.asarray(canopy['rgb'])**1.46).tolist(),set_asset=key+'/'+slug))
    for i in order:
        tri=front[i]
        if len(indices.union(tri))>58 or len(batch)>=56:
            emit();batch=[];indices=set()
        indices.update(tri);batch.append(tri)
    if batch:emit()
    return result


def _register_yard(reference, image, observation):
    """Transfer a garage through a verified static background, never a vehicle box."""
    import cv2
    if (not hasattr(cv2,'SIFT_create') or reference is None or image is None
            or reference.shape[:2]!=image.shape[:2]):
        return None
    h,w=image.shape[:2]
    # The upper strip and edges stay visible while the truck occludes the house.
    region=np.zeros((h,w),np.uint8)
    region[:round(.40*h)]=255
    region[:round(.68*h),:round(.22*w)]=255
    region[:round(.68*h),round(.85*w):]=255
    detector=cv2.SIFT_create(1300,contrastThreshold=.018)
    (a,x),(b,y)=[detector.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),region)
                 for im in (reference,image)]
    if x is None or y is None or min(len(x),len(y))<30:
        return None
    links=[m for m,n in cv2.BFMatcher().knnMatch(x,y,k=2) if m.distance<.72*n.distance]
    if len(links)<22:
        return None
    src=np.array([a[m.queryIdx].pt for m in links])
    dst=np.array([b[m.trainIdx].pt for m in links])
    mat,mask=cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=max(2.,.003*w))
    if mat is None or mask.sum()<max(18,.48*len(src)):
        return None
    scale=np.linalg.norm(mat[:,0])
    if not .73<scale<1.35 or abs(mat[1,0])>.055:
        return None
    spread=np.ptp(src[mask.ravel()>0],axis=0)/[w,h]
    if spread[0]<.38 or spread[1]<.12:
        return None
    center=mat@np.r_[np.asarray(observation['center'])*[w,h],1.]
    if not (.05*w<center[0]<1.05*w and .2*h<center[1]<.88*h):
        return None
    pitch=observation['pitch']*scale*w
    sky,canopy=_yard(image,observation['windows'],center,pitch)
    if sky is None or not canopy:
        return None
    return dict(observation,frame=0,center=(center/[w,h]).tolist(),pitch=float(pitch/w),
                sky_rgb=sky.tolist(),canopy=canopy,shrubs=_shrubs(image),
                trunks=[[x/w,bw/w] for x,bw in _tree_trunks(image)],
                registration_inliers=int(mask.sum()))


def _cropped_garages(cap,data,words,found,cancel):
    """Confirm a cropped residential panel against the paired garage and parked vehicle."""
    shots={str(s['id']):s for s in data['shots']}
    owners={sid for sid,r in found.items() if r['key']=='residential-garage-'+sid}
    for sid,language in zip(shots,words):
        shot=shots[sid]
        view=shot.get('vehicle_view') or {}
        if (sid in found or 'garage' not in language or view.get('travel')!='parked'
                or view.get('near_end')!='side' or not view.get('livery')):
            continue
        candidates=[found[o] for o in owners
                    if all(view.get(k)==(shots[o].get('vehicle_view') or {}).get(k)
                           for k in ('livery','near_end','body','nose_side'))]
        if len(candidates)!=1:
            continue
        ref=candidates[0]
        samples=[]
        for f in _exposures(shot):
            cancel()
            im=_read(cap,shot['first']+f)
            if im is None:
                continue
            h,w=im.shape[:2]
            # Infer the two obscured neighbours only if a distinct pane
            # repeats at the edge with the same horizontal cladding.
            for x,y,bw,bh in _panes(im,individual=True):
                if not (.045*w<bw<.12*w and 2.3<bw/bh<3.55 and y<.46*h):
                    continue
                sign=1 if x<w*.5 else -1
                if not 1.05*bw<min(x,w-x)<2.25*bw:
                    continue
                pitch=bw/.81
                mid=x+sign*pitch
                paint=_blue_siding(im,mid,y,pitch)
                if paint is not None and np.max(abs(paint-ref['wall_rgb']))<.13:
                    samples.append([f,mid/w,y/h,pitch/w,sign])
                    break
        if len(samples)<4:
            continue
        a=np.asarray(samples)
        consensus=np.max(abs(a[:,1:4]-np.median(a[:,1:4],axis=0)),axis=1)<.022
        if consensus.sum()<4 or np.ptp(a[consensus,0])<.25*(shot['end']-shot['first']):
            continue
        f,x,y,pitch,sign=a[consensus][0]
        found[sid]=dict(ref,frame=int(f),center=[x,y],pitch=pitch,crop_sign=int(sign),
                        windows=[],sky_rgb=None,canopy=[],trunks=[],shrubs=[])


def _return_views(cap, data, words, found, cancel):
    """An intervening reverse angle can separate two views of the very same yard."""
    shots={str(s['id']):s for s in data['shots']}
    language=dict(zip(shots,words))
    original=set(found)
    plan=data.get('scene_continuity') or {}
    for link in plan.get('place_links',()):
        pair=[str(k) for k in link.get('shots',()) if str(k) in shots]
        if len(pair)!=2 or len(original.intersection(pair))!=1:
            continue
        owner,target=sorted(pair,key=lambda k:k not in original)
        ref=found[owner]
        if (target in found or not ref.get('canopy') or not language[target]&{'tree','trees'}
                or not language[target]&{'residence','house','residential'}):
            continue
        cancel()
        result=_register_yard(_read(cap,shots[owner]['first']+ref['frame']),
                              _read(cap,shots[target]['first']),ref)
        if result:
            found[target]=result


def _wall_courses(built):
    """Keep long runs of parallel siding editable in small groups on wider views."""
    seams=[r for r in built if r['id'].startswith('driveway-lap-')]
    built[:]=[r for r in built if not r['id'].startswith('driveway-lap-')]
    faces=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
    signs=np.array(list(itertools.product((-.5,.5),repeat=3)))
    for i in range(0,len(seams),12):
        batch=seams[i:i+12]
        row=dict(batch[0])
        center=np.mean([r['location'] for r in batch],axis=0)
        vertices=np.vstack([signs*r['size']+[0,0,r['location'][2]-center[2]] for r in batch])
        row.update(kind='HULL',location=center.tolist(),size=np.ptp(vertices,axis=0).tolist(),
                   vertices=vertices.tolist(),faces=[[v+8*n for v in face] for n in range(len(batch)) for face in faces],
                   set_asset=row['set_asset']+'-courses')
        built.append(row)


def driveway_sets(data, observations, cancel=lambda:None):
    """Return evidence only for adjacent shots with verified matching residential garage details."""
    import cv2
    shots=data.get('shots',())
    words=[_scene_words(observations.get(str(s['id']),{})) for s in shots]
    pairs=[(i,i+1) for i in range(len(shots)-1)
           if any('garage' in words[j] for j in (i,i+1))
           and all(words[j]&{'house','garage','residence','residential'} for j in (i,i+1))]
    if not pairs or not data.get('source'):return {}
    cap=cv2.VideoCapture(str(data['source']))
    records={};found={}
    try:
        for i,j in pairs:
            for k in (i,j):
                if k not in records:records[k]=_observe(cap,shots[k],cancel)
            anchors=[(k,r) for k in (i,j) for r in records[k] if r[4] is not None]
            if not anchors:continue
            ka,r=max(anchors,key=lambda kv:kv[1][2])
            kb=j if ka==i else i
            side=[p for p in records[kb] if np.max(abs(r[3]-p[3]))<.23]
            if not side:continue
            rb=max(side,key=lambda p:p[2])
            a,b,pa=r[4];pitch_ratio=(b[0]-a[0])/pa
            f,c,p,paint,other,im=rb
            if other:
                ca,cb,pb=other;center=(ca[:2]+cb[:2])/2
            else:
                factor=im.shape[1]/data['width']
                occluders=[np.asarray(sample['box'])*factor for motor in shots[kb].get('object_tracks',())
                           if motor.get('category')=='vehicle' for sample in motor.get('samples',()) if sample['frame']==f]
                scores=[_partner_score(im,c[0]+sign*pitch_ratio*p,c[1],p,occluders) for sign in (-1,1)]
                if max(scores)<5 or max(scores)-min(scores)<3:continue
                sign=(-1,1)[int(np.argmax(scores))]
                center=c[:2]+[sign*.5*pitch_ratio*p,0.]
            key='residential-garage-'+str(shots[ka]['id'])
            wide,wide_center=(rb,center) if rb[2]<r[2] else (r,(a[:2]+b[:2])/2)
            extent,windows=_house(wide[5],wide_center,wide[2])
            for k,ref,mid in [(ka,r,(a[:2]+b[:2])/2),(kb,rb,center)]:
                h,w=ref[5].shape[:2]
                yard=bool(words[k]&{'tree','trees'})
                sky,canopy=_yard(ref[5],windows,mid,ref[2]) if yard else (None,[])
                found[str(shots[k]['id'])]=dict(frame=ref[0],center=(mid/[w,h]).tolist(),pitch=ref[2]/w,
                    repeated_pane_span=float(pitch_ratio),key=key,wall_rgb=((r[3]+rb[3])/2).tolist(),
                    extent=extent,windows=windows,sky_rgb=None if sky is None else sky.tolist(),canopy=canopy,
                    shrubs=_shrubs(ref[5]) if yard and canopy else [],
                    trunks=[[x/w,bw/w] for x,bw in _tree_trunks(ref[5])] if words[k]&{'tree','trees'} else [])
        _return_views(cap,data,words,found,cancel)
        _cropped_garages(cap,data,words,found,cancel)
    finally:
        cap.release()
    return found

def place_driveway(observation, cameras, intrinsics, size, rows):
    """Create one facade in the current camera coordinates, with stable keys for cross-cut reuse."""
    if not observation:
        return [],{}
    from math import atan2
    w,h=size;f=observation['frame'];cam=np.asarray(cameras[f]);lens=np.broadcast_to(intrinsics,(len(cameras),3,3))[f]
    pitch=observation['pitch']*w
    # Standard two-metre residential overhead door, using the independently measured pane pitch for scale.
    unit=.73
    depth=lens[0,0]*unit/pitch
    crop=observation.get('crop_sign')
    if crop:
        # Stay behind the truck and in front of anonymous wall proxies.
        limit=float("inf")
        minimum=0.
        for row in rows:
            if (row.get('set_part') or {}).get('id')=='vehicle.pickup':
                front=-(np.asarray(row['location'])-cam[:3,3])@cam[:3,2]+.5*np.linalg.norm(row['size'][:2])
                minimum=max(minimum,front+.35)
            if row['name'] in ('入口侧墙','入口侧壁','内景后墙') and row['kind']=='HULL':
                from scipy.spatial.transform import Rotation
                vertices=Rotation.from_euler('xyz',row.get('rotation',[0,0,0])).apply(row['vertices'])
                nearest=np.min(-(vertices+row['location']-cam[:3,3])@cam[:3,2])
                if nearest>0.:
                    limit=min(limit,nearest-.45)
        if minimum>limit:
            return [],{}
        depth=float(np.clip(depth,minimum,limit))
        unit=depth*pitch/lens[0,0]
    p=np.asarray(observation['center'])*size
    right=cam[:3,0].copy();right[2]=0.;right/=max(.01,np.linalg.norm(right))
    away=np.array([-right[1],right[0],0.]);up=np.array([0.,0.,1.])
    origin=cam[:3,3]+depth*(cam[:3,:3]@[(p[0]-lens[0,2])/lens[0,0],(lens[1,2]-p[1])/lens[1,1],-1.])
    if observation.get('registration_inliers'):
        # A long road proxy can continue through the facade. Keep the base
        # of a registered garage at the shared road elevation in this case.
        for row in rows:
            if row['kind']=='BOX' and row['name']=='地面' and not any(row.get('rotation',())):
                floor=np.asarray(row['location'])
                extent=np.asarray(row['size'])
                if (abs(origin[:2]-floor[:2])<.5*extent[:2]).all():
                    origin[2]=max(origin[2],floor[2]+.5*extent[2]+2.66*unit)
                break
    yaw=atan2(right[1],right[0]);key=observation['key'];built=[]
    def box(slug,label,u,v,d,sx,sy,sz,color,part=None):
        position=origin+unit*(right*u+up*v+away*d)
        r=dict(id='driveway-'+slug,name=label,kind='BOX',source='paired_residential_facade',
               location=position.tolist(),rotation=[0.,0.,yaw],size=[unit*sx,unit*sy,unit*sz],color=list(color),
               set_asset=key+'/'+slug)
        if part:r['set_part']={'id':part,'quarter_turn':0}
        built.append(r)
    if crop:
        index=0 if crop>0 else 1
        slug='door-'+str(index)
        box('siding','住宅 · 水平挂板外墙',0,0,.25,17,.36,10,np.asarray(observation['wall_rgb'])**1.65)
        box(slug+'-frame','住宅 · 车库门框',0,-1.17,-.005,3.55,.19,3.09,[.57,.59,.58])
        box(slug,'住宅 · 分节车库门',0,-1.21,-.12,3.30,.10,2.87,[.45,.46,.44])
        for n,dx in enumerate((-1,0,1)):
            box(slug+'-pane-'+str(n),'车库门 · 采光窗',dx,0,-.188,.78,.035,.275,[.042,.063,.063])
        for n in range(10):
            box('lap-'+str(n),'住宅 · 挂板下沿',0,.45+n*.29,.04,17,.05,.027,[.12,.16,.18])
        _wall_courses(built)
        cleared=[]
        for row in rows:
            if (row['kind']!='HULL' or row['name']!='背景占位'
                    or row.get('set_part') or row.get('source')):
                continue
            # Move only intersecting automatic proxies along their own rays.
            from scipy.spatial.transform import Rotation
            vertices=np.asarray(row['vertices'])
            pos=np.asarray(row['location'])-cam[:3,3]
            xyz=Rotation.from_euler('xyz',row.get('rotation',[0,0,0])).apply(vertices)+pos
            nearest=np.min(-xyz@cam[:3,2])
            if not .1<nearest<depth+.6:
                continue
            factor=(depth+1.)/nearest
            row.update(location=(cam[:3,3]+factor*pos).tolist(),vertices=(vertices*factor).tolist())
            if 'size' in row:row['size']=(np.asarray(row['size'])*factor).tolist()
            cleared.append(row['id'])
        return built,dict(frame=f,camera_depth_m=float(depth),shared_facade=key,
                          moved_anonymous_background=cleared,garage_glazing=3,window_groups=1,upper_windows=0)
    left,right_edge=observation['extent'];left=min(left,-4.6);right_edge=max(right_edge,4.6);mid=(left+right_edge)/2
    width=right_edge-left
    paint=np.asarray(observation['wall_rgb'])**1.65
    trim=[.57,.59,.58];panel=[.45,.46,.44];glass=[.042,.063,.063]
    wall_top=4.8 if observation['windows'] else 3.8
    box('siding','住宅 · 水平挂板外墙',mid,(wall_top-2.75)/2,.25,width,.36,wall_top+2.75,paint)
    for i,level in enumerate(np.arange(-2.55,wall_top,.29)):
        box('lap-'+str(i),'住宅 · 挂板下沿',mid,level,.04,width,.05,.027,paint*.70)
    if observation.get('registration_inliers'):
        _wall_courses(built)
    box('eave','住宅 · 檐口',mid,wall_top+.04,.11,width+.25,.65,.17,[.24,.25,.23])
    box('roof','住宅 · 坡屋面',mid,wall_top+1.61,3.25,width+.32,7.52,3.21,[.16,.17,.17])
    built[-1]['kind']='WEDGE'
    half=observation['repeated_pane_span']/2
    for i,u in enumerate((-half,half)):
        base='door-'+str(i)
        box(base+'-frame','住宅 · 车库门框',u,-1.17,-.005,3.55,.19,3.09,trim)
        box(base,'住宅 · 分节车库门',u,-1.21,-.12,3.30,.10,2.87,panel)
        for n in range(1,5):
            box(base+'-joint-'+str(n),'车库门 · 分节',u,-.30-n*.51,-.186,3.26,.028,.024,[.31,.33,.32])
        for n,dx in enumerate((-1,0,1)):
            box(base+'-pane-'+str(n),'车库门 · 采光窗',u+dx,0,-.188,.78,.035,.275,glass)
    for i,(u,y,span) in enumerate(observation['windows']):
        z=-y;scale=min(1.26,max(.76,span*.64))
        box('window-'+str(i),'住宅 · 楼层窗',u,z,-.044,1.2*scale,.13*scale,1.4*scale,trim,'furniture.window')
        box(f'window-{i}-glass','住宅 · 楼层窗玻璃',u,z,-.133,.96*scale,.028,1.14*scale,[.046,.059,.054])
        box(f'window-{i}-rail','住宅 · 窗中梃',u,z,-.160,.98*scale,.028,.062,trim)
        for j,side in enumerate((-1,1)):
            box(f'window-{i}-shutter-{j}','住宅 · 窗侧饰板',u+side*.76*scale,z,-.022,.28*scale,.12,1.44*scale,[.48,.48,.43])
    # Tree evidence is view-specific; register only a bark column that persists down half the source image.
    for i,(x,bw) in enumerate(observation['trunks']):
        px=x*w
        u=(px-p[0])/pitch*.82
        z_base=-2.75;z_top=max(5.,p[1]/pitch*.90)
        diameter=max(.18,bw*w/pitch*.82)
        box('trunk-'+str(i),'庭院 · 树干',u,(z_top+z_base)/2,-.18*depth/unit,
            diameter,diameter,z_top-z_base,[.14,.105,.075])
        # Use the installed foliage kit only where a trunk is supported by the image.
        if not observation.get('canopy'):
            box('crown-'+str(i),'庭院 · 树冠',u,z_top-.75,-.18*depth/unit,3.29,3.08,5.25,[.067,.11,.068],'prop.tree')
    if observation.get('sky_rgb') is not None:
        # A sky card sits farther away than the whole house. It replaces the arbitrary
        # jagged proxy silhouettes only in the verified residential camera views.
        sky_depth=depth*1.75
        height=sky_depth*h/lens[1,1]
        width_sky=sky_depth*w/lens[0,0]
        box('sky','庭院 · 林间天光',0,0,0,width_sky*2/unit,.2,height*2/unit,
            np.maximum(.15,np.asarray(observation['sky_rgb'])**1.4))
        built[-1]['location']=(cam[:3,3]-cam[:3,2]*sky_depth).tolist()
    if observation.get('canopy'):
        built.extend(_canopy_meshes(observation['canopy'],cam,lens,size,depth,key))
    for i,(u,v,bw,bh) in enumerate(observation.get('shrubs',())):
        shrub_depth=depth*.82
        scale=min(shrub_depth*bw*w/lens[0,0]/1.38,shrub_depth*bh*h/lens[1,1]/.9)
        dims=np.array([1.38,.944271,.9])*scale/unit
        box(f'shrub-{i}','庭院 · 灌木',0,0,0,*dims,[.080,.12,.056],'prop.bush')
        built[-1]['location']=(cam[:3,3]+shrub_depth*(cam[:3,:3]@[(u*w-lens[0,2])/lens[0,0],
                                                               (lens[1,2]-v*h)/lens[1,1],-1.])).tolist()
    support=next((r for r in rows if r['kind']=='BOX' and r['name']=='地面'),None)
    if support:
        # Join the existing near pavement to the measured door sill. Only bridge their
        # difference here; the foreground under the vehicle remains the support surface.
        from scipy.spatial.transform import Rotation
        sz=np.asarray(support['size'])
        base=np.array([[x,y,.5] for x,y in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))])*sz
        base=Rotation.from_euler('xyz',support.get('rotation',(0,0,0))).apply(base)+support['location']
        back=origin-away*.22*unit-up*2.66*unit
        road_z=float(np.median(base[:,2]))
        width_road=unit*(observation['repeated_pane_span']+3.65)
        closest=np.min((back-base)@away)
        distance=max(3.0,closest+.09,abs(road_z-back[2])/.19)
        front=back-away*distance
        front[2]=road_z-.012 if back[2]>=road_z else road_z+.012
        verts=np.array([front-right*width_road*.57,front+right*width_road*.57,
                        back+right*width_road*.50,back-right*width_road*.50])
        xyz=np.vstack([verts,verts-up*.09]);pos=xyz.mean(0)
        built.append(dict(id='driveway-apron',name='住宅 · 车库坡道',kind='HULL',source='paired_residential_facade',
                          set_asset=key+'/apron',size=np.maximum(np.ptp(xyz,axis=0),.01).tolist(),location=pos.tolist(),vertices=(xyz-pos).tolist(),
                          faces=[[0,1,2,3],[7,6,5,4],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]],color=[.23,.22,.195]))
    # Far-field silhouettes are generic meshes that may previously contain the whole facade.
    # Move only their depth along the camera ray, preserving their original camera projection.
    cleared=[]
    for row in rows:
        if row['kind']!='HULL' or row['name'] not in ('远景轮廓','背景占位') or row.get('set_part'):continue
        verts=np.asarray(row['vertices']);pos=np.asarray(row['location'])
        if not len(verts):continue
        from scipy.spatial.transform import Rotation
        xyz=Rotation.from_euler('xyz',row.get('rotation',[0,0,0])).apply(verts)+pos
        z=-(xyz-cam[:3,3])@cam[:3,2];positive=z[z>.05]
        if observation.get('sky_rgb') is not None and len(positive)==len(z):
            # Move the superseded silhouettes behind the calibrated sky surface;
            # keep their editable mesh and projected shape available in the project.
            factor=max(1.,depth*2.25/min(positive))
            if 1<factor<100:
                row.update(location=(cam[:3,3]+factor*(pos-cam[:3,3])).tolist(),vertices=(verts*factor).tolist())
                if 'size' in row:row['size']=(np.asarray(row['size'])*factor).tolist()
                cleared.append(row['id'])
                continue
        if len(positive)!=len(z) or min(positive)>depth+unit*2.7:continue
        uv=(xyz-cam[:3,3])@cam[:3,:3]
        u=lens[0,2]+lens[0,0]*uv[:,0]/z
        v=lens[1,2]-lens[1,1]*uv[:,1]/z
        if u.max()<p[0]+left*pitch or u.min()>p[0]+right_edge*pitch or v.max()<p[1]-wall_top*pitch or v.min()>p[1]+2.75*pitch:continue
        factor=(depth+2.9*unit)/min(positive)
        if not 1<factor<70:continue
        row.update(location=(cam[:3,3]+factor*(pos-cam[:3,3])).tolist(),vertices=(verts*factor).tolist())
        if 'size' in row:row['size']=(np.array(row['size'])*factor).tolist()
        cleared.append(row['id'])
    return built,dict(frame=f,camera_depth_m=round(float(depth),3),door_pitch_px=round(float(pitch),3),
                      door_threshold_z=round(float(origin[2]-2.65*unit),4),moved_anonymous_background=cleared,
                      shared_facade=key,window_groups=2,garage_glazing=6,upper_windows=len(observation['windows']))
