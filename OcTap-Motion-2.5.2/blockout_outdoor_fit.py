"""Conservative outdoor fixtures from masked, calibrated multi-view samples."""
import numpy as np

try:
    from .blockout_spec import primitive
    from . import blockout_verge_trees as trees
except ImportError:
    from blockout_spec import primitive
    import blockout_verge_trees as trees


def _world(camera, lens, x, y, z):
    rays = np.column_stack((x,y,np.ones(len(x)))) @ np.linalg.inv(lens).T
    return (rays*[1,-1,-1]*np.asarray(z).reshape(-1,1)) @ camera[:3,:3].T+camera[:3,3]


def _color(rgb):
    return np.clip(((np.asarray(rgb)/255.+.055)/1.055)**2.4,.018,.80).tolist()


def _body(name, vertices, faces, color, source):
    vertices = np.asarray(vertices,float)
    center = (vertices.min(0)+vertices.max(0))*.5
    return primitive('HULL',name,location=center.tolist(),size=np.ptp(vertices,axis=0).tolist(),
                     vertices=(vertices-center).tolist(),faces=faces,color=color,source=source)


def _blocks(name, parts, color, origin, basis, source):
    # Each closed cuboid uses eight vertices. Keep within the blockout schema.
    verts,faces=[],[]
    for x0,x1,y0,y1,z0,z1 in parts:
        base=len(verts)
        verts.extend([[x,y,z] for z in (z0,z1) for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))])
        for face in ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):
            faces.append([base+i for i in face])
    return _body(name,np.asarray(verts)@basis+origin,faces,color,source)


def _wall_sample(image, depth, mask, lens):
    import cv2
    h,w=mask.shape
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(float)
    vertical=(abs(gray[:,2:]-gray[:,:-2])>20)&mask[:,1:-1]
    support=cv2.GaussianBlur(vertical.mean(axis=1)[:,None],(1,13),2.)[:,0]
    splits=np.flatnonzero(np.diff(np.r_[False,support>.315,False])).reshape(-1,2)
    hits=[]
    for top,base in splits:
        if not (.08*h<top<base<.47*h and .06*h<base-top<.26*h):
            continue
        # A grille above an opaque wall must have regularly spaced dark
        # uprights, a continuous cap, and a quieter low-relief wall below.
        profile=np.median(gray[top:base],axis=0)
        posts=np.array([i for i in range(3,w-3) if profile[i]==min(profile[i-3:i+4])
                        and np.median(profile[i-3:i+4])-profile[i]>16])
        if len(posts)<9 or np.ptp(posts)<.70*w:
            continue
        gaps=np.diff(posts)
        pitch=float(np.median(gaps))
        if not (5<=pitch<.11*w and np.mean(abs(gaps-pitch)<.3*pitch)>.70):
            continue
        cap=abs(gray[2:]-gray[:-2])>20
        if np.max(cap[max(0,top-6):top+6].mean(axis=1))<.46:
            continue
        region=np.s_[base+5:round(base+.21*h)]
        wall=mask[region]
        if wall.mean()<.42 or mask[top:base].mean()<.72 or support[region].mean()>.23:
            continue
        z=depth[region][wall]
        near=float(np.median(z))
        panel=depth[top:base][mask[top:base]]
        if not (.8<near<12. and np.percentile(abs(z-near),80)<.045*near
                and abs(np.median(panel)-near)<.085*near):
            continue
        # A painted stripe on a single flat wall is not a raised open railing.
        rear=np.s_[round(.4*top):top-8]
        if (mask[rear].size==0 or mask[rear].mean()<.10
                or not float(np.median(depth[rear][mask[rear]]))>1.13*near):
            continue
        rgb=np.median(image[region][wall][:,::-1],axis=0)
        upper=image[round(.5*top):top-5,:,::-1].reshape(-1,3)
        behind=np.median(upper,axis=0)
        distinct=np.linalg.norm(behind-rgb)>55 and np.mean(np.linalg.norm(upper-behind,axis=1)<36)>.72
        hits.append((top,base,pitch,near,rgb,behind if distinct else None))
    return hits[0] if len(hits)==1 else None



def _profiles(samples,info,cameras,lenses,origin,basis,stand):
    """Repeated relief strips on the measured plane, no assumed pipe function."""
    import cv2
    wall={f:(cap,sill) for f,cap,sill,*_ in info}
    groups={}
    for t,img,z,valid in samples:
        if t not in wall:
            continue
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(float)
        mask=valid[1:-1]
        support=np.sum(((gray[2:]-gray[:-2])>18)&mask,axis=1)/np.maximum(1,mask.sum(1))
        cap,sill=wall[t]
        h,w=gray.shape
        for i in range(sill+round(.035*h),round(.64*h)):
            if (support[i]<.44 or mask[i].mean()<.45 or support[i]<max(support[i-4:i+5])):
                continue
            height=(_world(cameras[t],lenses[t],[.5*w],[i+1],stand)[0]-origin)@basis[2]
            key=round(height/.04)
            groups.setdefault(key,{})[t]=float(height)
    heights=sorted(float(np.median(list(g.values()))) for g in groups.values() if len(g)>=.58*len(info))
    if 2<=len(heights)<=6 and min(np.diff(heights))>.042:
        return heights
    return []


def _raised(samples,cameras,lenses,roots,floor,labels,context):
    if not (context.get('road') and context.get('fence') and 'wall' in labels and
            not any(context.get(k) for k in ('barrier','markings','parked','facade','entry'))):
        return
    h,w=samples[0][3].shape
    info=[]
    for t,image,z,mask in samples:
        found=_wall_sample(image,z,mask,lenses[t])
        if found is not None:
            info.append((int(t),*found))
    if len(info)<max(4,.68*len(samples)):
        return
    top,base,pitch,depth=np.median([a[1:5] for a in info],axis=0)
    if not np.all(abs(np.array([a[1:5] for a in info])-[top,base,pitch,depth])
                  < [.026*h,.026*h,.16*pitch,.09*depth]):
        return
    axis=-np.median(cameras[:,:3,2],axis=0)
    axis[2]=0.
    axis/=max(1.e-6,np.linalg.norm(axis))
    if np.min(-cameras[:,:3,2]@axis)<.987:
        return
    side=np.cross(axis,[0.,0.,1.])
    basis=np.stack([side,axis,[0.,0.,1.]])
    camera=np.median(cameras[:,:3,3],axis=0)
    # Keep room for a full arm reach behind every root, including the frames
    # outside the samples. Discard the fit if it needs an excessive depth change.
    stand=max(float(depth),float(np.max((roots-camera)@axis))+1.)
    if stand>1.18*depth:
        return
    origin=camera+axis*stand
    origin[2]=floor
    edges=[]
    for t,y0,y1,_,_,_,_ in info:
        pts=_world(cameras[t],lenses[t],[0.,w,w*.5,w*.5],[y0,y0,y0,y1],stand)
        edges.append((pts-origin)@basis.T)
    edges=np.array(edges)
    if np.ptp(edges[:,2:,2],axis=0).max()>.12:
        return
    left=edges[:,0,0].min()-.06
    right=edges[:,1,0].max()+.06
    cap,sill=np.median(edges[:,2:,2],axis=0)
    if not (1.2<sill<3.6 and .25<cap-sill<1.45 and 1.<right-left<18.):
        return
    count=round(w/pitch)
    if not 8<=count<=48:
        return
    trim=min(.030,(right-left)/count*.28)
    source='observed_wall_grille'
    def blocks(name,parts,color):
        return _blocks(name,parts,color,origin,basis,source)
    wall=blocks('沿街墙面',[(left,right,0.,.14,0.,sill)],_color(np.median([a[5] for a in info],axis=0)))
    times=[int(t) for t,*_ in info]
    wall['grille_role']='wall'
    wall['edit_regions']=[['墙面',8,times]]
    rows=[wall]
    relief=[z for z in _profiles(samples,info,cameras,lenses,origin,basis,stand) if .1<z<sill-.04]
    if relief:
        rows.append(blocks('墙面横条',[(left,right,-.039,-.002,y-.017,y+.017) for y in relief],
                           np.clip(np.asarray(wall['color'])*1.25,0.,1.).tolist()))
    ink=[.038,.048,.06]
    rows.append(blocks('墙顶围栏',[(left,right,.028,.087,sill,sill+.021),
                                   (left,right,.028,.087,cap-.032,cap)],ink))
    rows[-1]['grille_role']='rails'
    rows[-1]['edit_regions']=[['下横栏',8,times],['上横栏',8,times]]
    bars=[(x-trim*.5,x+trim*.5,.045,.068,sill+.022,cap-.033)
          for x in np.linspace(left+trim,right-trim,count)]
    for start in range(0,len(bars),16):
        rows.append(blocks('栅格竖杆',bars[start:start+16],ink))
        rows[-1]['grille_role']='uprights'
        rows[-1]['edit_regions']=[[f'立杆 {i+1}',8,times] for i in range(start,min(start+16,count))]
    backs=[a[6] for a in info if a[6] is not None]
    if len(backs)>=.75*len(info):
        # A separate, uniform backdrop seen behind the openings, no guessed building detail.
        high=max(_world(cameras[t],lenses[t],[w*.5],[0.],stand+.48)[0,2]-floor for t,*_ in info)
        rows.append(blocks('后方遮网',[(left-.4,right+.4,.4,.42,0.,high+.1)],_color(np.median(backs,axis=0))))
    rows.extend(_low_plants(samples,cameras,lenses,floor,roots,basis,origin,(right-left)*.5,ring=False))
    return rows,dict(kind=source,exposures=[r[0] for r in info],pitch_px=float(pitch),
                     support_px=[float(top),float(base)],wall_height_m=float(sill),top_m=float(cap),
                     depth_m=float(stand),observed_depth_m=float(depth),bars=count,relief_height_m=relief)

def _low_plants(samples, cameras, lenses, floor, roots, basis, origin, half, *, ring):
    """Build low clusters only inside a measured rim or next to a verified wall."""
    import cv2
    step=min(.48,.18*half) if ring else min(.32,.24*half)
    if step<.16:
        return []
    readings={}
    for t,img,z,mask in samples:
        hue,sat,val=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
        active=(hue>=23)&(hue<=85)&(sat>=38)&(val>=30)&mask
        edges=cv2.Canny(cv2.GaussianBlur(img,(3,3),0),35,70)>0
        y,x=np.nonzero(active&(cv2.blur(edges.astype('f'),(7,7))>.14))
        if len(x)<50:
            continue
        p=(_world(cameras[t],lenses[t],x,y,z[y,x])-origin)@basis.T
        choose=(p[:,2]>.12)&(p[:,2]<1.06)
        if ring:
            choose&=np.linalg.norm(p[:,:2],axis=1)<half-.11
        else:
            choose&=(abs(p[:,0])<half)&(p[:,1]>-1.05)&(p[:,1]<-.045)
        p=p[choose]
        x,y=x[choose],y[choose]
        if len(p)<30:
            continue
        bins=np.rint(p[:,:2]/step).astype(int)
        if not ring:
            bins[:,1]=-1
        for ij in np.unique(bins,axis=0):
            center=ij*step
            if ring and (np.linalg.norm(center)>half-step*.62-.12 or np.linalg.norm(center)<.32*half):
                continue
            take=np.all(bins==ij,axis=1)
            if take.sum()<12 or np.ptp(p[take,2])<.12 or np.ptp(p[take,1])<.055:
                continue
            high=float(np.percentile(p[take,2],83))
            color=np.median(img[y[take],x[take],::-1],axis=0)
            readings.setdefault(tuple(ij),[]).append((high,color,int(t)))
    clusters=[]
    for ij,measure in sorted(readings.items()):
        if len(measure)<max(3,.5*len(samples)):
            continue
        x,y=np.array(ij)*step
        if not ring:
            y=-step*.59
        center=origin+x*basis[0]+y*basis[1]
        if np.linalg.norm(roots[:,:2]-center[:2],axis=1).min()<.53+step*.52:
            continue
        heights,colors,times=zip(*measure)
        high=float(np.median(heights))
        if np.ptp(heights)>.43:
            continue
        clusters.append((center,high,np.median(colors,axis=0),list(times)))
    if not 3<=len(clusters)<=48:
        return []
    rows=[]
    for start in range(0,len(clusters),6):
        verts,faces,tints=[],[],[]
        regions=[]
        for center,high,tint,times in clusters[start:start+6]:
            regions.append([f'灌丛 {start+len(regions)+1}',19,times])
            first=len(verts)
            tints.append(tint)
            for level,girth in ((0.,.30),(.46,.49),(.89,.35)):
                for angle in np.arange(6)*np.pi/3:
                    delta=np.cos(angle)*basis[0]+np.sin(angle)*basis[1]
                    verts.append(center+delta*step*girth+[0.,0.,high*level])
            verts.append(center+[0.,0.,high])
            faces.append(list(range(first+5,first-1,-1)))
            for i in range(6):
                a,b=first+i,first+(i+1)%6
                faces.extend([[a,b,b+6,a+6],[a+6,b+6,b+12,a+12],[a+12,b+12,first+18]])
        rows.append(_body('花坛低灌丛' if ring else '墙根低灌丛',verts,faces,
                          _color(np.median(tints,axis=0)), 'bed_vegetation' if ring else 'observed_wall_grille'))
        rows[-1]['edit_regions']=regions
    return rows

def _path_frame(t,img,z,known,camera,lens,far):
    """Look for a genuine distant gap with two nearer flanks and rising pavement."""
    import cv2
    h,w=known.shape
    y,x=np.mgrid[:h,:w]
    distant=known&(y>.28*h)&(y<.55*h)&(z>max(3*far,16.))
    if distant.sum()<.012*h*w:
        return
    u=np.percentile(x[distant],[8,50,92])
    if not (.13*w<u[0]<u[2]<.87*w and .065*w<u[2]-u[0]<.34*w):
        return
    for region in (x<u[0]-.08*w,x>u[2]+.08*w):
        edge=known&region&(y>.27*h)&(y<.48*h)
        if edge.sum()<.018*h*w or np.median(z[edge])>.64*np.median(z[distant]):
            return
    world=_world(camera,lens,x[distant],y[distant],z[distant])
    forward=np.median(world,axis=0)-camera[:3,3]
    forward[2]=0.
    forward/=max(np.linalg.norm(forward),1.e-8)
    _,sat,val=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
    road=known&(sat<45)&(val>63)&(val<197)&(y>.37*h)&(z>.6*far)&(z<2.75*far)&(abs(x-u[1])<.28*w)
    if road.sum()<.068*h*w:
        return
    p=_world(camera,lens,x[road],y[road],z[road])
    A=np.c_[p[:,:2],np.ones(len(p))]
    ok=np.ones(len(p),bool)
    for _ in range(4):
        coef=np.linalg.lstsq(A[ok],p[ok,2],rcond=None)[0]
        residual=abs(A@coef-p[:,2])
        ok=residual<np.percentile(residual,70)+1.e-6
    grade=coef[:2]@forward[:2]
    if not (.028<grade<.17 and np.median(residual)<.055
            and np.ptp(p[ok]@forward)>4. and np.ptp(p[ok]@np.cross(forward,[0.,0.,1.]))>2.):
        return
    color=np.median(img[road][ok,::-1],axis=0)
    return forward,grade,color,float(np.median(z[distant]))


def _frontage(samples,cameras,lenses,far,basis,origin):
    """A longitudinal vertical plane on one side, supported across views."""
    import cv2
    panels=[]
    for t,img,z,m in samples:
        hue,sat,val=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
        h,w=m.shape
        valid=m&(z>far)&(z<3.*far)&~((hue>=30)&(hue<87)&(sat>27))&(val>35)
        valid[h//2:]=False
        y,x=np.nonzero(valid)
        if len(x)<.05*h*w:
            continue
        p=(_world(cameras[t],lenses[t],x,y,z[y,x])-origin)@basis.T
        modes,counts=np.unique(np.rint(p[:,0]/.45)*.45,return_counts=True)
        mode=modes[np.argmax(counts)]
        selected=abs(p[:,0]-mode)<.52
        if selected.sum()<.067*h*w or np.ptp(x[selected])<.15*w or abs(mode)<2.:
            continue
        points=p[selected]
        a,b=np.percentile(points,[7,93],axis=0)
        if b[1]-a[1]<2.65 or b[2]-a[2]<1.6 or b[2]>12.:
            continue
        panels.append((np.median(points[:,0]),a[1],b[1],b[2],np.median(img[y[selected],x[selected],::-1],axis=0)))
    if len(panels)<max(4,.63*len(samples)):
        return
    q=np.array([row[:4] for row in panels])
    x,near,end,top=np.median(q,axis=0)
    if np.ptp(q[:,0])>.27*abs(x) or np.ptp(q[:,3])>1.1:
        return
    return x,near,end,top,_color(np.median([r[4] for r in panels],axis=0))



def _screen(samples,cameras,lenses,far,basis,origin,wall):
    """A coloured, slatted panel measured on an already verified facade."""
    import cv2
    groups={}
    for t,img,z,m in samples:
        h,w=m.shape
        hue,sat,val=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(float)
        y,x=np.nonzero(m&(z>far)&(z<3*far)&(sat>77)&(val>30)&(val<160))
        points=(_world(cameras[t],lenses[t],x,y,z[y,x])-origin)@basis.T
        on=np.abs(points[:,0]-wall)<.67
        valid=np.zeros_like(m,bool)
        valid[y[on],x[on]]=True
        band=np.rint(hue/15).astype(int)%12
        for key in np.unique(band[valid]):
            colour=valid&(band==key)
            clean=cv2.morphologyEx(colour.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            for u,v,wide,tall,area in cv2.connectedComponentsWithStats(clean)[2][1:]:
                if (area<.009*h*w or wide<.105*w or area<.58*wide*tall or tall<15
                        or v==0 or u==0 or u+wide>=w or not .72<wide/tall<4.2):
                    continue
                profile=np.median(gray[v+5:v+tall-5,u:u+wide],axis=0)
                lows=[i for i in range(2,wide-2) if profile[i]==min(profile[i-2:i+3]) and
                      np.median(profile[i-2:i+3])-profile[i]>4.]
                if len(lows)<7 or np.ptp(lows)<.53*wide:
                    continue
                yy,xx=np.nonzero(colour[v:v+tall,u:u+wide])
                yy+=v
                xx+=u
                hits=(_world(cameras[t],lenses[t],xx,yy,z[yy,xx])-origin)@basis.T
                low,high=np.percentile(hits,[5,95],axis=0)
                if high[0]-low[0]>.5 or high[2]-low[2]<.34:
                    continue
                groups.setdefault(int(key),{})[int(t)]=([low[1],high[1],low[2],high[2],len(lows)],
                                                        np.median(img[yy,xx,::-1],axis=0))
    options=[group for group in groups.values() if len(group)>=max(4,.63*len(samples))]
    if len(options)!=1:
        return
    measures,rgb=zip(*options[0].values())
    near,end,low,high,count=np.median(measures,axis=0)
    if not (.7<end-near<6. and np.ptp(np.asarray(measures)[:,2:4],axis=0).max()<.25 and count<15):
        return
    return near,end,low,high,round(count),_color(np.median(rgb,axis=0)),list(options[0])

def _lane(samples,cameras,lenses,frame,floor,limits,labels,context,cancel):
    if (context or not labels.intersection({'buildings','building','house','houses'})
            or not labels.intersection({'tree','trees','canopy'}) or
            labels.intersection({'wall','garage','gate','bleachers','playground','mountains','field'})):
        return
    far=float(np.max(limits))
    survey=[]
    for t,img,z,m in samples:
        measure=_path_frame(t,img,z,m,cameras[t],lenses[t],far)
        if measure:
            survey.append((int(t),*measure))
    if len(survey)<max(4,.6*len(samples)):
        return
    forward=np.median([r[1] for r in survey],axis=0)
    forward/=max(np.linalg.norm(forward),1.e-7)
    side=np.cross(forward,[0.,0.,1.])
    if min(r[1]@forward for r in survey)<.987 or np.min(-cameras[:,:3,2]@forward)<.88:
        return
    basis=np.stack([side,forward,[0.,0.,1.]])
    origin=np.array([*np.median(cameras[:,:2,3],axis=0),floor])
    facade=_frontage(samples,cameras,lenses,far,basis,origin)
    if not facade:
        return
    xwall,start,end,high,color=facade
    grade=float(np.median([s[2] for s in survey]))
    # Independent depth protection in every original camera. Nothing added
    # here may enter a previously reserved actor envelope.
    def safe(verts):
        verts=np.asarray(verts)
        front=-np.einsum('tvc,tc->tv',verts[None]-cameras[:,None,:3,3],cameras[:,:3,2])
        return bool(np.all(front.min(axis=1)>limits))
    registered=trees._registered(samples,frame,cameras,lenses,far,cancel)
    if registered is None:
        return
    x,y,stable,views=registered
    z=next(sample[2] for sample in samples if sample[0]==frame)
    groups=[]
    for take in trees._crowns(x,y,stable,*z.shape):
        found=trees._appearance(take,views)
        if not found:
            continue
        rgb,frames=found
        u,v=x[take],y[take]
        depth=float(np.median(z[v,u]))
        shape=trees._volume(u,v,depth,cameras[frame],lenses[frame],floor)
        if not shape:
            continue
        center,vertices,faces=shape
        xyz=np.array(vertices)+center
        local=(xyz-origin)@basis.T
        pos=(center-origin)@basis.T
        if (abs(pos[0])<1. or np.min((xwall-local[:,0])*np.sign(xwall))<.07
                or not safe(xyz)):
            continue
        groups.append((pos,xyz,faces,rgb,frames))
    if not groups or not (min(g[0][0] for g in groups)<-1. and max(g[0][0] for g in groups)>1.):
        return
    # Fit the remote pavement to its observed grade. Leave the entire
    # foreground and all actor contacts on the original flat floor.
    edge0=min(xwall,min(r[0][0] for r in groups))-.35
    edge1=max(xwall,max(r[0][0] for r in groups))+.35
    front=far
    while front<far+3. and not safe(np.array([[edge0,front,0.],[edge1,front,0.]])@basis+origin):
        front+=.15
    distant=min(55.,np.median([r[4] for r in survey]))
    if front>=far+3. or distant-front<8. or min(g[0][1] for g in groups)<front+.6:
        return
    def rise(d):
        return max(0.,d-front)*grade
    rows=[]
    source='observed_open_street'
    lane_left=max(g[0][0] for g in groups if g[0][0]<0.)+.23
    lane_right=min(g[0][0] for g in groups if g[0][0]>0.)-.23
    if lane_right-lane_left<2.2:
        return
    for pos,xyz,faces,rgb,frames in groups:
        dz=rise(pos[1])+.078
        if dz>=np.min(xyz[8:16,2])-floor-.18:
            return
        for i in range(8):
            xyz[i,2]+=rise((xyz[i]-origin)@forward)+.078
        rows.append(_body('树冠与树干',xyz,faces,rgb,source))
        rows[-1]['edit_regions']=[['树干',16,frames],['树冠',len(xyz)-16,frames]]
    pane=[min(xwall,xwall+.15*np.sign(xwall)),max(xwall,xwall+.15*np.sign(xwall))]
    # A single supported building edge, never a mirrored second facade.
    for d in np.arange(start,end-.9,.12):
        if safe(np.array([[u,d,h] for u in pane for h in (0.,high)])@basis+origin):
            start=d
            break
    skin=_blocks('临街建筑立面',[(*pane,start,end,0.,high)],color,origin,basis,source)
    verts=np.array(skin['vertices'])+skin['location']
    if not safe(verts) or end-start<1.85:
        return
    rows.append(_body(skin['name'],verts,skin['faces'],color,source))
    panel=_screen(samples,cameras,lenses,far,basis,origin,xwall)
    confirmed=[]
    if panel:
        a,b,bottom,top,count,tint,frames=panel
        if start<a<b<end and high>top>bottom>rise(b)+.1:
            sign=np.sign(xwall)
            xx=sorted([xwall-.015*sign,xwall-.085*sign])
            yy=sorted([xwall-.088*sign,xwall-.125*sign])
            parts=[(*xx,a,b,bottom,top)]
            for point in np.linspace(a+.05,b-.05,count):
                parts.append((*yy,point-.022,point+.022,bottom,top))
            slats=_blocks('临街栅板',parts,tint,origin,basis,source)
            if safe(np.array(slats['vertices'])+slats['location']):
                slats['edit_regions']=[['背板',8,frames]]+[[f'栅条 {i+1}',8,frames] for i in range(count)]
                rows.append(slats)
                confirmed=frames
    road_color=_color(np.median([r[3] for r in survey],axis=0))
    for a,b,height,name in ((edge0,lane_left,.078,'左侧路缘'),(lane_left+.002,lane_right-.002,.008,'远处路面'),
                            (lane_right,edge1,.078,'右侧路缘')):
        tint=road_color if height<.02 else np.clip(np.array(road_color)*1.36,0.,.85).tolist()
        lane=_blocks(name,[(a,b,front,distant,-.04,height)],tint,origin,basis,source)
        verts=np.array(lane['vertices'])+lane['location']
        verts[6:8,2]+=rise(distant)
        if not safe(verts):
            return
        rows.append(_body(lane['name'],verts,lane['faces'],tint,source))
        times=[int(t) for t,*_ in survey]
        rows[-1]['edit_regions']=[['路基',4,times],['上表面',4,times]]
    return rows,dict(kind=source,exposures=[r[0] for r in survey],grade=grade,road_depth_m=float(distant),
                     street_direction=forward.tolist(),side_m=float(xwall),panel_exposures=confirmed,tree_evidence=[g[4] for g in groups])


def fit(samples,layout,shot,objects,evidence,cameras,lenses,floor,actors,limits,cancel):
    if (layout.get('setting')!='outdoor' or layout.get('space')!='open_ground'
            or layout.get('framing')!='wide' or layout.get('ceiling')!='open'
            or len({t for t,*_ in samples})<5 or not len(actors) or evidence.get('structures')
            or any(shot.get(k) for k in ('vehicle_observations','detail_proxy','hand_detail','stack_contact'))
            or not np.isfinite(floor) or not np.isfinite(cameras).all() or not len(cameras)
            or not objects or not all(len(s)==4 for s in samples)):
        return
    roots=np.asarray(actors)
    lenses=np.broadcast_to(lenses,(len(cameras),3,3))
    if (roots.ndim!=2 or roots.shape[1]!=3 or not np.isfinite(roots).all() or
            not np.isfinite(lenses).all() or np.any(abs(np.linalg.det(lenses))<1.e-7)
            or not len(limits) or not np.isfinite(limits).any()):
        return
    labels={str(name).lower() for name in layout.get('landmarks') or ()}
    context=shot.get('street_context') or {}
    edge=evidence.get('planting_edge')
    if edge and len(objects)<15 and objects[-1]['name']=='花坛边缘' and evidence.get('open_canopy'):
        radius=edge['radius_m']
        center=np.asarray(objects[-1]['location'])
        if np.linalg.norm(roots[:,:2]-center[:2],axis=1).min()<radius+.45:
            return
        plants=_low_plants(samples,cameras,lenses,floor,roots,np.eye(3),center,radius,ring=True)
        if plants:
            for row in plants:
                row['source']='open_canopy'
            return objects+plants,dict(kind='observed_planting',fragments=len(plants))
        return
    if (len(objects)!=2 or objects[1]['name']!='远景轮廓' or objects[1]['kind']!='HULL'
            or evidence.get('open_canopy') or objects[0]['name']!='地面'):
        return
    result=None
    if layout.get('far_boundary')=='wall' and layout.get('camera')=='static':
        result=_raised(samples,cameras,lenses,roots,floor,labels,context)
    elif layout.get('far_boundary')=='continues':
        result=_lane(samples,cameras,lenses,evidence['sample_frame'],floor,limits,labels,context,cancel)
    if not result:
        return
    parts,proof=result
    return [objects[0],*parts],proof
