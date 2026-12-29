"""Street boundaries and crossings, inferred per camera from source-only observations."""
import math
import re

import numpy as np


def _layout(row):
    layout=row.get('layout') or {}
    if layout.get('setting') not in ('outdoor','mixed') or layout.get('space')!='open_ground':
        return {}
    words=' '.join(str(v).lower() for v in (layout.get('landmarks') or ()))
    road=bool(re.search(r'\b(road|street|avenue|sidewalk|pavement|crosswalk)\b',words))
    wall=bool(re.search(r'\b(buildings?|houses?|shops?|facades?)\b',words))
    fence=bool(re.search(r'\b(fences?|barriers?|hoarding)\b',words))
    return dict(road=road,facade=wall,fence=fence,landmarks=words) if road or fence else {}


def _street_fronts(context, sid, objects):
    """A house beside a road does not establish two parallel rows of shops."""
    if not context.get('facade') or context.get('open_verge_frames'):
        return False
    # Prefer the measured set actually installed in this view. An adjacent
    # camera's garage, or one removed by the mesh budget, is not evidence.
    for obj in objects:
        if (obj.type == 'MESH' and str(obj.get('octap_blockout_shot')) == str(sid)
                and not obj.hide_render
                and re.fullmatch(r'residential-garage-[^/]+/siding', obj.get('octap_set_asset') or '')):
            return False
    words = context.get('landmarks', '').lower()
    residential = re.search(r'\b(houses?|residential|garages?|driveways?)\b', words)
    frontage = re.search(r'\b(shops?|storefronts?|facades?|buildings?)\b', words)
    return not residential or bool(frontage)


def _dashes(image,min_width=.071):
    import cv2
    # Detect several distinct low-chroma bright dashes below the horizon.
    h,w=image.shape[:2]
    b,g,r=cv2.split(cv2.resize(image,(640,round(640*h/w))).astype(np.int16))
    h,w=g.shape
    mask=((np.minimum(np.minimum(b,g),r)>128) & (np.maximum(np.maximum(b,g),r)-np.minimum(np.minimum(b,g),r)<64))
    mask[:int(h*.52)]=False
    opened=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_OPEN,np.ones((2,13),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(opened)
    spans=[]
    for x,y,width,height,area in stats[1:]:
        if width>max(7*height,min_width*w) and area>.46*width*height:
            spans.append([float(x/w),float((y+height*.5)/h),float((x+width)/w)])
    return spans


def _bands(image):
    spans=_dashes(image)
    if len(spans)<3:
        return None
    spans=np.array(spans)
    support=[spans[(spans[:,0]<x)&(spans[:,2]>x)] for x in np.arange(.05,.96,.025)]
    band=max(support,key=len)
    if len(band)<3 or np.ptp(band[:,1])<.032:
        return None
    return [round(float(v),5) for v in (np.min(band[:,0]),np.median(band[:,1]),np.max(band[:,2]),len(band))]


def _entry_paint(cap,scans,step,cancel):
    """Trace the first partial dash back from a confirmed multi-band crossing."""
    import cv2
    start,a,_,b,_ = scans[0]
    first = max(1,start-step)
    if start-first<4:
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES,first-1)
    run = []
    interval=max(1,(start-first)//12)
    for f in range(first,start):
        if not cap.grab():
            break
        if (start-f)%interval:
            continue
        cancel()
        ok,img=cap.retrieve()
        if not ok:
            break
        xspan = b-a
        partial = [y for x,y,u in _dashes(img,.042)
                   if y>.71 and min(u,b)-max(x,a)>.10*xspan]
        if partial:
            run.append((f,min(partial)))
        else:
            run=[]
    if len(run)>=2 and run[-1][1]<=run[0][1]+.015:
        return run[0][0]
    return None


def _barrier(image):
    """A row of repeated colour panels on a light rail with a coherent slope."""
    import cv2
    h, w = image.shape[:2]
    b,g,r = cv2.split(cv2.resize(image, (640,round(640*h/w))).astype(np.int16))
    h,w = g.shape
    high,low = np.maximum(np.maximum(r,g),b),np.minimum(np.minimum(r,g),b)
    paint = ((high-low>34) & (high>68) & (high-low>.39*high)).astype(np.uint8)
    paint[:int(.32*h)] = 0
    paint[int(.78*h):] = 0
    stats = cv2.connectedComponentsWithStats(paint)[2][1:]
    # Reject edges of clothing and isolated highlights.
    parts = np.asarray([(x+dx*.5,y+dy*.5,dx,dy) for x,y,dx,dy,n in stats
                        if .007*h<dy<.12*h and 2<=dx<.081*w and .22<dx/dy<1.65
                        and n>.48*dx*dy and n>=10],float)
    if len(parts)<5 or len(parts)>630:
        return None
    brightest = np.minimum(np.minimum(b,g),r)
    best = None
    for anchor in parts[::max(1,len(parts)//140)]:
        row = parts[(np.abs(parts[:,1]-anchor[1])<anchor[3]*1.28)
                    & (parts[:,3]>.58*anchor[3]) & (parts[:,3]<1.6*anchor[3])]
        if len(row)<5:
            continue
        ordered = row[np.argsort(row[:,0])]
        sub = np.split(ordered,np.flatnonzero(np.diff(ordered[:,0])>4.5*anchor[3])+1)
        group = max(sub,key=len)
        if len(group)<5 or (best is not None and len(group)<=best[0]):
            continue
        x,y,dx,dy = group.T
        if np.ptp(x)<.069*w:
            continue
        slope,offset = np.polyfit(x,y,1)
        if abs(slope)>.35 or np.median(abs(y-slope*x-offset))>.38*np.median(dy):
            continue
        ix,iy=x.astype(int),y.astype(int)
        pigment=np.stack([r[iy,ix],g[iy,ix],b[iy,ix]],axis=1)
        tint=np.median(pigment,axis=0)
        if np.mean(np.linalg.norm(pigment-tint,axis=1)<52.)<.72:
            continue
        # A coloured patch without an adjacent light rail is insufficient.
        yy,xx = np.mgrid[0:h, int(x.min()):int(x.max())+1]
        line = slope*xx+offset
        fill = brightest[yy,xx][np.abs(yy-line)<np.median(dy)]
        if not len(fill) or np.mean(fill>121)<.22:
            continue
        near = -1 if x.mean()<.35*w else 1 if x.mean()>.65*w else 0
        # The basal edge converges more quickly than the upper panel row.
        tip = (y+2.35*dy)
        edge = np.polyfit(x,tip,1)[0]
        best = (len(group),near,float(np.clip(edge,-.4,.4)),
                round(float(np.median(y)/h),5),round(float(np.ptp(x)/w),5),*tint)
    return best


def _entry_color(image):
    """Colour of a tall, solid facade opening near a frame edge."""
    import cv2
    h,w = image.shape[:2]
    small = cv2.resize(image,(480,round(h*480/w)))
    hsv = cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    mask = ((hsv[:,:,1]>105)&(hsv[:,:,2]>45)).astype(np.uint8)
    h,w = mask.shape
    opened = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,3),np.uint8))
    candidates = []
    for x,y,dx,dy,n in cv2.connectedComponentsWithStats(opened)[2][1:]:
        m = (x+dx*.5)/w
        if (abs(m-.5)<.29 or dy<.25*h or dx<.015*w or dy/dx<1.75
                or dx>.16*w or n<.35*dx*dy or y>.42*h):
            continue
        rgb = small[y:y+dy,x:x+dx][opened[y:y+dy,x:x+dx]>0][:,::-1]
        candidates.append((n, -1 if m<.5 else 1, np.median(rgb,axis=0)))
    return max(candidates,key=lambda c:c[0]) if candidates else None


def _entry_plan(patches,barrier):
    if not barrier or not barrier.get('side'):
        return None
    patches = [(f,rgb) for f,(_,side,rgb) in patches if side==-barrier['side']]
    if len(patches)<3:
        return None
    rgb = np.asarray([c for _,c in patches])
    median = np.median(rgb,axis=0)
    stable = [f for f,c in patches if np.linalg.norm(c-median)<25.]
    if len(stable)<3:
        return None
    tint = np.clip((median/255.)**1.95*1.48,.008,.82)
    return dict(rgb=tint.round(4).tolist(),frames=stable)


def _parked_edge(shot,width):
    """Only a stationary vehicle persisting at the edge can orient the curb."""
    options = []
    for item in shot.get('object_tracks',()):
        if item.get('motion')!='static' or item.get('label') not in ('car','suv','van','truck'):
            continue
        boxes = [s['box'] for s in item.get('samples',()) if s.get('confidence',0)>.5 and s.get('box')]
        if len(boxes)<3 or 'id' not in item or width<=1.:
            continue
        x,_,u,_ = np.median(boxes,axis=0)/width
        center = .5*(x+u)
        if u-x>.11 and abs(center-.5)>.18:
            options.append((float(u-x),dict(side=-1 if center<.5 else 1,track=item['id'],
                    center=round(float(center),4))))
    return max(options,key=lambda row:row[0])[1] if options else None


def _rail_plan(rows):
    if len(rows)<2:
        return None
    values = np.asarray(rows,float)
    side = int(np.sign(np.median(values[:,2])))
    good = values[values[:,2]==side]
    if len(good)<2 or len(good)<.52*len(values):
        return None
    tint = np.median(good[:,6:9],axis=0)
    rgb = np.clip((tint/255.)**1.72*1.55,.018,.75).round(4).tolist()
    return dict(side=side,rgb=rgb,bearing=round(float(np.median(good[:,3])),4),
                center=round(float(np.median(good[:,4])),4),
                frames=good[:,0].astype(int).tolist())


def _open_verge(image):
    """Require irregular foliage and open sky without a continuous architectural edge."""
    import cv2
    try:
        from .previs_exterior import _open_edges
    except ImportError:
        from previs_exterior import _open_edges
    h,w=image.shape[:2]
    resized=cv2.resize(image,(320,max(1,round(320*h/w))),interpolation=cv2.INTER_AREA)
    edge_mask=np.zeros(resized.shape[:2],bool)
    n=round(.42*len(resized))
    if n<24:
        return False
    edge_mask[:n]=True
    edge=_open_edges(resized,edge_mask)
    if edge is None:
        return False
    b,g,r=cv2.split(resized[:n].astype('f4'))
    green=(g>r*1.03)&(g>b*1.02)&(g>30)
    sky=(b>r+9)&(b>=g)&(g>160)
    return bool(green.mean()>.16 and sky.mean()>.065 and np.mean(edge[:n]>0)>.115)


def observe(data,cancel,retake=None):
    rows=(data.get('scene_continuity') or {}).get('performance_candidates',{}).get('shots',())
    context={str(s['shot']):_layout(s) for s in rows}
    places=(data.get('scene_continuity') or {}).get('places',{})
    cap=None
    try:
        for shot in data['shots']:
            sid=str(shot['id'])
            if retake and str(retake)!=sid:
                continue
            shot.pop('street_context',None)
            plan=context.get(sid)
            if not plan:
                continue
            nearby=[str(n) for members in places.values() if isinstance(members,list)
                    and sid in map(str,members) for n in members]
            if not (plan['road'] and (plan['facade'] or plan['fence'])) and not (
                    plan['fence'] and any(context.get(s,{}).get('road') for s in nearby)):
                continue
            shot['street_context']=plan
            parked=_parked_edge(shot,data.get('width') or 1)
            if parked and plan['fence'] and plan['road']:
                plan['parked']=parked
            import cv2
            if not data.get('source'):
                continue
            if cap is None:
                cap=cv2.VideoCapture(data['source'])
            if not cap.isOpened():
                continue
            times=np.unique(np.linspace(shot['first'],shot['end']-1,18).astype(int))
            panels,scans,patches=[],[],[]
            open_frames=[]
            trees=re.search(r'\b(trees?|canopy|woodland|foliage|vegetation)\b',plan['landmarks'])
            shops=re.search(r'\b(shops?|storefronts?|facades?|doors?|houses?|windows?)\b',plan['landmarks'])
            for t in times:
                cancel()
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(t))
                ok,img=cap.read()
                if ok:
                    panel=_barrier(img) if img is not None else None
                    if img is not None and plan['facade'] and not plan['fence']:
                        if trees and not shops and _open_verge(img):
                            open_frames.append(int(t)+1)
                        colour=_entry_color(img)
                        if colour:
                            patches.append((int(t)+1,colour))
                    if panel:
                        panels.append([int(t)+1,*panel])
                    band=_bands(img) if not plan['fence'] else None
                    if band:
                        scans.append([int(t)+1]+band)
            rail=_rail_plan(panels)
            if rail:
                plan['barrier']=rail
            if len(scans)>=2 and ('crosswalk' in plan['landmarks'] or max(v[-1] for v in scans)>=4):
                plan['markings']=scans
                if _onset(scans,shot['first']+1,shot['end']):
                    frame=_entry_paint(cap,scans,int(times[1]-times[0]),cancel)
                    if frame:
                        plan['paint_entry']=frame
                entry=_entry_plan(patches,rail)
                if entry:
                    plan['entry']=entry
            if (not rail and not plan.get('markings') and not parked
                    and len(open_frames)>=max(4,.7*len(times))):
                plan['open_verge_frames']=open_frames
    finally:
        if cap is not None:
            cap.release()


def _crossing(scene,camera,level,frame,x,y):
    from mathutils import Vector
    scene.frame_set(frame)
    bounds=camera.data.view_frame(scene=scene)
    low,high=[op(v.x for v in bounds) for op in (min,max)]
    bottom,top=[op(v.y for v in bounds) for op in (min,max)]
    ray=camera.matrix_world.to_3x3()@Vector((low+x*(high-low),top+y*(bottom-top),bounds[0].z))
    origin=camera.matrix_world.translation
    if ray.z>=-.001 or level>origin.z:
        return None
    point=origin+ray*((level-origin.z)/ray.z)
    return point if 1.5<(point-origin).length<21. else None


def _strip(block,name,tag,polygon,z,h,color):
    """Extrude a curb or a pavement along a planar outline, sharing the real arc."""
    x,y = np.asarray(polygon).mean(0)
    obj = block(name,tag,x,y,z+h*.5,(1.,1.,1.),color)
    path = list(polygon)
    n = len(path)
    if sum(a*d-b*c for (a,b),(c,d) in zip(path,path[1:]+path[:1]))<0:
        path.reverse()
    verts = [(u-x,v-y,t) for t in (-h*.5,h*.5) for u,v in path]
    faces = [tuple(reversed(range(n))),tuple(range(n,2*n))]
    faces.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
    obj.data.clear_geometry()
    obj.data.from_pydata(verts,[],faces)
    obj.data.update()
    return obj


def _series(block,name,tag,x,y,z,size,count,pitch,tint,angle=0.):
    """One editable object for a run of posts, in a shared local basis."""
    obj = block(name,tag,x,y,z,size,tint,angle)
    if count>1:
        mesh = obj.data
        coords = [v.co.copy() for v in mesh.vertices]
        topology = [tuple(p.vertices) for p in mesh.polygons]
        verts = [(v.x+(i-(count-1)*.5)*pitch,v.y,v.z) for i in range(count) for v in coords]
        faces = [tuple(idx+i*len(coords) for idx in face) for i in range(count) for face in topology]
        mesh.clear_geometry()
        mesh.from_pydata(verts,[],faces)
        mesh.update()
    return obj


def _hoarding(block,a,b,sign,barrier):
    """White barrier follows the line in front of the temporary wall."""
    x,y = (np.array(a)+np.array(b))*.5
    dx,dy = b[0]-a[0],b[1]-a[1]
    length = math.hypot(dx,dy)
    angle = math.atan2(dy,dx)
    c,s = dx/length,dy/length
    def lane(label,tag,d,z,size,count,tint):
        return _series(block,label,tag,x-sign*d*s,y+sign*d*c,z,
                       size,count,length/count,tint,angle)
    cream = (.81,.84,.88)
    accent = tuple(barrier.get('rgb',(.3,.34,.4)))
    joints = max(2, round(length/1.28))
    boards = max(5, round(length/.42))
    lane('围挡板','fence',.58,1.63,(length,.14,3.26),1,(.265,.19,.142))
    lane('面板接缝','joint',.50,1.63,(.03,.045,3.26),joints,(.125,.103,.092))
    lane('路侧压边','curb',.20,.061,(length,.86,.122),1,(.36,.39,.41))
    lane('护栏上横梁','rail',0.,.858,(length,.084,.222),1,cream)
    lane('护栏下横梁','rail',0.,.27,(length,.084,.123),1,cream)
    lane('护栏竖杆','post',0.,.54,(.041,.052,.418),boards*3,cream)
    lane('支承柱','post',0.,.57,(.059,.072,.896),joints,cream)
    lane('上横梁色标','rail',-.052,.858,(.209,.021,.179),boards,accent)
    lane('下横梁色标','rail',-.052,.27,(.18,.021,.06),boards,accent)


def _return(block,context,behind):
    barrier = context['barrier']
    side = barrier['side']
    parked = context.get('parked')
    if not (side and parked and parked['side']==-side and abs(barrier['bearing'])>.04):
        depth = behind+1.48
        skew = float(np.clip(-barrier['bearing']*6.,-.82,.82))
        _hoarding(block,(-6.,depth-skew),(6.,depth+skew),1,barrier)
        return
    # The vehicle and the barrier occupy opposite sides. Leave the opening
    # between them, with the far end of the rail nearest the vanishing point.
    depth = max(behind+2.05,6.7)
    recession = float(np.clip(6.7+32*abs(barrier['bearing']),7.,13.))
    _hoarding(block,(-side*3.48,depth+recession),(side*6.1,depth),side,barrier)
    block('街口远楼','facade',-side*4.,depth+recession+3.,3.6,(14.,.34,7.2),(.54,.58,.59))
    for z in (1.48,4.2,6.45):
        _series(block,'楼窗','opening',-side*4.,depth+recession+2.79,z,
                (.92,.09,1.37),9,1.52,(.105,.18,.23))
    # The inner sidewalk turns away from the speaker and towards the parked car.
    pts = [(side*(.64-2.16*t*t),.6+7.3*t) for t in np.linspace(0.,1.,17)]
    rim = [(x+side*.14,y) for x,y in pts]
    _strip(block,'街角路缘','curb',pts+rim[::-1],0.,.052,(.6,.63,.65))
    _strip(block,'街角人行道','walk',pts+[(-side*7.,pts[-1][1]),(-side*7.,.6)],
           0.,.013,(.32,.37,.4))
    block('路侧短柱','bollard',-side*1.56,6.35,.37,(.11,.11,.74),(.071,.089,.10))
    block('柱帽','cap',-side*1.56,6.35,.745,(.153,.153,.07),(.53,.59,.61))


def _onset(scans,first,last):
    """A single frame at a cut or a static crossing cannot imply a tracking move."""
    if len(scans)<3 or last-first<8 or scans[0][0]-first<.25*(last-first):
        return None
    if last-scans[-1][0]>.14*(last-first):
        return None
    if scans[0][2]<.72 or scans[0][2]-scans[-1][2]<.028:
        return None
    if np.ptp([v[2] for v in scans])>.26:
        return None
    return scans[0][0]


def _approach(scene,camera,level,origin,c,s,shot,context):
    scans = context['markings']
    values = np.asarray(scans,float)
    # People can split one white band into two. Use several frames, always
    # anchoring to the farthest visible stripe rather than the nearest foot.
    aim = float(np.median((values[:,1]+values[:,3])*.5))
    first, last = shot['first']+1,shot['end']
    start = _onset(scans,first,last)
    stride = max(1,len(scans)//5)
    points = []
    samples=scans[::stride]
    if samples[-1]!=scans[-1]:
        samples.append(scans[-1])
    for f,_,row,_,n in samples:
        point = _crossing(scene,camera,level,f,aim,row)
        if point is None:
            continue
        delta = point-origin
        points.append([f,c*delta.x+s*delta.y,-s*delta.x+c*delta.y,n])
    if not points:
        return None
    # Estimate the paint spacing in scene metres from the observed extent.
    pitch = float(np.clip(np.median([p[2] for p in points])*.055,.235,.46))
    width = float(np.clip(pitch*12.2,3.1,5.1))
    x = float(np.median([r[1] for r in points]))
    top = [p[2]+.5*(p[3]-1)*pitch for p in points]
    y = top[-1] if start else float(np.median(top))
    keys = []
    if start and len(points)>=2 and top[-1]>top[0]+.20:
        top = np.minimum(top[-1],np.maximum.accumulate(top)).tolist()
        # A camera cut can use a motion-stabilised coordinate frame. Recreate
        # only the missing set parallax. Leave camera, cast and contacts intact.
        rate = (top[-1]-top[0])/max(1,points[-1][0]-points[0][0])
        enter = max(first,start-round(min(.10*(last-first),.58*(points[-1][0]-points[0][0]))))
        enter=max(first,min(start-2,context.get('paint_entry',enter)))
        edge = _crossing(scene,camera,level,enter,aim,1.085)
        if edge is not None and enter>first and start>enter:
            delta = edge-origin
            low = min(top[0]-.06,-s*delta.x+c*delta.y)
            flow = (top[0]-low)/(start-enter)
            early = low-min(14.,max(2.3,max(rate,.78*flow)*(enter-first)))
            keys = [(first,early-y),(enter,low-y)]
            keys.extend((p[0],depth-y) for p,depth in zip(points,top))
    return x,y,width,pitch,keys


def _street_yaw(context):
    barrier=context.get('barrier') or {}
    return barrier.get('side',0)*float(np.clip(abs(barrier.get('bearing',0.))*.57,0.,.117))


def _set_margin(scene,shot,actors,origin,c,s,placement,context):
    """Keep the building outside the body's and held objects' lateral sweep.

    The set moves parallel to its own long axis, so this bound also applies
    between sparse translation keys. No samples alter the person or camera.
    """
    from mathutils import Vector
    side=-context['barrier']['side']
    angle=math.atan2(s,c)+_street_yaw(context)
    axis=Vector((math.cos(angle),math.sin(angle),0.))*side
    x,y=placement[:2]
    pivot=origin+Vector((c*x-s*(y+2.),s*x+c*(y+2.),0.))
    parts=[obj for obj in scene.objects if obj.type=='MESH' and obj.get('octap_prop_part')]
    limit=1.71
    for f in np.unique(np.linspace(shot['first']+1,shot['end'],37).astype(int)):
        scene.frame_set(int(f))
        for obj in parts:
            if obj.hide_render:
                continue
            for corner in obj.bound_box:
                edge=(obj.matrix_world@Vector(corner)-pivot).dot(axis)+side*x
                if limit<edge<5.6:
                    limit=edge
        for rig in actors:
            if rig.hide_render:
                continue
            for name in ('head','left_hand','right_hand'):
                bone=rig.pose.bones.get(name)
                if bone:
                    edge=(rig.matrix_world@bone.head-pivot).dot(axis)+side*x+.18
                    if limit<edge<5.6:
                        limit=edge
    scene.frame_set((shot['first']+shot['end']+1)//2)
    return limit+.53


def _corner(block,context,placement,clearance):
    x,y,width,pitch,keys = placement
    side = -context['barrier']['side']
    # Construct the same signed corner in the establishing shot and cutback.
    # The painted crossing is in front of the rounded curb.
    edge = min(-1.45,side*x-width*.5-.18)
    front = y+.31
    arc = 1.85
    for i in range(8):
        block('过街线','marking',x,y-i*pitch,.007,(width,.56*pitch,.011),(.82,.85,.88))
    def path(r):
        return [(side*(edge+arc+r*math.cos(t)),front+arc+r*math.sin(t))
                for t in np.linspace(math.pi,1.5*math.pi,13)]
    contour = [(side*edge,front+26.)]+path(arc)+[(side*6.6,front)]
    border = [(side*(edge-.125),front+26.)]+path(arc+.125)+[(side*6.6,front-.125)]
    _strip(block,'转角石边','curb',contour+border[::-1],0.,.081,(.60,.64,.65))
    _strip(block,'人行道','walk',contour+[(side*6.6,front+26.)],0.,.026,(.31,.355,.38))
    bx = max(clearance,edge+3.65)
    for direction,wall in ((side,bx),(-side,5.74)):
        side_x = direction*wall
        z = (.41,.48,.53)
        wall_obj=block('临街立面','facade',side_x,front+15.90,4.,(.26,26.4,8.),z)
        wall_obj['octap_wall_side']=direction
        block('腰线','ledge',side_x-direction*.178,front+15.90,2.92,(.113,26.4,.115),(.62,.68,.7))
        for h in (1.72,4.43,6.97):
            _series(block,'沿街门窗','opening',side_x-direction*.151,front+15.90,h,
                    (1.17,.048,1.52),13,2.,(.11,.18,.23),math.pi*.5)
        _series(block,'立面竖边','joint',side_x-direction*.156,front+15.90,3.8,
                (.14,.073,7.6),7,3.86,(.61,.64,.67),math.pi*.5)
    end=front+context.get('backdrop_depth',35.)
    block('尽端街区','facade',0.,end,4.,(18.,.22,8.),(.68,.73,.76))
    for z in (1.6,4.24,6.88):
        _series(block,'街区开窗','opening',0.,end-.16,z,
                (1.19,.09,1.52),10,1.75,(.21,.28,.31))
    block('转角墙','facade',side*(bx+2.04),front+2.78,4.,(4.23,.16,8.),(.49,.57,.6))
    tint = tuple((context.get('entry') or {}).get('rgb',(.13,.135,.17)))
    block('转角入口','opening',side*(bx+.66),front+2.66,1.27,(.96,.125,2.54),tint)
    block('门槛','sill',side*(bx+.66),front+2.44,.09,(1.38,.47,.18),(.35,.34,.34))
    for dx in (.105,1.21):
        block('入口侧边','joint',side*(bx+dx),front+2.633,1.27,(.11,.164,2.54),(.68,.71,.73))
    block('入口顶边','joint',side*(bx+.66),front+2.633,2.62,(1.24,.164,.16),(.65,.69,.71))
    block('边窗','opening',side*(bx+2.37),front+2.655,1.44,(1.42,.13,1.04),(.103,.154,.18))
    block('前檐','ledge',side*(bx+2.),front+2.58,2.9,(4.42,.33,.17),(.62,.65,.65))
    _series(block,'沿街短柱','bollard',side*(edge+.34),front+9.,.37,
            (.093,.093,.72),8,1.82,(.085,.10,.115),math.pi*.5)
    _series(block,'柱帽','cap',side*(edge+.34),front+9.,.77,
            (.133,.133,.074),8,1.82,(.57,.60,.64),math.pi*.5)
    _hoarding(block,(-side*3.85,front+.5),(-side*3.85,front+5.82),side,context['barrier'])
    return keys


def _tracking_group(scene,shot,pieces,s,c,keys,origin,placement,side):
    """One sparse edit track for the set in a tracking shot."""
    import bpy
    from .previs_scene import _visibility
    from .previs_stage_scene import _curves
    root = bpy.data.objects.new('街口相对运动',None)
    scene.collection.objects.link(root)
    sid = str(shot['id'])
    root['octap_blockout_shot']=sid
    root['octap_previs_shot_id']=sid
    root['octap_street_part']='tracking'
    root.empty_display_size=.14
    root['octap_street_parallax']=bool(keys)
    _visibility([root],shot['first']+1,shot['end']+1)
    for obj in pieces:
        obj.parent = root
    from mathutils import Vector,Matrix
    angle = _street_yaw(shot['street_context']) if side else 0.
    x,y = placement[:2]
    pivot = origin+Vector((c*x-s*(y+2.),s*x+c*(y+2.),0.))
    rotation = Matrix.Rotation(angle,3,'Z')
    delta = pivot-rotation@pivot
    root.rotation_euler.z=angle
    root.location=delta
    for f,d in keys:
        root.location = delta+rotation@Vector((-s*d,c*d,0.))
        root.keyframe_insert('location',frame=f,group='场地相对运动')
    for curve in _curves(root):
        if curve.data_path=='location':
            for key in curve.keyframe_points:
                key.interpolation='LINEAR'


    return root


def _kerbside(scene,shot,placement,context,origin,c,s,level,root):
    """Seat unmoving generated car shells along the kerb. Never retime a track."""
    from .previs_stage_scene import _curves
    from mathutils import Vector
    sid = str(shot['id'])
    views = {str(t['id']):t.get('views',()) for t in shot.get('vehicle_observations',())}
    cars = []
    # Tiny vehicles confirmed stationary in the original have one fixed
    # transform. Bind them to the moving street just like the near cars.
    parked=[]
    for obj in scene.objects:
        if (obj.get('octap_parked_background') and str(obj.get('octap_previs_shot_id'))==sid
                and not obj.parent and not obj.constraints and not obj.library and not obj.get('octap_stage_locked')):
            parked.append(obj)
            continue
        if (obj.type!='MESH' or str(obj.get('octap_blockout_shot'))!=sid or obj.parent
                or not obj.get('octap_blockout_id') or obj.constraints or obj.library
                or obj.get('octap_stage_locked') or any(obj.lock_location) or any(obj.lock_rotation)
                or not obj.name.startswith(('Sedan','车辆简模'))
                or any(curve.data_path not in ('hide_render','hide_viewport') for curve in _curves(obj))):
            continue
        number = str(obj.get('octap_set_asset','')).rsplit('/vehicle-',1)[-1]
        if len(views.get(number,()))<3 or not .8<obj.dimensions.x<2.65:
            continue
        spans = [v['box'][2]-v['box'][0] for v in views[number] if v.get('box')]
        if spans:
            apparent=np.median(spans)
            cars.append((float(apparent),obj))
    side = context['barrier']['side']
    depth = placement[1]+11.8
    for _,obj in sorted(cars,key=lambda row:-row[0]):
        y = depth+obj.dimensions.y*.5
        x = side*2.77
        height = obj.matrix_world.translation.z-min((obj.matrix_world@Vector(v)).z for v in obj.bound_box)
        obj.delta_location = (0.,0.,0.)
        obj.location = (origin.x+c*x-s*y,origin.y+s*x+c*y,level+height)
        facing = math.pi if math.cos(obj.rotation_euler.z)<0. else 0.
        obj.rotation_euler.z = math.atan2(s,c)+facing
        if root:
            obj.parent = root
        depth+=obj.dimensions.y+.85
    # Preserve the fitted near row. Additional parked vehicles continue
    # along that kerb in depth order, with no per-frame world-space keys.
    for obj in sorted(parked,key=lambda o:-s*(o.location.x-origin.x)+c*(o.location.y-origin.y)):
        from mathutils import Quaternion
        y=depth+obj.dimensions.y*.5
        x=side*2.77
        pos=(origin.x+c*x-s*y,origin.y+s*x+c*y,level+obj.dimensions.z*.5)
        rot=Quaternion((0,0,1),math.atan2(s,c))
        for curve in _curves(obj):
            if curve.data_path in ('location','rotation_quaternion'):
                value=pos if curve.data_path=='location' else rot
                for key in curve.keyframe_points:
                    key.co.y=value[curve.array_index]
                curve.update()
        obj.location=pos
        obj.rotation_quaternion=rot
        obj.parent=root
        depth+=obj.dimensions.y+.85


def exterior_layouts(data,layouts):
    """Borrow only the open-sky classification, never cast or camera evidence."""
    places=(data.get('scene_continuity') or {}).get('places',{})
    result=layouts.copy()
    street={str(s['id']) for s in data['shots'] if (s.get('street_context') or {}).get('barrier')}
    for members in places.values():
        group=[str(k) for k in members if str(k) in street and
               layouts.get(str(k),{}).get('space')=='open_ground' and
               layouts[str(k)].get('setting')=='outdoor']
        if any(layouts[k].get('ceiling')=='open' for k in group):
            for k in group:
                if layouts[k].get('ceiling') in ('unknown','implied'):
                    result[k]=dict(layouts[k],ceiling='open')
    return result


def _same_street_view(a,b):
    rail,other=a['barrier'],b['barrier']
    # A reverse angle can see the same rail from its opposite side.
    if (rail['side']!=other['side'] or abs(rail['bearing']-other['bearing'])>.055
            or abs(rail['center']-other['center'])>.075
            or any(bool(a.get(k))!=bool(b.get(k)) for k in ('road','fence','facade','markings'))):
        return False
    pa,pb=a.get('parked'),b.get('parked')
    if pa or pb:
        return bool(pa and pb and pa['side']==pb['side'] and abs(pa['center']-pb['center'])<.07)
    return bool(a.get('markings') and a.get('facade'))


def _street_views(data):
    """Bind repeated set dimensions to a measured view, not to a shot number."""
    plan=data.get('scene_continuity') or {}
    context={str(s['id']):s['street_context'] for s in data['shots'] if s.get('street_context')}
    observed=context.copy()
    for place,members in (plan.get('places') or {}).items():
        ids=[str(k) for k in members if context.get(str(k),{}).get('barrier')]
        if len(ids)<2:
            continue
        owners=[]
        for k in ids:
            obs=context[k]
            rail=dict(obs['barrier'])
            if rail.get('rgb'):
                close=[observed[j]['barrier']['rgb'] for j in ids if observed[j]['barrier'].get('rgb')
                       and max(abs(np.subtract(observed[j]['barrier']['rgb'],rail['rgb'])))<=.135]
                rail['rgb']=np.median(close,axis=0).tolist()
            master=next((j for j in owners if _same_street_view(context[j],obs)),None)
            if master is None:
                owners.append(k)
                master=k
            model=context[master]
            rail['bearing']=model['barrier']['bearing']
            row=dict(obs,barrier=rail,street_asset=f'{place}/street/{master}')
            if obs.get('entry') and model.get('entry'):
                if max(abs(np.subtract(obs['entry']['rgb'],model['entry']['rgb'])))<.10:
                    row['entry']=dict(obs['entry'],rgb=model['entry']['rgb'])
            context[k]=row
    return context


def _parking_depth(scene,views):
    # Do not let a whole parked row terminate inside the closing facade.
    # The reverse angle has its own depth and its own vanishing point.
    lengths={}
    for obj in scene.objects:
        if obj.type!='MESH' or obj.parent:
            continue
        parked=obj.get('octap_parked_background')
        sid=str(obj.get('octap_previs_shot_id') if parked else obj.get('octap_blockout_shot'))
        row=views.get(sid)
        if not row or not row.get('markings') or not row.get('barrier'):
            continue
        if parked or (obj.get('octap_blockout_id') and obj.name.startswith(('Sedan','车辆简模'))
                      and .8<obj.dimensions.x<2.65):
            lengths[sid]=lengths.get(sid,0.)+obj.dimensions.y+.85
    depths={}
    for sid,length in lengths.items():
        asset=views[sid].get('street_asset',sid)
        depths[asset]=max(depths.get(asset,35.),13.+length)
    for sid,row in list(views.items()):
        asset=row.get('street_asset',sid)
        if asset in depths:
            views[sid]=dict(row,backdrop_depth=depths[asset])


def _share_parts(pieces,asset,meshes):
    """Link completed matching meshes only. Timing, poses and visibility stay per camera."""
    import bpy
    count=0
    for obj in pieces:
        mesh=obj.data
        verts=np.empty(len(mesh.vertices)*3,dtype=np.float32)
        mesh.vertices.foreach_get('co',verts)
        key=(asset,obj.name.split('.')[0],obj.get('octap_street_part'),len(mesh.polygons),
             obj.active_material,verts.round(5).tobytes())
        obj['octap_street_asset']=asset
        previous=meshes.get(key)
        if previous is None:
            meshes[key]=mesh
        elif previous!=mesh:
            obj.data=previous
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
            count+=1
    return count



def _has_measured_grille(scene,sid):
    """Reuse a complete measured wall and railing already installed in this view."""
    import json
    try:
        spec=json.loads(scene.get('octap_blockout_spec','{}'))
        rows=[r for r in spec['objects'] if str(r.get('shot_id'))==str(sid)
              and r.get('source')=='observed_wall_grille' and r.get('grille_role')]
        if {r['grille_role'] for r in rows}!={'wall','rails','uprights'}:
            return False
        required={r['id'] for r in rows}
    except (KeyError,ValueError,TypeError,AttributeError):
        return False
    visible={obj.get('octap_blockout_id') for obj in scene.objects if obj.type=='MESH'
             and not obj.hide_render and str(obj.get('octap_blockout_shot'))==str(sid)}
    return bool(required) and required.issubset(visible)


def install(scene,data,retake=None):
    from .previs_stage_scene import _new_piece
    from .compat import solid_material
    from .previs_lighting import include_set
    before=scene.frame_current,scene.frame_subframe
    result=[]
    mats={}
    views=_street_views(data)
    _parking_depth(scene,views)
    meshes={}
    try:
        for shot in data['shots']:
            sid=str(shot['id'])
            context=views.get(sid)
            if not context or retake and str(retake)!=sid:
                continue
            scene.frame_set((shot['first']+shot['end']+1)//2)
            camera=scene.camera
            if not camera or camera.get('octap_street_context') or camera.data.type!='PERSP':
                continue
            floors=[o for o in scene.objects if o.type=='MESH' and not o.hide_render and
                    (str(o.get('octap_set_asset','')).endswith('/ground') or
                     (str(o.get('octap_blockout_shot'))==sid and o.name.split('.')[0]=='地面'))]
            if len(floors)!=1:
                continue
            floor=floors[0]
            level=max((floor.matrix_world@v.co).z for v in floor.data.vertices)
            origin=camera.matrix_world.translation.copy()
            front=-camera.matrix_world.to_3x3().col[2]
            if abs(front.z)>.35:
                continue
            yaw=math.atan2(-front.x,front.y)
            c,s=math.cos(yaw),math.sin(yaw)
            actors=[o for o in scene.objects if o.type=='ARMATURE' and not o.hide_render and
                    o.get('octap_previs_actor') and o.pose.bones.get('head')]
            heads=[o.matrix_world@o.pose.bones['head'].head-origin for o in actors]
            behind=max([4.]+[p.dot(front) for p in heads])
            radius=max([3.4]+[abs(p.x*c+p.y*s)+1.6 for p in heads])
            pieces=[]
            def block(name,tag,x,y,z,size,color,angle=0.):
                if color not in mats:
                    mats[color]=solid_material(name,(*color,1.))
                pos=(origin.x+c*x-s*y,origin.y+s*x+c*y,level+z)
                obj=_new_piece(scene,shot,name,tag,pos,size,mats[color],yaw=yaw+angle)
                del obj['octap_stage_part']
                obj['octap_street_part']=tag
                pieces.append(obj)
                return obj
            placement=None
            barrier=context.get('barrier') or {}
            if context.get('markings') and barrier.get('side') and context.get('facade'):
                placement=_approach(scene,camera,level,origin,c,s,shot,context)
                scene.frame_set((shot['first']+shot['end']+1)//2)
            if placement:
                clearance=_set_margin(scene,shot,actors,origin,c,s,placement,context)
                keys=_corner(block,context,placement,clearance)
                root=_tracking_group(scene,dict(shot,street_context=context),pieces,s,c,keys,origin,placement,barrier['side'])
                _kerbside(scene,shot,placement,context,origin,c,s,level,root)
            elif context['fence'] and barrier:
                _return(block,context,behind)
            elif context['fence']:
                if not context.get('markings') and _has_measured_grille(scene,sid):
                    continue
                depth=behind+1.75
                block('临街围挡','fence',0,depth,1.35,(18,.14,2.7),(.33,.285,.255))
                for i in range(-7,8):
                    block('围挡竖边','joint',i*1.22,depth-.082,1.35,(.045,.05,2.7),(.2,.18,.16))
                block('路缘','curb',0,depth-.63,.079,(18,.94,.158),(.31,.34,.37))
                block('围栏','rail',0,depth-.96,.66,(18,.08,.24),(.66,.69,.71))
                for i in range(-10,11):
                    block('围栏立柱','post',i*.87,depth-.96,.37,(.048,.07,.43),(.66,.69,.71))
            elif _street_fronts(context, sid, scene.objects):
                walking_pair = (len(heads)==2 and context.get('road')
                                and re.search(r'\b(sidewalk|pavement)\b',context.get('landmarks','').lower())
                                and sum(bool(row.get('posture',{}).get('paired_shaft'))
                                        for row in shot.get('held_props',()))==2)
                if walking_pair:
                    # Keep a sidewalk beside the carriers. Near and far
                    # bollards provide parallax under the actual camera.
                    margin = max(abs(p.x*c+p.y*s) for p in heads)
                    radius = max(2.32,margin+1.54)
                tracking = walking_pair and camera.get('octap_walk_rate')
                if tracking:
                    # Only beyond the farthest carrier. The near pavement
                    # remains free for the stride and approaching camera.
                    axis = sum(p.x*c+p.y*s for p in heads)*.5
                    # A shallow vanishing line keeps the first post from
                    # completely hiding all of the distant ones.
                    side = -1. if axis<0. else 1.
                    for j in range(7):
                        y = behind+.55+j*1.56
                        x = axis+side*(.20-.095*j)
                        block('人行道桩','post',x,y,.49,(.076,.076,.98),(.10,.13,.15))
                        block('桩帽','cap',x,y,1.01,(.09,.09,.06),(.44,.46,.47))
                for sign in (-1.,1.):
                    curb=sign*radius
                    block('路缘','curb',curb,11.,.06,(1.62,21.,.12),(.31,.34,.36))
                    block('沿街墙面','facade',curb+.95*sign,12.,3.55,(.31,23.,7.1),(.48,.53,.55))
                    for j in range(8):
                        block('门窗','opening',curb+.78*sign,2.2+j*2.72,1.56,(.045,1.51,1.96),(.12,.19,.23))
                        block('立面分隔','joint',curb+.77*sign,1.+j*2.72,3.41,(.09,.15,6.82),(.57,.61,.65))
                    block('楼层线','ledge',curb+.74*sign,12.,2.85,(.16,23.,.13),(.62,.67,.71))
                    if walking_pair:
                        for j in range(7):
                            block('路桩','post',curb-.64*sign,2.9+j*1.85,.55,(.09,.09,.86),(.13,.16,.18))
                        if tracking:
                            for j in range(3):
                                block('沿街台阶','step',curb+sign*(.14+.13*j),3.7,
                                      .18+j*.12,(1.18-.26*j,2.24,.12),(.41,.44,.45))
            if context.get('markings') and not placement:
                lane=_approach(scene,camera,level,origin,c,s,shot,context)
                scene.frame_set((shot['first']+shot['end']+1)//2)
                if lane:
                    x,y,width,pitch,keys=lane
                    x=min(radius-width*.5,max(width*.5-radius,x))
                    for i in range(8):
                        block('过街线','marking',x,y-i*pitch,.007,(width,.56*pitch,.011),(.82,.85,.88))
                    if keys:
                        _tracking_group(scene,shot,pieces,s,c,keys,origin,lane,0)
            if pieces:
                if context.get('street_asset'):
                    context['linked_parts']=_share_parts(pieces,context['street_asset'],meshes)
                include_set(scene,pieces,[])
                from mathutils import Vector
                # Substitute generated flat silhouettes only within this shot.
                # Cars on distant planes sometimes carry a spurious vertical offset.
                for obj in scene.objects:
                    if (obj.type!='MESH' or not obj.get('octap_blockout_id') or
                            str(obj.get('octap_blockout_shot'))!=sid or obj.hide_render):
                        continue
                    if obj.name.startswith('背景占位'):
                        obj['octap_street_replaced']=True
                        if obj.animation_data and obj.animation_data.action:
                            from .previs_stage_scene import _curves
                            for curve in _curves(obj):
                                if curve.data_path in ('hide_render','hide_viewport'):
                                    curve.mute=True
                        obj.hide_render=obj.hide_viewport=True
                    elif obj.name.startswith(('Sedan','车辆简模')) and not obj.parent:
                        dz=level-min((obj.matrix_world@Vector(v)).z for v in obj.bound_box)
                        if .16<abs(dz)<5.:
                            obj.delta_location.z+=dz
                camera['octap_street_context']=True
                result.append(dict(shot=sid,pieces=len(pieces),source=context))
    finally:
        scene.frame_set(before[0],subframe=before[1])
    return result
