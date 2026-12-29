"""Cropped carry and set-down onto an existing support in a fixed shot."""
import json
from pathlib import Path
import re

import numpy as np


def _suggested(hint):
    if (hint.get('layout') or {}).get('camera') != 'static':
        return False
    ids = {e.get('id') for e in hint.get('entities', ())
           if re.search(r'\b(box|carton|crate)\b', str(e.get('description')), re.I)}
    return bool(ids) and (any(r.get('object') in ids and r.get('relation') in
                           ('holds', 'carries', 'places', 'moves') for r in hint.get('relations', ()))
                          or any(re.search(r'\b(hold|carry|place|put)\w* .*\b(box|carton|crate)\b',
                                           str(r.get('actions')), re.I) for r in hint.get('held_items', ())))


def _boxes(model, image, grid):
    if __package__:
        from .previs_detail_forearm import _view
    else:
        from previs_detail_forearm import _view
    a, b = ([(p, m) for k, p, m in _view(model, image, grid, flip)
             if k in ('box', 'cardboard box', 'carton') and p > .12] for flip in (False, True))
    boxes = []
    for p,m in a:
        for q,n in b:
            mask = m & n
            if mask.sum() < .74*(m | n).sum() or mask.mean() < .026:
                continue
            y,x = np.where(mask)
            w,h = np.ptp(x), np.ptp(y)
            if .58*w < h < 1.6*w and mask.sum() > .68*w*h:
                boxes.append(np.array([x.min(), y.min(), x.max(), y.max()]))
    return boxes


def _stack(start, finish, before, after):
    """Only accept a persistent new rectangle above an unchanged, visible lower one."""
    stable = [box for box in finish[0] if all(any(np.max(abs(box-b)) < .08*(box[2]-box[0])
             for b in rows) for rows in finish[1:])]
    diff = np.abs(before.astype(float)-after)
    if np.mean(diff>22) > .28:
        return
    def existing(box):
        return sum(any(max(abs((box-b)[[0,2,3]])) < .10*(box[2]-box[0]) for b in rows)
                   for rows in start) >= 2
    def changed(box):
        x,y,r,b = box
        m = int(.11*(r-x))
        return (diff[y+m:b-m,x+m:r-m] > 20).mean()
    for low in stable:
        if not existing(low) or changed(low)>.29:
            continue
        w = low[2]-low[0]
        for top in stable:
            if (abs(top[3]-low[1])>.11*w or max(abs((top-low)[[0,2]]))>.20*w
                    or existing(top) or changed(top)<.48):
                continue
            # A neighbouring column must be visible at both ends, including
            # its seam. Suppress duplicate or merged masks across that seam.
            boxes = [top, low]
            for b in stable:
                if (min(low[2],b[2])-max(low[0],b[0])>.04*w or not existing(b)
                        or abs(low[3]-b[3])>.36*w or changed(b)>.20):
                    continue
                for a in stable:
                    if (max(abs((a-b)[[0,2]]))<.18*w and abs(a[3]-b[1])<.12*w
                            and changed(a)<.18):
                        boxes.extend((b,a))
                        break
                if len(boxes)>2:
                    break
            return np.array(boxes).tolist()


def _rims(detector,image,box):
    lines = detector.detect(image)[0]
    if lines is None:
        return []
    x1,y1,x2,y2 = box
    w = x2-x1
    ls = []
    for a,b in lines.reshape(-1,2,2):
        if a[0]>b[0]:
            a,b = b,a
        dx,dy = b-a
        if (.17*w<dx<.70*w and abs(dy)<.40*dx and max(a[1],b[1])<=y2+.09*w
                and x1-.8*w<a[0]<b[0]<x2+.8*w):
            ls.append((a,b))
    rims = []
    for a,b in ls:
        for c,d in ls:
            dx,dy = d-a
            if not (.76*w<dx<1.36*w and -.05*w<c[0]-b[0]<.59*w and abs(dy)<.37*dx):
                continue
            err = max(abs(q[1]-a[1]-(q[0]-a[0])*dy/dx) for q in (b,c))
            if err<.09*w:
                rims.append(np.r_[(a+d)/2,np.arctan2(dy,dx),dx,err])
    return rims

def _trace(images, points, ticks, box, fps):
    """Pair the two pieces of an occluded bottom edge with a measured wrist trajectory."""
    import cv2
    detector = cv2.createLineSegmentDetector(0)
    x,y,r,b = box
    w,center = r-x, np.array([(x+r)/2,b])
    choices = []
    for side in (0,1):
        wrists = points[:,9+side]
        ids = ticks[(wrists[ticks,2]>.62) & (wrists[ticks,1]<b-.23*w)
                    & (abs(wrists[ticks,0]-center[0])<.95*w)]
        if len(ids)<9:
            continue
        # A cleanly held plateau has many equal maxima. Include the
        # stationary edge samples, not just the instant before landing.
        highest = int(ids[np.argmax(wrists[ids,1])])
        plateau = ids[(abs(ids-highest)<=.18*fps) & (wrists[ids,1]>=wrists[highest,1]-.025*w)]
        peak = int(plateau[len(plateau)//2])
        if not (.28*w<b-wrists[peak,1]<.75*w and abs(wrists[peak,0]-center[0])<.42*w):
            continue
        before = ids[ids<peak]
        after = ids[ids>peak]
        if (len(before)<7 or len(after)<3 or np.ptp(wrists[before,1])<.48*w
                or np.min(wrists[after,1])>wrists[peak,1]-.30*w):
            continue
        choices.append((len(before),side,ids,peak))
    if not choices:
        return
    _,side,ids,peak = max(choices)
    wrist = points[:,9+side,:2]
    start = ids[ids<peak]
    start = start[max([0]+[j+1 for j,g in enumerate(np.diff(start)) if g>max(4,.15*fps)]):]
    if len(start)<7:
        return
    # Measure independent edge motion. The hand only disambiguates competing
    # parallel lines. A stationary ledge under a passing hand must fail.
    first = int(start[0])
    end = ids[ids>=peak]
    release = next((i for i in end if np.linalg.norm(wrist[i]-wrist[peak])>.14*w),None)
    if release is None:
        return
    last = int(ids[ids<release][-1])
    shift = center-wrist[peak]
    measured = []
    for i in range(first,peak+1):
        near = np.array([np.interp(i,ids,wrist[ids,k]) for k in (0,1)])+shift
        rows = _rims(detector,images[i],box)
        def cost(row):
            return np.linalg.norm(row[:2]-near)+row[4]+.25*abs(row[3]-w)
        if rows and cost(best:=min(rows,key=cost))<.24*w:
            measured.append((i,best))
    if (len(measured)<max(7,.50*(peak-first)) or measured[0][0]-first>.10*fps
            or peak-measured[-1][0]>.18*fps):
        return
    indices = np.array([i for i,row in measured])
    rows = np.vstack([row for i,row in measured])
    landed = np.where(np.linalg.norm(rows[:,:2]-center,axis=1)<.035*w)[0]
    if len(landed)<2:
        return
    landing = int(indices[landed[0]])
    if (np.ptp(rows[:,1])<.53*w or np.max(np.diff(indices))>max(.12*fps,4)
            or np.min(np.diff(rows[:,1]))<-.14*w or rows[0,1]>.80*w
            or np.corrcoef(indices,rows[:,1])[0,1]<.91 or landing>last):
        return
    # Continue along the same rim to the crop boundary only while edges agree.
    for i in range(first-1,max(int(ticks[0])-1,first-int(.50*fps)),-1):
        prev,prior = measured[0]
        if prev-i>max(3,.105*fps) or prior[1]<.12*w:
            break
        ref = measured[min(4,len(measured)-1)]
        delta = (prior[1]-ref[1][1])/(prev-ref[0])
        guess = prior[:2]-[0,max(0,delta)*(prev-i)]
        rows = _rims(detector,images[i],box)
        def continuity(row):
            return (np.linalg.norm(guess-row[:2])+row[4]+.15*abs(row[3]-prior[3])
                    +w*.29*abs(row[2]-prior[2]))
        if rows and continuity(best:=min(rows,key=continuity))<.20*w and best[1]<prior[1]+.04*w:
            measured.insert(0,(i,best))
    if measured[0][1][1]>.24*w:
        return
    track = np.array([[i,*row[:3]] for i,row in measured if i<landing]+[[landing,*center,0.]])
    for j in (1,2,3):
        a = track[:,j].copy()
        track[1:-1,j] = .25*a[:-2]+.5*a[1:-1]+.25*a[2:]
    return dict(track=track.round(4).tolist(), side=side, contact_range=[first,last],
                landing=landing, wrist_end=int(end[-1]), observed=len(measured))


def _stance(points, ticks, plan, grid):
    side = plan['side']
    first,last = plan['contact_range']
    span = ticks[(ticks>=first)&(ticks<=last)]
    if np.mean(points[span,:5,2]>.45)>.1:
        return
    # A standing lower leg and the wrist of the same cropped actor set the
    # image scale independently of the prop. Do not use a guessed second leg.
    candidates = []
    for leg in (0,1):
        knee,ankle = points[span,13+leg],points[span,15+leg]
        valid = (np.minimum(knee[:,2],ankle[:,2])>.67)
        if valid.sum()<max(7,.22*len(span)):
            continue
        foot = np.median(ankle[valid,:2],axis=0)
        shin = np.median(ankle[valid,1]-knee[valid,1])
        if (np.max(np.ptp(ankle[valid,:2],axis=0))>.13*shin or shin<.30*grid[1]
                or foot[1]<.61*grid[1] or foot[1]>.90*grid[1]):
            continue
        candidates.append((int(valid.sum()),leg,foot,shin))
    if not candidates:
        return
    _,leg,foot,shin = max(candidates,key=lambda row:row[0])
    if side==leg or np.mean(points[span,7+side,2]>.65)<.16:
        return
    joints = {}
    for name,idx in (('knee',13+leg),('ankle',15+leg),('wrist',9+side),('elbow',7+side),
                     ('hip',11+leg),('near_knee',13+side)):
        good = ticks[points[ticks,idx,2]>.59]
        if name in ('wrist','elbow'):
            good = good[(good>=first)&(good<=plan['wrist_end'])]
        joints[name] = np.column_stack((good,points[good,idx,:2])).round(3).tolist()
    return dict(joints=joints,leg=leg,foot=foot.round(3).tolist(),shin=float(shin),
                indices=ticks.tolist())


def _clearance(images,reference,points,ticks,plan,box):
    """A stationary exposed face and a disappearing wrist preclude a second reach."""
    x,y,r,b = box
    if y<6:
        return
    first = plan['wrist_end']
    visible = []
    for i in ticks[ticks>=first]:
        wrist = points[i,9+plan['leg']]
        if wrist[2]>.65 and x<=wrist[0]<=r and wrist[1]<b:
            return
        # Compare exposure-normalized regions separately. A walking subject
        # can change the lighting without touching the newly settled box.
        diff = images[i][:b,x:r].astype(float)-reference[:b,x:r]
        visible.append(max(np.median(abs(a-np.median(a))) for a in (diff[:y],diff[y:]))<12.)
    if len(visible)>=8 and np.mean(visible)>.88 and all(visible[-4:]):
        return int(first)


def _departure(images,before,after,plan,fps):
    """Use the reappearing textured backdrop as an outward bound after release."""
    import cv2
    if plan.get('clear_from') is None:
        return
    end = plan['indices'][-1]
    start = max(plan['clear_from'],end-round(.30*fps))
    if end-start<6:
        return
    w,h = plan['grid']
    x,_,r,_ = plan['boxes'][0]
    left = plan['foot'][0]<x
    if not left and plan['foot'][0]<=r:
        return
    width = (x if left else w-r)-4
    step = max(4,round(.025*h))
    if width<step*10 or width>.48*w:
        return
    # A terminal knee and ankle moving together to the same edge must
    # precede the loss of the track. Never guess from a disappearing wrist.
    for name in ('knee','ankle'):
        observed = np.array(plan['joints'][name])
        rows = observed[observed[:,0]>=start]
        if len(rows)<4 or end-rows[-1,0]>.12*fps:
            return
        u = rows[:,1] if left else w-rows[:,1]
        if u[-1]>.22*width or u[0]-u[-1]<.15*width:
            return
    # Keep the measured leading leg only when the second knee demonstrably
    # went out of frame and then repeatedly snapped onto that same joint.
    joints = plan['joints']
    if not joints['hip'] or not joints['near_knee'] or joints['hip'][-1][0]>start:
        return
    knees = {tick:np.array([x,y]) for tick,x,y in joints['knee']}
    matched = np.array([(tick,x,np.linalg.norm(knees[tick]-[x,y]))
                        for tick,x,y in joints['near_knee']
                        if tick in knees and tick>plan['contact_range'][1]])
    if len(matched)<8:
        return
    separation = matched[:,2]/plan['shin']
    distinct = matched[separation>.22]
    if len(distinct)<2:
        return
    last,x = distinct[-1,:2]
    subsequent = separation[matched[:,0]>last]
    if (last<plan['clear_from'] or last>=start
            or (x if left else w-x)>.12*width
            or len(subsequent)<max(4,.15*fps) or np.mean(subsequent<.10)<.90):
        return
    # Subsequent near-knee duplicates can't move the departed leg back
    # across exposed background. Limit continuation to a fraction of a shin.
    dt = last-distinct[-2,0]
    speed = (x-distinct[-2,1])/max(1.,dt)
    if speed*(1. if left else -1.)>=0.:
        return
    width = width//step*step
    height = h//3*3
    def patches(image):
        crop = image[:height,:width] if left else image[:height,::-1][:,:width]
        roi = crop.astype(float)
        edges = roi-cv2.GaussianBlur(roi,(0,0),2.)
        return edges.reshape(3,height//3,width//step,step)
    reference = patches(after)
    norm = np.sqrt((reference**2).sum(axis=(1,3)))
    def similarity(image):
        bands = patches(image)
        denom = norm*np.sqrt((bands**2).sum(axis=(1,3)))
        return (bands*reference).sum(axis=(1,3))/np.maximum(denom,1.)
    if np.quantile(similarity(before),.05)<.70:
        return
    bounds = []
    for tick in range(start,end+1):
        corr = similarity(images[tick])
        changed = ((corr<.45).sum(axis=0)>=2) | (corr.min(axis=0)<.25)
        extent = (np.flatnonzero(changed)[-1]+1)*step if changed.any() else 0
        bounds.append(int(extent))
    if (min(bounds[:3])<.55*width or bounds[-1]>.12*width
            or np.max(np.diff(bounds))>2*step or np.max(-np.diff(bounds))>.22*width
            or np.quantile(corr,.1)<.56):
        return
    return dict(left=bool(left),start=start,bounds=bounds,near_last=int(last),speed=float(speed))


def collect(data,folder,cancel,retake=None):
    """CPU-only confirmation of a boxed object, its support and an observed set-down."""
    import cv2
    if __package__:
        from . import previs_footwear, previs_source_joints
        from .previs_prop_observation import _images
    else:
        import previs_footwear, previs_source_joints
        from previs_prop_observation import _images

    candidates = (data.get('scene_continuity') or {}).get('performance_candidates') or {}
    hints = {str(r['shot']):r for r in candidates.get('shots',())}
    model,results = None,[]
    for shot in data.get('shots',()):
        sid = str(shot['id'])
        if retake is not None and sid!=str(retake):
            continue
        shot.pop('stack_contact',None)
        if (len(shot.get('actors',()))!=1 or not _suggested(hints.get(sid,{}))
                or data.get('held_prop_mode','AUTO')!='AUTO' or any(data.get('cast_signature') or ())
                or any(shot.get(k) for k in ('hand_detail','detail_proxy','held_props','mobile_support',
                                            'fixed_support','object_tracks','vehicle_observations'))):
            continue
        actor = shot['actors'][0]
        if actor.get('schematic') or actor.get('support') or len(actor.get('source_person_ids',()))!=1:
            continue
        with np.load(actor['data'],allow_pickle=False) as pose:
            ticks = np.asarray(pose['indices'],dtype=int)
        fps = data['fps']
        count = shot['end']-shot['first']
        if (len(ticks)<12 or len(ticks)>min(600,10*fps) or np.any(np.diff(ticks)!=1)
                or ticks[0]<max(3,.2*fps) or count-ticks[-1]<max(4,.2*fps)):
            continue
        with np.load(shot['camera'],allow_pickle=False) as camera:
            c2w = camera['camera_to_world']
            neutral = np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0]])
            if not np.allclose(c2w[:,:3,:4],neutral,atol=.013):
                continue
            if 'intrinsics_frames' in camera:
                lenses = camera['intrinsics_frames'][:,0,0]
                if np.ptp(lenses)>.005*lenses[0]:
                    continue
        size = np.array([data['width'],data['height']])
        grid = tuple(map(int,np.rint(384*size/size.max())))
        points = previs_source_joints.observations(shot,actor,tuple(size),fps)
        if points is None or np.mean(points[ticks,:5,2]>.45)>.1:
            continue
        points = points.copy()
        points[:,:,:2] *= np.array(grid)/size
        cancel()
        if model is None:
            try:
                model = previs_footwear._model({'box','cardboard box','carton','door','hand',
                                                'arm','leg','head','shoe','wheel','sleeve','foot','car'})
            except (ImportError,OSError,ValueError,RuntimeError,KeyError,AttributeError):
                return results
            if model is None or 'box' not in model.names.values():
                return results
        start,finish,images = [],[],{}
        witnesses = {0,int(ticks[0]//3),int(2*ticks[0]//3),int((ticks[-1]+count)//2),count-1}
        for i,frame in _images(data,shot['first'],witnesses | set(ticks),cancel):
            if i in witnesses:
                cancel()
                try:
                    boxes = _boxes(model,frame,grid)
                except (OSError,ValueError,RuntimeError,IndexError):
                    break
                (start if i<ticks[0] else finish).append(boxes)
            images[i] = cv2.cvtColor(cv2.resize(frame,grid,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        if len(images)!=len(ticks)+len(witnesses):
            continue
        stack = _stack(start,finish,images[0],images[count-1])
        if not stack:
            continue
        plan = _trace(images,points,ticks,stack[0],fps)
        stance = plan and _stance(points,ticks,plan,grid)
        if not stance:
            continue
        plan.update(stance,actor=str(actor['id']),kind='carton_stack',model_sha256=previs_footwear.MODEL_SHA,
                    grid=grid,boxes=stack)
        plan['clear_from'] = _clearance(images,images[count-1],points,ticks,plan,stack[0])
        departure = _departure(images,images[0],images[count-1],plan,fps)
        if departure:
            plan['departure'] = departure
        shot['stack_contact'] = plan
        results.append(dict(shot=sid,actor=plan['actor'],observed=plan['observed'],landing=plan['landing']))
    return results


def _pitch(angle):
    a,b = np.cos(angle),np.sin(angle)
    return np.array([[a,0.,b],[0.,1.,0.],[-b,0.,a]])


def _at(rows,i):
    values = np.asarray(rows)
    return np.array([np.interp(i,values[:,0],a) for a in values[:,1:].T])


def _layout(plan,focal,rest,level):
    """Calibrate scale from the weight-bearing shin and ankle above the measured floor."""
    w,h = np.array(plan['grid'])/2
    side = ('left','right')[plan['leg']]
    length = np.linalg.norm(rest[side+'_shin']-rest[side+'_foot'])
    depth = focal*length/plan['shin']
    height = rest[side+'_foot'][2]+(plan['foot'][1]-h)*depth/focal
    if not (.18<height<.65 and .7<depth<3.5):
        return
    stack = []
    for index in range(0,len(plan['boxes']),2):
        upper,lower = plan['boxes'][index:index+2] if not index else plan['boxes'][index:index+2][::-1]
        if lower[3]-h<.35*plan['shin']:
            return
        front = height*focal/(lower[3]-h)
        if abs(front-depth)>.36*depth:
            return
        seam = (lower[1]+upper[3])/2
        bottom = level
        for (left,top,right,base),high in ((lower,seam),(upper,upper[1])):
            scale = front/focal
            width = (right-left)*scale
            tall = (base if bottom==level else seam)-high
            size = np.array([width,.90*width,tall*scale])
            x = ((left+right)*.5-w)*scale
            if index:
                diff = x-stack[0]['origin'][0]
                gap = (width+max(s['size'][0] for s in stack[:2]))*.5+.003
                x = stack[0]['origin'][0]+np.sign(diff)*max(abs(diff),gap)
            if width<.14 or width>.70 or size[2]<.12:
                return
            origin = np.array([x,front,bottom])
            stack.append(dict(size=size,origin=origin))
            bottom += size[2]
    # Key the front-bottom midpoint. Its lowest corner cannot cross the support.
    moving = stack[1]
    track = []
    for i,x,y,roll in plan['track']:
        d = moving['origin'][1]
        z = level+height+(h-y)*d/focal
        floor = moving['origin'][2]+.5*moving['size'][0]*abs(np.sin(roll))
        track.append([i,(x-w)*d/focal,d,max(floor,z),roll])
    track[-1] = [plan['landing'],*moving['origin'],0.]
    # The upper edge of the frame occludes the approaching object. Continue
    # the measured entry slope only until the last corner is out of frame.
    dt = max(1.,track[3][0]-track[0][0])
    speed = (track[0][3]-track[3][3])/dt
    if speed>0.:
        edge = level+height+h*track[0][2]/focal + abs(track[0][4])*moving['size'][0]/2
        lead = min(10, int(np.ceil((edge-track[0][3])/speed))+1)
        if lead>0:
            track.insert(0,[track[0][0]-lead,*track[0][1:3],edge+.004,track[0][4]])
    moving['track'] = track
    return dict(depth=depth,height=height,stack=stack,level=level,focal=focal)


def _cartons(scene,shot,layout,created):
    from .compat import action_curves
    from .previs_prop_mesh import _box,_material,_root
    from .previs_scene import _visibility
    col = scene.collection
    tape = _material('PackingTape','856246')
    for index,row in enumerate(layout['stack']):
        w,d,h = row['size']
        root = _root(col,'搬运纸箱' if index==1 else '堆放纸箱')
        created.append(root)
        mat = _material('Carton','C3996B' if index%2 else 'B48A5B')
        body = _box(col,root,'箱体',mat,(w,d,h),(0,d/2,h/2),.003)
        band = _box(col,root,'封箱带',tape,(w*.115,d+.0016,h+.0016),(0,d/2,h/2),.001)
        created.extend((body,band))
        start = shot['first']+1
        if 'track' in row:
            for i,x,y,z,roll in row['track']:
                root.location = (x,y,z)
                root.rotation_euler.y = roll
                for key in ('location','rotation_euler'):
                    root.keyframe_insert(key,frame=start+int(i))
            for curve in action_curves(root.animation_data.action,root.animation_data.action_slot):
                for point in curve.keyframe_points:
                    point.interpolation = 'LINEAR'
            start += int(row['track'][0][0])
        else:
            root.location = row['origin']
        for obj in (root,body,band):
            obj['octap_previs_shot_id'] = str(shot['id'])
            obj['octap_stack_contact'] = 'carried' if index==1 else 'support'
        _visibility([body,band],start,shot['end']+1)


def _solve_arm(hip, target, elbow_x, shoulder, upper, lower, yaw, sign):
    """Solve the stock block arm at its actual distal face, jointly with torso flexion."""
    from .previs_detail_hand import _axes
    # Project the elbow bend away from the carton, preferring a measured
    # elbow ray over an arbitrary twist at the shoulder.
    leans = np.linspace(.06,1.49,130)
    dx,dy,dz = yaw@shoulder
    shoulders = np.column_stack((dx*np.cos(leans)+sign*dz*np.sin(leans),np.full_like(leans,dy),
                                  dz*np.cos(leans)-sign*dx*np.sin(leans)))+hip
    lengths = np.linalg.norm(upper),np.linalg.norm(lower)
    lines = target-shoulders
    dist = np.linalg.norm(lines,axis=1)
    axes = lines / np.maximum(1e-5,dist[:,None])
    along = (lengths[0]**2-lengths[1]**2+dist**2)/np.maximum(1e-5,2*dist)
    bend = np.column_stack((sign*axes[:,2],np.zeros_like(dist),-sign*axes[:,0]))
    bend /= np.maximum(1e-5,np.linalg.norm(bend,axis=1)[:,None])
    elbows = shoulders+axes*along[:,None]+bend*np.sqrt(np.maximum(0.,lengths[0]**2-along**2))[:,None]
    cost = abs(elbows[:,0]-elbow_x)+.04*leans+np.maximum(0.,dist-sum(lengths))*30.
    j = np.argmin(cost)
    depth_axis = [0.,1.,0.]
    def rotation(a,b):
        return _axes(b,depth_axis)@_axes(a,yaw.T@depth_axis).T
    return (_pitch(sign*leans[j])@yaw,rotation(upper,elbows[j]-shoulders[j]),
            rotation(lower,target-elbows[j]))


def _fit(plan,layout,rest,skin):
    level,height = layout['level'],layout['height']
    w,h = np.array(plan['grid'])/2
    f,depth = layout['focal'],layout['depth']
    j = plan['joints']
    far = ('left_','right_')[plan['leg']]
    near = ('left_','right_')[plan['side']]
    sign = 1. if plan['side'] else -1.
    yaw = np.array([[0.,-sign,0.],[sign,0.,0.],[0.,0.,1.]])
    start,last = plan['contact_range']
    box = layout['stack'][1]
    reach = plan['wrist_end']
    if not j['hip'] or not j['elbow'] or not j['near_knee'] or reach<=last:
        return
    elbow = rest[near+'forearm']
    arm = skin[near+'forearm']-elbow
    end = arm[np.argsort(arm[:,2])[:4]].mean(0)
    shoulder = rest[near+'upper_arm']
    leg = skin[far+'shin']-rest[far+'shin']
    poses = []
    for i in plan['indices']:
        ankle = _at(j['ankle'],i)
        knee = _at(j['knee'],i)
        hip_x = _at(j['hip'],i)[0]
        retreat = plan.get('departure')
        if retreat and i>max(plan['clear_from'],j['hip'][-1][0]):
            # The cropped hip no longer provides an independent horizontal
            # anchor. Keep its last measured offset to the visible knee.
            hip_x += knee[0]-_at(j['knee'],j['hip'][-1][0])[0]
        if (start<=i<=last and sign*(_at(j['wrist'],i)[0]-ankle[0])<.28*plan['shin']):
            return
        shin = rest[far+'foot']-rest[far+'shin']
        thigh = rest[far+'shin']-rest[far+'thigh']
        def align(vector,dx):
            a = yaw@vector
            angle = np.arctan2(a[0],-a[2])-np.arcsin(np.clip(dx/np.linalg.norm(a),-.68,.68))
            return _pitch(angle)@yaw
        lower = align(shin,(ankle[0]-knee[0])*depth/f)
        upper = align(thigh,(knee[0]-hip_x)*depth/f)
        planted = np.array([(ankle[0]-w)*depth/f,depth,0.])-lower@shin
        planted[2] = level-(leg@lower.T)[:,2].min()
        hip = planted-upper@thigh-yaw@(rest[far+'thigh']-rest['hips'])
        # For the nearer leg only the knee may be visible. Choose a lean
        # compatible with the observed knee and the same floor plane.
        near_hip = hip+yaw@(rest[near+'thigh']-rest['hips'])
        near_x = _at(j['near_knee'],i)[0]
        if retreat and i>retreat['near_last']:
            tick = retreat['near_last']
            shift = np.clip(retreat['speed']*(i-tick),-.35*plan['shin'],.35*plan['shin'])
            near_x = _at(j['near_knee'],tick)[0]+shift+ankle[0]-_at(j['ankle'],tick)[0]
        delta = (near_x-w)*near_hip[1]/f-near_hip[0]
        other = rest[near+'shin']-rest[near+'thigh']
        front = align(other,delta)
        near_joint = near_hip+front@other
        section = skin[near+'shin']-rest[near+'shin']
        angles = np.linspace(-.08,.89,100)
        profile = section@yaw.T
        gap = near_joint[2]-level+np.min(profile[:,2]*np.cos(angles[:,None])
                -sign*profile[:,0]*np.sin(angles[:,None]),axis=1)
        near_shin = _pitch(sign*angles[np.argmin(abs(gap))])@yaw
        wrist = _at(j['wrist'],i)
        x,y,z,roll = _at(box['track'],i)
        # The wrist is proximal to the end of the existing forearm. Continue
        # its measured approach to the moving edge only while contact holds.
        withdraw = np.clip((i-last)/max(1,reach-last),0.,1.)
        if i<start:
            wrist += np.array([x-_at(box['track'],start)[0],_at(box['track'],start)[2]-z])*f/y
        elbow_x = _at(j['elbow'],i)[0]
        radius = np.ptp(arm[:,0])/2
        distance = y-radius-.07*withdraw
        u = wrist[0]+np.clip((wrist[0]-elbow_x)*.34,-.16*plan['shin'],.16*plan['shin'])
        v = wrist[1]+.24*plan['shin']
        goal = np.array([(u-w)*distance/f,distance,level+height+(h-v)*distance/f])
        if i<=last:
            # Clamp the distal face inside the contact patch, avoiding a
            # false suspension from a rim that is already out of reach.
            local = _pitch(roll).T@(goal-[x,y,z])
            local[0] = np.clip(local[0],-.32*box['size'][0],.32*box['size'][0])
            local[2] = np.clip(local[2],.12*box['size'][2],.65*box['size'][2])
            goal = _pitch(roll)@local+[x,y,z]
        for _ in range(2):
            torso,a,b = _solve_arm(hip+yaw@(rest['spine']-rest['hips']),goal,(elbow_x-w)*distance/f,
                                   shoulder-rest['spine'],
                                   elbow-shoulder,end,yaw,sign)
            clearance = np.max((arm-end)@b[1])
            goal[1] = y-clearance-.001-.07*withdraw
        rotations = dict(hips=yaw,spine=torso,chest=torso,upper_chest=torso)
        rotations.update({near+'shoulder':torso,near+'upper_arm':a,near+'forearm':b,
                          far+'thigh':upper,far+'shin':lower,near+'thigh':front,near+'shin':near_shin})
        poses.append((hip,rotations))
    return poses


def _bind(scene,rig,shot,plan,layout,poses,skin):
    from mathutils import Matrix, Vector
    from .compat import action_curves
    from .previs_prop_posture import _record
    bones = rig.pose.bones
    frames = [shot['first']+i+1 for i in plan['indices']]
    start = layout['stack'][1]['track'][0][0]
    last = plan['wrist_end']
    first,final = plan['indices'][0],plan['indices'][-1]
    keys = {k:[] for k in poses[0][1]}
    roots = []
    for i,frame,(hip,rotations) in zip(plan['indices'],frames,poses):
        scene.frame_set(frame)
        if rig.hide_render:
            return False
        current = rig.matrix_world@bones['hips'].head
        t = np.clip(min((i-first)/max(1,start-first),(final-i)/max(1,final-last)),0.,1.)
        t = float(t*t*(3-2*t))
        # Keep the metric camera fit as the arm withdraws. Returning to
        # the distant solution would shrink the actor before leaving.
        target = Vector(hip)
        if i<start:
            target.x = current.x*hip[1]/max(.1,current.y)*(1.-t)+hip[0]*t
        roots.append(rig.delta_location+target-current)
        for name,rotation in rotations.items():
            b = bones[name]
            anchor = b.bone.matrix_local.to_3x3()
            parent = rotations.get(b.parent.name)
            if parent is None:
                parent = np.array((rig.matrix_world@b.parent.matrix@
                                   b.parent.bone.matrix_local.inverted()).to_3x3())
            local = (anchor.inverted()@Matrix((parent.T@rotation).tolist())@anchor).to_quaternion()
            if (plan.get('departure') and i>last
                    and name in ('hips','left_thigh','left_shin','right_thigh','right_shin')):
                # Reverting to unobserved full-body rotations can turn the
                # planted knee away from its measured trajectory at the crop.
                keys[name].append(local)
            else:
                keys[name].append(b.rotation_quaternion.slerp(local,t))
    for name,values in keys.items():
        if not _record(rig,bones[name],frames,values):
            return False
    # When the crop loses the torso the unconstrained root can move in
    # depth by several body lengths. Preserve the departing FK rotations
    # and transfer only the observed ankle translation onto their root.
    ankles = np.asarray(plan['joints']['ankle'])
    foot = ('left_','right_')[plan['leg']]+'foot'
    w,h = np.array(plan['grid'])/2
    for j,(frame,i) in enumerate(zip(frames,plan['indices'])):
        if start<=i<=last:
            continue
        scene.frame_set(frame)
        offset = roots[j]-rig.delta_location
        ankle = rig.matrix_world@bones[foot].head+offset
        if i>last:
            u,v = _at(ankles,i)
            if i>ankles[-1,0]:
                # Bound extrapolation to the distance traveled in the last
                # pair of observations at the crop boundary.
                delta = np.clip((i-ankles[-1,0])/(ankles[-1,0]-ankles[-2,0]),0.,1.)
                u += delta*(ankles[-1,1]-ankles[-2,1])
            depth = layout['depth']*np.clip((plan['foot'][1]-h)/max(1.,v-h),.68,1.05)
            f = np.clip((i-last)/max(1,plan['landing']-plan['contact_range'][0]) * 3.,0.,1.)
            roots[j].x += float(f*((u-w)*depth/layout['focal']-ankle.x))
            roots[j].y += float(f*(depth-ankle.y))
        bottom = float('inf')
        for name in ('left_shin','right_shin'):
            b = bones[name]
            world = np.array(rig.matrix_world@b.matrix@b.bone.matrix_local.inverted())
            bottom = min(bottom,(skin[name]@world[2,:3]).min()+world[2,3]+offset.z)
        roots[j].z += float(layout['level']-bottom)
    for frame,value in zip(frames,roots):
        rig.delta_location = value
        rig.keyframe_insert('delta_location',frame=frame,group='搬运接触')
    for curve in action_curves(rig.animation_data.action,rig.animation_data.action_slot):
        if curve.data_path=='delta_location':
            for key in curve.keyframe_points:
                if frames[0]<=key.co.x<=frames[-1]:
                    key.interpolation = 'LINEAR'
    return True


def _retreat(scene,rig,shot,plan,layout,mesh):
    """Keep the released actor within the measured edge silhouette. No visibility keys."""
    profile = plan.get('departure')
    if not profile:
        return
    import bpy
    from .compat import action_curves
    w,h = plan['grid']
    f = layout['focal']
    eye = layout['level']+layout['height']
    sign = 1. if profile['left'] else -1.
    adjustments = []
    for k,bound in enumerate(profile['bounds']):
        i = profile['start']+k
        frame = shot['first']+i+1
        scene.frame_set(frame)
        ob = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        xyz = np.array([ob.matrix_world@v.co for v in ob.data.vertices])
        if (xyz[:,1]<.1).any() or not np.isfinite(xyz).all():
            return
        v = h/2 + f*(eye-xyz[:,2])/xyz[:,1]
        visible = xyz[(v>=-1.) & (v<=h+1.)]
        if not len(visible):
            return
        # Solve in world space for a horizontal displacement only. The floor,
        # camera and projected depth of every surface remain unchanged.
        displacement = sign*visible[:,0]+(w/2-bound)*visible[:,1]/f
        delta = max(0.,float(displacement.max()))
        adjustments.append((frame,rig.delta_location.copy(),delta))
    shifts = np.array([d for _,_,d in adjustments])
    if shifts[0]>.015 or shifts.max()>.21 or np.max(abs(np.diff(shifts)))>.065:
        return
    for (frame,target,_),delta in zip(adjustments,shifts):
        target.x -= sign*float(delta)
        rig.delta_location = target
        rig.keyframe_insert('delta_location',frame=frame,group='搬运接触')
    for curve in action_curves(rig.animation_data.action,rig.animation_data.action_slot):
        if curve.data_path=='delta_location':
            for key in curve.keyframe_points:
                if adjustments[0][0]<=key.co.x<=adjustments[-1][0]:
                    key.interpolation = 'LINEAR'


def _withdraw(scene,rig,shot,plan,layout,skin):
    """Reuse the last clear forearm direction only where the solver re-enters empty pixels."""
    from .previs_prop_posture import _record, _local
    first = plan.get('clear_from')
    if first is None:
        return
    name = ('left_','right_')[plan['leg']]+'forearm'
    bone = rig.pose.bones[name]
    points = skin[name]-np.array(bone.bone.head_local)
    width,height = np.array(plan['grid'])/2
    left,_,right,_ = plan['boxes'][0]
    frames,values = [],[]
    for i in plan['indices']:
        if i<first:
            continue
        frame = shot['first']+i+1
        scene.frame_set(frame)
        arm = (rig.matrix_world@bone.matrix@bone.bone.matrix_local.inverted()).to_quaternion()
        origin = np.array(rig.matrix_world@bone.head)
        def clear(rotation):
            xyz = origin+points@np.array(rotation.to_matrix()).T
            u = width+layout['focal']*xyz[:,0]/np.maximum(.01,xyz[:,1])
            v = height-layout['focal']*(xyz[:,2]-layout['level']-layout['height'])/np.maximum(.01,xyz[:,1])
            return u.max()<left or u.min()>right or v.max()<-3.
        if not frames:
            if not clear(arm):
                return
            anchor = arm.copy()
        if not clear(arm):
            arm = next((rot for f in np.linspace(.05,1.,20)
                        if clear(rot:=arm.slerp(anchor,float(f)))),anchor)
        frames.append(frame)
        values.append(_local(bone,arm,rig))
    if len(frames)>1:
        _record(rig,bone,frames,values)


def _verify(scene,rig,cam,shot,plan,layout,mesh,created):
    """Reject a solve if the evaluated stock surface misses or intersects the carton."""
    import bpy
    side = ('left_','right_')[plan['side']]
    far = ('left_','right_')[plan['leg']]
    def group(name):
        group = mesh.vertex_groups[name].index
        return [v.index for v in mesh.data.vertices if any(g.group==group and g.weight>.90 for g in v.groups)]
    arm = group(side+'forearm')
    tip = sorted(arm,key=lambda i:mesh.data.vertices[i].co.z)[:4]
    foot = group(far+'shin')
    root = next(o for o in created if o.type=='EMPTY' and o.get('octap_stack_contact')=='carried')
    size = layout['stack'][1]['size']
    start,last = plan['contact_range']
    grip,ground,stance = [],[],[]
    for tick in range(start,last+1):
        scene.frame_set(shot['first']+tick+1)
        posed = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        world = posed.matrix_world
        face = root.matrix_world.inverted()@world
        local = np.array([face@posed.data.vertices[k].co for k in tip])
        if (abs(local[:,0].mean())>size[0]/2 or not 0.<local[:,2].mean()<size[2]
                or max((face@posed.data.vertices[k].co).y for k in arm)>.002):
            return
        grip.append(float(abs(local[:,1].max())))
        ground.append(float(abs(min((world@posed.data.vertices[k].co).z for k in foot)-layout['level'])))
        bone = rig.pose.bones[far+'foot']
        q = cam.matrix_world.inverted()@rig.matrix_world@bone.head
        if q.z>=-.05:
            return
        uv = np.array(plan['grid'])/2+np.array([q.x,-q.y])*layout['focal']/(-q.z)
        stance.append(float(np.linalg.norm(uv-plan['foot'])))
    if max(grip)>.005 or max(ground)>.006 or max(stance)>.13*plan['shin']:
        return
    return dict(max_hand_gap_m=max(grip),max_foot_gap_m=max(ground),
                max_foot_error_grid_px=max(stance))


def _apply(scene,data,shot,cam,rig,plan,blockout):
    import bpy
    from .previs_finish_ground import _floor,_GroundActionTrials
    from .compat import action_curves
    floor = _floor(scene,shot['id'],blockout)
    if (not floor.measured or rig.parent or cam.parent or cam.constraints or rig.constraints
            or not rig.animation_data or not rig.animation_data.action
            or not cam.animation_data or not cam.animation_data.action
            or any(c.data_path=='delta_location' for c in action_curves(cam.animation_data.action,
                                                                        cam.animation_data.action_slot))):
        return
    mesh = [o for o in rig.children if o.type=='MESH']
    if len(mesh)!=1 or not np.allclose(np.array(mesh[0].matrix_local),np.eye(4),atol=.001):
        return
    mesh = mesh[0]
    rest = {b.name:np.array(b.head_local) for b in rig.data.bones}
    skin = {}
    for name in ('left_shin','right_shin','left_forearm','right_forearm'):
        group = mesh.vertex_groups.get(name)
        if not group:
            return
        vertices = [v for v in mesh.data.vertices if any(g.group==group.index and g.weight>.90 for g in v.groups)]
        if len(vertices)<8:
            return
        skin[name] = np.array([v.co for v in vertices])
    for tick in np.unique(np.linspace(shot['first']+1,shot['end'],9,dtype=int)):
        scene.frame_set(int(tick))
        world = np.array(cam.matrix_world)
        if (not np.allclose(world[:3,:3],[[1,0,0],[0,0,-1],[0,1,0]],atol=.013)
                or np.linalg.norm(world[:3,3])>.01 or not np.allclose(np.array(rig.matrix_world)[:3,:3],np.eye(3),atol=.001)
                or cam.data.type!='PERSP' or abs(cam.data.shift_x)+abs(cam.data.shift_y)>.001):
            return
        frame = np.array(cam.data.view_frame(scene=scene))
        focal = plan['grid'][0]/np.ptp(frame[:,0]/-frame[:,2])
        if tick==shot['first']+1:
            reference = focal
        if abs(focal-reference)>.005*reference:
            return
    level = floor.at(np.array([[0.,1.,0.]]))[0]
    if not np.isfinite(level):
        return
    layout = _layout(plan,focal,rest,level)
    if not layout:
        return
    poses = _fit(plan,layout,rest,skin)
    if not poses:
        return
    original = cam.delta_location.copy()
    created = []
    committed = False
    try:
        with _GroundActionTrials(scene,rig,rig.pose.bones) as trial:
            action = trial.copy(trial.original)
            trial.bind(action)
            if not _bind(scene,rig,shot,plan,layout,poses,skin):
                return
            _withdraw(scene,rig,shot,plan,layout,skin)
            _retreat(scene,rig,shot,plan,layout,mesh)
            cam.delta_location.z += level+layout['height']-world[2,3]
            _cartons(scene,shot,layout,created)
            errors = _verify(scene,rig,cam,shot,plan,layout,mesh,created)
            if not errors:
                return
            trial.commit(action)
        committed = True
        return dict(shot=str(shot['id']),actor=plan['actor'],kind=plan['kind'],boxes=len(layout['stack']),
                    observed=plan['observed'],contact_range=plan['contact_range'],landing=plan['landing'],
                    camera_height_m=float(layout['height']),**errors)
    finally:
        if not committed:
            cam.delta_location = original
            for obj in reversed(created):
                bpy.data.objects.remove(obj,do_unlink=True)


def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    results = []
    if (data.get('motion_profile')!='SIMPLIFIED' or data.get('block_model')!='REFERENCE'
            or data.get('held_prop_mode','AUTO')!='AUTO' or any(data.get('cast_signature') or ())
            or not any(shot.get('stack_contact') for shot in data.get('shots',()))):
        return dict(changed=False,installed=0,shots=[])
    previous,sub = scene.frame_current,scene.frame_subframe
    try:
        cast = current_cast(scene,data)
        for cam,rig,shot,actor in cast:
            plan = shot.get('stack_contact')
            sid = str(shot['id'])
            if (not plan or plan.get('kind')!='carton_stack' or plan['actor']!=str(actor['id'])
                    or sum(str(other['id'])==sid for _,_,other,_ in cast)!=1
                    or retake is not None and sid!=str(retake)
                    or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                    or _locked(rig) or _locked(cam) or rig.get('octap_previs_actor_segments')
                    or any(ob.get('octap_stack_contact') and str(ob.get('octap_previs_shot_id'))==sid
                           for ob in scene.objects)):
                continue
            blockout = data.get('blockout') or {}
            if isinstance(blockout,str):
                blockout = json.loads(Path(blockout).read_text(encoding='utf-8-sig'))
            result = _apply(scene,data,shot,cam,rig,plan,blockout)
            if result:
                results.append(result)
    finally:
        scene.frame_set(previous,subframe=sub)
    return dict(changed=bool(results),installed=len(results),shots=results)
