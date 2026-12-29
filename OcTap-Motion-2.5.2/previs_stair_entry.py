"""Check actual first pixels of a shoe arriving at the top of an empty staircase."""
import numpy as np


def _edge_entry(images,stations,start,rate):
    first,_,x,y,width = stations[0]
    m = first-start
    if not .0<y<=.09 or m<=.28*rate or len(images)<=m or not .03<=width<=.18:
        return
    n,h,w = images.shape
    if w<20 or h<6 or start<0:
        return
    # The footprint must enter through the upper border, after a clear
    # background, at the same position as the first stable sole.
    prior = max(3,round(.14*rate))
    ref = np.median(images[:prior],axis=0)
    cover = []
    for view in images:
        delta = view.astype(float)-ref
        dark = delta< -42.
        light = delta>42.
        mask = light if light.sum()>dark.sum() else dark
        r,c = np.nonzero(mask)
        if (len(r)<max(7,.003*w*w) or r.min()>1 or np.ptp(c)<.16*w
                or not .18*w<np.mean(c)<.82*w or np.ptp(c)>.94*w):
            cover.append(0.)
            continue
        cover.append(np.percentile(r,95)+1.)
    cover = np.asarray(cover)
    marked = np.flatnonzero(cover[:m+1])
    if (len(marked)<max(4,.06*rate) or marked[0]<prior or m-marked[0]>.22*rate
            or np.max(np.diff(marked))>1 or marked[-1]!=m
            or cover[m]-cover[marked[0]]<.19*h or cover[m]<.21*h
            or np.max(np.maximum.accumulate(cover)-cover)>.19*h):
        return
    return start+int(marked[0])


def entry(path,plan,rate,cancel):
    import cv2
    first,_,x,y,width = plan['stations'][0]
    start = int(first-round(.44*rate))
    if not 0.<y<=.09 or start<0 or x<width or x>1.-width:
        return
    if not hasattr(cv2,'CAP_PROP_N_THREADS') or not supported(plan,rate):
        return
    cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    frames = []
    try:
        for i in range(first+1):
            cancel()
            if not cap.grab():
                return
            if i<start:
                continue
            ok,image = cap.retrieve()
            if not ok:
                return
            h,w = image.shape[:2]
            # Tiny grayscale strip centred on the first observed shoe.
            patch = image[:round(h*.09),round(w*(x-.8*width)):round(w*(x+.8*width))]
            strip = cv2.resize(patch,(round(512*1.6*width),max(6,round(512*h*.09/w))),interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    return _edge_entry(np.array(frames),plan['stations'],start,rate)


def _ease(phase):
    t = np.clip(phase,0.,1.)
    return t*t*(3.-2.*t)


def _swing(ticks,a,b,step,side,opening=.046):
    t = np.clip((ticks-a)/(b-a),0.,1.)
    lift = np.sin(np.pi*t)**2
    change = _ease(t/.77)[:,None]*step
    change[:,0] += opening*side*lift
    change[:,1] = _ease((t-.12)/.88)*step[1]+.056*lift
    return change


def _anticipate(goals,rest,caps,fps):
    reach = np.linalg.norm(rest[4:6]-rest[1:3],axis=1)+np.linalg.norm(caps.mean(1)-rest[4:6],axis=1)
    base = goals-(rest[1:3]-rest[0])
    root = base.mean(1)-[0.,0.,.03]
    spread = np.sum((base[:,:,[0,2]]-root[:,None,[0,2]])**2,2)
    envelope = np.min(base[:,:,1]+np.sqrt(np.maximum(.01,reach**2-spread)),axis=1)
    target = envelope.copy()
    for i in range(len(target)-2,-1,-1):
        target[i] = min(target[i],target[i+1]+1.36/fps)
    for i in range(1,len(target)):
        target[i] = min(target[i],target[i-1]+.22/fps)
    t = np.arange(-round(.09*fps),round(.09*fps)+1)
    w = np.exp(-.5*(t/(.043*fps))**2)
    low = np.convolve(np.pad(target,t[-1],mode='edge'),w/w.sum(),'valid')
    return np.maximum(.022,envelope-low+.030)


def path(plan,ticks,rate,rays,scale,rest,caps,prior):
    old,_,flight,delta = prior
    stations = np.asarray(plan['stations'],float)
    samples = stations[:,2:]
    # Each measured x defines a viewing plane. Its intersection with the
    # horizontal centreline of a tread gives an unbiased lateral placement.
    lines = rays(samples)
    other = rays(samples[:,:2]+np.array([0.,.20]))
    plane = np.cross(lines,other)
    if np.min(np.abs(plane[:,0]))<1.e-6:
        raise ValueError('ambiguous viewing plane')
    centered = -(flight[:,1:]*plane[:,1:]).sum(1)/plane[:,0]
    first = np.argmin(np.abs(old[int(stations[0,0]-ticks[0]),:,1]-flight[0,1]))
    signs = (-1.)**((np.arange(len(flight))+first)%2)
    soles = flight.copy()
    soles[:,0] += signs*np.clip(signs*(centered-flight[:,0]),.060,.09)
    base = np.zeros_like(old)
    for side in range(2):
        foot = side^first
        sign = (-1.)**side
        position = soles[0].copy() if not foot else flight[0]-delta+[sign*.08,0.,0.]
        curve = np.tile(position,(len(ticks),1))
        for j in range(foot or 2,len(stations),2):
            end = stations[j,0]
            start = stations[j-1,0]
            curve += _swing(ticks,start,end,soles[j]-position,sign)
            position = soles[j]
        landing = flight[-1]+delta
        if (len(stations)-1)%2!=foot:
            end = landing+[sign*.075,0.,0.]
            curve += _swing(ticks,stations[-1,0],plan['rear_exit'],end-position,sign)
            position = end
        # Once both soles are below the bottom edge, preserve the measured
        # lateral departure while guaranteeing room in front of the camera.
        turn = plan['turn']
        shift = np.array([sign*.086,0.,0.])
        depart = stations[-1,1]
        phase = (turn-depart)*.5
        start = depart + phase*int((len(stations)-1)%2!=foot)
        sample = np.array([[plan.get('turn_x',.5),.5],[.5+plan['direction']*.94,.5]])
        near,far = rays(sample)*(scale/.18)-[0.,1.04,0.]
        near[1] = landing[1]
        near[2] = landing[2]+.070
        far[0] += .045*plan["direction"]
        far[1] = landing[1]
        far[2] = landing[2]-.025
        curve += _swing(ticks,start,start+phase,near+shift-position,sign)
        curve += np.clip((ticks-turn)/(plan['exit']-turn),0.,1.)[:,None]*(far-near)
        base[:,side] = curve
    if ticks[0]<stations[0,0]:
        ramp = np.maximum(0.,(stations[0,0]-ticks)/(stations[0,0]-ticks[0]))
        projected = rays(samples[:1]+np.array([[0.,-.9*samples[0,1],0.]]))-lines[0]
        height = np.linalg.norm(projected[0])*scale/np.median(samples[:2,2])
        base[:,first,1] += min(.07,height)*ramp**1.5
    return base,_anticipate(base,rest,caps,rate),flight,delta


def supported(plan,rate):
    """The event clock is local to this cut. No speculative extra step."""
    if (plan.get('kind')!='stair_descent' or len(plan.get('stations',()))<3
            or len(plan.get('edges',()))!=len(plan['stations']) or not plan.get('rear_exit')
            or plan.get('direction') not in (-1,1) or not 15<=rate<=90):
        return False
    steps = np.asarray(plan['stations'],float)
    if (steps.ndim!=2 or steps.shape[1]!=5 or not np.isfinite(steps).all()
            or np.any(np.diff(steps[:,0])<.23*rate) or np.any(np.diff(steps[:,3])<.18)
            or np.any(steps[:-1,1]>=steps[1:,0]) or np.any(steps[:,0]>steps[:,1])
            or np.any(steps[:,4]<=0.) or np.ptp(plan['edges'])<.09):
        return False
    last = steps[-1]
    return (last[0]+.16*rate<=plan['rear_exit']<=last[1]
            and plan['turn']-last[1]>.32*rate and plan['exit']-plan['turn']>.28*rate)


def _valid(mesh,weights,vertices,rest,caps,rotation,root,goals,flight,delta,view):
    """Veto contacts on the actual rigid blocks before baking or moving a camera."""
    from mathutils.bvhtree import BVHTree
    from .previs_geometry import PARENTS
    mesh.data.calc_loop_triangles()
    triangles = np.array([t.vertices[:] for t in mesh.data.loop_triangles])
    if (len(mesh.data.vertices)!=len(vertices) or not len(triangles)
            or len(flight)>12 or not np.isfinite(root).all()):
        return False
    joints = np.zeros((len(root),24,3))
    joints[:,0] = root
    for j in range(1,24):
        k = PARENTS[j]
        joints[:,j] = joints[:,k]+rotation[:,k]@(rest[j]-rest[k])
    if np.max(np.linalg.norm(np.diff(root,axis=0),axis=1))>.09:
        return False
    labels = weights.argmax(axis=1)
    xyz = np.zeros((len(root),len(vertices),3))
    for k in np.unique(labels):
        xyz[:,labels==k] = joints[:,k,None]+(vertices[labels==k]-rest[k])@rotation[:,k].swapaxes(1,2)
    if (not np.isfinite(xyz).all() or np.max(xyz@view[2])>-.024
            or np.min(xyz[:,:,1])<flight[-1,1]+delta[1]-.0003):
        return False
    levels = np.stack([xyz[:,labels==k,1].min(1) for k in (4,5)],1)
    if np.max(np.abs(levels-goals[:,:,1]))>.001:
        return False
    leg = np.isin(labels[triangles[:,0]],(1,2,4,5))
    faces = triangles[leg]
    tags = labels[faces[:,0]]
    if not len(faces) or np.any(np.ptp(labels[faces],axis=1)):
        return False
    corners = np.array([[x,y,z] for z in (-.5,.5) for y in (0.,-1.) for x in (-.5,.5)])
    sides = [[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[1,5,7,3],[0,2,6,4]]
    blocks = []
    for j,center in enumerate(flight):
        hull = center+corners*[2.3,-delta[1]*(len(flight)-j),delta[2]]
        blocks.append(BVHTree.FromPolygons(hull.tolist(),sides))
    for frame in xyz:
        shell = BVHTree.FromPolygons(frame.tolist(),faces.tolist(),all_triangles=True)
        for x,y in shell.overlap(shell):
            if (tags[x] in (1,4))!=(tags[y] in (1,4)):
                return False
        if any(shell.overlap(tread) for tread in blocks):
            return False
    return True


def _sidestep(plan,ticks,goals,bend,rest,caps,rate,rays):
    # Both shoes have left the image. During the measured lateral exit,
    # infer alternating support only on the flat landing. Preserve the
    # original horizontal midpoint and solve flexion to keep pelvis height.
    turn = plan['turn']
    index = np.flatnonzero(ticks>=turn)
    if not len(index) or ticks[index[0]]!=turn or rate<24.:
        return
    base = goals[index]
    delta = base[-1]-base[0]
    step = delta.mean(0)
    if (np.ptp(base[:,:,1])>.001 or np.linalg.norm(delta[0]-delta[1])>.001
            or abs(step[2])>.3*abs(step[0]) or step[0]*plan['direction']<=0.):
        return
    # Do not synthesize visible contacts. The whole route must remain
    # below the lowest viewing ray, including swing clearance.
    bottom = rays(np.array([[0.,1.],[1.,1.]]))
    plane = np.cross(bottom[0],bottom[1])
    if abs(plane[1])<1.e-6 or not np.isfinite(plane).all():
        return
    plane *= np.sign(plane[1])/np.linalg.norm(plane)
    if (base@plane).max()>-.14:
        return
    distance = np.linalg.norm(step)
    cycles = max(1,int(np.ceil(distance/.34)))
    duration = (ticks[-1]-turn)/rate
    if not .17<=duration/(2*cycles)<=.45 or not .17<=distance/cycles<=.34:
        return
    progress = (ticks[index]-turn)/(ticks[-1]-turn)
    if np.max(abs(base-base[0]-progress[:,None,None]*step))>.001:
        return
    phase = progress*cycles%1.
    spread = np.minimum(phase,1.-phase)/cycles
    shift = spread[:,None]*step
    updated = base.copy()
    lead = int(step[0]<0.)
    updated[:,lead] += shift
    updated[:,1-lead] -= shift
    active = np.where(phase<.5,lead,1-lead)
    updated[np.arange(len(index)),active,1] += .033*np.sin(2*np.pi*phase)**2
    upper = rest[4:6]-rest[1:3]
    length = np.linalg.norm(upper,axis=1)+np.linalg.norm(caps.mean(1)-rest[4:6],axis=1)
    def reach(pair):
        origin = pair-(rest[1:3]-rest[0])
        center = origin.mean(1)-[0.,0.,.03]
        dist2 = np.sum((origin[:,:,[0,2]]-center[:,None,[0,2]])**2,axis=2)
        return np.min(origin[:,:,1]+np.sqrt(np.maximum(.01,length**2-dist2)),axis=1)
    new_bend = bend[index]+reach(updated)-reach(base)
    if np.min(new_bend)<.009 or np.max(new_bend)>.12:
        return
    out,sag = goals.copy(),bend.copy()
    out[index],sag[index] = updated,new_bend
    return out,sag


def solve(plan,ticks,rate,rays,scale,rest,caps,vertices,weights,mesh,basis,prior,pose):
    if not supported(plan,rate) or not isinstance(plan.get('edge_entry'),int):
        return
    first = plan['edge_entry']
    if first<0 or not 0<ticks[0]-first<=.22*rate or ticks[-1]!=plan['exit']:
        return
    expanded = np.arange(first,int(ticks[-1])+1)
    old,bend,flight,delta = prior
    if (delta[2]<.21 or not -.24<delta[1]<-.08
            or abs(delta[0])>.36*delta[2] or not np.isfinite(flight).all()):
        return
    old = np.concatenate((np.repeat(old[:1],int(ticks[0])-first,axis=0),old))
    try:
        goals,bend,_,_ = path(plan,expanded,rate,rays,scale,rest,caps,(old,bend,flight,delta))
        if not np.isfinite(goals).all() or np.max(bend)>.18:
            return
        step = _sidestep(plan,expanded,goals,bend,rest,caps,rate,rays)
        if step is not None:
            targets,flex = step
            raised = targets.copy()
            raised[:,:,1] += .0008
            rotation,root = pose(rest,caps,raised,flex,torso=True)
            if _valid(mesh,weights,vertices,rest,caps,rotation,root,raised,flight,delta,basis):
                return expanded,targets,flex
        raised = goals.copy()
        raised[:,:,1] += .0008
        rotation,root = pose(rest,caps,raised,bend,torso=True)
        if _valid(mesh,weights,vertices,rest,caps,rotation,root,raised,flight,delta,basis):
            return expanded,goals,bend
    except (ValueError,RuntimeError,TypeError,IndexError,KeyError,FloatingPointError):
        return
