"""Follow paired support changes during a sustained low floor sequence."""
import numpy as np

if __package__:
    from . import previs_floor_motion as fit
else:
    import previs_floor_motion as fit


def _exchange(J,B,scale,fps):
    """Two persistent, separated wrist supports change apparent order.
    Demand an independently observed low face and an elevated moving foot.
    """
    hands = J[:,9:11]
    pair = ((hands[:,:,2].min(1)>.48)&(hands[:,:,1].min(1)>B[:,3]-.25*scale)
            &(abs(hands[:,0,0]-hands[:,1,0])>.20*scale)
            &(abs(hands[:,0,1]-hands[:,1,1])<.12*scale))
    hits = np.flatnonzero(pair)
    if len(hits)<4 or fps<8:
        return
    order = np.sign(hands[:,0,0]-hands[:,1,0])
    wrists = np.where((order>0)[:,None,None],hands[:,::-1,:2],hands[:,:,:2])
    candidates = []
    for a in hits:
        for b in hits[(hits-a>.26*fps)&(hits-a<1.24*fps)&(order[hits]!=order[a])]:
            if np.max(np.linalg.norm(wrists[a]-wrists[b],axis=1))>.115*scale:
                continue
            spots = .5*(wrists[a]+wrists[b])
            near = np.max(np.linalg.norm(wrists[hits]-spots,axis=2),axis=1)<.108*scale
            inside = hits[near&(hits>=a)&(hits<=b)]
            if min(np.sum(order[inside]>0),np.sum(order[inside]<0))<2:
                continue
            spots = np.median(wrists[inside],axis=0)
            center,low = spots.mean(0)
            faces = J[a:b+1,0]
            on = (faces[:,2]>.49)&(abs(faces[:,0]-center)<.16*scale)&(abs(faces[:,1]-low)<.11*scale)
            if on.sum()<2:
                continue
            toes = J[a:b+1,15:17].reshape(-1,3)
            high = toes[(toes[:,2]>.49)&(toes[:,1]<low-.30*scale)]
            # A single heel label during the roll can be an inverted face.
            # Require the independent detector outline to back up the lift.
            top = B[a:b+1,1]
            if len(high)<2 or np.sum((top>0)&(top<low-.43*scale))<.13*fps:
                continue
            last = J[max(a,b-round(.24*fps)):b+1,15:17].reshape(-1,3)
            reach = last[(last[:,2]>.56)&(abs(last[:,0]-center)>.4*scale)]
            if len(reach)<2:
                continue
            direction = np.sign(np.median(reach[:,0])-center)
            candidates.append((len(inside),b-a,int(a),int(b),spots,float(order[a]),direction,
                               float(np.median(faces[on,0]))))
    if candidates:
        return max(candidates,key=lambda r:r[:2])[2:]


def _invert(body,J,B,fps,plan,poses,local,px,screen,floor,observed):
    a,b,spots,order,direction,head = observed
    center,low = spots.mean(0)
    scale = plan['scale']
    t = np.arange(len(J))
    outside = max(1,round(.18*fps))
    idx = np.arange(max(0,a-outside),min(len(J),b+outside+1))
    phase = np.clip((idx-a)/(b-a),0.,1.)
    width = spots[1,0]-spots[0,0]
    hips = J[:,11:13]
    visible = (hips[:,:,2]>.48)&(abs(hips[:,:,0]-center)<.4*scale)
    cred = np.sum(visible,axis=1)
    x = (hips[:,:,0]*visible).sum(1)/np.maximum(cred,1)
    if np.sum(cred[idx]>0)<3:
        return
    mid = fit._fill(x,cred>0,.26*fps)[idx]
    # The upper outline supplies elevation during missing ankle samples.
    pressure = np.clip((low-B[idx,1])/px[idx],.48,1.03)
    lift = fit._blur(np.clip(.265+.26*pressure,.41,.55),.18*fps)
    root = np.stack([poses[i][0]for i in idx])
    delta = (mid-screen[idx,0])/px[idx]
    root += local[idx,:,0]*delta[:,None]
    root[:,2] = floor+lift
    up = np.zeros_like(root)
    up[:,0] = np.clip((head-mid)/px[idx]/.63,-.68,.68)
    up[:,2] = (.13-lift)/.63
    up[:,1] = np.sqrt(np.maximum(.045,1.-up[:,0]**2-up[:,2]**2))
    up = fit._unit(fit._blur(up,.19*fps))
    across = fit._unit(np.column_stack([up[:,1],-up[:,0],np.zeros(len(idx))]))
    # The two observed supports exchange screen order through depth.
    theta = np.pi*np.clip((phase-.14)/.755,0,1)
    xaxis = order*across*np.cos(theta[:,None])+direction*np.cross(up,across)*np.sin(theta[:,None])
    R = local[idx]@np.stack([xaxis,np.cross(up,xaxis),up],axis=2)
    def target(x,z):
        p = root+local[idx,:,0]*((x-mid)/px[idx])[:,None]
        p[:,2] = floor+z
        return p
    rotations = {k:R for k in body.parts}
    obstacles = []
    feet = J[:,15:17]
    high = np.argwhere((feet[:,:,2]>.49)&(feet[:,:,1]<low-.29*scale)&(t[:,None]>=a)&(t[:,None]<=b))
    crest,outer = high[np.argmin(feet[high[:,0],high[:,1],1])]
    start = max(a,crest-round(.28*fps))
    planted = np.argwhere((feet[:,:,2]>.54)&((feet[:,:,0]-center)*direction>.39*scale)&
                           (feet[:,:,1]>low-.105*scale)&(t[:,None]>crest)&(t[:,None]<=b))
    if len(planted)<1:
        return
    land = planted[0,0]
    early = feet[crest,outer,:2]
    for leg in (False,True):
        for s in (0,1):
            if not leg:
                reach = order*(1-2*s)*np.cos(theta)
                goal = center+.5*width*reach
                z = .047+.09*np.sin(theta)**2*float(s==outer)
                wrist = target(goal,z)
                hinge = target(goal+.2*width*reach,z+.20)
                touch = (z<.15).astype(float)
            else:
                if s==outer:
                    exposed = direction*(feet[:,:,0]-center)
                    best = np.argmax(np.where(feet[:,:,2]>.54,exposed,-1.e4),axis=1)
                    at = feet[t,best]
                    keep = np.where((t>=land)&(t<=b+outside)&(at[:,2]>.54)&(at[:,1]>low-.28*scale)
                                    &((at[:,0]-center)*direction>.40*scale))[0]
                    raised = np.where((t>=crest)&(t<land)&(B[:,1]<early[1]+.054*scale))[0]
                    if not len(raised) or len(keep)<2:
                        return
                    edge = B[raised,2 if direction>0 else 0]
                    lead = [*raised,*keep]
                    uu = [*(.7*early[0]+.3*edge),*at[keep,0]]
                    vv = [*np.minimum(B[raised,1]+.03*scale,early[1]),*at[keep,1]]
                    # If the outline spreads past the eventual landing while the
                    # ankle is missing, preserve that lateral arc through the roll.
                    edge_x = B[:,2 if direction>0 else 0]
                    between = np.where((t>raised[0])&(t<land)&
                                       ((edge_x-center)*direction>.49*scale))[0]
                    if len(between)>=2 and land-raised[0]>=4:
                        far = between[np.argmax(direction*edge_x[between])]
                        if (far-raised[0]>1 and far<land-1 and
                                abs(edge_x[far]-feet[land,planted[0,1],0])<.31*scale):
                            retain = int(np.sum(raised<=(far+crest)*.5))
                            lateral = edge_x[far]-direction*.075*scale
                            lift_y = .43*(B[far,1]+.035*scale)+.57*low
                            lead[retain:len(raised)] = [far]
                            uu[retain:len(raised)] = [lateral]
                            vv[retain:len(raised)] = [lift_y]
                    if start<crest:
                        lead.insert(0,start)
                        uu.insert(0,center-direction*.6*width)
                        vv.insert(0,low)
                    xgoal,ygoal = [fit._blur(np.interp(idx,lead,k),.11*fps) for k in (uu,vv)]
                    z = np.clip((low-ygoal)/px[idx],.05,1.13)
                    knee = mid+.38*(xgoal-mid)-direction*.21*scale*(z>.52)
                    knee_height = np.clip(.61*lift+.45*z+.12,.28,.89)
                else:
                    points = feet[:,1-outer]
                    keep = (points[:,2]>.49)&(t>=crest)&(t<=b+outside)&(points[:,1]<low-.24*scale)
                    if not np.any(keep):
                        return
                    first = np.where(keep)[0][0]
                    if first-crest<.08*fps:
                        return
                    middle = int(round(.50*(first+crest)))
                    xs,ys = [np.interp(idx,np.r_[crest,middle,np.where(keep)[0]],np.r_[v,(mid[np.argmin(abs(idx-middle))],B[middle,1]+.025*scale)[j],points[keep,j]])
                             for j,v in enumerate((center-direction*.60*width,low))]
                    xgoal = fit._blur(xs,.19*fps)
                    z = np.clip((low-fit._blur(ys,.19*fps))/px[idx],.052,1.04)
                    knee = mid+.52*(xgoal-mid)
                    knee_height = .36*lift+.47*z+.21
                wrist = target(xgoal,z)
                hinge = target(knee,knee_height)
                touch = (z<.15).astype(float)
            rotations.update(fit._chain(body,root,local[idx],R,floor,s,leg,wrist,hinge,touch,obstacles,fps))
    from mathutils import Matrix
    weight = np.clip(np.minimum(1+(idx-a)/outside,(b+outside-idx)/outside),0,1)
    weight *= np.clip((idx-a+2)/(.32*fps),0.,1.)
    weight = weight*weight*(3-2*weight)
    for j,i in enumerate(idx):
        if weight[j]<=0:continue
        p,r = poses[i]
        v = root[j]+R[j]@(body.rest['hips']-body.pivot)
        for k in r:
            q = Matrix(r[k]).to_quaternion()
            r[k] = np.array(q.slerp(Matrix(rotations[k][j]).to_quaternion(),float(weight[j])).to_matrix())
        poses[i] = (p+(v-p)*weight[j],r)
    return int(idx[0]),int(idx[-1])


def _blocked(body,poses,side,origin,elbow,A,C):
    """A proposed lowering cannot move the arm through another link.
    Use the actual block section and a spherical head, not a head box.
    """
    q = {k:np.stack([r[k] for p,r in poses])for k in poses[0][1]}
    root = np.stack([p for p,r in poses])
    def box(name,p,R):
        points = body.skin[name]
        center = .5*(points.min(0)+points.max(0))
        return p+R@(center-body.rest[name]),R,.5*np.ptp(points,axis=0)
    rest = body.rest
    def position(key):
        if key.endswith(('shin','forearm')):
            parent = key.split('_')[0]+('_thigh' if key.endswith('shin')else '_upper_arm')
            return position(parent)+q[parent]@(rest[key]-rest[parent])
        return root+q['hips']@(rest[key]-rest['hips'])
    head,_,radius = box('head',position('head'),q['head'])
    upper = box(side+'upper_arm',origin[:,None],A)
    lower = box(side+'forearm',elbow,C)
    hit = np.zeros(A.shape[:2],bool)
    for p,R,extent in [upper,lower]:
        along = ((head[:,None]-p)[:,:,None,:]@R)[:,:,0]
        hit |= fit._sq(np.maximum(0.,abs(along)-extent))<(min(radius)+.002)**2
        for key in body.skin:
            if key not in q or key in ('head',side+'upper_arm',side+'forearm'):
                continue
            if R is A and key in ('hips','chest','upper_chest'):
                continue
            x,Y,w = box(key,position(key)[:,None],q[key][:,None])
            offset = x-p
            # Six face normals give a conservative separating axis test.
            separation = np.zeros_like(hit)
            for mat in (R,Y):
                size = extent@abs(R.swapaxes(-1,-2)@mat)+w@abs(Y.swapaxes(-1,-2)@mat)
                separation |= (abs((offset[:,:,None,:]@mat)[:,:,0])>size+.003).any(-1)
            hit |= ~separation
    hit[:,0] = False
    return hit

def _plants(J,B,scale,interval):
    hands = J[:,9:11]
    witness = ((hands[:,:,2]>.52)&(hands[:,:,1]>B[:,3,None]-.085*scale)&(B[:,3,None]>0))
    witness[interval[0]:interval[1]] = False
    return witness


def _lower(body,poses,plants,fps,floor):
    """Tilt the torso about the pelvis when a witnessed plant exceeds reach."""
    root = np.stack([p for p,r in poses])
    Q = np.stack([r['hips']for _,r in poses])
    rest = body.rest
    up = np.array([0.,0.,1.])
    corrections = []
    for s,side in enumerate(('left_','right_')):
        a,b = side+'upper_arm',side+'forearm'
        witness = plants[:,s]
        ray = Q@(rest[a]-rest['hips'])
        reach = np.linalg.norm(rest[b]-rest[a])+np.linalg.norm(body.ends[b]-rest[b])
        axis = fit._unit(np.cross(ray,-up))
        amount = (root[:,2]+ray[:,2]-floor-reach)/np.maximum(.25,np.linalg.norm(ray[:,:2],axis=1))
        corrections.append(np.clip(amount,0.,.31)[:,None]*witness[:,None]*axis)
    v = fit._blur(sum(corrections),.094*fps)*2.65
    spin = np.cross(np.eye(3),fit._unit(v)[:,None])
    theta = np.minimum(np.linalg.norm(v,axis=1),.31)[:,None,None]
    turn = np.eye(3)+np.sin(theta)*spin+(1.-np.cos(theta))*(spin@spin)
    for i in np.flatnonzero(theta[:,0,0]>0):
        r = poses[i][1]
        for k in body.parts:
            r[k] = turn[i]@r[k]

def _plant(body,poses,plants,fps,floor):
    """Lower each FK cap where a wrist is measured at the support plane.
    Use the smallest reachable changes, with hysteresis over neighbouring keys.
    """
    rest = body.rest
    n = len(poses)
    basis = np.stack([r['hips'] for _,r in poses])
    starts = np.stack([p for p,_ in poses])
    for s,side in enumerate(('left_','right_')):
        a,b = side+'upper_arm',side+'forearm'
        witness = plants[:,s]
        if not np.any(witness):
            continue
        support = np.maximum(witness,fit._blur(witness.astype(float),.12*fps))
        origin = starts+basis@(rest[a]-rest['hips'])
        aa,bb = np.meshgrid(np.arange(8)*.13,np.arange(8)*.13)
        def move(k,axis,angle):
            q = np.stack([r[k] for _,r in poses])
            ray = fit._unit(q@axis)
            spin = np.cross(ray,[0.,0.,-1.])
            skew = np.cross(np.eye(3),fit._unit(spin)[:,None])
            tilt = np.minimum(np.arccos(np.clip(-ray[:,2:3],-1.,1.)),angle.reshape(1,-1))
            x = tilt[:,:,None,None]
            y = np.eye(3)+np.sin(x)*skew[:,None]+(1.-np.cos(x))*(skew@skew)[:,None]
            return y@q[:,None]
        A = move(a,rest[b]-rest[a],aa)
        C = move(b,body.ends[b]-rest[b],bb)
        elbow = origin[:,None]+A@(rest[b]-rest[a])
        low = elbow[:,:,2]+(C[:,:,2]@(body.skin[b]-rest[b]).T).min(2)-floor
        postures = np.column_stack((aa.ravel(),bb.ravel()))
        local = .056*fit._sq(postures)+20.*support[:,None]*np.maximum(0.,low-.018)**2
        local += 65.*np.minimum(0.,low-.001)**2
        local[:,1:] += .1*(support[:,None]==0)
        local[_blocked(body,poses,side,origin,elbow,A,C)] = np.inf
        drift = (fps/30.)**2*.88*fit._sq(postures[:,None]-postures[None])
        links = []
        for i in range(1,n):
            best = local[i-1,:,None]+drift
            local[i] += best.min(0)
            links.append(best.argmin(0))
        path = [local[-1].argmin()]
        for link in reversed(links):
            path.append(link[path[-1]])
        for i,j in enumerate(reversed(path)):
            if j:
                r = poses[i][1]
                r[a],r[b] = A[i,j],C[i,j]

def _ease(poses,fps):
    """Spread isolated large FK steps, without dragging sustained movement."""
    rotations = np.stack([np.stack(list(r.values()))for _,r in poses])
    swing = np.linalg.norm(np.diff(rotations,axis=0),axis=(2,3))*fps/30.
    influence = fit._blur((np.maximum(np.r_[[swing[0]],swing],np.r_[swing,[swing[-1]]])>1.08).astype(float),.11*fps)
    amount = np.minimum(1.,influence*1.65)[:,:,None,None]
    blurred = fit._blur(rotations,.082*fps)
    smooth = fit._orthogonal(rotations+amount*(blurred-rotations))
    for i,(_,pose) in enumerate(poses):
        for j,key in enumerate(pose):
            if influence[i,j]>0:
                pose[key] = smooth[i,j]


def _surface(mesh):
    """Test actual triangulated, non-neighbour surfaces after FK evaluation."""
    from mathutils.bvhtree import BVHTree
    groups = [g.name for g in mesh.vertex_groups]
    owner = []
    for v in mesh.data.vertices:
        name = groups[max(v.groups,key=lambda g:g.weight).group]
        owner.append('body' if name in ('hips','chest','upper_chest') else name)
    owner = np.asarray(owner)
    mesh.data.calc_loop_triangles()
    triangles = np.asarray([p.vertices[:]for p in mesh.data.loop_triangles],dtype=int)
    triangles_by_group = {}
    for name in np.unique(owner):
        selected = triangles[owner[triangles[:,0]]==name]
        index,local = np.unique(selected,return_inverse=True)
        triangles_by_group[name] = index,local.reshape(-1,3).tolist()
    def adjacent(a,b):
        if 'body' in (a,b):
            other = a if b=='body' else b
            return other=='head' or other.endswith(('thigh','upper_arm'))
        if a.split('_')[0]!=b.split('_')[0]:
            return False
        return (a.endswith('forearm') and b.endswith('upper_arm') or
                a.endswith('shin') and b.endswith('thigh'))
    def check(points):
        bounds = {}
        trees = {}
        for name,(indices,faces) in triangles_by_group.items():
            part = points[indices]
            low,high = part.min(0),part.max(0)
            for key,(p,q) in bounds.items():
                if adjacent(key,name) or (p>high).any() or (q<low).any():
                    continue
                for k in (key,name):
                    if k not in trees:
                        vi,fi = triangles_by_group[k]
                        trees[k] = BVHTree.FromPolygons(points[vi].tolist(),fi,all_triangles=True)
                if trees[key].overlap(trees[name]):
                    return False
            bounds[name] = low,high
        return True
    return check,owner


def _accept(J,plan,observed,prior,start,previous,current,head_gap):
    """Preserve the original fit gates and require the low face to improve."""
    a,b,spots,*_ = observed
    size = plan['scale']
    if not np.isfinite(current).all() or np.mean(head_gap[a:b+1]<.08)<.40:
        return
    center,low = spots.mean(0)
    face_mask = ((J[:,0,2]>.49)&(abs(J[:,0,0]-center)<.16*size)&(abs(J[:,0,1]-low)<.11*size))
    face_mask[:a] = False
    face_mask[b+1:] = False
    def miss(positions):
        return np.median(np.linalg.norm((positions[:,0]-J[:,0,:2])[face_mask],axis=1))
    if not np.any(face_mask) or not miss(current)<min(.21*size,.73*miss(previous)):
        return
    active = slice(plan['first'],plan['last']+1)
    source = J[active][:,[0,*range(5,17)]]
    error = np.linalg.norm(source[:,:,:2]-current[active],axis=2)[source[:,:,2]>.52]
    def step(x):
        return np.linalg.norm(np.diff(x,axis=0),axis=2).max(axis=1)
    velocity = step(current)
    if (np.median(error)>.85*prior[0] or np.quantile(error,.9)>prior[1]
            or np.quantile(velocity,.95)>np.quantile(step(previous),.95)
            or np.quantile(velocity[active],.95)>np.quantile(step(previous)[active],.95)
            or velocity.max()>1.09*step(previous).max()):
        return
    return dict(first=int(a+start),last=int(b+start),after_px=float(np.median(error)),
                low_face_px=float(miss(current)),head_support=int(np.sum(head_gap[a:b+1]<.08)))


def refine(scene,data,shot,cam,rig,geo,floor_object,evidence,prior):
    """Post-process only a solved, uninterrupted reference-block floor take."""
    import bpy
    from . import previs_acro_support as ac
    from .previs_finish_ground import _GroundActionTrials
    body,mesh = geo
    J,B,_ = evidence
    fps = data['fps']
    plan = shot['floor_motion']
    observed = _exchange(J,B,plan['scale'],fps)
    if not observed or observed[0]<plan['first'] or observed[1]>plan['last']:
        return
    body.place(np.zeros(3),np.eye(3))
    frames = list(range(shot['first']+1,shot['end']+1))
    graph = bpy.context.evaluated_depsgraph_get()
    axes = list(body.parts)+[s+k for s in ('left_','right_')for k in ('upper_arm','forearm','thigh','shin')]
    names = ['head']+[s+k for k in ('upper_arm','forearm','hand','thigh','shin','foot')for s in ('left_','right_')]
    bones = rig.pose.bones
    check,owner = _surface(mesh)
    def mesh_world():
        obj = mesh.evaluated_get(graph)
        verts = np.empty((len(owner),3),dtype='f')
        obj.data.vertices.foreach_get('co',verts.ravel())
        w = np.asarray(obj.matrix_world)
        return verts@w[:3,:3].T+w[:3,3]
    def project(points,view):
        q = points@view[:,:3].T+view[:,3]
        if np.min(q[...,3])<=.01:
            return np.full_like(q[...,:2],np.nan)
        return (.5+.5*q[...,:2]/q[...,3:]*[1,-1])*[data['width'],data['height']]
    def landmarks(view):
        w = rig.matrix_world
        return project(np.array([(w@bones[k].head)[:] for k in names]),view)
    poses,views,scale,screen,projections = [],[],[],[],[]
    previous = []
    for f in frames:
        scene.frame_set(f)
        if rig.hide_render or mesh.hide_render or scene.camera!=cam or cam.data.type!='PERSP':
            return
        w = rig.matrix_world
        p = np.array(w@bones['hips'].head)
        r = {k:np.array(w@bones[k].matrix@bones[k].bone.matrix_local.inverted())[:3,:3]for k in axes}
        poses.append((p,r))
        vp = np.array(cam.matrix_world)
        views.append(vp)
        depth = (vp[:3,3]-p)@vp[:3,2]
        if depth<.2:
            return
        scale.append(data['width']*cam.data.lens/(cam.data.sensor_width*depth))
        P = cam.calc_matrix_camera(graph,x=data['width'],y=data['height'])
        view = np.array(P@cam.matrix_world.inverted())
        projections.append(view)
        previous.append(landmarks(view))
        screen.append(project(p,view))
        pts = mesh_world()
        low = pts[pts[:,2].argmin()]
        if not -.15<low[2]-floor_object.at(low[None])[0]<.066:
            return
    ground = floor_object.at(np.array([p for p,r in poses]))
    if (not np.isfinite(ground).all() or np.ptp(ground)>.025 or min(scale)<20
            or not np.isfinite(previous).all() or np.max(abs(np.array(views)[:,2,2]))>.23):
        return
    floor = float(ground.mean())
    right = np.array(views)[:,:3,0]
    right[:,2] = 0.
    right = fit._unit(right)
    up = np.broadcast_to([0.,0.,1.],right.shape)
    local = np.stack((right,np.cross(up,right),up),axis=2)
    interval = _invert(body,J,fit._fill(B,B[:,3]>0,.09*fps),fps,plan,poses,local,np.asarray(scale),
                       np.asarray(screen),floor,observed)
    if not interval:
        return
    plants = _plants(J,B,plan['scale'],interval)
    _lower(body,poses,plants,fps,floor)
    _ease(poses,fps)
    fit._arm_clearance(body,poses,fps)
    fit._ground(body,poses,floor)
    _plant(body,poses,plants,fps,floor)
    fit._ground(body,poses,floor)
    with _GroundActionTrials(scene,rig,[bones[n] for n in axes]) as trials:
        action = trials.copy(trials.original)
        trials.bind(action)
        if not ac._bind(scene,rig,poses,frames,group='低位换撑'):
            return
        current,head_gap = [],[]
        for frame,view in zip(frames,projections):
            scene.frame_set(frame)
            points = mesh_world()
            low = points[points[:,2].argmin()]
            if not -.006<=low[2]-floor_object.at(low[None])[0]<=.025 or not check(points):
                return
            current.append(landmarks(view))
            head_gap.append(np.min(points[owner=='head',2])-floor)
        result = _accept(J,plan,observed,prior,frames[0],np.array(previous),
                         np.array(current),np.array(head_gap))
        if not result:
            return
        trials.commit(action)
    return result
