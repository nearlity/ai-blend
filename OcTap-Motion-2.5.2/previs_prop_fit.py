"""Metric grip and tip placement in the evaluated camera frame. No inference runtime in Blender."""
import numpy as np


def unit(a):
    return a / np.maximum(1.e-8,np.linalg.norm(a,axis=-1,keepdims=True))


def smooth(values, sigma):
    if len(values) < 3 or sigma < .3:
        return values.copy()
    n = min(len(values)-1, int(np.ceil(2.7*sigma)))
    kernel = np.exp(-np.arange(-n,n+1)**2/(2*sigma*sigma))
    padded = np.pad(values,[(n,n)]+[(0,0)]*(values.ndim-1),mode='edge')
    return sum(w*padded[i:i+len(values)] for i,w in enumerate(kernel/kernel.sum()))


def sparse(values, tolerance, protected=()):
    """Keep turns, contacts and the largest remaining multi-channel interpolation errors."""
    data = np.asarray(values,dtype=float) / tolerance
    keep = {0,len(data)-1,*(v for v in protected if 0 <= v < len(data))}
    intervals = list(zip(sorted(keep),sorted(keep)[1:]))
    while intervals:
        a,b = intervals.pop()
        if b-a < 2:
            continue
        delta = data[a:b+1]-np.linspace(data[a],data[b],b-a+1)
        error = np.linalg.norm(delta,axis=1)
        i = int(error.argmax())
        if error[i] > 1 and 0 < i < b-a:
            keep.add(a+i)
            intervals.extend(((a,a+i),(a+i,b)))
    return sorted(keep)


def observe(keys, frames):
    rows = np.asarray(keys,dtype=float)
    if rows.ndim != 2 or not len(rows) or not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0):
        raise ValueError('道具观测的帧序或坐标无效')
    return np.column_stack([np.interp(frames,rows[:,0],col) for col in rows.T[1:]])


def ray(p, lens):
    return np.column_stack(((p-lens[:,1:])*[1.,-1.]/lens[:,:1],-np.ones(len(p))))


def project(p, lens):
    return lens[:,1:] + p[:,:2]*[1.,-1.]*lens[:,:1]/np.maximum(.04,-p[:,2:])


def _dot(a,b):
    return (a*b).sum(-1,keepdims=True)


def metric_scale(depth_reference,diameter,lens,exterior):
    # The width measured on the image comes from the hem, closer than the apex.
    depth = lens[:,0]*.98 / np.maximum(1.,diameter)
    return np.clip(depth + .39*exterior,1.24,np.maximum(5.8,depth_reference*1.65))


def reframe(head, face, diameter, lens, camera, height, rate, exterior, improve, support=0.):
    """Infer body scale from a complete open canopy. A visible ground contact limits height motion."""
    diameter = smooth(diameter,max(1.1,rate*.104))
    depth = metric_scale(-head[:,2],diameter,lens,exterior)
    projected = smooth(face,rate*.039)
    projected[:,1] -= diameter*.018
    target = ray(projected,lens)*depth[:,None]
    # Do not let a measurement outlier switch the subject across the screen.
    mix = 1. if improve else .986
    delta = (target-head)*mix
    world_delta = np.einsum('nij,nj->ni',camera[:,:3,:3],delta)
    # Feet estimated to be in-frame stay on their measured support plane.
    feet = projected[:,1]+1.54*lens[:,0]/depth
    floor_weight = smooth(np.clip((1.12*height-feet)/(.18*height),0.,1.),rate*.16)
    world_delta[:,2] += (support-world_delta[:,2])*floor_weight
    # Cancelling a monocular depth spike requires smoothing the target position.
    # Smoothing the correction would leave the original spike in the result.
    source = np.einsum('nij,nj->ni',camera[:,:3,:3],head)+camera[:,:3,3]
    sigma = rate*(.048 if improve else .074)
    stable = smooth(source+world_delta,sigma)-source
    anchor = np.clip(np.abs(delta[:,2])/depth-.35,0.,1.)[:,None]
    return stable*anchor+(1.-anchor)*smooth(world_delta,sigma)


def _direction(grip, hub, lens, tilt, length):
    eye = unit(grip)
    probe = unit(ray(hub,lens))
    tangent = probe-eye*_dot(eye,probe)
    up = np.array([0.,1.,0.])
    tangent = unit(np.where(_dot(tangent,tangent) < 1.e-5,up-_dot(up,eye)*eye,tangent))
    alpha = np.deg2rad(tilt)
    if length > .3:
        distance = np.linalg.norm(grip-probe*_dot(grip,probe),axis=1)
        offset = np.arccos(np.clip(_dot(eye,probe)[:,0],-1.,1.))
        inferred = np.where(tilt<0,-1.,1.)*np.arccos(np.clip(distance/length,.03,.99))-offset
        # The apparent centre of a canopy is not always its apex.
        if length > .5:
            # Measure the apparent tilt at the canopy centre.
            incidence = np.arctan2(.68*length*np.cos(alpha),np.linalg.norm(grip,axis=1)+.68*length*np.sin(alpha))
            trust = np.clip((np.abs(tilt)-12.)/32.,0.,1.)
            alpha = np.clip(alpha-incidence + .28*trust*np.clip(inferred-alpha+incidence,-.42,.42),-1.25,1.24)
        else:
            alpha = np.clip(.42*alpha+.58*inferred,-1.25,1.24)
    axis = np.cos(alpha[:,None])*tangent + np.sin(alpha[:,None])*eye
    return unit(axis)


def _avoidance(grip, axis, obstacles, radii, low, high):
    relative = obstacles-grip[:,None]
    along = np.clip(_dot(relative,axis[:,None]),low,high)
    away = along*axis[:,None]-relative
    distance = np.linalg.norm(away,axis=-1,keepdims=True)
    amount = np.maximum(0.,radii[None,:,None]-distance)
    push = unit(away)*amount/np.maximum((amount>0).sum(axis=1,keepdims=True),1)
    return push.sum(axis=1),(push*along).sum(axis=1)


def _reach(grip,axis,shoulders,offsets,maximum):
    for i in range(shoulders.shape[1]):
        center = shoulders[:,i]-axis*offsets[i]
        delta = grip-center
        norm = np.linalg.norm(delta,axis=1,keepdims=True)
        grip = center+delta*np.clip(norm,.115,maximum[:,i:i+1])/np.maximum(norm,1.e-6)
    return grip


def _clearance(grip,axis,body,head,margin,prior=None):
    # The strip is clear along its full length if a plane parallel to its
    # centre line separates every trunk vertex with a positive margin.
    u = np.cross(axis,[0.,0.,1.])
    u = unit(np.where(_dot(u,u)<1.e-8,np.cross(axis,[0.,1.,0.]),u))
    v = np.cross(axis,u)
    phase = np.arange(32)*np.pi/16.
    directions = u[:,None]*np.cos(phase)[None,:,None]+v[:,None]*np.sin(phase)[None,:,None]
    relative = body-grip[:,None]
    depth = np.matmul(relative,directions.transpose(0,2,1))
    separation = -np.max(depth,axis=1)
    idx = np.arange(len(grip))
    def project(score,target):
        weight = _dot(directions,target[:,None])[:,:,0]*.085 if target is not None else 0.
        preferred = np.argmax(score+weight,axis=1)
        normal = directions[idx,preferred]
        return np.maximum(0.,margin-score[idx,preferred])[:,None]*normal
    shift = project(separation,prior[0] if prior is not None else None)
    sphere = _dot(directions,(grip-head)[:,None])[:,:,0]-.141
    return shift,project(sphere,prior[1] if prior is not None else None)


def _visible_shaft(grip, axis, head, obs, lens, length, hands, rate, seen):
    """Keep a measured open face on its side of the shaft, including on a profile turn."""
    if seen is None or len(obs)<3:
        return grip,axis
    face = project(head,lens)
    depth = np.maximum(.1,-head[:,2])
    width = np.maximum(1.,obs[:,4])
    delta = (obs[:,0]-face[:,0])/width
    rise = (obs[:,1]-face[:,1])/width
    good = np.asarray(seen,bool)&(rise>.14)&(obs[:,5]>=0)&(head[:,2]<-.3)
    if np.count_nonzero(good)<max(3,.3*len(good)):
        return grip,axis
    side = np.sign(np.median(delta[good]))
    if not side or np.mean(side*delta[good]>.035)<.65:
        return grip,axis
    # The canopy centroid can wander across a profile while the wrist remains
    # on the same side. Do not follow it through the visible head silhouette.
    weight = smooth((good & (side*delta>.012)).astype(float),.10*rate)[:,None]
    wrist = project(grip,lens)
    # If the wrist, rim and face are all visible, a shaft tilted back over a
    # shoulder may run behind the silhouette. Solve for a grazing line in 3D,
    # with the same lateral sign as the observed grip. The shoulder clearance
    # and arm reach passes still apply. An occluded hub is not a missing prop.
    if hands==2:
        weight *= np.clip((obs[:,5:6]-25.)/16.,0.,1.)
    lean = (obs[:,2]-obs[:,0])/np.maximum(.2*width,obs[:,1]-obs[:,3])
    lean = smooth(np.clip(-side*lean,-.1,.46),rate*.12)
    lateral = side*(wrist[:,0]-face[:,0])*depth/lens[:,0]
    measured = side*delta*depth*width/lens[:,0]
    target = (.048+.02*lean if hands==2 else .123+.146*lean)
    target = np.maximum(target,measured)
    adjusted = grip.copy()
    adjusted[:,0] += side*np.clip(target-lateral,-.18,.118)*(-grip[:,2]/depth)
    dy = (wrist[:,1]-obs[:,1]-.036*width)*(-grip[:,2]/lens[:,0])
    adjusted[:,1] += np.clip(dy,-.07,.035)
    # Tilt a resting canopy back over the shoulder, using the wrist ray
    # to preserve the on-screen grip position as its depth changes.
    retract = np.clip((adjusted[:,2]-head[:,2])-.285,0.,.067)
    if hands==2:
        retract = np.clip(adjusted[:,2]-head[:,2]-.35,-.072,.067)
    adjusted += unit(adjusted)*retract[:,None]
    centre = head-adjusted
    direct = unit(centre)
    # Retain the grip's depth, fit the measured side of the head. The tangent
    # cone bounds the closest approach in 3D rather than shadowing the face.
    lateral = np.broadcast_to([side,0.,0.],direct.shape)
    tangent = unit(lateral-_dot(lateral,direct)*direct)
    inward = unit(np.cross(direct,tangent))*side
    drift = (.54 if hands==2 else .62)+.57*lean[:,None]
    tangent = unit(tangent+drift*inward)
    sine = np.clip(.161/np.maximum(.001,np.linalg.norm(centre,axis=1,keepdims=True)),0.,.85)
    candidate = direct*np.sqrt(1.-sine*sine)+tangent*sine
    # Preserve the canopy tilt for side and distant views without evidence of
    # a shaft passing behind the head.
    reach = (obs[:,3]-face[:,1])/width
    weight *= smooth(np.clip((.15-reach)/.17,0.,1.),rate*.07)[:,None]
    # If the finite stick would cross the foreground, use a tangent plane
    # through the eye instead. A crossing strictly behind the head is valid.
    eye = unit(adjusted)
    radial = head-eye*_dot(eye,head)
    radial_unit = unit(radial)
    transverse = unit(np.cross(eye,radial_unit))
    transverse *= np.where(side*transverse[:,:1]<0.,-1.,1.)
    sine = np.clip(.162/np.maximum(.001,np.linalg.norm(radial,axis=1,keepdims=True)),0.,.998)
    plane = np.sqrt(1.-sine*sine)*transverse-sine*radial_unit
    viewer = unit(head)
    d = candidate-viewer*_dot(viewer,candidate)
    v = adjusted-viewer*_dot(viewer,adjusted)
    t = np.clip(-_dot(d,v)/np.maximum(1.e-8,_dot(d,d)),0.,length)
    margin = _dot(adjusted+t*candidate-head,viewer)
    front = smooth(np.clip((.02-margin)/.035,0.,1.),rate*.05)
    candidate = unit(candidate-plane*front*np.minimum(0.,_dot(candidate,plane)))
    return grip+weight*(adjusted-grip),unit(axis+weight*(candidate-axis))


def solve(observed, lens, points, indices, offsets, lengths, kind, rate, improve=False, *, core=None, rod=.74, face_visible=None):
    """Project the rigid prop to the hand, respecting shoulder reach and a finite shaft."""
    umbrella = kind=='umbrella'
    length = {'umbrella':rod,'fan':.327,'bottle':.142,'cup':.072,'phone':.078}.get(kind,.08)
    shaft = umbrella or kind=='fan'
    scale = rate/30.
    obs = smooth(observed,scale*(1.25 if improve else 1.65))
    shoulders = points[:,indices]
    wrists = points[:,np.array(indices)+2]
    head,chest,hips = points[:,4], points[:,5], points[:,6]
    shoulder_line = unit(points[:,0]-points[:,1])
    normal = unit(np.cross(shoulder_line,unit(chest-hips)))
    elbow_side = np.array([1.-2*i for i in indices])
    poles = shoulders + .26*elbow_side[None,:,None]*shoulder_line[:,None] - .57*unit(chest-hips)[:,None]
    poles -= .1*normal[:,None]
    if umbrella:
        poles += .45*normal[:,None]+.18*elbow_side[None,:,None]*shoulder_line[:,None]
    primary = shoulders.mean(axis=1)
    maximum = lengths.sum(axis=2)*.94
    if umbrella:
        # The carrier's facing changes continuously in profile. Front grip and
        # a canopy viewed from outside need opposite depth corrections.
        outside = smooth(np.clip((-obs[:,5]-12.)/12.,0.,1.),rate*.13)
        z = primary[:,2] + (1.-outside)*(.17+.141*normal[:,2])-outside*.232
        # Entry side chosen relative to the shoulders stays consistent through short occlusions.
        middle = (points[:,0]+points[:,1])*.5
        profile = np.zeros(len(obs))
        if len(indices)==1:
            z = middle[:,2]+.31-.07*normal[:,0]-.59*outside
        else:
            profile = smooth(np.clip((.85-normal[:,2])/.58,0.,1.)*
                             np.clip((24.-np.abs(obs[:,5]))/18.,0.,1.),rate*.14)
            z = z*(1.-profile)+(middle[:,2]-.23)*profile
        grip = ray(obs[:,:2],lens)*np.maximum(.52,-z)[:,None]
        side = 1. if np.median(obs[:,0]-project(head,lens)[:,0])>=0. else -1.
        if len(indices)==2:
            lateral = .07+.16*profile+.13*np.sin(profile*np.pi)
            grip[:,0] = middle[:,0]+side*np.maximum(lateral,side*(grip[:,0]-middle[:,0]))
        else:
            grip[:,0] += .11*normal[:,0]
    else:
        raw = wrists.mean(axis=1)
        inferred = ray(obs[:,:2],lens)*np.maximum(.3,-raw[:,2:])
        grip = raw+unit(inferred-raw)*np.minimum(.38,np.linalg.norm(inferred-raw,axis=-1,keepdims=True))*.86
    axis = _direction(grip,obs[:,2:4],lens,obs[:,5],length)
    if kind=='towel':
        axis = unit(-axis+np.array([0.,.14,0.]))
    if kind in ('cup','bottle','phone','bag','round'):
        axis = unit(axis*.33+np.array([0.,.72,0.]))
    grip = _reach(grip,axis,shoulders,offsets,maximum)
    desired,aim = grip.copy(),axis.copy()
    mid = (points[:,0]+points[:,1])*.5
    probes = np.stack([mid,.5*(mid+chest),chest,.67*chest+.33*hips,.33*chest+.67*hips],axis=1)
    torso = np.concatenate([probes+d*shoulder_line[:,None] for d in (-.08,0.,.08)],axis=1)
    spheres = np.concatenate([head[:,None],torso,hips[:,None]],axis=1)
    radii = np.array([.16]+[.15,.16,.16,.155,.152]*3+[.165])
    if not shaft:
        radii += .026
    if umbrella:
        rear = np.maximum(profile,outside)
        prior = unit(np.column_stack([side*(.37+.63*profile),np.zeros(len(grip)),.93-1.86*rear]))
        if len(indices)==1:
            prior[:,0] += .14*elbow_side[0]
        bias = (prior,prior)
    for step in range(32 if improve else 16):
        # A simultaneous projection onto the arm-length and obstacle constraints.
        push,bend = _avoidance(grip,axis,spheres,radii,-.04,length)
        if shaft:
            to = grip[:,None]+axis[:,None]*offsets[None,:,None]-shoulders
            direct = unit(to)
            distance = np.maximum(.01,np.linalg.norm(to,axis=2))
            stop = (lengths[:,:,0]**2-lengths[:,:,1]**2+distance**2)/(2.*distance)
            side = poles-shoulders
            hinge = unit(side-direct*_dot(side,direct))
            elbow = shoulders+direct*stop[:,:,None]+hinge*np.sqrt(np.maximum(
                .0001,lengths[:,:,0]**2-stop**2))[:,:,None]
            fore = np.concatenate([shoulders*(1.-v)+elbow*v for v in (.0,.4,.8,1.)]+[
                .6*elbow+.4*(shoulders+to)],axis=1)
            arm,tilt = _avoidance(grip,axis,fore,np.full(fore.shape[1],.11),.16,length)
            push += arm*.62
            bend += tilt*.62
        if umbrella:
            delta = head-grip
            along = _dot(delta,axis)
            radial = delta-along*axis
            above = np.clip(along+.155+.197*_dot(radial,radial)/.545**2-length,0.,.08)
            push += above*axis*.55
            bend += above*radial
        if umbrella and core is not None:
            body,skull = _clearance(grip,axis,core,head,.030,bias)
            push += .88*body+.58*skull
            bend += .22*body+.55*skull
        # Use ray distance as the reprojection residual, preserving scale along the line of sight.
        line = unit(ray(obs[:,:2],lens))
        target = unit(ray(obs[:,2:4],lens))
        tip = grip+length*axis
        push += (.27 if improve and umbrella else .19 if improve else .06)*(line*_dot(grip,line)-grip)
        if umbrella:
            bend += (.18 if improve else .09)*(target*_dot(tip,target)-tip)
        grip += .75*push+.055*(desired-grip)
        axis = unit(axis+.85*bend+.055*(aim-axis))
        grip = _reach(grip,axis,shoulders,offsets,maximum)
        if step%4==3:
            grip = smooth(grip,.64*scale)
            axis = unit(smooth(axis,.69*scale))
    if umbrella and core is not None:
        grip = smooth(grip,2.3*scale)
        axis = unit(smooth(axis,2.3*scale))
        for step in range(28):
            if step<18:
                # Spend the remaining depth freedom first, keeping the carrier's wrists close to their image rays.
                tip = grip+length*axis
                weight = .17 if improve else .09
                correction = weight*(line*_dot(grip,line)-grip)*(1.-.8*profile[:,None])
                grip += correction
                axis = unit(axis+weight*(target*_dot(tip,target)-tip)-.32*correction)
            if step<18:
                # An edge-on rim determines tilt more reliably than a shortened shaft.
                view = unit(grip)
                factor = np.clip(1.-np.abs(obs[:,5])/30.,0.,1.)[:,None]
                axis = unit(axis + .18*factor*view*_dot(aim-axis,view))
            body,skull = _clearance(grip,axis,core,head,.024,bias)
            grip += .72*body+.28*skull
            axis = unit(axis+1.25*body+1.77*skull)
            grip = _reach(grip,axis,shoulders,offsets,maximum)
            if step%3==0 and step<24:
                grip = smooth(grip,1.12*scale)
                axis = unit(smooth(axis,1.12*scale))
        # Resolve isolated switches between adjacent support planes without
        # introducing an unchecked spline between the angular samples.
        smooth_axis = unit(smooth(axis,1.55*scale))
        follow = smooth(grip,.86*scale)
        for _ in range(4):
            move,hit = _clearance(follow,smooth_axis,core,head,.023)
            follow = _reach(follow+move+hit,smooth_axis,shoulders,offsets,maximum)
        move,hit = _clearance(follow,smooth_axis,core,head,.018)
        if max(abs(move).max(),abs(hit).max())<.001:
            axis,grip = smooth_axis,follow
    for _ in range(4):
        grip = _reach(grip,axis,shoulders,offsets,maximum)
    if umbrella:
        # A wrist may project onto the opposite side in a profile view. Keep it
        # on the chest side of the torso, including when the camera sees a back.
        support = (points[:,0]+points[:,1])*.5
        def in_front(value):
            local = value-support
            x = _dot(local,shoulder_line)
            width = .048 if len(indices)==2 else .025
            if len(indices)==2:
                dx = np.clip(x,-width,width)-x
            else:
                dx = elbow_side[0]*np.maximum(0.,-width-elbow_side[0]*x)
            return value+shoulder_line*dx+normal*np.maximum(0.,(.401 if len(indices)==2 else .32)-_dot(local,normal))
        start = grip.copy()
        grip = in_front(grip)
        axis = unit(axis-(grip-start)*.76)
        if len(indices)==1:
            # A far-side hand in profile holds the shaft past the far shoulder.
            # A near-side hand should retain the incoming camera depth.
            far = smooth(np.clip((normal[:,0]*elbow_side[0]-.37)/.26,0.,1.),.27*rate)[:,None]
            at = grip-support
            shift = .105*elbow_side[0]-_dot(at,shoulder_line)
            grip += far*shift*shoulder_line
            axis[:,2:3] = (1.-far)*np.minimum(axis[:,2:3],-.38+.9*outside[:,None])+far*np.minimum(-.50,aim[:,2:3])
            axis = unit(axis)
            preference=unit(.42*normal+elbow_side[0]*shoulder_line)
            prior=unit((1.-far)*bias[0]+far*preference)
            bias=(prior,prior)
        else:
            hidden=outside[:,None]
            out=unit(np.column_stack([.47*axis[:,0],np.full(len(axis),.594),np.full(len(axis),.78)]))
            axis=unit(axis*(1.-hidden)+out*hidden)
            preference=unit(.7*normal + np.array([0.,0.,.82]))
            primary=unit((1.-hidden)*bias[0]+hidden*preference)
            bias=(primary,primary)
        if core is not None:
            for k in range(12):
                axis[:,1]=np.maximum(.36,axis[:,1])
                axis=unit(axis)
                push,head_delta = _clearance(grip,axis,core,head,.027,bias)
                axis = unit(axis+push*1.4+head_delta*1.82)
                grip = _reach(in_front(grip+.54*push+.26*head_delta),axis,shoulders,offsets,maximum)
        if face_visible is not None and len(indices)==1:
            # For a frontal wrist hold the observed elbow hangs underneath
            # the shoulder instead of flaring out towards the frame edge.
            frontal = smooth(np.clip((normal[:,2]-.75)/.2,0.,1.)*np.asarray(face_visible),rate*.1)
            poles -= frontal[:,None,None]*.27*elbow_side[None,:,None]*shoulder_line[:,None]
        if face_visible is not None and len(indices)==2:
            # When the hands meet below the chest the elbows fall beside
            # the lower ribs instead of crossing the torso in projection.
            frontal = smooth(np.clip((normal[:,2]-.75)/.2,0.,1.)*np.asarray(face_visible),rate*.1)
            poles += frontal[:,None,None]*(.08*elbow_side[None,:,None]*shoulder_line[:,None]-.32*normal[:,None])
        grip,axis = _visible_shaft(grip,axis,head,obs,lens,length,len(indices),rate,face_visible)
        grip = _reach(grip,axis,shoulders,offsets,maximum)
        grip = smooth(grip,1.17*scale)
        axis = unit(smooth(axis,1.14*scale))
        if core is not None:
            for k in range(6):
                push,hit = _clearance(grip,axis,core,head,.018 if face_visible is not None else .027)
                grip = _reach(grip+push*.84+hit*.68,axis,shoulders,offsets,maximum)
                axis = unit(axis+hit*1.42+push*.68)
        # Lift the apex along the shaft until the spherical head and any
        # elevated shoulder under the hem both clear the curved fabric.
        radial = head-grip
        axial = _dot(radial,axis)
        span = np.linalg.norm(radial-axial*axis,axis=1,keepdims=True)
        height = .168+.067*span/.54+.175*(span/.54)**2
        need = np.clip(height+axial-length,0.,.145)
        if core is not None:
            relative=core-grip[:,None]
            rise=_dot(relative,axis[:,None])
            r=np.linalg.norm(relative-rise*axis[:,None],axis=2,keepdims=True)
            sag=(.084*r/.54+.17*(r/.54)**2)*length/.74
            occupied=np.max(np.where(r<.558,rise+sag+.025-length,0.),axis=1)
            need=np.maximum(need,np.minimum(occupied,.128))
        raise_by=np.maximum(need,smooth(need,1.7*scale))
        grip = _reach(grip+axis*raise_by,axis,shoulders,offsets,maximum)
    if kind=='fan':
        # An open fan with visible pleats lies across the image, not flat
        # against its carrier's sleeve. Prefer a slightly nearer palm depth.
        line=unit(ray(obs[:,:2],lens))
        span=unit(ray(obs[:,2:4],lens)-ray(obs[:,:2],lens))
        axis=unit(.83*span+.17*axis-.26*line)
        grip=_reach(grip-.22*line,axis,shoulders,offsets,maximum)
    return grip,axis,smooth(poles,1.9*scale),length


def relax_carry(grip,axis,points,indices,offsets,maximum,core,obs,lens,seen,rate):
    """Use a foreshortened visible grip and the rim to resolve a side-on carry."""
    if seen is None or core is None or len(grip)<3:
        return grip,axis
    head = points[:,4]
    face = project(head,lens)
    span = np.maximum(obs[:,4],1.)
    dx = (obs[:,0]-face[:,0])/span
    rise = (obs[:,1]-face[:,1])/span
    lean = (obs[:,2]-obs[:,0])/span
    shoulders = points[:,indices]
    middle = points[:,:2].mean(axis=1)
    line = unit(points[:,0]-points[:,1])
    normal = unit(np.cross(line,points[:,5]-points[:,6]))
    measured = seen & (rise>.21) & (rise<.56) & (np.abs(dx)<.19)
    if len(indices)==1:
        # A visible profile, short projected grip and a hub on the other
        # side of the face describe a pole resting behind the far shoulder.
        side = 1.-2.*indices[0]
        evidence = np.clip((side*normal[:,0]-.53)/.28,0.,1.)*np.clip((-side*lean-.21)/.16,0.,1.)
        measured &= (side*dx>.015) & (obs[:,5]>0.)
        desired = head + np.stack([np.full(len(head),.196*side),-.29-.08*rise,
                                    np.full(len(head),-.075)],axis=1)
        backward = np.clip(-side*lean*1.55,.33,.69)
        direction = unit(np.stack([-side*backward,np.full(len(head),.69),np.full(len(head),-.46)],axis=1))
    else:
        # Fold the elbows on a two-handed profile. The depth needed for
        # frontal clearance should not become an arm's-length reach here.
        evidence = np.clip((np.abs(normal[:,0])-.63)/.25,0.,1.)
        measured &= (dx*normal[:,0]>.018) & (obs[:,5]>-8.)
        offset = grip-middle
        # A grip pulled across the far shoulder can fold the near elbow
        # through the chest. Centre it between the two arm sockets.
        desired = grip-normal*np.maximum(_dot(offset,normal)-.30,0.)-line*_dot(offset,line)
        direction = unit(axis+(grip-desired)*.6)
    weight = smooth(evidence*measured,rate*.105)[:,None]
    if np.max(weight)<.1:
        return grip,axis
    proposed = grip+(desired-grip)*weight
    tilt = unit(axis+(direction-axis)*weight)
    for _ in range(6):
        move,hit = _clearance(proposed,tilt,core,head,.021)
        proposed = _reach(proposed+move+hit,tilt,shoulders,offsets,maximum)
    active = np.minimum(1.,weight*8.)
    return grip+active*(proposed-grip),unit(axis+active*(tilt-axis))


def clear_head(grip,axis,cloud,shoulders,offsets,maximum,rate):
    """Separate a rigid shaft from a skinned head in camera space before key reduction."""
    if not len(grip) or not np.isfinite(cloud).all() or cloud.shape[1]<8:
        return grip,axis
    center=(cloud.max(1)+cloud.min(1))*.5
    delta=grip-center
    # Prefer an outward tilt about the existing grip. Keep the side stable
    # across turns, without steering toward the visible part of the face.
    nearest=delta-axis*_dot(delta,axis)
    lateral=smooth(nearest,rate*.14)
    width=np.ptp(cloud[:,:,0],axis=1,keepdims=True)
    sign=np.where(lateral[:,0:1]>=0.,1.,-1.)
    outward=unit(lateral)+np.array([1.,0.,0.])*sign*.48
    out=axis.copy()
    shift=np.zeros_like(grip)
    tilt=np.zeros_like(axis)
    for _ in range(5):
        normal=unit(outward-out*_dot(outward,out))
        distance=((grip+shift)[:,None]-cloud)
        gap=np.einsum('nki,ni->nk',distance,normal).min(axis=1,keepdims=True)
        reserve=np.clip(.089*width,.03,.048)
        need=np.clip(reserve-gap,0.,.14)
        need=np.where((width>.05)&(width<.84),need,0.)
        if not (need>.0005).any():
            break
        push=np.maximum(need,smooth(need,rate*.09))
        lever=np.maximum(.14,_dot(center-grip,out))
        tilt+=normal*(.82*push/lever)
        tilt*=np.minimum(1.,.40/np.maximum(np.linalg.norm(tilt,axis=1,keepdims=True),1.e-8))
        out=unit(axis+tilt)
        move=shift+normal*(.21*push)
        move*=np.minimum(1.,.065/np.maximum(np.linalg.norm(move,axis=1,keepdims=True),1.e-8))
        shift=_reach(grip+move,out,shoulders,offsets,maximum)-grip
    return grip+shift,out


def _measured_shaft(grip,axis,cloud,core,shoulders,offsets,maximum,slope,rate,*,block_lift=None):
    """Keep the observed shaft slope, using depth before sacrificing image alignment."""
    center = (cloud.max(1)+cloud.min(1))*.5
    side = np.sign(np.median(grip[:,0]-center[:,0]))
    if len(offsets)>1 and abs(np.median(slope))>.04:
        side = -np.sign(np.median(slope))
    target_z = smooth(axis[:,2:3],rate*.095)
    def aim(g):
        z = target_z/np.sqrt(np.maximum(.07,1.-target_z**2))
        # Perspective projection: the normal of the plane through the
        # eye and the measured image line must be perpendicular to the pole.
        xy = g[:,:2]/np.maximum(.1,-g[:,2:3])
        return unit(np.column_stack([slope,np.ones(len(g)),z])-np.column_stack([xy*z,np.zeros(len(g))]))
    def along(g,a,points):
        u = unit(np.cross(a,[0.,0.,1.]))
        v = np.cross(a,u)
        phi = np.arange(24)*np.pi/12.
        normals = u[:,None]*np.cos(phi)[None,:,None]+v[:,None]*np.sin(phi)[None,:,None]
        gap = -np.matmul(points-g[:,None],normals.transpose(0,2,1)).max(axis=1)
        idx = np.arange(len(g))
        select = (gap+.04*side*normals[:,:,0]).argmax(axis=1)
        return normals[idx,select]*np.maximum(.034-gap[idx,select,None],0.)
    # Tuck the wrist toward the shoulder before separating the shaft.
    g = grip.copy()
    g[:,1] += .042 if block_lift is None else block_lift
    g[:,2] -= .105
    if block_lift is not None:
        # A 3D-safe shaft can still project over the face. Reserve space
        # for the thickness of the rod and for sparse curve interpolation.
        tangent = unit(np.column_stack((np.ones(len(g)),-slope,np.zeros(len(g))))) * side
        boundary = np.einsum('nki,ni->nk',cloud,tangent)/np.maximum(.1,-cloud[:,:,2])
        edge = boundary.max(axis=1,keepdims=True)
        if len(offsets)>1:
            # Keep stacked wrists close to the chest centre. Sloping rods
            # need more room for the subsequent camera and rim adjustment.
            reserve = .021+.012*np.clip(np.abs(slope[:,None])/.22,0.,1.)
    for _ in range(14):
        a = aim(g)
        move = along(g,a,cloud)
        body = along(g,a,core) if core is not None else 0.
        proposed = g+.85*move+.72*body
        if block_lift is not None:
            gap = _dot(proposed,tangent)+edge*proposed[:,2:3]
            if len(offsets)>1:
                proposed += tangent*np.clip(reserve-gap,-.018,.04)
            else:
                proposed += tangent*np.clip(.032-gap,0.,.04)
                # At shoulder height an inclined shaft can enter the sleeve
                # even though the wrist is in front. Reserve the upper-arm
                # cross section plus the possible forward socket slide.
                shoulder = shoulders[:,0]
                normal = unit(np.column_stack((np.zeros(len(g)),-a[:,2],a[:,1])))
                clearance = _dot(proposed-shoulder,normal)[:,0]
                margin = np.minimum(.19,maximum[:,0]*.33)
                delta = shoulder-proposed
                lateral = np.abs(delta[:,0]-delta[:,1]*a[:,0]/np.maximum(.25,a[:,1]))
                near = np.clip((.22-lateral)/.08,0.,1.)*np.clip((delta[:,1]+.08)/.12,0.,1.)
                # Move along the camera ray. Do not change the measured
                # wrist pixel or rotate the shaft across the face.
                push = near*np.clip(margin-clearance,0.,.05)
                proposed -= proposed/np.maximum(.1,-proposed[:,2:])*push[:,None]
        g = _reach(proposed,a,shoulders,offsets,maximum)
        g = smooth(g,rate*.029)
    g = _reach(smooth(g,rate*.057),aim(g),shoulders,offsets,maximum)
    a = aim(g)
    return clear_head(g,a,cloud,shoulders,offsets,maximum,rate)


def _lower_along_shaft(grip,axis,shoulders,offsets,reach,lens,target,rate):
    """Let a two-handed grip slide down the same line within both reach spheres."""
    y = (lens[:,2]-target)/lens[:,0]
    amount = (grip[:,1]+y*grip[:,2])/np.maximum(.25,axis[:,1]+y*axis[:,2])
    delta = grip[:,None]+offsets[None,:,None]*axis[:,None]-shoulders
    dot = np.einsum('nki,ni->nk',delta,axis)
    limit = dot+np.sqrt(np.maximum(0.,dot**2+reach**2-np.sum(delta**2,axis=2)))
    slide = np.clip(np.minimum(amount,limit.min(axis=1)),0.,.09)
    return grip-axis*np.minimum(slide,smooth(slide,.08*rate))[:,None]


def _canopy_length(grip,axis,cloud,length):
    """Enclose the swept head, including hair, below the cloth and diagonal struts."""
    points = cloud-grip[:,None]
    height = _dot(points,axis[:,None])
    radius = np.linalg.norm(points-height*axis[:,None],axis=2)/.54
    # The entire umbrella mesh scales along its local Z axis. At the
    # runner, the diagonal brace is lower than the fabric itself.
    cloth = 1.-(.084*radius+.17*radius**2)/.74
    brace = .762+radius*.27
    fraction = np.maximum(.60,np.minimum(cloth,brace))
    need = np.where(radius<1.05,(height[:,:,0]+.026)/fraction,0.)
    return float(np.clip(need.max(),length,max(length,1.04)))


def _stable_carry(grip,axis,points,indices,offsets,maximum,core,obs,lens,rate):
    """Filter a discontinuous constraint residual without retiming the observed hand."""
    if len(grip)<6 or core is None:
        return grip,axis
    shoulder = points[:,indices]
    base = ray(obs[:,:2],lens)*(-grip[:,2:3])
    residual = grip-base
    jump = np.linalg.norm(np.diff(project(grip,lens)-obs[:,:2],axis=0),axis=1)
    spikes = jump>np.maximum(4.,.018*obs[:-1,4])*30./rate
    if not spikes.any():
        return grip,axis
    strength = np.maximum(np.r_[spikes,False],np.r_[False,spikes]).astype(float)
    weight = np.minimum(1.,smooth(strength,rate*.09)*8.)[:,None]
    target = ray(obs[:,:2],lens)*-smooth(grip[:,2:3],rate*.086)+smooth(residual,rate*.086)
    # Depth jumps do not show up in pixel space but would still flip the elbows.
    g = grip+weight*(target-grip)
    a = unit(axis+weight*(smooth(axis,rate*.073)-axis))
    for _ in range(4):
        move,hit = _clearance(g,a,core,points[:,4],.019)
        g = _reach(g+move+hit,a,shoulder,offsets,maximum)
    return grip+weight*(g-grip),a


def _covered_grip(grip,axis,points,indices,offsets,maximum,core,obs,lens,length,rate):
    """An outside view reverses depth order. Carry the grip just outside the near shoulder."""
    if core is None or len(indices)!=2:
        return grip,axis
    head = points[:,4]
    obs = smooth(obs,.11*rate)
    z = head[:,2:3]+.025
    hand = ray(obs[:,:2],lens)*(-z)
    side = np.sign(np.median(obs[:,0]-obs[:,2]))
    hand[:,0] += .090*side
    hand[:,1] += .014
    hub = ray(obs[:,2:4],lens)*(-z-length*np.clip(np.sin(np.deg2rad(-obs[:,5:6])),.54,.7))
    direction = unit(hub-hand)
    for _ in range(9):
        body,skull = _clearance(hand,direction,core,head,.028)
        hand = _reach(hand+body+.58*skull,direction,points[:,indices],offsets,maximum)
        direction = unit(direction+.92*skull)
    return hand,direction


def _brace_clearance(grip,axis,points,indices,offsets,maximum,length,rate):
    """Slide the grip along the pole when a forehead approaches a lower runner brace."""
    delta = points[:,4]-grip
    along = _dot(delta,axis)
    radial = np.linalg.norm(delta-axis*along,axis=1,keepdims=True)
    brace = (.765+.27*radial/.54)*length
    need = np.clip(along+.137-brace,0.,.025)
    lift = np.maximum(need,smooth(need,.087*rate))
    return _reach(grip+lift*axis,axis,points[:,indices],offsets,maximum)
