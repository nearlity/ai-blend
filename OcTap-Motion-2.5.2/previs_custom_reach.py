"""Fit measured reach and cropped gestures on custom characters."""
import numpy as np
from .previs_closeup_arms import _project
from .previs_deck_contact import _positions

def angle(a,b):
    return np.arctan2(a[:,1]*b[:,0]-a[:,0]*b[:,1],(a*b).sum(axis=1))

def turn(axis,a):
    x,y,z=axis.T
    m=np.zeros((len(x),3,3))
    m[:,0,1],m[:,1,0]=-z,z
    m[:,1,2],m[:,2,1]=-x,x
    m[:,2,0],m[:,0,2]=-y,y
    return np.eye(3)+np.sin(a)[:,None,None]*m+(1-np.cos(a))[:,None,None]*(m@m)

def refine(rotations, roots, rest, cameras, intrinsics, points, fps, *, rig=None):
    n=len(roots)
    if n<5 or points.shape!=(n,17,3) or not np.isfinite(points[:,:11]).all():return rotations, 0
    points=np.nan_to_num(points,nan=0.,posinf=0.,neginf=0.)
    src=points[:,:,:2]
    xyz=_positions(rotations,roots,rest)
    uv=_project(xyz,cameras,intrinsics)
    shoulder,elbow,wrist=(src[:,i:i+2] for i in (5,7,9))
    gap=lambda a:np.linalg.norm(a[:,0]-a[:,1],axis=1)
    span=gap(shoulder)
    eg=gap(elbow)
    wg=gap(wrist)
    both=(points[:,5:11,2].min(1)>.68)&(span>10)&(points[:,0,2]>.5)
    both&=(src[:,5:11,:].min((1,2))>1)
    both&=(wrist[:,:,1].max(1)<src[:,0,1])&(elbow[:,:,1].max(1)<shoulder[:,:,1].min(1))
    both&=(((wrist-elbow)[:,:,1]<-.28*span[:,None]).all(1))
    both&=((wrist[:,0,0]-wrist[:,1,0])*(shoulder[:,0,0]-shoulder[:,1,0])>0)
    both&=((uv[:,16,0]-uv[:,17,0])*(shoulder[:,0,0]-shoulder[:,1,0])>0)
    both&=np.max(np.linalg.norm(uv[:,16:18]-shoulder,axis=2),axis=1)<.85*span
    both&=np.isfinite(points[:,5:11]).all((1,2))
    strength=np.where(both,np.clip((eg-wg)/np.maximum(span*.40,1),0,1),0.)
    kernel=np.array([1.,2.,3.,2.,1.])
    out=rotations.copy()
    weight=np.convolve(strength,kernel,'same')/kernel.sum()
    # A single detection cannot authorize a reach. Never fill a hidden actor.
    weight=np.maximum(weight,strength)
    weight*=both&(np.convolve((strength>.15).astype(float),np.ones(3),'same')>=2)
    if not np.any(weight):return rotations,0
    for j in (0,1):
        for bone,obs,child,cap in [(16+j,5+j,18+j,.21),(18+j,7+j,20+j,.73)]:
            delta=angle(uv[:,child]-uv[:,bone],src[:,obs+2]-src[:,obs])
            delta=np.where(strength>0,np.clip(delta,-cap,cap),0.)
            d=np.convolve(delta*strength,kernel,'same')/np.maximum(np.convolve(strength,kernel,'same'),1.e-8)
            step=turn(cameras[:,:3,2],weight*d)
            out[:,bone]=step@rotations[:,bone]
            if bone>=18:
                # Rotate the wrist with its forearm, with a small extra palm turn only
                # where the measured wrists draw close and continue inward.
                extra=np.clip((1.35-wg/np.maximum(span,1))*.50+np.maximum(0.,d*np.sign(elbow[:,j,0]-elbow[:,1-j,0])-.22)*.96,0,.65)
                sign=np.sign(elbow[:,j,0]-elbow[:,1-j,0])
                step=turn(cameras[:,:3,2],weight*extra*sign)@step
                for k in (20+j,22+j):
                    out[:,k]=step@rotations[:,k]
    new=_project(_positions(out,roots,rest),cameras,intrinsics)
    goal=wg*np.clip(gap(uv[:,16:18])/np.maximum(span,1),1.,1.05)
    residual=(gap(new[:,20:22])-goal)
    for j in (0,1):
        a=18+j
        sign=np.sign(elbow[:,j,0]-elbow[:,1-j,0])
        size=np.linalg.norm(new[:,a]-new[:,a+2],axis=1)
        angle_fix=np.where(weight>0,sign*weight*np.clip(residual/np.maximum(1,2*size),-.10,.16),0)
        step=turn(cameras[:,:3,2],angle_fix)
        for k in (a,a+2,a+4):out[:,k]=step@out[:,k]
    active = _elevate(out, roots, rest, cameras, intrinsics, src, both, weight, span, wg, fps)
    if _cycles(points) is not None:
        active |= _swing(out, roots, rest, cameras, intrinsics, points, fps)
        if rig is not None:
            _clear_head(out, roots, rest, cameras, points, _arm_clouds(rig,rest))
    return out,int(np.count_nonzero((weight>0) | active))


def _arm_clouds(rig, rest):
    """Bind-space samples of the head and sleeves, including inherited twist groups."""
    from .base_bodies import MODEL_TO_BODY, NAMES
    wanted = (15, 16, 17, 18, 19)
    clouds = {joint: [] for joint in wanted}
    for mesh in rig.children:
        if mesh.type != 'MESH' or mesh.find_armature() != rig:
            continue
        groups = {}
        for group in mesh.vertex_groups:
            bone = rig.data.bones.get(group.name)
            while bone and bone.name not in NAMES:
                bone = bone.parent
            if bone and NAMES.index(bone.name) in wanted:
                groups[group.index] = NAMES.index(bone.name)
        if not groups:
            continue
        transform = rig.matrix_world.inverted() @ mesh.matrix_world
        for vertex in mesh.data.vertices:
            link = max(vertex.groups, key=lambda g:g.weight, default=None)
            if link and link.group in groups and link.weight > .5:
                clouds[groups[link.group]].append(tuple(transform @ vertex.co))
    result = {}
    for joint, points in clouds.items():
        if len(points) < 4:
            continue
        local = np.asarray(points) @ MODEL_TO_BODY - rest[joint]
        # Keep the support vertices in a spread of directions on detailed rigs.
        if len(local) > 128:
            dirs = np.indices((5,5,5)).reshape(3,-1)-2
            local = local[np.unique(np.argmax(local @ dirs, axis=0))]
        result[joint] = local
    return result


def _outward(collar, arm, fore, sleeve, cuff, head, valid):
    """In a side-normalized image plane, open the elbow, then recover the wrist."""
    def rotate(points, angle):
        co, si = np.cos(angle), np.sin(angle)
        matrix = np.stack((co,-si,si,co),axis=1).reshape(-1,2,2)
        return np.einsum('n...i,nij->n...j',points,matrix)

    def dot(a,b):
        return np.einsum('n...i,ni->n...',a,b)

    length = np.linalg.norm(arm,axis=1)
    margin = .025*length
    # Share the opening in equal arc lengths, so short clavicles rotate
    # farther than long humeri without dropping the elbows below the ears.
    ratio = np.clip(length/np.maximum(1.e-6,np.linalg.norm(collar,axis=1)),.5,3.)
    room = np.clip(np.arctan2(collar[:,1],collar[:,0]),0.,.7)
    def gap(edge, anchor, cloud):
        normal = np.column_stack((edge[:,1],-edge[:,0]))
        normal /= np.maximum(np.linalg.norm(normal,axis=1),1.e-7)[:,None]
        return dot(anchor,normal)+dot(cloud,normal).min(1)-dot(head,normal).max(1)

    def opening(angle):
        shoulder = rotate(collar,np.minimum(angle*ratio,room))
        edge = rotate(arm,angle)
        elbow = shoulder+edge
        return elbow, np.minimum(gap(edge,shoulder,rotate(sleeve,angle)),gap(fore,elbow,cuff))

    # Move the shoulder laterally as well as the elbow. A pure elbow swing
    # cannot clear a wide temple at the proximal end of the upper arm.
    lo = np.zeros(len(arm))
    hi = np.where(valid & (opening(lo)[1] < margin), .48, 0.)
    for _ in range(9):
        mid = (lo+hi)*.5
        ok = opening(mid)[1] >= margin
        lo,hi = np.where(ok,lo,mid),np.where(ok,mid,hi)
    open_angle = np.maximum(hi,np.convolve(hi,[.25,.50,.25],'same'))*valid
    elbow = opening(open_angle)[0]
    # Preserve hand direction and recover lateral position whenever the
    # rotated forearm remains outside the same silhouette.
    delta = elbow[:,0]-arm[:,0]-collar[:,0]
    desired = (fore[:,0]-delta)/np.maximum(np.linalg.norm(fore,axis=1),1.e-7)
    lo = np.zeros(len(arm))
    hi = np.clip(np.arctan2(fore[:,0],fore[:,1])-np.arcsin(np.clip(desired,-1.,1.)),0.,.65)
    for _ in range(9):
        mid = (lo+hi)*.5
        ok = gap(rotate(fore,-mid),elbow,rotate(cuff,-mid)) >= margin
        lo,hi = np.where(ok,mid,lo),np.where(ok,hi,mid)
    lost = delta + rotate(fore,-lo)[:,0] - fore[:,0]
    return np.minimum(open_angle*ratio,room),open_angle,lo,np.maximum(lost,0.)


def _clear_head(out, roots, rest, cameras, points, clouds):
    """Reserve physical clearance before FK baking, after wrist reprojection."""
    if 15 not in clouds:
        return
    xyz = _positions(out,roots,rest)
    side = np.sign(points[:,5,0]-points[:,6,0])
    raised = ((points[:,5:11,2].min(1) > .65)
              & (points[:,9:11,1].max(1) < points[:,0,1])
              & (points[:,0,2] > .5))
    for j, sign in enumerate((side,-side)):
        collar, upper, fore = 13+j, 16+j, 18+j
        if fore not in clouds or upper not in clouds:
            continue
        basis = cameras[:,:3,:2].copy()
        basis[:,:,0] *= sign[:,None]
        def xy(v):
            return np.einsum('n...i,nij->n...j',v,basis)
        def mesh(joint):
            return xy(clouds[joint] @ out[:,joint].transpose(0,2,1))
        arm = xy(xyz[:,fore]-xyz[:,upper])
        lower = xy(xyz[:,20+j]-xyz[:,fore])
        valid = (raised & (sign != 0.) & (lower[:,1] > .5*np.linalg.norm(lower,axis=1))
                 & (arm[:,1] > .5*np.linalg.norm(arm,axis=1)))
        head = mesh(15)+xy(xyz[:,15]-xyz[:,collar])[:,None]
        start = xy(xyz[:,upper]-xyz[:,collar])
        spread,opening,return_angle,lost = _outward(start,arm,lower,mesh(upper),mesh(fore),head,valid)
        # Preserve fingertip proximity when a wide sleeve limits elbow flexion.
        # Never add more wrist deviation than the forearm's inward rotation.
        palm = np.minimum(return_angle,np.minimum(.30,lost/np.maximum(.70*np.linalg.norm(lower,axis=1),1.e-7)))
        for bone,angle in ((collar,-spread),(upper,-opening),(fore,return_angle),
                           (20+j,palm),(22+j,palm)):
            out[:,bone] = turn(cameras[:,:3,2],sign*angle*valid) @ out[:,bone]


def _cycles(points):
    """Repeated bilateral opening and closing, excluding crossed or passing feet."""
    legs = points[:,15:17,1]-points[:,11:13,1]
    span = points[:,15,0]-points[:,16,0]
    if (len(points)<12 or not np.isfinite(points[:,11:17]).all()
            or np.min(points[:,[11,12,15,16],2])<.6 or np.min(legs)<8
            or np.any(span*np.sign(np.median(span))<=0)):
        return
    width = np.abs(span)/np.median(legs)
    def repeated(mask):
        return sum(b-a>=2 for a,b in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2))>=2
    if repeated(width>.78) and repeated(width<.24):
        return width


def _swing(out, roots, rest, cameras, intrinsics, points, fps):
    """Use both visible downswings as well as the overhead phase on shorter binds."""
    valid = (points[:,5:11,2].min(1)>.65)
    valid &= ((points[:,9,0]-points[:,10,0])*(points[:,5,0]-points[:,6,0])>0)
    if np.mean(valid)<.60:
        return np.zeros(len(out),bool)
    xyz = _positions(out, roots, rest)
    pixels = _project(xyz,cameras,intrinsics)
    span = np.linalg.norm(pixels[:,16]-pixels[:,17],axis=1)
    signed = np.sign(pixels[:,16,0]-pixels[:,17,0])
    mid = pixels[:,16:18,0].mean(1)
    valid &= (span>10) & (signed*(points[:,5,0]-points[:,6,0])>0)
    valid &= np.linalg.norm(points[:,5:7,:2]-pixels[:,16:18],axis=2).max(1)<.85*span
    amplitude = (points[:,5:7,1]-points[:,9:11,1]).mean(1)/np.maximum(1.,span)
    if np.sum(valid & (amplitude>1.1))<.18*fps or np.sum(valid & (amplitude<-1.1))<.18*fps:
        return np.zeros(len(out),bool)
    # Only use the additional range of a short collar where both shoulders
    # sit below the observed player. Leave room around the cranium.
    up = np.clip((amplitude-.25)/1.25,0.,1.)*valid
    for j,sign in enumerate((signed,-signed)):
        collar = pixels[:,16+j]-pixels[:,13+j]
        tilt = np.arctan2(-collar[:,1],sign*collar[:,0])
        short = (pixels[:,16+j,1]-points[:,5+j,1])/np.maximum(1.,span)
        change = up*np.clip(short,0.,.28)*np.clip((.75-tilt)/.23,0.,1.)
        out[:,13+j] = turn(cameras[:,:3,2],sign*change) @ out[:,13+j]
    xyz = _positions(out,roots,rest)
    for j,sign in enumerate((signed,-signed)):
        targets = points[:,[7+j,9+j],:2].copy()
        below = np.clip(-amplitude,0.,1.)
        margins = np.column_stack((.68+.04*below,.30+.44*below))*span[:,None]
        targets[:,:,0] = mid[:,None]+sign[:,None]*np.maximum(
            margins,(targets[:,:,0]-mid[:,None])*sign[:,None])
        twists = _fit_arm(xyz[:,16+j],xyz[:,18+j],xyz[:,20+j],targets,
                          cameras,intrinsics,np.median(span[valid])*5.)
        # Soften isolated pose errors without changing unmeasured frames.
        twists *= valid[:,None,None]
        padded = np.pad(twists,((1,1),(0,0),(0,0)),mode='edge')
        twists = (.16*padded[:-2]+.68*twists+.16*padded[2:])*valid[:,None,None]
        for v,indices in ((twists[:,0],[16+j]),(twists[:,1],[18+j,20+j,22+j])):
            theta = np.linalg.norm(v,axis=1)
            step = turn(v/np.maximum(theta[:,None],1.e-8),np.minimum(theta,.29))
            out[:,indices] = step[:,None]@out[:,indices]
    return valid


def _elevate(out, roots, rest, cameras, intrinsics, src, both, weight, span, wg, fps):
    """Balance head clearance and height while keeping the bind lengths and local wrist pose."""
    # The wrist cannot reach the measured height by opening an already straight
    # elbow. The clavicle can still rotate, especially on a flat T-pose bind.
    uv = _project(_positions(out, roots, rest), cameras, intrinsics)
    collar = uv[:,16:18] - uv[:,13:15]
    lengths = np.linalg.norm(collar, axis=2)
    sign = np.sign(collar[:,:,0])
    eligible = both & (sign[:,0]*sign[:,1] < 0) & (lengths.min(1) > .12*span)
    miss = (uv[:,20:22,1] - src[:,9:11,1]).min(1)
    fore = np.linalg.norm(rest[20:22]-rest[18:20],axis=1)
    palm = np.linalg.norm(rest[22:24]-rest[20:22],axis=1)
    if min(fore.min(),palm.min()) < 1.e-6:
        return np.zeros(len(out), dtype=bool)
    # Ramp through visible neighbouring overhead poses only.
    radius = min((len(out)-1)//2, max(1,round(.10*fps)))
    nearby = np.convolve((weight>0).astype(float), np.ones(2*radius+1), 'same')>0
    eligible &= nearby & (miss > 0)
    if not eligible.any():
        return eligible
    # A flat collar needs elevation. A steeply raised one brings the shoulder
    # in against the head, so open it a little before steering the elbows.
    theta = np.arctan2(-collar[:,:,1], np.abs(collar[:,:,0]))
    room = np.clip(.47-theta, -.35, .55)
    strength = np.clip(miss/np.maximum(lengths.max(1),1.),0.,1.) * eligible
    kernel = np.r_[1:radius+2,radius:0:-1]
    blend = np.convolve(strength,kernel/kernel.sum(),'same')
    blend = np.maximum(blend, strength*weight)*eligible
    for j in (0,1):
        step = turn(cameras[:,:3,2], sign[:,j]*room[:,j]*blend)
        out[:,13+j] = step @ out[:,13+j]

    # Elevation also narrows both shoulders. Leave room for the hands by
    # counter-rotating the upper arms when the projected fingers would cross.
    new = _project(_positions(out, roots, rest), cameras, intrinsics)
    # A hand bone can stop at the knuckles or extend to the fingertips.
    # Estimate the tip from its axis and forearm length, not bone length.
    tips = new[:,20:22] + (new[:,22:24]-new[:,20:22])*(.70*fore/palm)[:,None]
    space = (tips[:,0,0]-tips[:,1,0])*sign[:,0]
    width = np.linalg.norm(new[:,20:22]-new[:,18:20],axis=2).mean(1)
    guard = np.maximum(.12*width, wg-.77*span)
    close = np.clip((1.15-wg/np.maximum(span,1.))*4,0.,1.)
    shift = .5*np.maximum(-.35*width*close,guard-space)*blend
    for j in (0,1):
        dy = np.maximum(1.,new[:,16+j,1]-new[:,18+j,1])
        radial = sign[:,j]*(new[:,18+j,0]-new[:,15,0])
        spread = np.clip(.78*width-radial, 0., .24*dy) * blend
        angle_fix = -sign[:,j]*np.minimum(.30,np.maximum(spread,shift)/dy)
        out[:,16+j] = turn(cameras[:,:3,2],angle_fix) @ out[:,16+j]
        reach = np.maximum(width, new[:,18+j,1]-tips[:,j,1])
        correction = np.clip((spread-shift)/np.maximum(reach,1.),0.,.25)
        step = turn(cameras[:,:3,2],sign[:,j]*correction)
        for k in (18+j,20+j,22+j):
            out[:,k] = step @ out[:,k]
    return blend>0


def _fit_arm(shoulder, elbow, wrist, targets, cameras, intrinsics, height):
    """Damped reprojection solve. Retain the current depth branch and both link lengths."""
    n=len(wrist)
    twists=np.zeros((n,2,3))
    links=np.stack((elbow-shoulder,wrist-elbow),axis=1)
    optical=cameras[:,:3,:3].transpose(0,2,1)*np.array([1,-1,-1])[None,:,None]
    focal=intrinsics[:,[0,1],[0,1]]
    centre=intrinsics[:,:2,2]
    limits=np.array([.55,.95])
    weight=np.array([.65,.65,1.,1.])
    eye=np.eye(3)
    for _ in range(7):
        norms=np.linalg.norm(twists,axis=2)
        changes=turn((twists/np.maximum(norms[:,:,None],1.e-9)).reshape(-1,3),
                     norms.ravel()).reshape(n,2,3,3)
        edges=(changes@links[:,:,:,None])[...,0]
        world=shoulder[:,None]+edges.cumsum(axis=1)
        local=(world-cameras[:,None,:3,3])@optical.transpose(0,2,1)
        depth=np.maximum(local[:,:,2:],1.e-4)
        ratio=local[:,:,:2]/depth
        residual=targets-centre[:,None]-ratio*focal[:,None]
        # d(pixel) / d(point), then d(point) / d(world rotation vector).
        dp=(optical[:,None,:2]-ratio[:,:,:,None]*optical[:,None,2:3])
        dp*= (focal[:,None]/depth)[:,:,:,None]
        axes=np.cross(eye,edges[:,:,None,:]).transpose(0,1,3,2)
        jac=np.zeros((n,4,6))
        jac[:,:2,:3]=dp[:,0]@axes[:,0]
        jac[:,2:,:3]=dp[:,1]@axes[:,0]
        jac[:,2:,3:]=dp[:,1]@axes[:,1]
        jac*=weight[None,:,None]
        jt=jac.transpose(0,2,1)
        rhs=(jt@(residual.reshape(n,4)*weight)[:,:,None])[...,0]
        damping=(height*.055)**2
        delta=np.linalg.solve(jt@jac+damping*np.eye(6),
                              (rhs-.24*damping*twists.reshape(n,6))[:,:,None])
        twists+=np.clip(delta.reshape(n,2,3),-.19,.19)
        twists*=np.minimum(1.,limits/np.maximum(np.linalg.norm(twists,axis=2),1.e-8))[:,:,None]
    return twists


def _join_elbow_gap(visible, measured, projected, other, size, fps, held):
    """Keep the observed wrist through one weak elbow in a long, separate swing."""
    edges=np.flatnonzero(np.diff(np.r_[False,visible,False])).reshape(-1,2)
    coords=measured[:,:,:2]
    h=size[1]
    fresh=~held
    for (lo,i),(start,end) in zip(edges[:-1],edges[1:]):
        if start!=i+1 or min(fresh[lo:i].sum(),fresh[start:end].sum())<max(8,.35*fps):
            continue
        sl=slice(i-1,i+2)
        ranks=measured[sl,:,2]
        if (not fresh[sl].all() or not .4<ranks[1,1]<=.55 or ranks[::2,1].min()<=.60
                or ranks[:,[0,2]].min()<=.65 or other[sl,2].min()<=.65):
            continue
        palm=coords[sl,2]
        elbow=coords[sl,1]
        guess=(elbow[0]+elbow[2])*.5
        if (not ((coords[i]>1)&(coords[i]<np.asarray(size)-1)).all()
                or np.min(np.linalg.norm(palm-other[sl,:2],axis=1))<.16*h
                or np.linalg.norm(elbow[1]-guess)>=.05*h
                or np.linalg.norm(guess-coords[i,0])<=.09*h
                or np.linalg.norm(palm[1]-projected[i,2])>=.42*h
                or np.linalg.norm(coords[i,0]-projected[i,0])>=.19*h
                or np.linalg.norm(palm[1]-(palm[0]+palm[2])*.5)>=.035*h
                or np.max(np.linalg.norm(np.diff(palm,axis=0),axis=1))>=.085*h):
            continue
        # Only bridge if the uncorrected pose would lose this particular beat.
        if np.linalg.norm(palm[1]-projected[i,2])<.08*h:
            continue
        if not coords.flags.owndata:
            coords=coords.copy()
        coords[i,1]=guess
        visible[i]=True
    return coords


def gestures(rotations,roots,rest,cameras,intrinsics,points,size,fps,*,indices=None,repeats=()):
    """Restore visible beats on cropped performers after proportion calibration."""
    n=len(roots)
    _,height=size
    if n<max(9,.4*fps) or points.shape!=(n,17,3) or not np.isfinite(points).all():
        return rotations,0
    if np.mean(points[:,13:,2].max(1)>.5)>.15:
        return rotations,0
    xyz=_positions(rotations,roots,rest)
    pixels=_project(xyz,cameras,intrinsics)
    out=rotations
    total=0
    for side in (0,1):
        upper,fore,hand,palm=(j+side for j in (16,18,20,22))
        measured=points[:,[5+side,7+side,9+side]]
        coords=measured[:,:,:2]
        visible=(measured[:,:,2].min(1)>.55)&((coords>1)&(coords<np.asarray(size)-1)).all((1,2))
        visible&=np.linalg.norm(coords[:,0]-pixels[:,upper],axis=1)<.19*height
        visible&=(np.linalg.norm(coords[:,1]-coords[:,0],axis=1)>.09*height)
        visible&=np.linalg.norm(coords[:,2]-pixels[:,hand],axis=1)<.42*height
        # Only solve continuous, independently visible runs. Reject isolated swaps.
        jumps=np.linalg.norm(np.diff(coords[:,2],axis=0),axis=1)>.30*height
        visible[1:]&=~jumps
        visible[:-1]&=~jumps
        if indices is not None:
            coords=_join_elbow_gap(visible,measured,pixels[:,[upper,fore,hand]],points[:,10-side],
                                   size,fps,np.isin(indices,repeats))
        intervals=np.flatnonzero(np.diff(np.r_[False,visible,False])).reshape(-1,2)
        for start,end in intervals:
            if end-start<max(8,.35*fps):continue
            sl=slice(start,end)
            track=coords[sl,2]
            if np.linalg.norm(np.ptp(track,axis=0))<.17*height:continue
            error=np.linalg.norm(track-pixels[sl,hand],axis=1)
            if (error>.055*height).sum()<max(3,.10*fps):continue
            # Reach the observed screen position where possible. A short symmetric
            # filter takes out single-frame noise without averaging separate beats.
            targets=coords[sl,1:].copy()
            # A foreshortened elbow can switch depth branch while the wrist
            # barely moves. Temper only that weaker observation, never the beat.
            elbow_jump=np.linalg.norm(np.diff(targets[:,0],axis=0),axis=1)
            wrist_jump=np.linalg.norm(np.diff(targets[:,1],axis=0),axis=1)
            poor=np.minimum(measured[sl][1:,1,2],measured[sl][:-1,1,2])<.74
            abrupt=(elbow_jump>.065*height)&(wrist_jump<.062*height)&poor
            if np.any(abrupt):
                from .previs_prop_fit import smooth
                radius=max(1,round(.09*fps))
                mask=np.convolve(np.r_[0.,abrupt],np.ones(2*radius+1),'same')>0
                targets[mask,0]=smooth(targets[:,0],.078*fps)[mask]
            twists=_fit_arm(xyz[sl,upper],xyz[sl,fore],xyz[sl,hand],targets,
                            cameras[sl],intrinsics[sl],height)
            padded=np.pad(twists,((1,1),(0,0),(0,0)),mode='edge')
            twists=.16*padded[:-2]+.68*twists+.16*padded[2:]
            ease=min((end-start)//2,max(2,round(.09*fps)))
            if start:twists[:ease]*=np.linspace(0,1,ease+1)[:-1,None,None]
            if end<n:twists[-ease:]*=np.linspace(1,0,ease+1)[1:,None,None]
            if out is rotations:out=rotations.copy()
            for v,bones in ((twists[:,0],[upper]),(twists[:,1],[fore,hand,palm])):
                theta=np.linalg.norm(v,axis=1)
                delta=turn(v/np.maximum(theta[:,None],1.e-8),theta)
                out[sl,bones]=delta[:,None]@rotations[sl,bones]
            total+=end-start
    return out,int(total)
