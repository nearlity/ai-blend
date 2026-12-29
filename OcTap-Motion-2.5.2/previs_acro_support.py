"""Two-person balance with a supine base, a moving flyer and measured supporting limbs."""
import json
from pathlib import Path
import re

import numpy as np


def _suggested(hint):
    subjects = hint.get('subjects') or ()
    return (any(p.get('posture')=='lying' for p in subjects)
            and re.search(r'\b(balance|balancing|supporting|acrobat\w*|handstand|lifting|holding partner)\b',
                          str(subjects),re.I) is not None)


def _source(directory,track,actor,count):
    key = str(track.get('id'))
    path = directory/('person-'+key+'-source-pose.npz')
    if (track.get('pose_source')!='vitpose_h_full_frame' or not key.isdecimal()
            or list(map(str,track.get('source_ids',())))!=[key] or not path.is_file()
            or path.resolve()!=Path(track.get('pose_observations') or '').resolve()):
        return
    with np.load(path,allow_pickle=False) as src:
        points = np.array(src['keypoints'],float)
        if (points.shape!=(count,17,3) or not np.isfinite(points).all()
                or not np.array_equal(src['decoded_source_frames'],np.arange(count))):
            return
        # Per-person detector rows precede the general shared-rectangle
        # exclusion. Never borrow propagated, masked or completed joints.
        valid = (src['observation_kind'][:,None]==1) & src['measured_joints'].astype(bool)
        points[~valid] = 0.
    with np.load(actor['data'],allow_pickle=False) as src:
        indices = np.asarray(src['indices'],int)
    if not len(indices) or indices[-1]>=count or not np.array_equal(indices,np.arange(len(indices))):
        return
    return points,len(indices)


def _evidence(base,flyer,fps):
    n = len(base)
    good = ((base[:,[0,5,6,11,12],2]>.48).all(1) & (flyer[:,[5,6,11,12],2]>.62).all(1))
    if good.sum()<.61*n:
        return
    hips = base[:,11:13,:2].mean(1)
    head = base[:,0,:2]
    aerial = flyer[:,11:13,:2].mean(1)
    axis = flyer[:,5:7,:2].mean(1)-aerial
    scale = np.median((hips-aerial)[good,1])
    if scale<28:
        return
    def extent(x):
        return np.ptp(np.quantile(x[good],[.05,.95],axis=0),axis=0)
    if (np.max(extent(head))>.14*scale or np.max(extent(hips))>.19*scale
            or np.median(abs((head-hips)[good,1]))>.22*scale
            or not .27*scale<np.median(abs((head-hips)[good,0]))<.72*scale
            or np.quantile((hips-aerial)[good,1],.04)<.75*scale
            or np.quantile(abs((hips-aerial)[good,0]),.93)>.59*scale
            or np.quantile(np.linalg.norm(axis[good],axis=1),.12)<.31*scale):
        return
    # Check two independent supports. Feet must rise from the stationary
    # hips toward a second moving torso. A hand-to-hand episode is required.
    feet = base[:,15:17,:2]
    delta = feet-aerial[:,None]
    along = np.sum(delta*axis[:,None],axis=2)/np.maximum(1.,np.sum(axis**2,axis=1)[:,None])
    residual = delta-np.clip(along,0.,1.)[:,:,None]*axis[:,None]
    touches = ((base[:,15:17,2]>.53) & (np.linalg.norm(residual,axis=2)<.34*scale)
               & (feet[:,:,1]<hips[:,1,None]-.56*scale))
    hands = np.linalg.norm(base[:,9:11,:2]-flyer[:,9:11,:2],axis=2)
    joined = ((hands<.21*scale) & (base[:,9:11,2]>.62) & (flyer[:,9:11,2]>.65))
    if (np.sum(touches.any(1)&good)<.56*n or np.sum(touches.all(1)&good)<.17*n
            or np.sum(joined.any(1)&good)<max(.32*fps,.10*n)
            or np.sum((axis[:,1]>.30*scale)&good)<.22*fps
            or extent(axis)[0]<.47*scale):
        return
    return dict(scale=float(scale),supine=int(good.sum()),support=int(np.sum(touches.any(1)&good)),
                grips=int(np.sum(joined.any(1)&good)))


def _witness(images,points,scale,missing):
    """Require a textured, persistent head and torso through each detector gap."""
    import cv2
    radius = max(4,int(round(.10*scale)))
    valid = np.where((points[:,[0,5,6,11,12],2]>.45).all(1))[0]
    if not len(valid):
        return
    scores = []
    for i in missing:
        ref = int(valid[np.argmin(abs(valid-i))])
        if i not in images or ref not in images:
            return
        head = points[ref,0,:2]
        shoulder = np.mean(points[ref,5:7,:2],axis=0)
        mid = .40*shoulder+.60*points[ref,11:13,:2].mean(0)
        for point in (head,shoulder,mid):
            x,y = np.rint(point).astype(int)
            r = radius
            if min(x,y,images[i].shape[1]-x,images[i].shape[0]-y)<r+3:
                return
            patch = images[ref][y-r:y+r+1,x-r:x+r+1]
            region = images[i][y-r-2:y+r+3,x-r-2:x+r+3]
            if np.std(patch)<9.:
                return
            corr = float(cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED).max())
            if corr<.70:
                return
            scores.append(corr)
    return min(scores,default=1.)


def _background(images,ticks,base,flyer):
    """Measure the static setting independently, masking both complete motion envelopes."""
    import cv2
    ref = images[0]
    h,w = ref.shape
    mask = np.full_like(ref,255)
    for actor in (base,flyer):
        pts = actor[actor[:,:,2]>.5,:2]
        left,top = np.floor(pts.min(0)-.09*h).astype(int)
        right,bottom = np.ceil(pts.max(0)+.09*h).astype(int)
        mask[max(0,top):bottom,max(0,left):right] = 0
    corners = cv2.goodFeaturesToTrack(ref,300,.01,6,mask=mask)
    if corners is None or len(corners)<32:
        return
    rows = []
    for i in sorted(ticks):
        target,ok,errs = cv2.calcOpticalFlowPyrLK(ref,images[i],corners,None,winSize=(17,17),maxLevel=2)
        keep = ((ok>0)&(errs<14)).ravel()
        source = corners[keep,0]
        if len(source)<28:
            return
        matrix,valid = cv2.estimateAffinePartial2D(source,target[keep,0],ransacReprojThreshold=1.8)
        if matrix is None or valid.sum()<.62*len(source):
            return
        anchors = source[valid.ravel()>0]
        if np.ptp(anchors[:,0])<.56*w or np.ptp(anchors[:,1])<.18*h:
            return
        shift = matrix@np.array([w/2,h/2,1.])-[w/2,h/2]
        roll = np.arctan2(matrix[1,0],matrix[0,0])
        scale = np.linalg.norm(matrix[:2,0])
        if np.linalg.norm(shift)>.032*h or abs(roll)>.03 or abs(scale-1.)>.025:
            return
        rows.append([int(i),float(shift[0]),float(shift[1]),float(roll),int(len(anchors))])
    return rows


def _observations(data,shot,folder,cancel):
    if __package__:
        from .previs_prop_observation import _images
    else:
        from previs_prop_observation import _images
    n = shot['end']-shot['first']
    fps = data['fps']
    if not max(24,fps)<n<=min(600,16*fps):
        return
    actors = shot['actors']
    root = Path(folder)/f"shot-{int(shot['id']):02d}"
    if not (root/'people.json').is_file():
        return
    tracks = {str(t['id']):t for t in json.loads((root/'people.json').read_bytes())['tracks']}
    if len(tracks)!=2:
        return
    rows = []
    for actor in actors:
        ids = actor.get('source_person_ids',())
        if (len(ids)!=1 or str(ids[0]) not in tracks or actor.get('support') or actor.get('schematic')
                or actor.get('presence') or actor.get('raw_segments')):
            return
        row = _source(root,tracks.pop(str(ids[0])),actor,n)
        if row is None:
            return
        rows.append(row)
    for j in (0,1):
        base,m = rows[j]
        flyer,k = rows[1-j]
        if k!=n or n-m>min(.14*n,.80*fps):
            continue
        plan = _evidence(base,flyer,fps)
        if not plan:
            continue
        missing = np.where((base[:,[0,5,6,11,12],2]<=.45).any(1) | (np.arange(n)>=m))[0]
        if len(missing)>.25*n:
            continue
        valid = np.where((base[:,[0,5,6,11,12],2]>.45).all(1))[0]
        pairs = {int(valid[np.argmin(abs(valid-i))]) for i in missing}
        import cv2
        ticks = set(range(0,n,max(1,int(round(fps*.2)))))|{n-1}
        images = {i:cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                  for i,im in _images(data,shot['first'],set(missing)|pairs|ticks,cancel)}
        if not ticks.issubset(images):
            continue
        background = _background(images,ticks,base,flyer)
        if not background:
            continue
        plan['background'] = background
        score = _witness(images,base,plan['scale'],missing)
        if score is None:
            continue
        with np.load(shot['camera'],allow_pickle=False) as camera:
            if (not np.allclose(camera['camera_to_world'][:,:3,:4],[[1,0,0,0],[0,0,-1,0],[0,1,0,0]],atol=.055)
                    or 'intrinsics_frames' in camera and np.ptp(camera['intrinsics_frames'][:,0,0])>2.):
                continue
        return j,m,plan,base,flyer,float(score)


def collect(data,folder,cancel,retake=None):
    hints = ((data.get('scene_continuity') or {}).get('performance_candidates') or {})
    hints = {str(h['shot']):h for h in hints.get('shots',())}
    results = []
    for shot in data.get('shots',()):
        sid = str(shot['id'])
        if retake is not None and str(retake)!=sid:
            continue
        if (len(shot.get('actors',()))!=2 or not _suggested(hints.get(sid,{}))
                or any(data.get('cast_signature') or ())
                or any(shot.get(k) for k in ('fixed_support','mobile_support','stack_contact','contact_groups',
                                            'hand_detail','held_props','detail_proxy'))):
            continue
        cancel()
        found = _observations(data,shot,folder,cancel)
        if not found:
            continue
        j,m,plan,base,flyer,score = found
        actor = shot['actors'][j]
        n = len(base)
        directory = Path(shot['camera']).parent
        source = Path(actor['data'])
        if source.parent.resolve()!=directory.resolve():
            continue
        # Extend visibility on a new generated track only after independent
        # pixel confirmation. Keep the original detector observations intact.
        if m<n:
            with np.load(source,allow_pickle=False) as archive:
                values = {k:archive[k] for k in archive}
            if any(v.ndim==0 or len(v)!=m for v in values.values()):
                continue
            out = directory/(source.stem+'-support.npz')
            for k,v in values.items():
                values[k] = np.concatenate((v,np.repeat(v[-1:],n-m,axis=0)))
            values['indices'] = np.arange(n,dtype=values['indices'].dtype)
            np.savez_compressed(out,**values)
            actor['data'] = str(out)
        path = directory/'acro-tracks.npz'
        np.savez_compressed(path,base=base.astype('f4'),flyer=flyer.astype('f4'))
        plan.update(base=str(actor['id']),flyer=str(shot['actors'][1-j]['id']),measurements=str(path),
                    extension=n-m,minimum_patch=score)
        shot['acro_support'] = plan
        results.append(dict(shot=sid,base=plan['base'],flyer=plan['flyer'],extension=n-m))
    return results


def _unit(x):
    return x/max(np.linalg.norm(x),1.e-8)


def _axes(axis,reference):
    first = _unit(axis)
    if abs(first@reference)>.97:
        reference = np.eye(3)[np.argmin(abs(first))]
    last = _unit(np.cross(first,reference))
    return np.stack((first,np.cross(last,first),last),axis=1)


class _Body:
    """Stock FK joint lengths and the real cap of each rectangular limb."""

    def __init__(self,rest,skin):
        self.rest = rest
        self.skin = skin
        self.shoulder_fk = False
        self.pivot = (rest['left_thigh']+rest['right_thigh'])/2
        self.ends = {}
        for name in ('left_shin','right_shin','left_forearm','right_forearm'):
            vertices = skin[name]
            self.ends[name] = vertices[np.argsort(vertices[:,2])[:4]].mean(0)

    def point(self,name):
        if self.shoulder_fk and name.endswith('_upper_arm'):
            parent = name.removesuffix('upper_arm')+'shoulder'
            return self.point(parent)+self.parts[parent]@(self.rest[name]-self.rest[parent])
        return self.root+self.basis@(self.rest[name]-self.pivot)

    def place(self,root,basis):
        self.previous = getattr(self,'parts',{})
        self.root,self.basis = root,basis
        self.parts = {k:basis for k in ('hips','spine','chest','upper_chest','neck','head',
                                        'left_shoulder','right_shoulder')}
        self.shapes = {'torso':(np.vstack([self.skin['hips'],self.skin['upper_chest']])-self.pivot)@basis.T+root,
                       'head':(self.skin['head']-self.pivot)@basis.T+root}
        return self

    def move(self,delta):
        self.root = self.root+delta
        self.shapes = {k:v+delta for k,v in self.shapes.items()}

    def segment(self,name,target,origin,point,reference):
        # Parallel-transport a transverse direction through foreshortening.
        # A fixed camera axis flips when a limb points straight at the lens.
        frame = _axes(point-self.rest[name],reference)
        if name in self.previous:
            reference = _unit(self.previous[name]@frame[:,1]+.20*reference)
        rot = _axes(target-origin,reference)@frame.T
        self.parts[name] = rot
        self.shapes[name] = (self.skin[name]-self.rest[name])@rot.T+origin
        return origin+rot@(point-self.rest[name])

    def limb(self,side,leg,goal,bend):
        a,b = (side+'thigh',side+'shin') if leg else (side+'upper_arm',side+'forearm')
        start = self.point(a)
        l1,l2 = np.linalg.norm(self.rest[b]-self.rest[a]),np.linalg.norm(self.ends[b]-self.rest[b])
        line = goal-start
        axis = _unit(line)
        span = np.clip(np.linalg.norm(line),abs(l1-l2)+1.e-4,l1+l2-1.e-4)
        along = (l1*l1-l2*l2+span*span)/(2*span)
        outward = bend-start
        if a in self.previous:
            outward += .42*(self.previous[a]@(self.rest[b]-self.rest[a]))
        outward = _unit(outward-axis*(axis@outward))
        # A folded arm must travel above the floor, even when the
        # measured elbow ray is almost horizontal in a supine pose.
        radius = np.sqrt(max(0.,l1*l1-along*along))
        if not leg and self.basis[2,1]<-.98 and radius>.001:
            mid = start+axis*along
            up = np.array([0.,0.,1.])-axis*axis[2]
            z = (start[2]+.032-mid[2])/radius
            if outward[2]<z and np.linalg.norm(up)>.001:
                q = np.clip(z/np.linalg.norm(up),-.999,.999)
                across = np.cross(axis,_unit(up))
                outward = q*_unit(up)+np.copysign(np.sqrt(1.-q*q),outward@across)*across
        joint = start+axis*along+outward*radius
        reference = np.array([0.,1.,0.])
        mid = self.segment(a,joint,start,self.rest[b],reference)
        return self.segment(b,start+span*axis,mid,self.ends[b],reference)

    def result(self):
        return self.point('hips'),self.parts


def _separate(base,flyer,scale):
    """Reject duplicate detections on the base and short, whole-side flips during inversion."""
    flyer = flyer.copy()
    head = np.median(base[base[:,0,2]>.56,0,:2],axis=0)
    conflict = (np.linalg.norm(flyer[:,0,:2]-head,axis=1)<.16*scale) & (flyer[:,0,2]>.4)
    if conflict.sum()>.12*len(base):
        return
    flyer[conflict,:,2] = 0.
    axis = flyer[:,5:7,:2].mean(1)-flyer[:,11:13,:2].mean(1)
    across = np.column_stack((-axis[:,1],axis[:,0]))
    differences = flyer[:,5:17:2,:2]-flyer[:,6:17:2,:2]
    signs = np.sum(across[:,None]*differences,axis=2)
    wrong = (np.sum(signs<0.,axis=1)>=4)&(~conflict)
    if wrong.sum()>.15*len(base):
        return
    flyer[wrong,5:17] = flyer[wrong,5:17].reshape(-1,6,2,3)[:,:,::-1].reshape(-1,12,3)
    return flyer


def _smooth(points):
    out = np.zeros(points.shape[:2]+(2,))
    for k in range(points.shape[1]):
        ids = np.flatnonzero(points[:,k,2]>.45)
        if len(ids)<3:
            return
        for j in range(2):
            values = np.interp(np.arange(len(out)),ids,points[ids,k,j])
            med = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(values,2,mode='edge'),5),axis=1)
            out[:,k,j] = np.convolve(np.pad(med,2,mode='edge'),[.08,.24,.36,.24,.08],'valid')
    return out


def _lift(pixel,depth,camera):
    center,focal,eye = camera
    xy = (pixel-center)*depth/focal
    return np.array([xy[0],depth,eye-xy[1]])


def _alignment(base,flyer,plan,camera,floor):
    """Use a stable face and pelvis on the ground to determine scale and heading."""
    count = plan['scale']
    frame,focal = camera
    depth = focal/count
    pelvis = np.median(base[:,11:13].mean(1),axis=0)
    nose = np.median(base[:,0],axis=0)
    eye = floor+.115+(pelvis[1]-frame[1])/count
    camera = frame,focal,eye
    root = _lift(pelvis,depth,camera)
    dx = np.clip((nose[0]-pelvis[0])/(count*.65),-.91,.91)
    axis = np.array([dx,-np.sqrt(1.-dx**2),0.])
    down = np.array([0.,0.,-1.])
    basis = np.stack((np.cross(down,axis),down,axis),axis=1)
    return root,basis,camera


def _direction(points):
    axis = points[5:7].mean(0)-points[11:13].mean(0)
    dz = _unit(np.array([axis[0],0.,-axis[1]]))
    dx = np.array([dz[2],0.,-dz[0]])
    return np.stack((dx,np.cross(dz,dx),dz),axis=1)


def _stance(base,flyer,lower,upper,camera):
    scale = camera[1]/lower.root[1]
    for j,side in enumerate(('left_','right_')):
        # Retain the flyer's independently observed ankle sweep. Its changing
        # apparent length during the turn is accommodated in depth.
        start = upper.point(side+'thigh')
        ray = _lift(flyer[15+j],start[1],camera)
        knee = _lift(flyer[13+j],start[1],camera)
        projected = np.linalg.norm(ray-start)
        ray[1] -= np.sqrt(max(0.,.855**2-projected**2))
        knee[1] = .5*(start[1]+ray[1])-.03
        upper.limb(side,True,ray,knee)
        # One or two legs can carry the weight during a hand transfer.
        hip = lower.point(side+'thigh')
        foot = _lift(base[15+j],lower.root[1],camera)
        joint = _lift(base[13+j],lower.root[1],camera)
        foot[1] = lower.root[1]+.18*(hip[1]-lower.root[1])-.14*abs(upper.basis[2,2])**2
        # The released foot passes behind the inverted partner. Preserve
        # its own ankle projection while the other leg remains in support.
        free = np.clip((base[15+j,1]-base[16-j,1])/scale-.10,0.,.25)
        foot[1] += .55*free
        foot[2] += np.clip(.11*scale,4.,12.)/scale
        joint[1] = hip[1]+.145
        lower.limb(side,True,foot,joint)


def _face_offset(body,side,grip):
    """Route a shared grip past the actual head, in the actor's frame."""
    head = body.shapes['head']
    center = .5*(head.min(0)+head.max(0))
    front = -body.basis[:,1]
    offset = grip-center
    margin = .5*np.ptp(head,axis=0).max()+.12
    if front[2]>.98:
        # Supine. A grip lowered onto the face must move up as a pair.
        weight = np.clip((margin+.05-np.linalg.norm(offset))/.05,0.,1.)
    else:
        # The flyer turns past the joined hands. Check the distal portion
        # of the reach, including when the cap has passed the midline.
        start = body.point(side+'upper_arm')
        arm = grip-start
        flat = arm-front*(arm@front)
        t = np.clip((center-start)@flat/max(1.e-7,flat@flat),.55,1.)
        delta = start+t*arm-center
        across = np.linalg.norm(delta-front*(delta@front))
        outward = (1 if side=='left_' else -1)*body.basis[:,0]
        weight = np.clip((margin-.02-across)/.05,0.,1.)*np.clip((-offset@outward-.02)/.16,0.,1.)
    return weight*np.clip(margin-offset@front,0.,.10)


def _released_arm(body,side,goal,bend,joined,distance):
    """Retain the measured screen side as the hand clears the partner."""
    front = -body.basis[:,1]
    outward = (1 if side=='left_' else -1)*body.basis[:,0]
    across = (goal-body.root)@outward
    if joined>=1.:
        return
    if front[2]>.98:
        crossing = np.clip((.28-across)/.22,0.,1.)*(1.-joined)
        crossing *= np.clip((.35-(goal-body.root)@front)/.10,0.,1.)
        # When the shoulder line recedes in depth, a released hand can
        # lie alongside the body. Move in depth towards its own side.
        free = np.clip((abs(outward[1])-.35)/.20,0.,1.)*np.clip((distance-.24)/.10,0.,1.)
        depth = (.28-across)/max(.35,abs(outward[1]))
        lift = np.clip((goal-body.root)@front-.12,0.,.08)
        offset = np.array([0.,np.copysign(min(.53,depth),outward[1]),0.])
        goal += free*crossing*(offset-lift*front)
        bend += .14*free*crossing*outward
        crossing *= 1.-free
        goal += crossing*front*np.clip(.23-(goal-body.root)@front,0.,.22)
        bend += crossing*front*.215
    else:
        # Resolve a folded arm in depth, leaving the fully extended
        # sweep on its original ray. The wrist leads the elbow.
        reach = goal-body.point(side+'upper_arm')
        crossing = np.clip((.44-across)/.42,0.,1.)*(1.-joined)
        crossing *= np.clip((.69-np.linalg.norm(reach))/.23,0.,1.)
        goal += crossing*front*.34
        bend += crossing*front*.075


def _reach(body,side,goal,bend,shoulder):
    """Follow an observed reach with the clavicle before solving arm IK."""
    sign = 1. if side=='left_' else -1.
    outward = sign*body.basis[:,0]
    front = -body.basis[:,1]
    start = body.point(side+'upper_arm')
    across = (start-goal)@outward
    elbow = (start-bend)@outward
    below = np.clip((start-goal)@body.basis[:,2]/.18,0.,1.)
    supine = front[2]>.98
    if supine:
        # Let the elbow clear the side of the chest on the way up.
        turn = .85*np.clip((across-.02)/.20,0.,1.)*np.clip((elbow+.18)/.22,0.,1.)
        bend += turn*(.15*front+.20*outward)
        tilt = 0.
    else:
        cross = np.clip((max(across*.55,elbow)+.045)/.205,0.,1.)*np.clip((elbow+.16)/.18,0.,1.)
        # A narrowing projected shoulder span can also mean a raised arm
        # coming towards the lens. Limit the tilt to the middle of the arc.
        inward = (start-shoulder)@outward
        raised = (shoulder-start)@body.basis[:,2]
        forward = np.clip((inward-.065)/.055,0.,1.)*np.clip((-across-.1)/.15,0.,1.)
        turn = max(cross,.18*forward*np.clip((raised+.01)/.06,0.,1.))
        length = np.linalg.norm(body.rest[side+'upper_arm']-body.rest[side+'shoulder'])
        tilt = 4.*cross*(1.-cross)*np.clip(inward-.5*raised,0.,.075)/length*sign
        # Preserve space for the wrist, then for an elbow folded below it.
        lead = max(cross,np.clip((across+.31)/.28,0.,1.)*np.clip((elbow+.18)/.17,0.,1.))
        goal += lead*front*np.clip(.24-(goal-body.root)@front,0.,.25)
        lead = max(lead,below*np.clip((elbow+.20)/.08,0.,1.))
        bend += lead*front*np.clip(.255-(bend-body.root)@front,0.,.25)
    angle = -sign*(.80+.02*below)*turn
    c,s = np.cos(angle),np.sin(angle)
    ca,sa = np.cos(tilt),np.sin(tilt)
    body.parts[side+'shoulder'] = body.basis@np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@np.array(
        [[ca,0.,sa],[0.,1.,0.],[-sa,0.,ca]])


def _attached(body,side):
    """Require an upper-arm chord to enter the torso near the shoulder."""
    name = side+'upper_arm'
    origin = body.point(name)
    axis = _unit(body.parts[name]@(body.rest[side+'forearm']-body.rest[name]))
    verts = body.shapes[name]
    along = (verts-origin)@axis
    near = along<.05
    if not np.any(near):
        return False
    # Clip each chord of the convex stock block to its proximal portion
    # and to the interior of the torso, with room for curve interpolation.
    start = verts[near]
    segment = (verts[None]-start[:,None])@body.basis
    base = (start-origin)@body.basis
    trunk = (body.shapes['torso']-origin)@body.basis
    rate = np.where(abs(segment)>1.e-9,segment,1.e-9)
    a = (trunk.min(0)+.002-base[:,None])/rate
    b = (trunk.max(0)-.002-base[:,None])/rate
    limit = (.05-along[near,None])/np.maximum(1.e-9,along-along[near,None])
    first = np.maximum(0.,np.minimum(a,b).max(2))
    last = np.minimum(np.minimum(1.,limit),np.maximum(a,b).min(2))
    return np.any(first<last)


def _arms(base,flyer,lower,upper,camera):
    scale = camera[1]/lower.root[1]
    targets = {}
    for j,side in enumerate(('left_','right_')):
        hand = base[9+j]
        other = flyer[9+j]
        delta = np.linalg.norm(hand-other)/scale
        joined = np.clip((.24-delta)/.045,0.,1.)
        joint = lower.point(side+'upper_arm')
        lift = upper.point(side+'upper_arm')
        grip = _lift((hand+other)*.5,.5*(joint[1]+lift[1]),camera)
        # Contacts that pass the face stay in front of it. Interpolate
        # the approach before a projected crossing changes sides.
        separation = min(np.linalg.norm(hand-flyer[0]),np.linalg.norm(hand-flyer[10-j]))/scale
        across = np.clip((.57-separation)/.32,0.,1.)
        grip[1] = (1.-across)*grip[1]+across*(upper.shapes['head'][:,1].min()-.11)
        # A lateral component makes room for the elbow as the common
        # grip goes past the flyer's head. Both targets use the same point.
        cover = _face_offset(upper,side,grip)
        grip -= _face_offset(lower,side,grip)*lower.basis[:,1]
        grip += cover*(.8*(1-2*j)*upper.basis[:,0]-upper.basis[:,1])
        # The block forearm extends beyond the anatomical wrist landmark.
        bottom = _lift(hand,joint[1],camera)
        bottom += _unit(bottom-joint)*.10
        top = _lift(other,lift[1],camera)
        top += _unit(top-lift)*.10
        b = _lift(base[7+j],joint[1],camera)
        b[1] += (.17 if not j else -.17)
        a = _lift(flyer[7+j],lift[1],camera)
        a[1] -= .13+1.4*cover*joined
        _released_arm(lower,side,bottom,b,joined,delta)
        _released_arm(upper,side,top,a,joined,delta)
        bottom = bottom*(1.-joined)+grip*joined
        top = top*(1.-joined)+grip*joined
        if lower.shoulder_fk and upper.shoulder_fk:
            # Over the abdomen, lift the shared endpoint as a pair. Depth
            # changes at the flyer's wrist also move the partner's target.
            front = -lower.basis[:,1]
            cross = (joint-bottom)@lower.basis[:,0]*(1-2*j)
            lift_by = np.clip(cross/.22,0.,1.)*np.clip(.235-(bottom-lower.root)@front,0.,.08)
            bottom += lift_by*front
            top += lift_by*front*joined
            _reach(lower,side,bottom,b,_lift(base[5+j],joint[1],camera))
            before = top.copy()
            _reach(upper,side,top,a,_lift(flyer[5+j],lift[1],camera))
            bottom += (top-before)*joined
        targets[0,side] = (bottom,b)
        targets[1,side] = (top,a)
    bodies = (lower,upper)
    def update(index,key):
        return bodies[index].limb(key,False,*targets[index,key])
    for index,key in targets:
        update(index,key)
    # Push only the contacting forearms, not either whole actor.
    for _ in range(7):
        axes = {}
        hits = _sweep(lower,upper,np.array([0.,-1.,0.]),axes)
        changes = {}
        for bottom,top,_,_,gap in hits:
            if gap<=0.:
                continue
            active = [(k,part) for k,part in enumerate((bottom,top)) if part.endswith('forearm')]
            for index,part in active:
                side = part[:-7]
                direction = (2*index-1)*axes[bottom,top]
                amount = (gap+.003)/len(active)
                change = direction*amount
                if (index,side) not in changes or amount>np.linalg.norm(changes[index,side]):
                    changes[index,side] = change
        if not changes:
            break
        for key,delta in changes.items():
            target,bend = targets[key]
            targets[key] = (target+delta,bend+.5*delta)
            update(*key)

def _sweep(lower,upper,direction,normals=None,reserve=0.):
    """Translation at first contact along the separating direction, by block pair."""
    keys = list(lower.shapes),list(upper.shapes)
    def shells(body):
        bases,centers,radii = [],[],[]
        for name,vertices in body.shapes.items():
            axes = body.basis if name=='torso' else body.parts[name]
            if name=='head':
                axes = np.eye(3)
            projected = vertices@axes
            centers.append(axes@(projected.max(0)+projected.min(0))*.5)
            bases.append(axes.T)
            radii.append(np.ptp(projected,axis=0)*.5)
        return np.array(bases),np.array(centers),np.array(radii)
    a,x,r = shells(lower)
    b,y,s = shells(upper)
    i,j = np.indices((len(a),len(b))).reshape(2,-1)
    u,v = a[i],b[j]
    axes = np.concatenate((u,v,np.cross(u[:,:,None],v[:,None,:]).reshape(-1,9,3)),axis=1)
    norm = np.linalg.norm(axes,axis=2)
    axes /= np.maximum(norm,1.e-8)[:,:,None]
    dot = np.sum((y[j]-x[i])[:,None]*axes,axis=2)
    width = np.sum(abs(axes@u.transpose(0,2,1))*r[i,None]+abs(axes@v.transpose(0,2,1))*s[j,None],axis=2)
    # The stock shins taper and their sole is angled. Tighten the
    # projection intervals on the actual cap vertices before landing.
    possible = np.flatnonzero(np.all((abs(dot)<=width)|(norm<1.e-6),axis=1)) if normals is not None else range(len(i))
    for m in possible:
        left,right = keys[0][i[m]],keys[1][j[m]]
        if normals is None and not left.endswith(('shin','thigh')):
            continue
        lo = lower.shapes[left]@axes[m].T
        hi = upper.shapes[right]@axes[m].T
        a0,a1,b0,b1 = lo.min(0),lo.max(0),hi.min(0),hi.max(0)
        dot[m] = .5*(b0+b1-a0-a1)
        width[m] = .5*(b1-b0+a1-a0)
    rate = axes@direction
    if reserve:
        # Reserve a small normal clearance for interpolation of the
        # published leg and root channels. Bound it at grazing incidence.
        width += reserve*np.minimum(1.,3.*abs(rate))
    low = (-width-np.sign(rate)*dot)/np.maximum(abs(rate),1.e-8)
    high = (width-np.sign(rate)*dot)/np.maximum(abs(rate),1.e-8)
    low[norm<1.e-6],high[norm<1.e-6] = -np.inf,np.inf
    high[(abs(rate)<1.e-7)&(abs(dot)>width)&(norm>=1.e-6)] = -np.inf
    start,stop = low.max(1),high.min(1)
    depth = np.where(norm<1.e-6,np.inf,width-abs(dot)).min(1)
    if normals is not None:
        for m in np.flatnonzero(depth>0.):
            col = np.argmin(np.where(norm[m]<1.e-6,np.inf,width[m]-abs(dot[m])))
            normals[keys[0][i[m]],keys[1][j[m]]] = axes[m,col]*np.sign(dot[m,col])
    return [(keys[0][p],keys[1][q],float(begin),float(end),float(gap))
            for p,q,begin,end,gap in zip(i,j,start,stop,depth) if begin<end]


def _solve(lower,upper,base,flyer,root,basis,camera):
    lower.place(root,basis)
    tilt = _direction(flyer)
    horizontal = abs(tilt[0,2])
    center = _lift(flyer[11:13].mean(0),root[1]-.18-.11*tilt[2,2]**2,camera)
    upper.place(center,tilt)
    _stance(base,flyer,lower,upper,camera)
    move = _unit(np.array([0.,-1.,.13+horizontal**5*3.5]))
    impact = _sweep(lower,upper,move,reserve=.004)
    candidates = [row for row in impact if row[0].endswith('shin') and row[1]=='torso']
    if not candidates:
        return
    arrival = max(row[3] for row in candidates)
    for _ in range(3):
        arrival = max([arrival]+[end for _,_,begin,end,_ in impact if begin<arrival<end])
    upper.move(move*(arrival+.0005))
    _arms(base,flyer,lower,upper,camera)
    return arrival


def _geometry(rig):
    meshes = [o for o in rig.children if o.type=='MESH']
    if len(meshes)!=1 or not np.allclose(np.array(meshes[0].matrix_local),np.eye(4),atol=.001):
        return
    mesh = meshes[0]
    rest = {b.name:np.array(b.head_local) for b in rig.data.bones}
    skin = {}
    for group in mesh.vertex_groups:
        vs = [v.co[:] for v in mesh.data.vertices if any(g.group==group.index and g.weight>.9 for g in v.groups)]
        if vs:
            skin[group.name] = np.array(vs)
    if not {'left_shin','right_shin','left_thigh','right_thigh','left_forearm','right_forearm',
            'left_upper_arm','right_upper_arm','hips','head','upper_chest'}.issubset(skin):
        return
    body = _Body(rest,skin)
    body.shoulder_fk = all(
        side+'shoulder' in rest and side+'upper_arm' in rest
        and rig.data.bones[side+'upper_arm'].parent == rig.data.bones[side+'shoulder']
        and len(skin[side+'upper_arm'])==8
        and np.linalg.norm(rest[side+'upper_arm']-rest[side+'shoulder'])>.10
        for side in ('left_','right_'))
    return body,mesh


def _bind(scene,rig,poses,frames,*,group='双人托举',move_root=True):
    from mathutils import Matrix,Vector
    from .compat import action_curves
    from .previs_prop_posture import _curves
    from .previs_prop_fit import sparse
    bones = rig.pose.bones
    keys = {name:[] for name in poses[0][1]}
    anchors = {k:bones[k].bone.matrix_local.to_3x3() for k in keys}
    roots = []
    for frame,(hip,rotations) in zip(frames,poses):
        scene.frame_set(frame)
        if rig.hide_render or not np.allclose(np.array(rig.matrix_world)[:3,:3],np.eye(3),atol=.001):
            return False
        if move_root:
            roots.append(rig.delta_location+Vector(hip)-rig.matrix_world@bones['hips'].head)
        for name,rotation in rotations.items():
            b = bones[name]
            parent = rotations.get(b.parent.name)
            if parent is None:
                parent = np.array((rig.matrix_world@b.parent.matrix@
                                   b.parent.bone.matrix_local.inverted()).to_3x3())
            anchor = anchors[name]
            keys[name].append((anchor.transposed()@Matrix((parent.T@rotation).tolist())@anchor).to_quaternion())
    for name,values in keys.items():
        # A few milliradians of thigh interpolation can put the sole
        # through the other actor. Preserve the contact-bearing samples.
        curves = _curves(rig,bones[name])
        if len(curves)!=4:
            return False
        for first,second in zip(values,values[1:]):
            second.make_compatible(first)
        keep = sparse(values,.00016)
        for curve in curves:
            for key in reversed(list(curve.keyframe_points)):
                if frames[0]<=key.co.x<=frames[-1]:
                    curve.keyframe_points.remove(key,fast=True)
            for i in keep:
                key = curve.keyframe_points.insert(frames[i],values[i][curve.array_index],options={'FAST'})
                key.interpolation = 'LINEAR'
            curve.update()
    if not move_root:
        return True
    for frame,value in zip(frames,roots):
        rig.delta_location = value
        rig.keyframe_insert('delta_location',frame=frame,group=group)
    for curve in action_curves(rig.animation_data.action,rig.animation_data.action_slot):
        if curve.data_path=='delta_location':
            for key in curve.keyframe_points:
                if frames[0]<=key.co.x<=frames[-1]:
                    key.interpolation = 'LINEAR'
    return True


def _verify(scene,frames,meshes,floor):
    import bpy
    from mathutils.bvhtree import BVHTree
    crossings = []
    contact = []
    ground = []
    graph = bpy.context.evaluated_depsgraph_get()
    polygons = [[tuple(p.vertices) for p in m.data.polygons] for m in meshes]
    feet = []
    for side in ('left_shin','right_shin'):
        idx = meshes[0].vertex_groups[side].index
        vs = [v for v in meshes[0].data.vertices if any(g.group==idx and g.weight>.9 for g in v.groups)]
        feet.extend(v.index for v in sorted(vs,key=lambda v:v.co.z)[:4])
    for frame in frames:
        scene.frame_set(frame)
        shapes = []
        for mesh in meshes:
            evaluated = mesh.evaluated_get(graph)
            if mesh.hide_render or len(evaluated.data.vertices)!=len(mesh.data.vertices):
                return
            shapes.append([evaluated.matrix_world@v.co for v in evaluated.data.vertices])
        trees = [BVHTree.FromPolygons(shape,faces) for shape,faces in zip(shapes,polygons)]
        if trees[0].overlap(trees[1]):
            crossings.append(frame)
        ground.append(abs(min(p.z for p in shapes[0])-floor))
        contact.append(min(trees[1].find_nearest(shapes[0][k])[3] for k in feet))
    return dict(overlaps=len(crossings),first_overlap=crossings[:6],max_ground_gap_m=float(max(ground)),
                median_contact_m=float(np.median(contact)),p90_contact_m=float(np.quantile(contact,.9)),
                max_contact_m=max(contact))


def _stabilize(scene,cam,plan,frames,focal):
    """Preserve the measured small framing changes without modifying the lens."""
    from mathutils import Euler
    from .compat import action_curves
    curves = [c for c in action_curves(cam.animation_data.action,cam.animation_data.action_slot)
              if c.data_path=='rotation_quaternion']
    if cam.rotation_mode!='QUATERNION' or len(curves)!=4:
        return False
    basis = cam.rotation_quaternion.copy()
    tracks = np.asarray(plan['background'])
    shifts = np.array([np.interp(np.arange(len(frames)),tracks[:,0],tracks[:,k]) for k in (1,2,3)])
    keys = [basis@Euler((dy/focal,dx/focal,roll),'XYZ').to_quaternion() for dx,dy,roll in shifts.T]
    for curve in curves:
        for point in reversed(list(curve.keyframe_points)):
            if frames[0]<=point.co.x<=frames[-1]:
                curve.keyframe_points.remove(point,fast=True)
        for frame,rotation in zip(frames,keys):
            point = curve.keyframe_points.insert(frame,rotation[curve.array_index],options={'FAST'})
            point.interpolation = 'LINEAR'
        curve.update()
    return True


def _poses(lower,upper,base,flyer,root,basis,camera):
    # Retry the whole take with the original fixed shoulders if either
    # stock arm would detach. Do not switch solutions in the middle.
    supported = lower.shoulder_fk and upper.shoulder_fk
    for enabled in ((True,False) if supported else (False,)):
        for body in (lower,upper):
            body.shoulder_fk = enabled
            body.parts = {}
        poses = ([],[])
        for a,b in zip(base,flyer):
            step = _solve(lower,upper,a,b,root,basis,camera)
            if step is None or abs(step)>.22:
                return
            if any(not np.isfinite(body.root).all() or min(np.linalg.det(r) for r in body.parts.values())<.999
                   for body in (lower,upper)):
                return
            if enabled and not all(_attached(body,side) for body in (lower,upper) for side in ('left_','right_')):
                break
            poses[0].append(lower.result())
            poses[1].append(upper.result())
        else:
            return poses


def _swing(a,b):
    """Minimal rotation between unit vectors known to be away from opposition."""
    x,y,z = np.cross(a,b)
    skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+skew+skew@skew/(1.+a@b)


def _bridge_knees(body,poses,points,fps):
    """Interpolate a flipped bend plane only inside a short missing-knee interval."""
    result = None
    for j,side in enumerate(('left_','right_')):
        thigh,shin = side+'thigh',side+'shin'
        first = body.rest[shin]-body.rest[thigh]
        second = body.ends[shin]-body.rest[shin]
        measured = np.flatnonzero(points[:,13+j,2]>.45)
        for start,end in zip(measured,measured[1:]):
            if not 4<=end-start<=.45*fps or np.min(points[[start,end],11+j:17:2,2])<=.45:
                continue
            # Retain the solved hip-to-cap sweep and both measured boundaries.
            parts = [p for _,p in poses[start:end+1]]
            a = np.array([p[thigh]@first for p in parts])
            b = np.array([p[shin]@second for p in parts])
            axes = np.array([_unit(v) for v in a+b])
            radius = a-axes*np.sum(a*axes,axis=1)[:,None]
            lengths = np.linalg.norm(radius,axis=1)
            if (np.min(np.sum(axes[:-1]*axes[1:],axis=1))<.99 or np.min(lengths)<1.e-5
                    or np.max(lengths)>.30*min(np.linalg.norm(first),np.linalg.norm(second))):
                continue
            poles = radius/lengths[:,None]
            if np.min(np.sum(poles[:-1]*poles[1:],axis=1))>=0.:
                continue
            # Parallel transport separates the bend from the swing of the
            # whole leg. Preserve the signed turn, including near 180 degrees.
            turns = []
            for k in range(1,len(parts)):
                prior = _swing(axes[k-1],axes[k])@poles[k-1]
                turns.append(np.arctan2(axes[k]@np.cross(prior,poles[k]),prior@poles[k]))
            cumulative = np.cumsum(turns)
            step = cumulative[-1]/(end-start)
            if abs(step)>np.pi/6:
                continue
            if result is None:
                result = list(poses)
            for k in range(1,end-start):
                phase = step*k-cumulative[k-1]
                pole = np.cos(phase)*poles[k]+np.sin(phase)*np.cross(axes[k],poles[k])
                delta = lengths[k]*pole-radius[k]
                values = parts[k].copy()
                for name,v,w in ((thigh,a[k],a[k]+delta),(shin,b[k],b[k]-delta)):
                    values[name] = _swing(_unit(v),_unit(w))@values[name]
                result[start+k] = (poses[start+k][0],values)
    return result


def _arm_shells(body,pose):
    hip,parts = pose
    """Rebuild the solved FK boxes without touching either body's temporal state."""
    b = _Body(body.rest,body.skin)
    b.shoulder_fk = True
    b.place(hip-parts['hips']@(b.rest['hips']-b.pivot),parts['hips'])
    b.parts = parts
    for side in ('left_','right_'):
        for a,bone in (('thigh','shin'),('upper_arm','forearm')):
            start,end = side+a,side+bone
            p = b.point(start)
            b.shapes[start] = (b.skin[start]-b.rest[start])@parts[start].T+p
            q = p+parts[start]@(b.rest[end]-b.rest[start])
            b.shapes[end] = (b.skin[end]-b.rest[end])@parts[end].T+q
    return b


def _clear_arm(body,partner,side,floor):
    a,b = side+'upper_arm',side+'forearm'
    if not _attached(body,side) or min(body.shapes[k][:,2].min() for k in (a,b))<floor+.001:
        return False
    from types import SimpleNamespace
    def subset(names):
        return SimpleNamespace(parts=body.parts,basis=body.basis,shapes={k:body.shapes[k] for k in names})
    opposite = 'right_' if side=='left_' else 'left_'
    peers = subset(['head',opposite+'forearm',opposite+'upper_arm','left_thigh','right_thigh',
                    'left_shin','right_shin'])
    trunk = subset(['torso'])
    for first,last in ((subset([a,b]),partner),(subset([a,b]),peers),(subset([b]),trunk)):
        if any(d>0. for *_,d in _sweep(first,last,np.array([1.,0.,0.]),{})):
            return False
    return True


def _quiet_grip(points,other,j,scale,fps,step):
    # Require measured, nearly stationary elbow and wrist positions bracketing
    # the jump. The other wrist must also be visible near the grip.
    source = points[:,[7+j,9+j]]
    valid = (source[:,:,2]>.45).all(1)&(other[:,9+j,2]>.45)
    anchors = np.flatnonzero(valid)
    k = np.searchsorted(anchors,step)
    if k==0 or k==len(anchors) or anchors[k]-anchors[k-1]>.28*fps:
        return False
    first,last = anchors[k-1:k+1]
    if np.linalg.norm(source[first,:,:2]-source[last,:,:2],axis=1).max()>.06*scale:
        return False
    near = anchors[abs(anchors-step)<=.15*fps]
    return bool(len(near) and np.linalg.norm(points[near,9+j,:2]-other[near,9+j,:2],axis=1).min()<.24*scale)


def _elbow_options(arm,wrist,reach,target):
    # The elbow travels on a circle about the shoulder-to-contact line.
    # Keep both segment lengths and apply only the shortest necessary swing.
    length = np.linalg.norm(reach)
    if length<1.e-5:
        return
    axis = reach/length
    along = (arm@arm-wrist@wrist+length**2)/(2.*length)
    pole = arm-axis*(arm@axis)
    if abs(along)>.98*np.linalg.norm(arm) or np.linalg.norm(pole)<1.e-5:
        return
    pole = _unit(pole)*np.sqrt(arm@arm-along*along)
    tangent = np.cross(axis,pole)
    turn = np.clip(np.arctan2(target@tangent,target@pole),-.32,.32)
    for amount in (1.,.7,.45,.25,.13):
        phi = turn*amount
        aim = along*axis+np.cos(phi)*pole+np.sin(phi)*tangent
        if aim@arm>0. and (reach-aim)@wrist>0.:
            yield _swing(_unit(arm),_unit(aim)),_swing(_unit(wrist),_unit(reach-aim))


def _elbow_trial(lower,partner,pose,side,arm,forearm,elbow,target,released,floor,camera):
    hip,parts = pose
    a,b = side+'upper_arm',side+'forearm'
    # If the partner is along the edge of a broad hand cap, retain a pivot
    # near that edge. When in close contact keep the exact cap centre.
    corners = lower.skin[b][np.argsort(lower.skin[b][:,2])[:4]]
    corners = (corners-lower.rest[b])@parts[b].T
    basis = partner.parts[b]
    hand = partner.shapes[b]@basis
    pos = (elbow+corners)@basis
    separation = np.linalg.norm(pos-np.clip(pos,hand.min(0),hand.max(0)),axis=1)
    wrist = forearm
    if .02<separation.min()<.065:
        wrist = wrist+.85*(corners[separation.argmin()]-wrist)
    reach = wrist+arm
    lines = [reach]
    if (released and separation.min()>.09
            and not _clear_arm(_arm_shells(lower,pose),partner,side,floor)):
        # Only after a measured release, allow a small clearance correction
        # along the camera ray. The projected hand remains at its solved pixel.
        ray = _unit(elbow+forearm-np.array([0.,0.,camera[2]]))
        lines.extend(reach+depth*ray for depth in (-.025,.025))
    for index,line in enumerate(lines):
        for first,second in _elbow_options(arm,wrist,line,target):
            if index==0 and np.linalg.norm((first@arm-arm)+(second@forearm-forearm))>.009:
                continue
            candidate = dict(parts)
            candidate[a] = first@parts[a]
            candidate[b] = second@parts[b]
            if _clear_arm(_arm_shells(lower,(hip,candidate)),partner,side,floor):
                return hip,candidate


def _steadier(before,after,camera):
    def project(x):
        return (x[:,::2]-[0.,camera[2]])/x[:,1:2]
    if not np.isfinite(after).all() or np.min(after[:,1])<.1 or np.min(before[:,1])<.1:
        return False
    for old,new in ((before,after),(project(before),project(after))):
        a,b = np.diff(old,axis=0),np.diff(new,axis=0)
        if (np.linalg.norm(b,axis=1).max()>=np.linalg.norm(a,axis=1).max()
                or np.sum(np.diff(b,axis=0)**2)>=np.sum(np.diff(a,axis=0)**2)):
            return False
    return True


def _steady_arms(lower,upper,poses,points,other,scale,fps,floor,camera):
    """Ease only short, unsupported elbow jumps of a supine base in a two-person grip."""
    if not lower.shoulder_fk or not upper.shoulder_fk or lower.basis[2,1]>-.98 or not 12<=fps<=60:
        return
    result = list(poses[0])
    changed = False
    radius = max(1,round(.10*fps))
    for j,side in enumerate(('left_','right_')):
        shoulder,a,b = side+'shoulder',side+'upper_arm',side+'forearm'
        rest = lower.rest
        first,second = rest[b]-rest[a],lower.ends[b]-rest[b]
        starts = np.stack([hip+p['hips']@(rest[shoulder]-rest['hips'])+p[shoulder]@(rest[a]-rest[shoulder])
                           for hip,p in poses[0]])
        arm = np.stack([p[a]@first for _,p in poses[0]])
        forearm = np.stack([p[b]@second for _,p in poses[0]])
        elbow = starts+arm
        jumps = np.flatnonzero(np.linalg.norm(np.diff(elbow,axis=0),axis=1)*fps>7.5*np.linalg.norm(first))+1
        active = np.zeros(len(elbow),bool)
        for i in jumps:
            if _quiet_grip(points,other,j,scale,fps,i):
                active[max(0,i-radius):i+radius+1] = True
        edges = np.flatnonzero(np.diff(np.r_[False,active,False]))
        for lo,hi in edges.reshape(-1,2):
            if lo<radius or hi+radius>len(elbow) or hi-lo>.5*fps:
                continue
            # A real fast motion near either boundary takes priority.
            measured = points[lo-1:hi+1,[7+j,9+j]]
            valid = (measured[1:,:,2]>.45)&(measured[:-1,:,2]>.45)
            if (np.linalg.norm(np.diff(measured[:,:,:2],axis=0),axis=2)[valid]>.06*scale).any():
                continue
            trial = result[lo:hi]
            updated = elbow[lo-1:hi+1].copy()
            for i in range(lo,hi):
                target = elbow[i-radius:i+radius+1].mean(0)-starts[i]
                released = (min(points[i,9+j,2],other[i,9+j,2])>.45
                            and np.linalg.norm(points[i,9+j,:2]-other[i,9+j,:2])>.24*scale)
                pose = _elbow_trial(lower,_arm_shells(upper,poses[1][i]),result[i],side,arm[i],
                                    forearm[i],elbow[i],target,released,floor,camera)
                if pose is not None:
                    trial[i-lo] = pose
                    updated[i-lo+1] = starts[i]+pose[1][a]@first
            if _steadier(elbow[lo-1:hi+1],updated,camera):
                result[lo:hi] = trial
                changed = True
    return result if changed else None


def _apply(scene,data,shot,cam,rigs,plan):
    from .previs_finish_ground import _floor
    from .compat import action_curves
    if (cam.parent or cam.constraints or not cam.animation_data or not cam.animation_data.action
            or any(c.data_path=='delta_location' for c in action_curves(cam.animation_data.action,
                                                                        cam.animation_data.action_slot))):
        return
    blockout = data.get('blockout') or {}
    if isinstance(blockout,str):
        blockout = json.loads(Path(blockout).read_bytes())
    ground = _floor(scene,shot['id'],blockout)
    floor = ground.at(np.array([[0.,5.,0.]]))[0]
    if not ground.measured or not np.isfinite(floor):
        return
    frames = list(range(shot['first']+1,shot['end']+1))
    scene.frame_set(frames[0])
    frame = np.array(cam.data.view_frame(scene=scene))
    focal = data['width']/np.ptp(frame[:,0]/-frame[:,2])
    center = np.array([data['width'],data['height']])*.5
    geometry = [_geometry(rig) for rig in rigs]
    if not all(geometry):
        return
    (lower,upper),meshes = zip(*geometry)
    with np.load(plan['measurements'],allow_pickle=False) as tracks:
        observed = _separate(tracks['base'],tracks['flyer'],plan['scale'])
        if observed is None:
            return
        measured = tracks['base']
        base,flyer = _smooth(measured),_smooth(observed)
    if base is None or flyer is None or len(base)!=len(frames) or len(flyer)!=len(frames):
        return
    root,basis,camera = _alignment(base,flyer,plan,(center,focal),floor)
    offset = camera[2]-cam.matrix_world.translation.z
    if abs(offset)>.7 or not 1.5<root[1]<15.:
        return
    poses = _poses(lower,upper,base,flyer,root,basis,camera)
    if not poses:
        return
    bridged = _bridge_knees(upper,poses[1],observed,data['fps'])
    target = bridged if bridged is not None else poses[1]
    steady = _steady_arms(lower,upper,(poses[0],target),measured,observed,plan['scale'],data['fps'],floor,camera)
    if steady is not None:
        result = _publish_pair(scene,shot,cam,rigs,plan,frames,focal,offset,meshes,floor,(steady,target))
        if result:
            return result
        scene.frame_set(frames[0])
    # A failed arm trial leaves the independently verified knee solution eligible.
    if bridged is not None:
        result = _publish_pair(scene,shot,cam,rigs,plan,frames,focal,offset,meshes,floor,(poses[0],bridged))
        if result:
            return result
        # A leg newly touching the base invalidates the entire adjustment.
        scene.frame_set(frames[0])
    return _publish_pair(scene,shot,cam,rigs,plan,frames,focal,offset,meshes,floor,poses)


def _publish_pair(scene,shot,cam,rigs,plan,frames,focal,offset,meshes,floor,poses):
    from contextlib import ExitStack
    from .previs_finish_ground import _GroundActionTrials
    original = cam.delta_location.copy()
    committed = False
    try:
        with ExitStack() as context:
            trials = []
            if plan.get('background'):
                camera_trial = context.enter_context(_GroundActionTrials(scene,cam,()))
                corrected = camera_trial.copy(camera_trial.original)
                camera_trial.bind(corrected)
                if not _stabilize(scene,cam,plan,frames,focal):
                    return
                trials.append((camera_trial,corrected))
            for rig,keys in zip(rigs,poses):
                trial = context.enter_context(_GroundActionTrials(scene,rig,rig.pose.bones))
                candidate = trial.copy(trial.original)
                trial.bind(candidate)
                if not _bind(scene,rig,keys,frames):
                    return
                trials.append((trial,candidate))
            cam.delta_location.z += offset
            errors = _verify(scene,frames,meshes,floor)
            if (not errors or errors['overlaps'] or errors['max_ground_gap_m']>.009
                    or errors['p90_contact_m']>.012 or errors['max_contact_m']>.025):
                return
            for trial,action in trials:
                trial.commit(action)
        # The trial restores unkeyed offsets when switching actions.
        cam.delta_location.z = original.z+offset
        committed = True
        return dict(shot=str(shot['id']),base=plan['base'],flyer=plan['flyer'],
                    extension=plan['extension'],weight_bearing=plan['support'],**errors)
    finally:
        if not committed:
            cam.delta_location = original


def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    results = []
    if (data.get('motion_profile')!='SIMPLIFIED' or data.get('block_model')!='REFERENCE'
            or any(data.get('cast_signature') or ())):
        return dict(changed=False,installed=0,shots=[])
    previous,sub = scene.frame_current,scene.frame_subframe
    try:
        cast = current_cast(scene,data)
        for shot in data.get('shots',()):
            sid = str(shot['id'])
            plan = shot.get('acro_support')
            if not plan or retake is not None and str(retake)!=sid:
                continue
            pair = [(cam,rig,str(actor['id'])) for cam,rig,other,actor in cast if str(other['id'])==sid]
            if (len(pair)!=2 or pair[0][0]!=pair[1][0] or _locked(pair[0][0])
                    or {key for _,_,key in pair}!={plan['base'],plan['flyer']}):
                continue
            rigs = sorted([rig for _,rig,_ in pair],key=lambda r:str(r.get('octap_previs_actor'))!=plan['base'])
            if any(_locked(rig) or rig.parent or rig.constraints or not rig.animation_data
                   or not rig.animation_data.action or rig.get('octap_block_preset')!='REFERENCE'
                   or rig.get('octap_acro_support') or rig.get('octap_custom_character')
                   or rig.get('octap_previs_actor_segments') for rig in rigs):
                continue
            result = _apply(scene,data,shot,pair[0][0],rigs,plan)
            if result:
                for rig in rigs:
                    rig['octap_acro_support'] = True
                results.append(result)
    finally:
        scene.frame_set(previous,subframe=sub)
    return dict(changed=bool(results),installed=len(results),shots=results)
