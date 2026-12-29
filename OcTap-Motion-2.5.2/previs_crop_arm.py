"""Keep a non-carrying arm clear when a high-angle approach crops it from below."""
from pathlib import Path
import numpy as np

from . import previs_prop_walk as walk
from . import previs_canopy_elbow as ce
from .previs_temporal_review import reversals


def _crop(points,side,height,rate):
    arm = points[:,5+side:11:2]
    last = walk._lower_exit(arm,height,rate)
    if last is None:
        return
    seen = np.flatnonzero(arm[:,2,2]>=.30)
    if len(seen) and last<=seen[-1]<=last+.25*rate and len(points)-seen[-1]>rate:
        return int(seen[-1])


def _clearance(boxes,side,shoulder,rot):
    def pose(key):
        c,r,h = boxes[key]
        return (shoulder[:,None]+ce._mul(rot,(c-shoulder)[:,None]),
                r[:,None]@rot.swapaxes(-1,-2),h if h.ndim==1 else h[:,None])

    def gap(a,b):
        c,r,h = boxes[b]
        return ce.arms._separation(a,(c[:,None],r[:,None],h))

    upper,distal,fore = (pose(k) for k in (16+side,'distal',18+side))
    clearance = np.minimum.reduce([gap(distal,0),gap(fore,0),gap(fore,1+side),gap(fore,4+side)])
    return clearance, gap(upper,0)


def _ease(t):
    t = np.clip(t,0.,1.)
    return t*t*(3.-2.*t)


def _solve(sample,template,side,crop,rate,size):
    body = sample['meshes'][:,0]
    points = sample['points'][:,0]
    src = sample['src'][:,0,7+side]
    project = sample['projection']
    s,e,w = points[:,side:6:2].transpose(1,0,2)
    boxes = ce._geometry(body,points,template,side)
    axes = boxes[0][1]
    t = np.arange(len(body))
    straight = np.eye(3)[None,None]
    gap,seam = _clearance(boxes,side,s,straight)
    if np.count_nonzero((gap[:,0]<-.006)&(t>crop))<.5*rate:
        return
    sign = 2*side-1
    loss_scale = 720./size[1]
    # Where the source still shows the hand, the shoulder-wrist line is fixed.
    penetration = ce.arms._separation(boxes['distal'],boxes[0])
    hit = np.flatnonzero((penetration<-.003)&(t<=crop)&(t>.45*rate))
    swivel = np.broadcast_to(np.eye(3),(len(t),3,3))
    if len(hit) and hit[-1]+.35*rate<crop:
        envelope = _ease((t-hit[0])/(.46*rate)+1.)*_ease((hit[-1]-t)/(.46*rate)+1.)
        turn = np.array([a*b for a in range(2,26,2) for b in (sign,-sign)])
        trial = ce._rotate((w-s)[:,None],np.deg2rad(envelope[:,None]*turn))
        clear,root = _clearance(boxes,side,s,trial)
        eligible = ((clear[hit]>.002).all(0)
                    &(clear>=np.minimum(gap-.0001,0.)).all(0)
                    &(root<=np.maximum(seam+.0001,-.004)).all(0))
        if eligible.any():
            swivel = trial[:,np.flatnonzero(eligible)[0]]
    # During the descending crop solve for a relaxed shoulder swing. The elbow
    # angle remains the generated one, not a reconstructed forearm length.
    alpha = _ease((t-crop)/(.36*rate))
    grid = np.array([(i,j) for i in range(0,19,2) for j in range(-10,5,2)],float)
    def swing(a,b):
        return ce._rotate(axes[:,None,1],np.deg2rad(sign*a))@ce._rotate(axes[:,None,0],np.deg2rad(b))

    pose = swing(alpha[:,None]*grid[:,0],alpha[:,None]*grid[:,1])
    clear,root = _clearance(boxes,side,s,pose)
    el = ce._project(project,s[:,None]+ce._mul(pose,(e-s)[:,None]))
    wr = ce._project(project,s[:,None]+ce._mul(pose,(w-s)[:,None]))
    el0 = ce._project(project,e)[:,None]
    wr0 = ce._project(project,w)[:,None]
    seen = (src[:,2]>.65)&(src[:,:2]>0.).all(1)&(src[:,:2]<size).all(1)
    err = loss_scale*np.linalg.norm(el-src[:,None,:2],axis=-1)
    cost = (loss_scale*(.35*np.linalg.norm(el-el0,axis=-1)+.16*np.linalg.norm(wr-wr0,axis=-1))
            +np.where(seen[:,None],.84*err,0.)
            +np.maximum(.008-clear,0.)*4.e3+np.maximum(.003+root,0.)*1.e4)
    cost += 3.e6*np.maximum(0.,.004-clear)**2
    cost += .05*np.sum(grid**2,axis=-1)
    penalty = 3.*np.sum((grid[None,:]-grid[:,None])**2,axis=-1)*(rate/30.)**2
    traceback = []
    state = 0.*grid[:,0]
    for row in cost[crop+1:]:
        trans = state[:,None]+penalty
        traceback.append(trans.argmin(0))
        state = row+trans.min(0)
    index = state.argmin()
    path = []
    for link in traceback[::-1]:
        path.append(index)
        index = link[index]
    values = np.zeros((len(body),2))
    values[crop+1:] = ce.fit.smooth(grid[path[::-1]],.094*rate)*alpha[crop+1:,None]
    return swing(values[:,0,None],values[:,1,None])[:,0]@swivel

def _read(context,item,data,row,side,frames,controls,surface):
    from mathutils.bvhtree import BVHTree
    from .previs_finish_collision import _distal_arm_hit
    camera,rig,_,_ = item
    name = ('left','right')[side]
    sample = ce.st._samples(context,[item],data,int(frames[0]),int(frames[-1]))
    if not sample['visible'].all() or not all(np.isfinite(x).all() for x in sample.values()):
        raise ValueError('incomplete carrier')
    faces,tags,parts = surface
    upper,lower = 16+side,18+side
    bones = [rig.pose.bones[name+'_'+part] for part in ('upper_arm','hand')]
    poses = []
    issues = set()
    handle = []
    for i,(frame,body) in enumerate(zip(frames,sample['meshes'][:,0])):
        context.scene.frame_set(int(frame))
        if context.scene.camera!=camera:
            raise ValueError('camera changed')
        poses.append([np.asarray((rig.matrix_world@b.matrix).to_3x3()) for b in bones])
        root = controls['root']
        transform = np.asarray(root.matrix_world)
        handle.append(transform)
        local = (body-transform[:3,3])@transform[:3,:3]
        tree = BVHTree.FromPolygons(local.tolist(),faces.tolist(),all_triangles=True)
        for a,b in tree.overlap(tree):
            x,y = tags[a],tags[b]
            if x not in (upper,lower) or y in (upper,lower) or (i,x,y) in issues:
                continue
            if x==upper and y==0 and not _distal_arm_hit(rig,name,name+'_upper_arm','hips',
                                                        body[faces[a]],body[faces[b]]):
                continue
            issues.add((i,x,y))
        if row['first']<=frame<=row['last'] and not root.hide_render:
            for kind,part in parts.items():
                for _,face in part.overlap(tree):
                    if tags[face] in (upper,lower):
                        issues.add((i,tags[face],kind))
    sample['src'] = sample['src'][frames-item[2]['first']-1]
    sample.update(bones=np.asarray(poses),handle=np.asarray(handle),issues=issues)
    return sample


def _adopt(before,after,side,labels,crop,size,rate):
    if not after['issues']<before['issues'] or len(before['issues']-after['issues'])<.4*rate:
        return False
    protected = ~np.isin(labels,[16+side,18+side])
    if (not np.array_equal(before['roots'],after['roots']) or
            not np.array_equal(before['projection'],after['projection']) or
            not np.allclose(before['handle'],after['handle'],atol=1.e-5,rtol=0.) or
            not np.allclose(before['meshes'][:,:,protected],after['meshes'][:,:,protected],
                            atol=1.e-5,rtol=0.)):
        return False
    old,new = (sam['points'][:,0,side+2:side+5:2] for sam in (before,after))
    if (np.linalg.norm(new[:crop+1,1]-old[:crop+1,1],axis=-1).max()>.0001
            or not np.allclose(before['bones'][:,1],after['bones'][:,1],atol=.0001,rtol=0.)):
        return False
    # The residual guard has no witnesses once the arm leaves the frame.
    # Even offscreen the correction must not introduce a snap into the FK.
    delta = new-old
    if (np.max(np.linalg.norm(delta,axis=2))>.18 or
            np.max(np.linalg.norm(np.diff(delta,axis=0),axis=2))*rate>.85):
        return False
    evidence = before['src'][:,0,7+side:10+side:2]
    source = evidence[:,:,:2].copy()
    source[(evidence[:,:,2]<.65)|(source<0.).any(-1)|(source>=size).any(-1)] = np.nan
    scores = []
    for points in (old,new):
        xy = ce._project(before['projection'],points)
        error = xy-source
        scores.append((np.nanmean(np.linalg.norm(error,axis=-1),axis=0),
                       np.nan_to_num(reversals(source,error,rate))))
    (prior,jitter),(current,now) = scores
    return (np.all(current<=prior+.005*size[1])
            and np.all(now<=np.maximum(max(1.5,.005*size[1]),jitter+.01)))


def _apply_rotations(q,poses,R):
    from mathutils import Matrix,Quaternion
    values = q.copy()
    for i,(basis,turn) in enumerate(zip(poses,R)):
        if np.max(np.abs(turn-np.eye(3)))<1.e-7:
            continue
        for j,world in enumerate(basis):
            matrix = Matrix(world).to_quaternion()
            delta = Matrix(turn if j==0 else turn.T).to_quaternion()
            original = Quaternion(q[i,j])
            changed = original@matrix.inverted()@delta@matrix
            changed.make_compatible(original)
            values[i,j] = changed
    return values


def attempt(scene,data,shot,row,rig,camera,controls):
    """Generation-only, following the registered single-canopy contact solve."""
    import bpy
    from . import previs_prop_scene as props
    from .previs_source_joints import observations
    saved = scene.frame_current,scene.frame_subframe
    written = accepted = False
    try:
        owner = scene.get('octap_previs_owner')
        ad = rig.animation_data
        if (not owner or not scene.get('octap_previs_transaction') or bpy.context.scene!=scene
                or rig.get('octap_previs_owner',owner)!=owner or not ce._eligible(shot,row,data)
                or rig.get('octap_block_preset')!='REFERENCE' or props._locked(rig)
                or rig.parent or rig.constraints or rig.get('octap_custom_character')
                or rig.get('octap_generated_custom_cast') or rig.get('octap_publish_stock_rigify')
                or not rig.get('octap_stable_shoulders') or not ad or not ad.action
                or ad.action.library or ad.nla_tracks or ad.action.users-int(ad.action.use_fake_user)>1
                or ad.action.get('octap_previs_owner',owner)!=owner or ad.action.get('octap_local_edits')
                or rig.get('octap_previs_initial_action') or rig.get('octap_sparse_action')):
            return
        rate = float(data['fps'])
        size = np.asarray([data['width'],data['height']])
        side = ('right','left').index(row['hands'][0])
        name = ('left','right')[side]
        actor = shot['actors'][0]
        source = observations(shot,actor,tuple(size),rate)
        crop = _crop(source,side,size[1],rate)
        if crop is None or crop<rate or crop>=row['last']-row['first']:
            return
        frames = np.arange(shot['first']+1,shot['end']+1)
        chain = walk._chain(rig,name,('upper_arm','hand'),frames)
        if not chain or rig.pose.bones[name+'_forearm'].constraints:
            return
        curves,raw = chain
        start = max(0,crop-round(3.75*rate))
        indices = np.arange(start,len(frames))
        crop -= start
        template = ce.st.gap._resources(Path(ce.st.gap.__file__).parent)[1]
        labels = template['weights'].argmax(1)
        surface = ce._surface(props._skins(rig)[0],controls,labels,bpy.context.evaluated_depsgraph_get())
        args = bpy.context,(camera,rig,shot,actor),data,row,side,frames[start:],controls,surface
        before = _read(*args)
        turns = _solve(before,template,side,crop,rate,size)
        if turns is None:
            return
        trial = _apply_rotations(raw[start:],before['bones'],turns)
        written = True
        walk._write(curves,indices,trial)
        ad.action.update_tag()
        after = _read(*args)
        accepted = _adopt(before,after,side,labels,crop,size,rate)
        if accepted:
            return dict(side=name,crop=int(frames[crop+start]),removed=len(before['issues']-after['issues']))
    except (IndexError,KeyError,RuntimeError,TypeError,ValueError,OSError,np.linalg.LinAlgError):
        return
    finally:
        if written and not accepted:
            walk._write(curves,indices,raw[indices])
            ad.action.update_tag()
        scene.frame_set(saved[0],subframe=saved[1])
