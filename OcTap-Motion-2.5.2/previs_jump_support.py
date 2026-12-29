"""Reconcile a fully observed lateral jump and a shallow, independently measured grade."""

from pathlib import Path
from zipfile import BadZipFile
import json
import numpy as np


def _crossing(points,size,fps):
    """Require a planted start, a two-foot sweep and a low landing on the far side."""
    if not isinstance(points,np.ndarray) or points.shape[1:]!=(17,3):
        return
    count = len(points)
    if not 12.<=fps<=120. or not 2.*fps<=count<=min(15.*fps,600) or not np.isfinite(points).all():
        return
    seen = ((points[:,11:17,2]>.5).all(1)
            & (points[:,11:17,:2]>.01*np.array(size)).all((1,2))
            & (points[:,11:17,:2]<.99*np.array(size)).all((1,2)))
    n = max(3,int(round(.55*fps)))
    if seen.mean()<.85 or min(seen[:n].mean(),seen[-n:].mean())<.8:
        return
    hip = points[:,11:13,:2].mean(1)
    ankles = points[:,15:17,:2]
    foot = ankles.mean(1)
    start = np.median(foot[:n][seen[:n]],0)
    end = np.median(foot[-n:][seen[-n:]],0)
    length = np.median((foot[:n]-hip[:n])[seen[:n],1])
    if (length<max(28.,.13*size[1]) or np.max(abs(foot[:n][seen[:n]]-start))>.13*length
            or np.max(abs(hip[:n][seen[:n]]-np.median(hip[:n],0)))>.15*length
            or abs(end[1]-start[1])>.30*length or abs(end[0]-start[0])<2.5*length):
        return
    direction = np.sign(end[0]-start[0])
    clear = seen & (ankles[:,:,1].max(1)<min(start[1],end[1])-.13*length)
    high = np.flatnonzero(clear)
    for run in np.split(high,np.flatnonzero(np.diff(high)>1)+1):
        if not .15*fps<=len(run)<=.75*fps:
            continue
        a,b = int(run[0]-1),int(run[-1]+1)
        if a<n or b+2*n>=count or not seen[a:b+3].all():
            continue
        lead = (foot[:,0]-hip[:,0])*direction
        sweep = direction*(ankles[b+2,:,0]-ankles[a,:,0])
        landing = foot[b:b+n][seen[b:b+n]]
        if (min(sweep)<1.6*length or np.ptp(sweep)>.45*length or len(landing)<.5*n
                or np.max(abs(foot[a]-start))>.28*length
                or min(start[1],end[1])-ankles[run,:,1].max(1).min()<.32*length
                or lead[a]>-.4*length or max(lead[b:b+3])<.28*length
                or min((foot[b:b+n]-hip[b:b+n])[seen[b:b+n],1])>.54*length
                or direction*(np.median(landing[:,0])-start[0])<2.*length):
            continue
        return dict(takeoff=a,landing=b,window=n,direction=float(direction),
                    band=[float(min(start[1],end[1])),float(max(start[1],end[1])+.35*length)],
                    span=float(length))


def _grade(points,plan,size,depth,confidence,indices,calibration,views):
    """Use independent ground samples spanning the lane, excluding the performer."""
    width,height = size
    slopes = []
    ticks = []
    h,w = depth.shape[-2:]
    lower,upper = plan['band']
    y,x = np.mgrid[int(lower*h/height):int(upper*h/height),:w]
    if len(y)<6 or np.max(y)>=h:
        return
    for d,c,i,k in zip(depth,confidence,indices,calibration):
        if min(k[0,0],k[1,1])<=0. or not np.isfinite(k).all():
            continue
        body = points[i][points[i,:,2]>.4,:2]
        if not len(body):
            continue
        lo,hi = np.min(body[:,0])-.25*plan['span'],np.max(body[:,0])+.25*plan['span']
        valid = (c[y,x]>1.) & (d[y,x]>0.) & ((x*width/w<lo)|(x*width/w>hi))
        ray = np.stack(((x-k[0,2])/k[0,0],(k[1,2]-y)/k[1,1],-np.ones_like(x)),axis=-1)
        world = (ray@views[i,:3,:3].T)*d[y,x,None]
        rows = []
        for band in np.array_split(np.arange(w),18)[1:-1]:
            block = world[:,band][valid[:,band]]
            if len(block)>.45*y.shape[0]*len(band):
                rows.append(np.median(block,axis=0))
        if len(rows)<8:
            continue
        across,depths,elevation = np.asarray(rows).T
        if np.ptp(across)<.34*np.median(abs(depths)) or np.ptp(elevation)<1.e-6:
            continue
        slope = np.polyfit(across,elevation,1)[0]
        if abs(np.corrcoef(across,elevation)[0,1])>.86:
            slopes.append(slope)
            ticks.append(int(i))
    if len(slopes)<max(5,.65*len(indices)) or min(ticks)>=plan['takeoff'] or max(ticks)<plan['landing']:
        return
    grades = -plan['direction']*np.asarray(slopes)
    grade = float(np.median(grades))
    if .014<grade<.065 and np.quantile(grades,.1)>0. and np.quantile(abs(grades-grade),.75)<.55*grade:
        return dict(grade=grade,views=len(slopes))

def _hinge(scene,cam,rig,frames,shot,data,plan,ground,offsets,measured):
    """Pitch at the hip line without rotating either planted thigh in world space."""
    from mathutils import Matrix
    from bpy_extras.object_utils import world_to_camera_view
    from .previs_prop_fit import smooth
    size = data['width'],data['height']
    bones = rig.pose.bones
    hip = bones['hips']
    legs = [bones[s+'_thigh'] for s in ('left','right')]
    shoulders = [bones[s+'_upper_arm'] for s in ('left','right')]
    angles = np.zeros(len(frames))
    a,b,n = plan['takeoff'],plan['landing'],plan['window']
    def ray(part):
        uv = world_to_camera_view(scene,cam,rig.matrix_world@part.head)
        return np.array([uv.x*size[0],(1.-uv.y)*size[1]])
    for i,obs in enumerate(measured):
        if i<a-2*n or i>b+1.5*n or np.min(obs[[5,6,11,12],2])<.5:
            continue
        target = obs[5:7,:2].mean(0)-obs[11:13,:2].mean(0)
        if not .32*plan['span']<np.linalg.norm(target)<.88*plan['span']:
            continue
        scene.frame_set(frames[i])
        axis = (rig.matrix_world.to_3x3()@(legs[1].head-legs[0].head)).normalized()
        if abs(axis.y)<.93:
            continue
        current = sum(map(ray,shoulders))*.5-sum(map(ray,legs))*.5
        delta = np.arctan2(target[0],-target[1])-np.arctan2(current[0],-current[1])
        if .12<delta*plan['direction']<1.2:
            angles[i] = np.clip(.8*delta,-.56,.56)
    angles = smooth(angles,max(.7,.045*data['fps']))
    angles[abs(angles)<.018] = 0.
    # Only counterrotate arms during a measured high backswing. In front
    # of the body their existing relative sweep clears the knees.
    behind = (measured[:,9:11,0]-measured[:,5:7,0])*(-plan['direction'])
    above = measured[:,11:13,1]-measured[:,9:11,1]
    wide = np.minimum(behind,above)
    back = np.clip(wide.min(1)/(.24*plan['span']),0.,1.)*(measured[:,9:11,2].min(1)>.52)
    back[a:] = 0.
    back = smooth(back,max(.7,.045*data['fps']))
    for i in shot.get('repeated_exposures',()):
        if 0<i<len(frames):
            angles[i],back[i] = angles[i-1],back[i-1]
    keys = []
    world = rig.matrix_world.to_3x3().normalized()
    for i,angle in enumerate(angles):
        if not np.any(abs(angles[max(0,i-1):i+2])>.018):
            continue
        scene.frame_set(frames[i])
        pivot = (legs[0].head+legs[1].head)*.5
        axis = (legs[1].head-legs[0].head).normalized()
        turn = float(angle if (world@axis).y>0 else -angle)
        matrix = Matrix.Rotation(turn,3,axis)
        rotation = matrix@hip.matrix.to_3x3()
        target = rotation.to_4x4()
        target.translation = hip.matrix.translation
        values = []
        moves = [(hip,target,hip.parent.matrix)]+[(leg,leg.matrix,target) for leg in legs]
        for bone in shoulders:
            # Preserve the observed backswing while correcting torso pitch.
            pitch = Matrix.Rotation(float(turn*(1.-back[i])),3,axis)
            shoulder = (pitch@bone.matrix.to_3x3()).to_4x4()
            parent = (matrix@bone.parent.matrix.to_3x3()).to_4x4()
            moves.append((bone,shoulder,parent))
        for bone,pose,parent in moves:
            local = bone.bone.convert_local_to_pose(pose,bone.bone.matrix_local,invert=True,
                    parent_matrix=parent,parent_matrix_local=bone.parent.bone.matrix_local)
            quat = local.to_quaternion()
            quat.make_compatible(bone.rotation_quaternion)
            values.append((bone,quat))
        shift = world@(matrix@(hip.head-pivot)-(hip.head-pivot))
        position = rig.delta_location+shift
        offsets[i] = position.z
        keys.append((frames[i],position,values))
    ground._insert(rig,keys)
    return len(keys)


def _swing(pair,observed):
    """Open a foreshortening-free knee in its own hinge plane, keeping both lengths."""
    first,second = np.diff(pair,axis=0)
    l1,l2 = np.linalg.norm(first),np.linalg.norm(second)
    if min(l1,l2)<.1:
        return
    one,two = first/l1,second/l2
    normal = np.cross(one,two)
    bend = np.arccos(np.clip(one@two,-1.,1.))
    if not .33<bend<1. or max(abs(one[1]),abs(two[1]))>.3:
        return
    normal /= np.linalg.norm(normal)
    x,y,z = normal
    skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    def rotate(angle):
        return np.eye(3)+np.sin(angle)*skew+(1.-np.cos(angle))*(skew@skew)
    # Keep some 3D flexion even when consecutive observations look straight.
    reduce = min(.38,.84*(bend-max(.13,observed)))
    if reduce<.08:
        return
    def bearing(theta):
        return np.arctan2(l2*np.sin(theta),l1+l2*np.cos(theta))
    turn = bearing(bend)-bearing(bend-reduce)
    return rotate(turn),rotate(turn-reduce)


def _extension(points,plan):
    start,stop = plan['takeoff'],plan['landing']
    result = {}
    for i in range(start,start+(stop-start)//2):
        legs = points[i,11:17].reshape(3,2,3)
        if legs[:,:,2].min()<.65:
            continue
        segment = np.diff(legs[:,:,:2],axis=0)
        span = np.linalg.norm(segment,axis=2)
        if np.min(span)<plan['span']*.39 or np.max(span)>plan['span']*.66:
            continue
        axis = segment/span[:,:,None]
        bend = np.arccos(np.clip(np.sum(axis[0]*axis[1],axis=1),-1.,1.))
        if bend.max()<.32:
            result[i] = bend.tolist()
    return {i:v for i,v in result.items() if i-1 in result or i+1 in result}

def _push_off(scene,rig,frames,observed,ground):
    bones = [[rig.pose.bones[side+'_'+name] for name in ('thigh','shin','foot')] for side in ground.SIDES]
    keys = []
    for i in range(min(observed)-1,max(observed)+2):
        scene.frame_set(frames[i])
        values = []
        for j,chain in enumerate(bones):
            quats = [bone.rotation_quaternion.copy() for bone in chain]
            if i in observed:
                pair = np.array([rig.matrix_world@bone.head for bone in chain])
                turns = _swing(pair,observed[i][j])
                if turns is None:
                    return
                quats = list(ground._local_quaternions(rig,chain,turns))
            values.extend(zip(chain,quats))
        keys.append((frames[i],None,values))
    ground._insert(rig,keys,write_root=False)
    return True

def observe(data,shot,folder,cancel):
    if __package__:
        from .previs_source_joints import observations
    else:
        from previs_source_joints import observations
    if (len(data.get('shots',()))!=1 or len(shot.get('actors',()))!=1
            or any(shot.get(key) for key in ('fixed_support','stack_contact','hand_detail','detail_proxy',
                                            'foot_contact_mode','footwear_detail','near_seats','contact_groups',
                                            'held_props','object_tracks'))
            or data.get('held_prop_mode','AUTO')!='AUTO' or any(data.get('cast_signature') or ())):
        return
    actor = shot['actors'][0]
    if (len(actor.get('source_person_ids',()))!=1 or
            any(actor.get(k) for k in ('raw_segments','schematic','support','presence','seat_event'))):
        return
    path = Path(folder)/f"shot-{int(shot['id']):02d}"/'da3-raw.npz'
    if (not path.is_file() or not isinstance(shot.get('quality'),str) or not shot.get('camera')
            or not 2.*data['fps']<=shot['end']-shot['first']<=min(15.*data['fps'],600)):
        return
    size = data['width'],data['height']
    points = observations(shot,actor,size,data['fps'])
    plan = _crossing(points,size,data['fps'])
    if not plan:
        return
    cancel()
    try:
        fit = json.loads(Path(shot['quality']).read_bytes())
        if not fit.get('rotation_only') or fit.get('supported_frames',0)<.85*len(points):
            return
        with np.load(shot['camera'],allow_pickle=False) as camera:
            views = camera['camera_to_world']
        if (views.shape!=(len(points),4,4) or not np.isfinite(views).all() or np.ptp(views[:,:3,3],axis=0).max()>.015
                or np.max(abs(views[:,:3,:3]-np.array([[1,0,0],[0,0,-1],[0,1,0]])))>.09):
            return
        with np.load(path,allow_pickle=False) as source:
            idx = source['indices']
            if (idx.ndim!=1 or idx.dtype.kind not in 'iu' or len(idx)<5 or np.any(idx[1:]<=idx[:-1])
                    or idx[0]<0 or idx[-1]>=len(points)
                    or not np.array_equal(source['original_hw'],size[::-1])):
                return
            depth,confidence,lens = source['depth'],source['depth_conf'],source['intrinsics']
            if (depth.ndim!=3 or len(depth)!=len(idx) or depth.shape!=confidence.shape or min(depth.shape[1:])<18
                    or lens.shape!=(len(idx),3,3) or not np.isfinite(depth).all()):
                return
            evidence = _grade(points,plan,size,depth,confidence,idx,lens,views)
        if evidence:
            return dict(kind='graded_landing',actor=str(actor['id']),**plan,**evidence)
    except (OSError,ValueError,KeyError,IndexError,TypeError,AttributeError,BadZipFile,EOFError,np.linalg.LinAlgError):
        return


def _landing(plan,soles,gaps,feet,level):
    """Require a matching height change in released foot geometry after the jump."""
    n,a,b = plan['window'],plan['takeoff'],plan['landing']
    start = np.median(soles[:n,:,0])
    end = np.median(soles[-n:,:,0])
    travel = plan['direction']*(end-start)
    if (travel<1.8 or np.ptp(soles[:n,:,0])>.32 or abs(np.median(gaps[:n]))>.02
            or gaps[a:b].max()<.10 or np.median(gaps[b:b+n])>-.04):
        return
    # The still contact end and later stride provide separate scale evidence.
    grade = plan['grade']
    required = -np.median(gaps[-n:])/travel
    if not .72*grade<required<1.40*grade or np.ptp(gaps[-n:])>.10:
        return
    drop = travel*(grade+required)*.5
    if not .05<drop<.19:
        return
    progress = (feet[:,:,0]-start)/(end-start)
    new = (feet[:,:,2]-level+drop*np.clip(progress,0.,1.)).min(1)
    if (np.median(abs(new[-n:]))>.025 or np.min(new)<-.14
            or np.max(abs(new[:a]-gaps[:a]))>.015):
        return
    delta = np.zeros(len(feet))
    delta[b:] = np.maximum(.003-new[b:],0.)
    if np.max(abs(np.diff(delta)))>.14:
        return
    return start,end,drop,delta


def _surface(bounds,sweep,start,end,drop):
    """Subdivide a single generated ground box, preserving the wall and perimeter."""
    lo,hi = bounds
    x0,x1 = sorted((start,end))
    near,far = sweep
    if not (lo[0]+1.<x0<x1<hi[0]-1. and lo[1]+1.<near<far<hi[1]-1.):
        return
    xs = [lo[0],lo[0]+.5,x0,x1,hi[0]-.5,hi[0]]
    ys = [lo[1],near-1.,near,far,far+1.,hi[1]]
    nx,ny = len(xs),len(ys)
    points,faces = [],[]
    for z in (hi[2],lo[2]):
        for j,y in enumerate(ys):
            for i,x in enumerate(xs):
                offset = 0.
                if 0<i<nx-1 and j in (2,3):
                    offset = drop*np.clip((x-start)/(end-start),0.,1.)
                points.append((x,y,z-offset))
    layer = nx*ny
    for j in range(ny-1):
        for i in range(nx-1):
            k = j*nx+i
            cell = [k,k+1,k+nx+1,k+nx]
            faces.extend((cell,[p+layer for p in reversed(cell)]))
    border = [*range(nx),*range(2*nx-1,layer,nx),*range(layer-2,layer-nx-1,-1),*range(layer-2*nx,0,-nx)]
    for a,b in zip(border,border[1:]+border[:1]):
        faces.append([a,a+layer,b+layer,b])
    return np.array(points),faces


def _touchdown(scene,rig,frames,points,plan,ground,meshes,floor,repeated):
    """After a paired landing, settle a second foot corroborated by both ankle tracks."""
    import bpy
    start = plan['landing']
    end = min(len(frames)-1,start+2*plan['window'])
    ankles = points[:,15:17]
    good = np.flatnonzero((ankles[:,:,2]>.48).all(1))
    if len(good)<2:
        return {}
    near = np.interp(np.arange(len(points)),good,np.abs(ankles[good,0,1]-ankles[good,1,1]))
    legs = [[rig.pose.bones[name] for name in chain] for chain in ground.LEGS]
    poses = []
    adjusted = {}
    release = None
    fraction = 0.
    for i in range(start-1,end+1):
        scene.frame_set(frames[i])
        soles,_,shell = ground._world_skin(bpy.context,meshes,floor,keep_shell=True)
        gap = soles[:,2]-floor.at(soles)
        targets = [(bone,bone.rotation_quaternion.copy()) for chain in legs for bone in chain]
        poses.append((frames[i],None,targets))
        if i<start:
            continue
        if (near[i]>.11*plan['span'] or gap.max()>.15 or i==end
                or np.min(abs(good-i))>max(1,.15*plan['window'])):
            break
        if release is None and gap.min()>.015:
            release = i
        if release is not None:
            if min(ankles[[release,i],:,2].ravel())<=.48:
                return {}
            # Return both feet together, following the measured lift.
            amount = (ankles[release,:,1]-ankles[i,:,1]).mean()
            if i==release or i not in repeated:
                fraction = max(fraction,float(np.clip(.18+amount/(.16*plan['span']),.15,1.)))
            if fraction>=1. or i-release>.5*plan['window']:
                break
        for j in range(2):
            target = .004+fraction*(gap[j]-.004)
            if gap[j]-target<.008:
                continue
            xyz = np.array([rig.matrix_world@bone.head for bone in legs[j]])
            goal = xyz[2]-[0.,0.,gap[j]-target]
            shape = ground.solve_chain(*xyz,goal,xyz[1],goal[2])
            for _ in range(4):
                if shape is None:
                    return {}
                error = ground._shoe_gap(shape,xyz,shell[j],floor)-target
                if abs(error)<.001:
                    break
                goal[2] -= error
                shape = ground.solve_chain(*xyz,goal,xyz[1],goal[2])
            if shape is None or abs(ground._shoe_gap(shape,xyz,shell[j],floor)-target)>.004:
                return {}
            knee,ankle = shape
            turns = (ground.align(xyz[1]-xyz[0],knee-xyz[0]),ground.align(xyz[2]-xyz[1],ankle-knee))
            if any(np.trace(turn)<2.85 for turn in turns):
                return {}
            targets[3*j:3*j+3] = zip(legs[j],ground._local_quaternions(rig,legs[j],turns))
            adjusted[i] = max(adjusted.get(i,.012),target+.005,gap.min())
    if adjusted:
        ground._insert(rig,poses,write_root=False)
    return adjusted


def _split_step(chains,skins,gaps,floor,ground,amount):
    """Separate near/far ankles while keeping both link lengths and the existing support."""
    if not np.isfinite(chains).all() or not 0.<amount<=.032:
        return
    sides = chains[1]-chains[0]
    direction = np.sign(sides[0,1])
    if (abs(sides[0,1])<.10 or np.max(abs(sides[:2,0]))>.08
            or np.min(direction*sides[:,1])<.055 or
            not np.isfinite(gaps).all() or gaps.min()<0. or gaps.max()>.015):
        return
    result = []
    for j,chain in enumerate(chains):
        goal = chain[2]+[0.,direction*amount*(2*j-1),0.]
        for _ in range(6):
            solution = ground.solve_chain(*chain,goal,chain[1],goal[2])
            if solution is None or np.linalg.norm(solution[1]-goal)>.0001:
                return
            knee,ankle = solution
            leg = ground.align(chain[2]-chain[1],ankle-knee)
            points = (skins[j]-chain[2])@leg.T+ankle
            gap = points[:,2]-floor.at(points)
            if not np.isfinite(gap).all():
                return
            error = gap.min()-gaps[j]
            if abs(error)<.00001:
                break
            goal[2] -= error
        else:
            return
        upper = ground.align(chain[1]-chain[0],knee-chain[0])
        if (min(np.trace(upper),np.trace(leg))<2.98 or abs(ankle[2]-chain[2,2])>.01
                or np.dot(np.cross(chain[1]-chain[0],chain[2]-chain[1]),
                          np.cross(knee-chain[0],ankle-knee))<=0.):
            return
        result.append((points,(upper,leg)))
    return result


def _split_profile(offsets,repeated,fps):
    """Keep the excursion continuous around paired ground contact, including held exposures."""
    result = np.array(offsets,dtype=float)
    if not np.isfinite(result).all() or np.any(result<0.) or result.max(initial=0.)>.032:
        return
    active = np.flatnonzero(result)
    for group in np.split(active,np.flatnonzero(np.diff(active)>1)+1):
        if len(group)<2:
            result[group] = 0.
            continue
        # Fade larger corrections within the contact interval. Equal source
        # exposures receive the same separation, never an extra step.
        falloff = np.exp(-1./(.07*fps))
        for order in (group,group[::-1]):
            for a,b in zip(order,order[1:]):
                ratio = 1. if max(a,b) in repeated else falloff
                result[b] = max(result[b],result[a]*ratio)
    if any(0<i<len(result) and result[i]!=result[i-1] for i in repeated):
        return
    if np.max(abs(np.diff(result)),initial=0.)*fps>.43:
        return
    return result


def _separate(scene,cam,rig,frames,plan,ground,meshes,floor,shot,data,image_error):
    """Guard the paired squat. Use only measured overlap of closed, rigid lower legs."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from bpy_extras.object_utils import world_to_camera_view
    from .previs_finish_collision import _closed_parts
    from .agent_restore_animation import _ContactExposure
    from .previs_contact_shells import _tree,deepest
    legs = [[rig.pose.bones[name] for name in chain] for chain in ground.LEGS]
    mesh,probes = meshes[0]
    # Limit this pass to the unmodified reference shell. Separate feet,
    # skinned ankles and other rigs need a different rotation model.
    if any(foot for _,foot in probes) or mesh.data.shape_keys:
        return
    cache = {}
    def sample():
        exposure = _ContactExposure(bpy.context)
        surface = exposure.evaluated_surface(mesh)
        if surface is None:
            return
        parts = _closed_parts(mesh,surface,exposure.graph,cache)
        by_name = {part['part']:part for part in parts}
        pair = [by_name.get(name) for name in ('left_shin','right_shin')]
        if (len(by_name)!=len(parts) or any(not p or not p['closed'] or len(p['vertices'])!=len(indices)
                for p,(indices,_) in zip(pair,probes))):
            return
        return pair,parts

    def touches(parts):
        relevant = set()
        for i,p in enumerate(parts):
            for q in parts[i+1:]:
                if (any(x['part'].endswith(('_thigh','_shin')) for x in (p,q))
                        and _tree(p).overlap(_tree(q))):
                    relevant.add(tuple(sorted((p['part'],q['part']))))
        return relevant

    def overlaps(pair):
        left,right = map(_tree,pair)
        return bool(left.overlap(right))

    def project(points):
        uv = [world_to_camera_view(scene,cam,Vector(p)) for p in points]
        return np.asarray([[q.x*data['width'],(1-q.y)*data['height']] for q in uv])

    n,a,b = plan['window'],plan['takeoff'],plan['landing']
    inputs = {}
    shifts = np.zeros(len(frames))
    for i in (*range(max(1,a-n),a),*range(b,min(b+n,len(frames)-1))):
        scene.frame_set(frames[i])
        state = sample()
        if not state:
            return
        pair,parts = state
        if not overlaps(pair):
            continue
        chains = np.array([[rig.matrix_world@bone.head for bone in chain] for chain in legs])
        skins = [part['vertices'] for part in pair]
        gaps = np.asarray([(skin[:,2]-floor.at(skin)).min() for skin in skins])

        def clears(amount):
            solved = _split_step(chains,skins,gaps,floor,ground,amount)
            if not solved:
                return False
            trees = [BVHTree.FromPolygons(points.tolist(),part['topology'])
                     for (points,_),part in zip(solved,pair)]
            return not trees[0].overlap(trees[1])

        # Bound each ankle correction, refining the first clear step to a millimetre.
        lo,hi = 0.,.030
        if not clears(hi):
            continue
        for _ in range(5):
            mid = (lo+hi)*.5
            if clears(mid):
                hi = mid
            else:
                lo = mid
        shifts[i] = hi+.0015
        inputs[i] = dict(chains=chains,skins=skins,gaps=gaps,screen=project(np.vstack(skins)),
                         contacts=touches(parts),error=image_error(i))
    shifts = _split_profile(shifts,shot.get('repeated_exposures',()),data['fps'])
    if shifts is None or not shifts.any():
        return
    keys = []
    changed = np.flatnonzero(shifts)
    for i in sorted(set(np.concatenate((changed-1,changed,changed+1)))):
        scene.frame_set(frames[i])
        if not shifts[i]:
            targets = [(bone,bone.rotation_quaternion.copy()) for chain in legs for bone in chain]
        else:
            row = inputs[i]
            solution = _split_step(row['chains'],row['skins'],row['gaps'],floor,ground,shifts[i])
            if not solution:
                return
            targets = []
            for chain,(_,turns) in zip(legs,solution):
                targets.extend(zip(chain,ground._local_quaternions(rig,chain,turns)))
        keys.append((frames[i],None,targets))
    ground._insert(rig,keys,write_root=False)
    error_change = 0.
    for i in changed:
        scene.frame_set(frames[i])
        row = inputs[i]
        error_change += image_error(i)-row['error']
        state = sample()
        if not state:
            return
        pair,parts = state
        if overlaps(pair) or deepest(*pair)>0. or touches(parts)-row['contacts']:
            return
        skins = [part['vertices'] for part in pair]
        gaps = np.asarray([(skin[:,2]-floor.at(skin)).min() for skin in skins])
        shift = project(np.vstack(skins))-row['screen']
        if (not np.isfinite(gaps).all() or gaps.min()<0.
                or max(abs(gaps-row['gaps']))>.0005
                or np.linalg.norm(shift,axis=1).max()>.004*data['height']):
            return
    if error_change<=0.:
        return len(changed)


def apply(scene,data,shot,cam,rig,plan):
    import bpy
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view
    from . import previs_finish_ground as ground
    from .compat import action_curves
    from .previs_prop_scene import _locked
    if (len(data.get('shots',()))!=1 or len(shot['actors'])!=1 or rig.parent or rig.constraints
            or not rig.animation_data or not rig.animation_data.action
            or any(shot.get(k) for k in ('held_props','foot_contact_mode','fixed_support','stack_contact'))):
        return
    frames = list(range(shot['first']+1,shot['end']+1))
    scene.frame_set(frames[0])
    obj = ground._ground_object(scene,shot['id'])
    if (not obj or _locked(obj) or obj.modifiers or obj.constraints or obj.parent or obj.data.users!=1
            or len(obj.data.vertices)!=8 or len(obj.data.polygons)!=6 or obj.data.shape_keys
            or obj.get('octap_blockout_kind')!='BOX' or not obj.get('octap_blockout_owner')
            or obj.get('octap_blockout_owner')!=obj.data.get('octap_blockout_owner')
            or not np.allclose(np.array(obj.matrix_world)[:3,:3],np.eye(3),atol=1.e-5)):
        return
    box = np.array([obj.matrix_world@v.co for v in obj.data.vertices])
    if any(len(np.unique(axis))!=2 for axis in box.T):
        return
    bounds = box.min(0),box.max(0)
    level = bounds[1][2]
    meshes = list(ground._mesh_samples(rig))
    if len(meshes)!=1:
        return
    from .previs_source_joints import observations
    from .previs_finish_collision import scan
    actor = shot['actors'][0]
    measured = observations(shot,actor,(data['width'],data['height']),data['fps'])
    checked = _crossing(measured,(data['width'],data['height']),data['fps'])
    if not checked or any(checked[key]!=plan.get(key) for key in ('takeoff','landing','direction','window')):
        return
    joints = [rig.pose.bones[s+'_'+name] for name in ('upper_arm','forearm','hand','thigh','shin','foot')
              for s in ground.SIDES]
    def image_error(i):
        if i<plan['takeoff']-2*plan['window']:
            return 0.
        error = 0.
        for bone,(x,y,confidence) in zip(joints,measured[i,5:17]):
            if confidence>.56:
                uv = world_to_camera_view(scene,cam,rig.matrix_world@bone.head)
                error += np.hypot(uv.x*data['width']-x,(1.-uv.y)*data['height']-y)
        return error
    original = ground.Floor(level)
    feet,soles,gaps,offsets,hips = [],[],[],[],[]
    previous_error = 0.
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        points,bottom,shell = ground._world_skin(bpy.context,meshes,original,keep_shell=True)
        if rig.hide_render or not np.isfinite(points).all() or abs(points[:,2].min()-level-bottom)>.025:
            return
        soles.append(points)
        feet.append(np.vstack([np.vstack(pair) for pair in shell]))
        gaps.append(points[:,2].min()-level)
        offsets.append(rig.delta_location.z)
        hips.append((rig.matrix_world@rig.pose.bones['hips'].head).z)
        previous_error += image_error(i)
    feet = np.asarray(feet)
    fitted = _landing(plan,np.asarray(soles),np.asarray(gaps),feet,level)
    if not fitted:
        return
    start,end,drop,delta = fitted
    # Keep a rising pelvis from reversing on release. Any second flight
    # exposed by the lower surface needs independent upward ankle travel.
    b,n = plan['landing'],plan['window']
    level_y = np.median(measured[-n:,15:17,1])
    airborne = ((measured[:,15:17,2]>.5).all(1)
                & (measured[:,15:17,1].max(1)<level_y-.10*plan['span']))
    for i in range(b+1,len(delta)):
        if hips[i]>=hips[i-1] and delta[i]<delta[i-1]:
            delta[i] = max(delta[i],delta[i-1]-.95*(hips[i]-hips[i-1]))
    near,far = feet[:,:,1].min()-.20,feet[:,:,1].max()+.20
    if (np.min(feet[:,:,0])<bounds[0][0]+.5 or np.max(feet[:,:,0])>bounds[1][0]-.5):
        return
    surface = _surface(bounds,(near,far),start,end,drop)
    if surface is None:
        return
    # Never remove support under another set object.
    for ob in scene.objects:
        if ob.type!='MESH' or ob in (obj,meshes[0][0]):
            continue
        corners = np.array([ob.matrix_world@v for v in map(Vector,ob.bound_box)])
        if (corners[:,2].min()<level+.1 and corners[:,1].max()>near-1. and corners[:,1].min()<far+1.
                and ((corners[:,0]-start)*plan['direction']).max()>0.):
            return
    cast = [(cam,rig,shot,actor)]
    def self_contacts():
        result = scan(bpy.context,cast,data)[str(shot['id'])]
        if not result.get('unmeasured'):
            return {c['frame'] for c in result['contacts']}
    before = self_contacts()
    if before is None:
        return
    old = obj.data
    candidate = old.copy()
    committed = False
    try:
        candidate.clear_geometry()
        candidate.from_pydata((surface[0]-np.array(obj.location)).tolist(),[],surface[1])
        candidate.update()
        obj.data = candidate
        scene.frame_set(frames[0])
        floor = ground._floor(scene,shot['id'],{})
        if not floor.surface:
            return
        observed = _extension(measured,plan)
        with ground._GroundActionTrials(scene,rig,rig.pose.bones) as trial:
            action = trial.copy(trial.original)
            trial.bind(action)
            extended = observed and _push_off(scene,rig,frames,observed,ground)
            pitched = _hinge(scene,cam,rig,frames,shot,data,plan,ground,offsets,measured)
            first = plan['landing']-1
            for i in range(first,len(frames)):
                rig.delta_location.z = offsets[i]+delta[i]
                rig.keyframe_insert('delta_location',index=2,frame=frames[i],group='地面接触')
            for curve in action_curves(action,rig.animation_data.action_slot):
                if curve.data_path=='delta_location' and curve.array_index==2:
                    for key in curve.keyframe_points:
                        if key.co.x>=frames[first]:
                            key.interpolation = 'LINEAR'
            adjusted = _touchdown(scene,rig,frames,measured,plan,ground,meshes,floor,shot.get('repeated_exposures',()))
            if not adjusted:
                return
            distances = []
            error = 0.
            for i,frame in enumerate(frames):
                scene.frame_set(frame)
                error += image_error(i)
                points,bottom,shell = ground._world_skin(bpy.context,meshes,floor,keep_shell=True)
                transformed = np.vstack([np.vstack(pair) for pair in shell])
                untouched = i not in adjusted and not (extended and i in observed)
                if (not np.isfinite(bottom) or bottom<-.002
                        or untouched and not np.allclose(transformed,feet[i]+[0.,0.,delta[i]],atol=.001)):
                    return
                if i in adjusted and np.max(points[:,2]-floor.at(points))>adjusted[i]+.008:
                    return
                if i>=b and bottom>.055 and not airborne[max(b,i-n//3):i+n//3+1].any():
                    return
                distances.append(float(bottom))
            if not error<previous_error or max(distances[plan['takeoff']:plan['landing']])<.10:
                return
            after = self_contacts()
            if after is None or after-before:
                return
            # Discard only the optional leg separation if it compromises support or the camera fit.
            split = trial.copy(action)
            trial.bind(split)
            separated = _separate(scene,cam,rig,frames,plan,ground,meshes,floor,shot,data,image_error)
            if separated and self_contacts()==after:
                action = split
            else:
                separated = 0
                trial.bind(action)
            trial.commit(action)
        committed = True
        return dict(shot=str(shot['id']),actor=plan['actor'],kind=plan['kind'],drop_m=float(drop),
                    maximum_lift_m=float(delta.max()),minimum_gap_m=min(distances),
                    extended=len(observed) if extended else 0,pitched=pitched,separated=separated)
    finally:
        if not committed:
            obj.data = old
        discard = old if committed else candidate
        if not discard.users:
            bpy.data.meshes.remove(discard)
