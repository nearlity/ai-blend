"""Close portrait: restore depth only when measured reaching hands converge."""
import numpy as np


def _smooth(x):
    return np.apply_along_axis(lambda v:np.convolve(np.pad(v,1,mode='edge'),[.24,.52,.24],'valid'),0,x)


def _evidence(people,h,fps):
    # A foreground head loses its shoulder and both arms on crossing.
    # Only transfer the ambiguous second wrist when this happens in a
    # short upper-body shot with a measured, laterally closing wrist pair.
    if len(people)!=2:
        return
    n = len(people[0])
    if n<6 or n>1.4*fps:
        return
    rows = []
    t = np.arange(n)
    for k,p in enumerate(people):
        if p.shape!=(n,17,3) or (p[:,[11,12,15,16],2]>.45).any() or (p[:,13:15,2]>.45).mean()>.15:
            return
        ear = p[:,3:5]
        size = np.linalg.norm(ear[:,0,:2]-ear[:,1,:2],axis=1)
        valid = (ear[:,:,2].min(1)>.38)&(size>.16*h)&(size<.53*h)
        if valid.mean()<.45:
            return
        width = np.median(size[valid])
        offset = np.median((ear[valid,1,:2]-ear[valid,0,:2])*.5,axis=0)
        centers = np.full((n,2),np.nan)
        for j in (0,1):
            reliable = ear[:,j,2]>.46
            centers[reliable] = ear[reliable,j,:2]+(-1)**j*offset
        centers[valid] = ear[valid,:,:2].mean(1)
        keep = np.isfinite(centers).all(1)
        path = _smooth(np.column_stack([np.interp(t,t[keep],v[keep]) for v in centers.T]))
        rows.append((k,p,width,path))
    (a,far,unit,back),(b,near,front_width,front) = sorted(rows,key=lambda x:x[2])
    sign = np.sign(np.median(front[:,0]-back[:,0]))
    if (not 1.14<front_width/unit<1.85 or np.mean(front[:,1]>.67*h)<.72
            or np.mean(back[:,1]<.52*h)<.72 or np.median(front[:,1]-back[:,1])<.24*h
            or np.median(abs(front[:,0]-back[:,0]))<1.1*unit
            or np.mean(near[:,5:7,2].max(1)>.45)>.18
            or np.mean(far[:,5:7,2].max(1)>.55)<.72):
        return
    side = int(sign>0)
    lead = far[:,9+side]
    other = far[:,10-side]
    live = lead[:,2]>.55
    joint = live&(other[:,2]>.46)&(np.linalg.norm(other[:,:2]-lead[:,:2],axis=1)<.9*unit)
    if live.sum()<4 or joint.sum()<2:
        return
    finish = int(np.flatnonzero(joint)[-1])
    start = int(np.flatnonzero(live)[0])
    if (finish<=start or (lead[finish,0]-lead[start,0])*sign<.65*unit
            or not .05*h < lead[finish,1]-back[finish,1] < .48*h):
        return
    # Continue the blocked wrist relative to the actor's observed head,
    # without following a partner that is no longer visible.
    rel = lead[:,:2]-back
    main = _smooth(np.column_stack([np.interp(t,t[live],v[live]) for v in rel.T])+back)
    high = abs(main[finish,1]-main[start,1])
    if high<.22*unit:
        return
    target = main.copy()
    target[:finish+1] = np.column_stack([
        np.interp(t[:finish+1],np.r_[0,t[joint]],np.r_[anchor,v[joint]])
        for v,anchor in zip(other[:,:2].T,[front[0,0]-sign*front_width*.5,1.08*h])])
    target[finish+1:] += other[finish,:2]-main[finish]
    shift = np.minimum(1.,t/max(1,finish))[:,None]
    target += .84*shift*(main-target)
    return a,b,side,main,_smooth(target),back,front,unit/front_width,finish


def _bind_arm(body,side,start,bend,goal,prior,result):
    from .previs_acro_support import _unit,_axes
    a,b = side+'upper_arm',side+'forearm'
    r = body.rest
    upper,lower = r[b]-r[a],body.ends[b]-r[b]
    u,v = np.linalg.norm(upper),np.linalg.norm(lower)
    d = _unit(goal-start)
    length = np.clip(np.linalg.norm(goal-start),abs(u-v)+.001,u+v-.001)
    along = (u*u-v*v+length*length)/(2.*length)
    outward = bend-start
    if a in prior:
        outward += .32*(prior[a]@upper)
    pole = _unit(outward-d*(d@outward))
    joint = start+d*along+pole*np.sqrt(max(0.,u*u-along*along))
    reference = np.array([0.,1.,0.])
    for name,rest,actual in ((a,upper,joint-start),(b,lower,start+d*length-joint)):
        basis = _axes(rest,reference)
        axis = prior[name]@basis[:,1] if name in prior else reference
        result[name] = _axes(actual,axis)@basis.T


def _plan(scene,frames,cam,size,cast,bodies,evidence,fps):
    import bpy
    a,b,side,main,target,back,front,ratio,finish = evidence
    sign = 2*side-1
    poses = [[],[]]
    graph = bpy.context.evaluated_depsgraph_get()
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        if scene.camera!=cam or cam.data.type!='PERSP' or abs(cam.matrix_world[2][2])>.25:
            return
        proj = np.array(cam.calc_matrix_camera(graph,x=size[0],y=size[1])@cam.matrix_world.inverted())
        right,up,lens = np.asarray(cam.matrix_world)[:3,:3].T
        def point(xy,depth):
            coord = np.array(xy)/size*[2.,-2.]+[-1.,1.]
            return np.linalg.solve(proj[[0,1,3],:3],depth*np.r_[coord,1.]-proj[[0,1,3],3])
        def center(rig,body):
            matrix = np.array(rig.matrix_world@rig.pose.bones['head'].matrix@rig.data.bones['head'].matrix_local.inverted())
            return matrix[:3,:3]@body.skin['head'].mean(0)+matrix[:3,3]
        ca,cb = [center(cast[k][1],bodies[k]) for k in (a,b)]
        depth = float(lens@(np.array(cam.matrix_world.translation)-ca))
        if depth<.94 or depth>2.2:
            return
        close = depth*np.clip(ratio,.71,.82)
        if i==0 and lens@(cb-ca)>.10:
            return
        # Keep the original camera, shot scale and root articulation.
        # Infer foreground depth from both ear spans instead of box height.
        delta = [None,None]
        delta[a] = (point(back[i],depth)-ca)*.66
        delta[b] = point(front[i],close)-cb
        focus = depth-.24
        raised = point(main[i],focus)
        receive = point(target[i],focus-.057-.30*max(0.,1.-i/max(1,finish)))
        for k in (a,b):
            body = bodies[k]
            rig = cast[k][1]
            if rig.hide_render or not np.allclose(np.array(rig.matrix_world)[:3,:3],np.eye(3),atol=.001):
                return
            hip = np.array(rig.matrix_world@rig.pose.bones['hips'].head)+delta[k]
            rot = {}
            prior = poses[k][-1][1] if poses[k] else {}
            for j,prefix in enumerate(('left_','right_')):
                start = np.array(rig.matrix_world@rig.pose.bones[prefix+'upper_arm'].head)+delta[k]
                elbow = np.array(rig.matrix_world@rig.pose.bones[prefix+'forearm'].head)+delta[k]
                if k==a and side==j:
                    goal = raised
                    bend = elbow+.56*lens-.29*up-.155*sign*right
                elif k==b and side!=j:
                    goal = receive
                    bend = start+.05*up+.31*lens+.065*sign*right
                else:
                    out = (1. if k==a else -1.)*(1-2*j)*right
                    goal = start+.08*out-.58*up+(-.17 if k==a else -.26)*lens
                    bend = start+.19*out-.23*up-.19*lens
                _bind_arm(body,prefix,start,bend,goal,prior,rot)
            poses[k].append((hip,rot))
    # Ease the measured reach into its stop. A cropped arm has no reliable
    # elbow through the transition, so keep its first and last measured
    # orientations and use the neighbouring stable sample as a tangent.
    from mathutils import Matrix
    for k,j in ((a,side),(b,1-side)):
        settle = finish+(.10 if k==a else .08)*fps
        stop = min(len(frames)-1,int(np.ceil(settle)))
        span = min(float(stop),settle)
        for part in ('upper_arm','forearm'):
            name = ('left_','right_')[j]+part
            first = Matrix(poses[k][0][1][name].tolist()).to_quaternion()
            last = Matrix(poses[k][stop][1][name].tolist()).to_quaternion()
            last.make_compatible(first)
            for i in range(1,stop):
                t = 1.-max(0.,1.-i/span)**2
                poses[k][i][1][name] = np.array(first.slerp(last,t).to_matrix())
    return poses


def _clear(context,frames,geometries,evidence):
    import bpy
    from mathutils.bvhtree import BVHTree
    graph = bpy.context.evaluated_depsgraph_get()
    a,b,side,_,_,_,_,_,finish = evidence
    lead = ('left_','right_')[side]+'forearm'
    reply = ('right_','left_')[side]+'forearm'
    groups = []
    for k,(_,mesh) in enumerate(geometries):
        name = lead if k==a else reply
        index = mesh.vertex_groups[name].index
        vertices = [v for v in mesh.data.vertices if any(g.group==index and g.weight>.9 for g in v.groups)]
        cap = [v.index for v in sorted(vertices,key=lambda v:v.co.z)[:4]]
        if len(cap)!=4:
            return False
        groups.append((mesh,[p.vertices[:] for p in mesh.data.polygons],cap))
    gaps = []
    for i,frame in enumerate(frames):
        context.scene.frame_set(frame)
        shapes = []
        for mesh,faces,cap in groups:
            if mesh.hide_render:
                return False
            obj = mesh.evaluated_get(graph)
            if len(obj.data.vertices)!=len(mesh.data.vertices):
                return False
            v = [obj.matrix_world@p.co for p in obj.data.vertices]
            shapes.append((BVHTree.FromPolygons(v,faces),[v[j] for j in cap]))
        if shapes[a][0].overlap(shapes[b][0]):
            return False
        if i>=finish:
            gaps.append(min((x-y).length for x in shapes[a][1] for y in shapes[b][1]))
    return len(gaps)>=2 and np.median(gaps)<.065


def install(context,data,retake=None):
    from contextlib import ExitStack
    from . import previs_acro_support as ac,previs_finish_collision as collision
    from .previs_finish_ground import _GroundActionTrials
    from .previs_prop_scene import _locked
    from .previs_source_joints import observations
    from .previs_acceptance import current_cast
    scene = context.scene
    initial = scene.frame_current
    changed = []
    size = data['width'],data['height']
    fps = data['fps']
    try:
        casts = current_cast(scene,data)
        for shot in data['shots']:
            if (len(shot.get('actors',()))!=2 or shot.get('vehicle_view') or shot.get('contact_groups')
                    or shot.get('held_props') or shot.get('continuity_fragments') or shot.get('partial_report')
                    or (retake and str(shot['id'])!=str(retake)) or shot['end']-shot['first']>1.4*fps):
                continue
            cast = [row for row in casts if row[2] is shot]
            if len(cast)!=2 or any(_locked(r) or r.parent or r.constraints or not r.animation_data
                                   or not r.animation_data.action or r.get('octap_block_preset')!='REFERENCE'
                                   or r.get('octap_custom_character') for _,r,_,_ in cast):
                continue
            evidence = _evidence([observations(shot,row[3],size,fps) for row in cast],size[1],fps)
            if not evidence:
                continue
            key = str(shot['id'])
            report = collision.scan(context,cast,dict(data,shots=[shot])).get(key,{})
            if not any(row.get('kind')=='pair' for row in report.get('contacts',())):
                continue
            geometries = [ac._geometry(row[1]) for row in cast]
            if not all(geometries):
                continue
            frames = list(range(shot['first']+1,shot['end']+1))
            poses = _plan(scene,frames,cast[0][0],size,cast,[g[0] for g in geometries],evidence,fps)
            if not poses:
                continue
            with ExitStack() as stack:
                trials = []
                for row,keys in zip(cast,poses):
                    rig = row[1]
                    trial = stack.enter_context(_GroundActionTrials(scene,rig,list(rig.pose.bones)))
                    action = trial.copy(trial.original)
                    trial.bind(action)
                    if not ac._bind(scene,rig,keys,frames,group='近景格挡'):
                        break
                    trials.append((trial,action))
                if len(trials)!=2:
                    continue
                if not _clear(context,frames,geometries,evidence):
                    continue
                after = collision.scan(context,cast,dict(data,shots=[shot])).get(key)
                if not after or after.get('contacts') or after.get('unmeasured'):
                    continue
                for trial,action in trials:
                    trial.commit(action)
                changed.append(str(shot['id']))
    finally:
        scene.frame_set(initial)
    return changed
