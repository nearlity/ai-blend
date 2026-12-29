"""Close portraits: recover a measured outward elbow arc around a fitted block end."""
import numpy as np


def _sweep(points,side,height,fps):
    if points is None or not np.isfinite(points).all():
        return
    if len(points)<.70*fps or np.mean(np.max(points[:,13:17,2],axis=1)>.55)>.11:
        return
    joint = points[:,[5+side,7+side,9+side]]
    shoulder,elbow,tip = joint.transpose(1,0,2)
    seen = ((joint[:,:,2].min(1)>.63)&(joint[:,:,1].min(1)>.018*height)
            &(joint[:,:,1].max(1)<.93*height))
    # Require an actual lateral bend, not a flexion inferred from a short lever.
    out = (elbow[:,0]-shoulder[:,0])*(1-2*side)
    back = (elbow[:,0]-tip[:,0])*(1-2*side)
    anchor = seen&(out>.115*height)&(back>.095*height)&(elbow[:,1]-shoulder[:,1]<.25*height)
    hit = np.flatnonzero(anchor)
    if not len(hit):
        return
    runs = np.split(hit,np.where(np.diff(hit)>.13*fps)[0]+1)
    runs = [r for r in runs if len(r)>.31*fps and np.ptp(elbow[r,1])>.11*height]
    if not runs:
        return
    run = max(runs,key=len)
    start = max(0,int(run[0]) - round(.19*fps))
    stop = min(len(points),int(run[-1]) + round(.19*fps)+1)
    return np.arange(start,stop),run,seen


def _projection(points,P,size):
    q = np.einsum("tij,tnj->tni",P[:,:,:3],points)+P[:,None,:,3]
    return (q[:,:,:2]/np.maximum(.01,q[:,:,3:])*[1,-1]+1.)*np.array(size)*.5


def _orbit(points,P,size,measurement,seen,run,fps):
    """The elbow pivots around shoulder to wrist. No arm length change."""
    shoulder,elbow,tip = points.transpose(1,0,2)
    base = _projection(points,P,size)
    h = size[1]
    dist = np.linalg.norm(base-measurement[:,:,:2],axis=2)
    if not np.isfinite(base).all():
        return
    if (np.median(dist[run,2])>.095*h or np.median(dist[run,0])>.25*h
            or np.median(dist[run,1])<.13*h):
        return
    axis = tip-shoulder
    length = np.linalg.norm(axis,axis=1,keepdims=True)
    if np.min(length)<.07:
        return
    axis /= length
    pivot = shoulder+np.sum((elbow-shoulder)*axis,axis=1,keepdims=True)*axis
    u = elbow-pivot
    v = np.cross(axis,u)
    samples = np.linspace(-2.,2.,101)
    cloud = pivot[:,None]+u[:,None]*np.cos(samples[:,None])+v[:,None]*np.sin(samples[:,None])
    gap = np.linalg.norm(_projection(cloud,P,size)-measurement[:,None,1,:2],axis=2)/h
    weight = seen & (dist[:,2]<.16*h)
    score = gap**2*weight[:,None]+.0018*samples**2
    score[[0,-1]] += samples**2*1.e3
    # Keep the swivel continuous while the shoulder moves around the subject.
    drift = (fps/30.)**2*.063*(samples[:,None]-samples[None])**2
    links = []
    for i in range(1,len(score)):
        cost = score[i-1,:,None]+drift
        links.append(cost.argmin(0))
        score[i] += cost.min(0)
    path = [score[-1].argmin()]
    for arg in reversed(links):
        path.append(arg[path[-1]])
    theta = samples[path[::-1]]
    theta = np.convolve(theta,[.12,.23,.30,.23,.12],'same')
    theta[0] = theta[-1] = 0.
    if np.max(abs(np.diff(theta)))*fps>11.:
        return
    K = np.cross(np.eye(3),axis[:,None])
    angle = theta[:,None,None]
    turn = np.eye(3)+np.sin(angle)*K+(1.-np.cos(angle))*(K@K)
    return turn

def _barrier(scene,mesh,side,graph):
    """Do not swing an elbow into the head, other arm or another visible actor."""
    from mathutils.bvhtree import BVHTree
    arm,fore = [('left_','right_')[side]+k for k in ('upper_arm','forearm')]
    owner = np.array([mesh.vertex_groups[max(p.groups,key=lambda g:g.weight).group].name
                      for p in mesh.data.vertices])
    mesh.data.calc_loop_triangles()
    tris = np.array([t.vertices[:] for t in mesh.data.loop_triangles])
    moving = np.isin(owner[tris[:,0]],[arm,fore])
    opposed = ~moving & ~np.isin(owner[tris[:,0]],['hips','chest','upper_chest'])
    def tree(vertices,faces):
        ix,tr = np.unique(faces,return_inverse=True)
        return BVHTree.FromPolygons(vertices[ix].tolist(),tr.reshape(-1,3).tolist(),all_triangles=True)
    def check(points):
        segment = points[np.unique(tris[moving])]
        low,high = segment.min(0),segment.max(0)
        limb = tree(points,tris[moving])
        if limb.overlap(tree(points,tris[opposed])):
            return False
        for peer in scene.objects:
            if (peer==mesh or peer.type!='MESH' or peer.hide_render or
                    not peer.parent or not peer.parent.get('octap_previs_actor')):
                continue
            obj = peer.evaluated_get(graph)
            v = np.empty((len(obj.data.vertices),3),dtype='f')
            obj.data.vertices.foreach_get('co',v.ravel())
            mat = np.array(obj.matrix_world)
            v = v@mat[:3,:3].T+mat[:3,3]
            if not len(v) or np.any(v.max(0)<low) or np.any(v.min(0)>high):
                continue
            obj.data.calc_loop_triangles()
            other = np.array([t.vertices[:]for t in obj.data.loop_triangles])
            if len(other) and limb.overlap(tree(v,other)):
                return False
        return True
    return check

def _fit(scene,cam,rig,shot,data,J,side,observed):
    import bpy
    from . import previs_acro_support as ac
    from .previs_observed_arms import _surface,_arm_overlap_test
    from .previs_finish_ground import _GroundActionTrials
    geo = ac._geometry(rig)
    if not geo:
        return
    body,mesh = geo
    times,run,seen = observed
    run = run-times[0]
    frames = shot['first']+1+times
    arm,fore = [('left_','right_')[side]+k for k in ('upper_arm','forearm')]
    upper,lower = rig.pose.bones[arm],rig.pose.bones[fore]
    if upper.constraints or lower.constraints:
        return
    graph = bpy.context.evaluated_depsgraph_get()
    size = (data['width'],data['height'])
    weight = np.array([max(v.groups,key=lambda g:g.weight).group for v in mesh.data.vertices])
    select = np.flatnonzero(weight==mesh.vertex_groups[fore].index)
    cap = sorted(select,key=lambda i:mesh.data.vertices[int(i)].co.z)[:4]
    surface = _surface(rig)
    if surface is None:
        return
    collides = _arm_overlap_test(surface,side)
    if not collides:
        return
    def observe():
        obj = mesh.evaluated_get(graph)
        w = np.array(obj.matrix_world)
        coords = np.empty((len(weight),3),'f')
        obj.data.vertices.foreach_get('co',coords.ravel())
        points = coords@w[:3,:3].T+w[:3,3]
        return np.array([(rig.matrix_world@upper.head)[:],(rig.matrix_world@lower.head)[:],
                         points[cap].mean(0)]),points
    clear = _barrier(scene,mesh,side,graph)
    tracks,moves,views = [],[],[]
    for frame in frames:
        scene.frame_set(int(frame))
        if rig.hide_render or mesh.hide_render or scene.camera!=cam:
            return
        track,_ = observe()
        tracks.append(track)
        moves.append(np.asarray(rig.matrix_world@upper.matrix@upper.bone.matrix_local.inverted())[:3,:3])
        views.append(np.asarray(cam.calc_matrix_camera(graph,x=size[0],y=size[1])@cam.matrix_world.inverted()))
    tracks,views = np.array(tracks),np.array(views)
    measurement = J[times][:,[5+side,7+side,9+side]]
    turn = _orbit(tracks,views,size,measurement,seen[times],run,data['fps'])
    if turn is None:
        return
    target = [(np.zeros(3),{arm:q})for q in turn@moves]
    with _GroundActionTrials(scene,rig,[upper]) as trials:
        action = trials.copy(trials.original)
        trials.bind(action)
        if not ac._bind(scene,rig,target,frames.tolist(),move_root=False):
            return
        after = []
        for frame in frames:
            scene.frame_set(int(frame))
            track,points = observe()
            if collides(points) or not clear(points):
                return
            after.append(track)
        previous = _projection(tracks,views,size)
        actual = _projection(np.array(after),views,size)
        if (not np.isfinite(actual).all() or
                np.max(np.linalg.norm(previous[:,2]-actual[:,2],axis=1))>.004*size[1]):
            return
        old,new = [np.linalg.norm(p[run,1]-measurement[run,1,:2],axis=1) for p in (previous,actual)]
        if np.median(new)>.72*np.median(old) or np.percentile(new,90)>np.percentile(old,90):
            return
        trials.commit(action)
    return dict(first=int(frames[0]),last=int(frames[-1]),side=arm,before=float(np.median(old)),
                after=float(np.median(new)))


def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    from .previs_source_joints import observations
    previous,sub = scene.frame_current,scene.frame_subframe
    results = []
    try:
        for cam,rig,shot,actor in current_cast(scene,data):
            if (retake is not None and str(retake)!=str(shot['id']) or not rig.get('octap_measured_closeup_arms')
                    or len(actor.get('source_person_ids',()))!=1 or rig.get('octap_previs_actor_segments')
                    or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                    or rig.parent or rig.constraints or not rig.animation_data or not rig.animation_data.action
                    or any(str(p.get('actor'))==str(actor['id']) for p in shot.get('held_props',()))
                    or _locked(rig)):
                continue
            points = observations(shot,actor,(data['width'],data['height']),data['fps'])
            for side in range(2):
                found = _sweep(points,side,data['height'],data['fps'])
                if found is None:
                    continue
                row = _fit(scene,cam,rig,shot,data,points,side,found)
                if row:
                    results.append(dict(row,shot=str(shot['id']),actor=str(actor['id'])))
    finally:
        scene.frame_set(previous,subframe=sub)
    return results
