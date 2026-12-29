"""Keep the original block hands on the measured device corners."""
import numpy as np
def _unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-8)

def _blend(x,r):
    from .previs_floor_motion import _blur
    return _blur(x,r)

def _locate(P,wh,samples,frames,starts,fps):
    uv = np.stack([np.interp(frames,samples[:,0],v) for v in samples[:,1:].T],axis=1)
    uv = _blend(uv,.052*fps)
    along = _unit(P[:,3,:3])
    right = _unit(P[:,0,:3]);up = _unit(P[:,1,:3])
    upright = _unit(up*uv[:,5,None]-right*uv[:,4,None])
    transverse = _unit(np.cross(along,upright))
    R = np.stack((transverse,along,upright),axis=2)
    ray = P[:,3,:3]
    centre = np.stack(starts).mean(0)
    offset = np.abs(np.sum((starts[0]-starts[1])*ray,axis=1))
    depth = _blend(np.sum(centre*ray,axis=1)+P[:,3,3]-.22*offset,.18*fps)
    # A phone-sized rectangle seen from its broad side.
    focal = .5*wh[0]*np.linalg.norm(P[:,0,:3],axis=1)
    size = np.median(uv[:,3]*depth/focal)
    screen = (uv[:,:2]/wh-.5)*[2.,-2.]
    xyz = np.stack([screen[:,0]*depth,screen[:,1]*depth,depth],axis=1)
    rows = P[:,[0,1,3]]
    solved = np.linalg.solve(rows[:,:,:3],(xyz-rows[:,:,3])[:,:,None])[:,:,0]
    return solved,R,np.array([.079,.014,.157])*size/.157

def _goal(start,lengths,center,R,extent,edge,sign,front,shape,ref):
    from .previs_floor_motion import _transport
    x,y,z = R.transpose(2,0,1)
    a,b = lengths
    corner = center+x*(edge*.5*extent[0])+z*(sign*.5*extent[2])
    target = corner.copy()
    pole = sign*z+.88*edge*x+.88*front*y
    axes = np.linalg.eigh(np.cov(shape.T))[1]
    lo,hi = np.full(len(start),-.025),np.full(len(start),.080)
    limit = .5*extent*[1.,1.32,1.]
    # Find the touching plane of the actual sleeve and case. Both arm links
    # keep their rest lengths, including the existing palm overhang.
    for i in range(11):
        axis = _unit(target-start)
        d = np.linalg.norm(target-start,axis=1)
        line = ((a*a-b*b+d*d)/(2*d))[:,None]
        radius = np.sqrt(np.maximum(0.,a*a-line*line))
        lateral = _unit(np.cross(np.cross(axis,pole),axis))
        elbow = start+axis*line+lateral*radius
        if i==10:
            return elbow,target
        normal = _unit(elbow-target)
        swivel = _transport(-normal,y)@_transport(ref,np.array([1.,0.,0.])).T
        fore = swivel@axes
        l = fore.transpose(0,2,1)
        r = R.transpose(0,2,1)
        cross = _unit(np.cross(l[:,:,None],r[:,None])).reshape(len(l),9,3)
        projections = np.concatenate((l,r,cross),axis=1).transpose(0,2,1)
        span = limit@abs(r@projections)
        vertices = (elbow-center)[:,None,:]+shape@swivel.transpose(0,2,1)
        distances = vertices@projections
        separation = (np.maximum(distances.min(1),-distances.max(1))-span).max(1)
        mid = np.sum((target-corner)*normal,axis=1)
        if i>0:
            hi = np.where(separation>.00065,mid,hi)
            lo = np.where(separation>.00065,lo,mid)
        target = corner+normal*((lo+hi)*.5)[:,None]

def _clear(scene,mesh,graph,frames,center,rotation,size,hands):
    from .previs_raised_reach import _barrier
    from .previs_observed_arms import _surface,_arm_overlap_test
    from mathutils.bvhtree import BVHTree
    surface=_surface(mesh.find_armature())
    if surface is None:
        return False
    check=[_arm_overlap_test(surface,i) for i in range(2)]
    apart=[_barrier(scene,mesh,i,graph) for i in range(2)]
    if not all(check):
        return False
    names=np.array([mesh.vertex_groups[max(v.groups,key=lambda a:a.weight).group].name
                    for v in mesh.data.vertices])
    mesh.data.calc_loop_triangles()
    tris=np.array([f.vertices[:]for f in mesh.data.loop_triangles])
    cube=np.array([[i,j,k] for i in (-1,1)for j in (-1,1)for k in (-1,1)])*.5*size*[1.,1.25,1.]
    faces=[[0,1,3,2],[4,5,7,6],[0,4,6,2],[1,5,7,3],[0,1,5,4],[2,3,7,6]]
    for i,f in enumerate(frames):
        scene.frame_set(int(f))
        obj=mesh.evaluated_get(graph)
        points=np.empty((len(obj.data.vertices),3),'f')
        obj.data.vertices.foreach_get('co',points.ravel())
        mat=np.asarray(obj.matrix_world)
        points=points@mat[:3,:3].T+mat[:3,3]
        if any(check[j](points) or not apart[j](points)for j in (0,1)):
            return False
        corners=cube@rotation[i].T+center[i]
        prop=BVHTree.FromPolygons(corners.tolist(),faces)
        if prop.overlap(BVHTree.FromPolygons(points.tolist(),tris.tolist(),all_triangles=True)):
            return False
        for side in hands:
            shell=tris[names[tris[:,0]]==side]
            indices,local=np.unique(shell,return_inverse=True)
            tree=BVHTree.FromPolygons(points[indices].tolist(),local.reshape(-1,3).tolist(),all_triangles=True)
            if min(tree.find_nearest(v)[3] for v in corners)>.020:
                return False
    return True


def _solve(scene,rig,cam,shot,data,plan):
    import bpy
    from . import previs_acro_support as ac,previs_floor_motion as fit,previs_prop_mesh,previs_prop_scene
    from .previs_finish_ground import _GroundActionTrials
    from mathutils import Matrix
    geo=ac._geometry(rig)
    if not geo:
        return
    body,mesh=geo
    samples=np.asarray(plan['samples'])
    times=np.arange(int(samples[0,0]),int(samples[-1,0])+1)
    frames=shot['first']+1+times
    size=np.array([data['width'],data['height']])
    graph=bpy.context.evaluated_depsgraph_get()
    starts,views=[],[]
    arms=[('left_upper_arm','left_forearm'),('right_upper_arm','right_forearm')]
    bones=rig.pose.bones
    for frame in frames:
        scene.frame_set(int(frame))
        if rig.hide_render or mesh.hide_render or scene.camera!=cam or cam.data.type!='PERSP':
            return
        starts.append([(rig.matrix_world@bones[a].head)[:]for a,b in arms])
        views.append(np.asarray(cam.calc_matrix_camera(graph,x=size[0],y=size[1])@cam.matrix_world.inverted()))
    starts=np.asarray(starts).transpose(1,0,2)
    center,R,extent=_locate(np.asarray(views),size,samples,times,starts,data['fps'])
    if (not np.isfinite(center).all() or not .091<extent[2]<.23 or
            np.max(np.linalg.norm(np.diff(center,axis=0),axis=1))*data['fps']>4.):
        return
    rotations={}
    rest=body.rest
    for side,(a,b) in enumerate(arms):
        start=starts[side]
        u,v=rest[b]-rest[a],body.ends[b]-rest[b]
        lengths=np.linalg.norm(u),np.linalg.norm(v)
        sign=(1-2*side)*plan['order']
        front=np.sign(np.median(np.sum((start-starts[1-side])*R[:,:,1],axis=-1)))
        elbow,tip=_goal(start,lengths,center,R,extent,plan['side'],sign,front,body.skin[b]-rest[b],v)
        if np.max(np.abs(np.linalg.norm(elbow-start,axis=1)-lengths[0]))>.002:
            return
        for key,ref,line in ((a,u,elbow-start),(b,v,tip-elbow)):
            first=fit._transport(ref,np.array([1.,0.,0.]))
            target=fit._transport(line,R[:,:,1])
            rotations[key]=target@first.T
    poses=[(np.zeros(3),{k:v[i]for k,v in rotations.items()})for i in range(len(times))]
    with _GroundActionTrials(scene,rig,[bones[k]for k in rotations]) as trials:
        action=trials.copy(trials.original)
        trials.bind(action)
        if not ac._bind(scene,rig,poses,frames.tolist(),move_root=False):
            return
        if not _clear(scene,mesh,graph,frames,center,R,extent,[b for a,b in arms]):
            return
        col=rig.users_collection[0]
        plate=previs_prop_mesh.create(col,'手持设备',dict(kind='phone'))
        plate.scale=(float(extent[2]/.157),)*3
        angles=[]
        for basis in R:
            q=Matrix(basis).to_quaternion()
            if angles:q.make_compatible(angles[-1])
            angles.append(q)
        t0=int(frames[0])
        previs_prop_scene._keys(plate,t0,np.column_stack((center,np.array(angles))),.0001)
        for part in [plate,*plate.children]:
            part['octap_previs_shot_id']=str(shot['id'])
            part['octap_edge_device']=str(plan['actor'])
            previs_prop_scene._show(part,t0,[True]*len(times))
        trials.commit(action)
    return dict(actor=str(plan['actor']),first=t0,last=int(frames[-1]))

def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    previous,sub=scene.frame_current,scene.frame_subframe
    rows=[]
    try:
        for cam,rig,shot,actor in current_cast(scene,data):
            plan=shot.get('edge_device')
            if (not plan or str(actor['id'])!=plan['actor']
                    or (retake is not None and str(retake)!=str(shot['id']))
                    or len(actor.get('source_person_ids',()))!=1 or _locked(rig)
                    or rig.parent or rig.constraints or not rig.animation_data or not rig.animation_data.action
                    or rig.get('octap_previs_actor_segments') or rig.get('octap_block_preset')!='REFERENCE'
                    or rig.get('octap_custom_character') or not rig.users_collection
                    or any(str(p.get('actor'))==plan['actor']for p in shot.get('held_props',()))):
                continue
            if any(o.get('octap_edge_device')==plan['actor'] and o.get('octap_previs_shot_id')==str(shot['id'])
                   for o in scene.objects):
                continue
            result=_solve(scene,rig,cam,shot,data,plan)
            if result:
                rows.append(dict(result,shot=str(shot['id'])))
    finally:
        scene.frame_set(previous,subframe=sub)
    return rows
