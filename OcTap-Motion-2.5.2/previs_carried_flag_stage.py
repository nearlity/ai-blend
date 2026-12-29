"""Editable flag, carried by the existing forearm block without a separate hand."""
import numpy as np


def _unit(v):
    return v/max(np.linalg.norm(v),1.e-8)


def _grip(skin,cap,axis,forward,normal,radius):
    # Project the convex sleeve across the pole. Support the complete circular
    # profile on the nearest edge instead of plugging the shaft through the wrist.
    outward = forward-(axis@forward)*axis
    if np.linalg.norm(outward)<.025:
        outward = normal-(axis@normal)*axis
    outward = _unit(outward)
    x = (skin-cap)@outward
    y = (skin-cap)@np.cross(axis,outward)
    i,j = np.triu_indices(len(skin),1)
    valid = np.abs(y[i]-y[j])>1.e-7
    i,j = i[valid],j[valid]
    slope = (x[i]-x[j])/(y[i]-y[j])
    r = radius+.0014
    start = np.maximum(-r,np.minimum(y[i],y[j]))
    stop = np.minimum(r,np.maximum(y[i],y[j]))
    lateral = np.clip(r*slope/np.hypot(slope,1.),start,stop)
    reach = x[i]+slope*(lateral-y[i])+np.sqrt(np.maximum(0.,r*r-lateral*lateral))
    if np.any(start<=stop):
        return cap+outward*float(np.max(reach[start<=stop]))


def _pieces(collection,root,length,radius,plan):
    from .previs_prop_mesh import _Geometry, _material
    shaft = _Geometry()
    shaft.sweep([(0.,0.,-.21*length),(0.,0.,0.),(0.,0.,length+.036)],radius,10)
    pole = shaft.attach(collection,root,'长杆',_material('Pole','C9BA98',.40,.17))
    cloth = _Geometry()
    height = .86*length*plan['depth_ratio']
    last = None
    for i in range(7):
        u = i/6.
        row = [cloth.point((length*u,-.045*length*np.sin(3*np.pi*u),
                            -plan['droop']*length*u-height*(1-.18*u)*v)) for v in (0.,1.)]
        if last:
            cloth.face((last[0],row[0],row[1],last[1]),0,False)
        last = row
    panel = cloth.attach(collection,root,'布面',_material('Cloth',plan['color']))
    panel.location.z = length
    return pole,panel


def _plan(scene,rig,cam,body,plan,size,first,depth):
    import bpy
    from mathutils import Matrix
    graph = bpy.context.evaluated_depsgraph_get()
    name = ('left_forearm','right_forearm')[plan['side']]
    bone = rig.pose.bones.get(name)
    if not bone or name not in body.skin or len(body.skin[name])!=8 or rig.constraints:
        return
    ids = np.arange(plan['first'],plan['last']+1)
    visible = np.asarray(plan['observed'])
    targets = np.asarray(plan['tips'])
    tracks = []
    for index in ids:
        scene.frame_set(first+int(index))
        if rig.hide_render or cam.data.type!='PERSP':
            return
        parent = rig.matrix_world @ bone.matrix
        parent.translation = rig.matrix_world @ bone.tail
        if not np.allclose(parent.to_scale(),(1,1,1),atol=.003):
            return
        pose = np.array(rig.matrix_world @ bone.matrix @ bone.bone.matrix_local.inverted())
        skin = body.skin[name]@pose[:3,:3].T+pose[:3,3]
        anchor = np.array(rig.matrix_world @ bone.head)
        cap = skin[np.argsort(np.linalg.norm(skin-anchor,axis=1))[-4:]].mean(0)
        view = np.array(cam.matrix_world)
        lens = np.array(cam.calc_matrix_camera(graph,x=size[0],y=size[1]))
        q = lens@np.linalg.inv(view)@np.r_[cap,1.]
        if q[3]<.45:
            return
        xy = (.5+q[:2]/q[3]*[.5,-.5])*size
        tracks.append((np.array(parent),skin,cap,_unit(cap-anchor),view,xy,2*q[3]/(size[0]*lens[0,0])))
    shaft = np.array([targets[k]-tracks[i-ids[0]][5]for k,i in enumerate(visible)])
    scale = np.array([tracks[i-ids[0]][-1]for i in visible])
    length = float(np.percentile(np.linalg.norm(shaft,axis=1)*scale,81)*1.04)
    if not .70<length<3.5:
        return
    direction = plan['sign']
    tilt = np.asarray(plan['tilt'])
    measured = np.arctan2(shaft[:,0],-shaft[:,1])
    delta = np.median(measured-tilt[visible-ids[0]])
    tilt = tilt+np.clip(delta,-.12,.20)
    radius = float(np.clip(.012*length,.016,.027))
    previous = None
    values = []
    for theta,(parent,skin,cap,forward,view,xy,scale) in zip(tilt,tracks):
        axis = _unit(view[:3,:3]@np.array([np.sin(theta),np.cos(theta),depth]))
        x = direction*(view[:3,:3]@np.array([-np.cos(theta),np.sin(theta),0.]))
        basis = np.column_stack([x,np.cross(axis,x),axis])
        grip = _grip(skin,cap,axis,forward,view[:3,2],radius)
        if grip is None or np.linalg.norm(grip-cap)>.18:
            return
        local = parent[:3,:3].T@(grip-parent[:3,3])
        rotation = Matrix((parent[:3,:3].T@basis).tolist()).to_quaternion()
        if previous is not None:
            rotation.make_compatible(previous)
        values.append([*local,*rotation])
        previous = rotation
    return name,length,radius,np.array(values)


def _clear(scene,mesh,arm,pole,panel,start,count,radius,length,cast):
    import bpy
    from mathutils.bvhtree import BVHTree
    graph = bpy.context.evaluated_depsgraph_get()
    group = mesh.vertex_groups[arm].index
    sleeve = [v.index for v in mesh.data.vertices if any(g.group==group and g.weight>.9 for g in v.groups)]
    if len(sleeve)!=8:
        return False
    i,j = np.triu_indices(8,1)
    actors = [o for rig in cast for o in rig.children if o.type=='MESH']

    def vertices(obj):
        item = obj.evaluated_get(graph)
        world = np.array(item.matrix_world)
        xyz = np.empty(3*len(item.data.vertices),'f')
        item.data.vertices.foreach_get('co',xyz)
        return xyz.reshape(-1,3)@world[:3,:3].T+world[:3,3]

    def tree(obj,xyz):
        polygons = obj.evaluated_get(graph).data.polygons
        return BVHTree.FromPolygons(xyz.tolist(),[p.vertices[:] for p in polygons])

    for frame in range(start,start+count):
        scene.frame_set(frame)
        if pole.hide_render or panel.hide_render or mesh.hide_render:
            return False
        rod = np.asarray(pole.matrix_world)
        v = vertices(mesh)[sleeve]-rod[:3,3]
        # The closest chord of a convex block to an outside line is on its hull.
        active = v-(v@rod[:3,2])[:,None]*rod[:3,2]
        diff = active[j]-active[i]
        t = np.clip(-(active[i]*diff).sum(1)/(diff**2).sum(1).clip(min=1.e-10),0,1)
        gap = np.linalg.norm(active[i]+t[:,None]*diff,axis=1)-radius
        k = gap.argmin()
        at = (v[i[k]]+(v[j[k]]-v[i[k]])*t[k])@rod[:3,2]
        if not -.21*length<at<length or not .0001<gap[k]<.005:
            return False
        parts = []
        for obj in (pole,panel):
            xyz = vertices(obj)
            parts.append((xyz.min(0),xyz.max(0),tree(obj,xyz)))
        for obj in actors:
            if obj.hide_render:
                continue
            xyz = vertices(obj)
            lo,hi = xyz.min(0),xyz.max(0)
            for a,b,surface in parts:
                if ((lo>b)|(hi<a)).any():
                    continue
                if surface.overlap(tree(obj,xyz)):
                    return False
    return True


def _turn(scene,cam,root,panel,start,widths,plan,data):
    """Fold the trailing fabric around the shaft to match the observed exit."""
    import bpy
    from . import previs_prop_fit
    observed = plan.get('edge_px')
    if not observed:
        return
    graph = bpy.context.evaluated_depsgraph_get()
    sign = plan['sign']
    w,h = data['width'],data['height']
    mesh = np.array([v.co[:]for v in panel.data.vertices])
    angles = np.linspace(0.,1.53,45)
    cos,sin = np.cos(angles)[:,None],sign*np.sin(angles)[:,None]
    begin = len(widths)-len(observed)
    turns = np.zeros(len(widths))
    for i,edge in enumerate(observed,begin):
        scene.frame_set(start+i)
        mat = np.array(cam.calc_matrix_camera(graph,x=w,y=h) @ cam.matrix_world.inverted() @ root.matrix_world)
        x,y,z = mesh.T
        local = np.stack([cos*x*widths[i]-sin*y,sin*x*widths[i]+cos*y,
                          np.broadcast_to(z+panel.location.z,(len(cos),len(z)))],axis=2)
        proj = local@mat[:,:3].T+mat[:,3]
        if np.min(proj[:,:,3])<.1:
            return
        total = (.5-.5*sign*proj[:,:,0]/proj[:,:,3]).max(1)*w
        turns[i] = angles[np.argmin(np.abs(total-edge)+1.5*angles)]
    for _ in range(4):
        turns[1:-1] = .25*(turns[:-2]+turns[2:])+.5*turns[1:-1]
    for i in previs_prop_fit.sparse(turns[:,None],.025):
        panel.rotation_euler.z = sign*turns[i]
        panel.keyframe_insert('rotation_euler',index=2,frame=start+i,group='布面转向')


def _clear_face(scene,cam,mesh,panel,start,plan,data):
    """Keep high cloth above the visible crown when the hand bobs on a step."""
    import bpy
    from .previs_prop_fit import sparse
    graph = bpy.context.evaluated_depsgraph_get()
    head = mesh.vertex_groups['head'].index
    ids = [v.index for v in mesh.data.vertices if any(g.group==head and g.weight>.9 for g in v.groups)]
    vertices = np.array([v.co[:] for v in panel.data.vertices])
    factors = np.linspace(1.,.82,10)
    local = vertices[None]*np.column_stack([np.ones((len(factors),2)),factors])[:,None]
    values = np.ones(len(plan['tilt']))
    for index in range(plan.get('core',plan['first']),plan['observed'][-1]+1):
        i = index-plan['first']
        scene.frame_set(start+i)
        view = cam.calc_matrix_camera(graph,x=data['width'],y=data['height']) @ cam.matrix_world.inverted()
        transform = np.array(view @ panel.matrix_world)
        points = local@transform[:3,:3].T+transform[:3,3]
        depth = local@transform[3,:3]+transform[3,3]
        if np.min(depth)<.1:
            continue
        projected = points[:,:,:2]/depth[:,:,None]
        evaluated = mesh.evaluated_get(graph)
        xyz = np.empty(len(evaluated.data.vertices)*3,'f')
        evaluated.data.vertices.foreach_get('co',xyz)
        gm = np.array(view @ evaluated.matrix_world)
        q = xyz.reshape(-1,3)[ids]@gm[:,:3].T+gm[:,3]
        if np.min(q[:,3])<.1:
            continue
        xy = q[:,:2]/q[:,3:4]
        if xy[:,0].max()<projected[0,:,0].min() or xy[:,0].min()>projected[0,:,0].max():
            continue
        safe = np.min(projected[:,:,1],axis=1)>xy[:,1].max()+.005
        values[i] = factors[np.argmax(safe)] if np.any(safe) else factors[-1]
    if np.min(values)>.99:
        return
    # A flutter responds over several neighbouring exposures.
    for _ in range(2):
        values[1:-1] = np.minimum(values[1:-1],np.minimum(values[:-2],values[2:]))
    for _ in range(3):
        values[1:-1] = .25*(values[:-2]+values[2:])+.5*values[1:-1]
    for i in sparse(values[:,None],.006):
        panel.scale.z = values[i]
        panel.keyframe_insert('scale',index=2,frame=start+i,group='布面起伏')


def _build(scene,data,cam,rig,shot,actor,plan,cast,depth):
    import bpy
    from . import previs_acro_support as ac,previs_prop_scene as props
    from .previs_prop_mesh import _root
    from .previs_prop_fit import sparse
    geo = ac._geometry(rig)
    if not geo or not rig.animation_data or not rig.animation_data.action:
        return
    body,mesh = geo
    first = int(shot['first'])+1
    result = _plan(scene,rig,cam,body,plan,(data['width'],data['height']),first,depth)
    if result is None:
        return
    name,length,radius,values = result
    collection = rig.users_collection[0]
    root = _root(collection,'持杆 · 旗帜')
    success = False
    try:
        root.parent = rig
        root.parent_type = 'BONE'
        root.parent_bone = name
        pole,panel = _pieces(collection,root,length,radius,plan)
        start = first+plan['first']
        count = props._keys(root,start,values,.0015)
        widths = np.asarray(plan['width_ratio'])
        for i in sparse(widths[:,None],.018):
            panel.scale.x = widths[i]
            panel.keyframe_insert('scale',index=0,frame=start+i,group='布面宽度')
        _turn(scene,cam,root,panel,start,widths,plan,data)
        props._linear(panel)
        _clear_face(scene,cam,mesh,panel,start,plan,data)
        props._linear(panel)
        for obj in (root,pole,panel):
            obj['octap_previs_shot_id'] = str(shot['id'])
            obj['octap_carried_flag'] = str(plan['source'])
            props._show(obj,start,[True]*len(values))
        if not _clear(scene,mesh,name,pole,panel,start,len(values),radius,length,cast):
            return
        success = True
        return dict(shot=shot['id'],actor=actor['id'],source=plan['source'],samples=len(plan['observed']),
                    length=length,radius=radius,first=start,keys=int(count),arm=name,depth=depth)
    finally:
        if not success:
            for obj in (*tuple(root.children),root):
                action = obj.animation_data and obj.animation_data.action
                mesh_data = obj.data
                bpy.data.objects.remove(obj,do_unlink=True)
                if action and not action.users:
                    bpy.data.actions.remove(action)
                if mesh_data and not mesh_data.users:
                    bpy.data.meshes.remove(mesh_data)


def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    old = scene.frame_current
    results = []
    try:
        cast = list(current_cast(scene,data))
        for cam,rig,shot,actor in cast:
            plan = shot.get('carried_flag')
            if (not plan or shot.get('held_props') or shot.get('string_instrument')
                    or (retake and str(shot['id'])!=str(retake))
                    or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                    or str(actor['id'])!=plan['actor'] or list(map(str,actor.get('source_person_ids',())))!=[plan['source']]):
                continue
            if any(o.get('octap_carried_flag')==plan['source'] and o.get('octap_previs_shot_id')==str(shot['id'])
                   for o in scene.objects):
                continue
            others = [r for _,r,s,_ in cast if s['id']==shot['id']]
            sides = [plan['side']]
            if plan.get('alternate'):
                sides.append(1-plan['side'])
            attempts = [plan]
            if 'core' in plan:
                # Do not lose a measured grip if the earlier unobserved legs
                # obstruct every feasible pose along the carrier's approach.
                cut = plan['core']-plan['first']
                attempts.append(dict(plan,first=plan['core'],tilt=plan['tilt'][cut:],
                                     width_ratio=plan['width_ratio'][cut:]))
            # Choose one consistent hand and one depth for the complete take.
            choices = ((dict(p,side=side),z) for p in attempts for z in (-.27,.28,-.48) for side in sides)
            for candidate,depth in choices:
                report = _build(scene,data,cam,rig,shot,actor,candidate,others,depth)
                if report:
                    results.append(report)
                    break
    finally:
        scene.frame_set(old)
    return results
