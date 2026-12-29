"""Editable stock-block guitar. Measure wrist caps and preserve the original arm lengths."""
import numpy as np


def _unit(x):
    return x/max(np.linalg.norm(x),1.e-8)


def _smoothstep(t):
    t = min(1.,max(0.,t))
    return t*t*(3.-2.*t)


def _track(head,cam,proj,plan,index,size,fps):
    sign = plan['sign']
    x,y,slope,strike = plan['path'][index]
    turn = plan.get('turn')
    phase = release = float(bool(plan.get('continuation')))
    if turn:
        peak,exchange = turn[:2]
        phase = _smoothstep(.5+(index-peak)/(.56*fps))
        release = _smoothstep(1.+(index-exchange)/max(1,exchange-peak))
    lens = cam[:3,2]
    # The shoulder-order reversal plus a neck lift determines the side of
    # the head the instrument occupies. Clear the actual head on the way up.
    depth = .216*(1.-phase)-.367*phase-.14*release
    z = float(lens@(cam[:3,3]-head))-depth
    nx,ny = np.array([x,y])/plan['scale']/size*[2,-2]+[-1,1]
    axis = _unit(cam[:3,0]-slope*cam[:3,1])*sign
    cross = _unit(np.cross(lens,axis))
    root = np.linalg.solve(np.vstack([proj[0,:3],proj[1,:3],proj[3,:3]]),
                           np.array([nx*z,ny*z,z])-proj[[0,1,3],3])
    # Rotate the soundboard about the neck while the player slips under it.
    angle = -.25*sign*np.pi*phase
    up = np.cos(angle)*cross+np.sin(angle)*lens
    face = np.cross(axis,up)
    across = float((root-head)@cross)*sign
    sweep = np.sin(np.pi*phase)
    root += max(0.,.273-across)*sweep*cross*sign
    root -= max(0.,.31-(head-root)@axis)*sweep*axis
    return root,np.stack([axis,up,face],axis=1),strike,release,phase


def _normal(x):
    return x/np.maximum(1.e-9,np.linalg.norm(x,axis=-1,keepdims=True))


def _align(previous,u,directions):
    # Parallel transport our last transverse axis; avoid a twist at near-vertical poses.
    x = _unit(previous@u)
    y = _normal(directions)
    v = np.cross(x,y)
    return previous+np.cross(v[:,None],previous.T).transpose(0,2,1)+(
        np.cross(v[:,None],np.cross(v[:,None],previous.T)).transpose(0,2,1)
        /np.maximum(.00001,1.+y@x)[:,None,None])


def _contact_cost(x):
    # Fit the tapered bouts with several short boxes. The neck is shallower.
    lo = np.array([[-.345,-.11,-.031],[-.29,-.139,-.031],[-.111,-.105,-.031],
                   [-.019,-.115,-.031],[.095,-.021,.002],[.543,-.033,-.003]])
    hi = np.array([[-.29,.11,.030],[-.111,.139,.030],[-.019,.105,.030],
                   [.125,.115,.030],[.543,.021,.041],[.647,.033,.043]])
    center = .5*(hi+lo)
    radius = .5*(hi-lo)
    distance = np.maximum(lo-x.max(1)[:,None],x.min(1)[:,None]-hi).max(2)
    axes = _normal(x[:,[1,2,4]]-x[:,:1])
    mid = x.mean(1)
    extent = np.abs((x-mid[:,None])@axes.transpose(0,2,1)).max(1)
    gap = np.abs((center-mid[:,None])@axes.transpose(0,2,1))-(extent[:,None]+radius@np.abs(axes.transpose(0,2,1)))
    return np.maximum(distance,gap.max(2)).min(1)


def _arm(body,side,start,elbow,goal,reference,prior,root,basis):
    a,b = side+'upper_arm',side+'forearm'
    r = body.rest
    u,v = r[b]-r[a],body.ends[b]-r[b]
    l1,l2 = np.linalg.norm(u),np.linalg.norm(v)
    line = _unit(goal-start)
    span = np.clip(np.linalg.norm(goal-start),abs(l1-l2)+1.e-4,l1+l2-1.e-4)
    along = (l1*l1-l2*l2+span*span)/(2*span)
    pole = elbow-start
    pole = _unit(pole-line*(line@pole))
    angles = np.arange(48)*2.*np.pi/48
    directions = np.cos(angles[:,None])*pole+np.sin(angles[:,None])*np.cross(line,pole)
    mid = start+line*along+np.sqrt(max(0.,l1*l1-along*along))*directions
    upper = _align(prior.get(a,reference[a]),u,mid-start)
    lower = _align(prior.get(b,reference[b]),v,start+span*line-mid)
    xa = ((body.skin[a]-r[a])@upper.transpose(0,2,1)+start-root)@basis
    xb = ((body.skin[b]-r[b])@lower.transpose(0,2,1)+mid[:,None]-root)@basis
    d = np.minimum(_contact_cost(xa),_contact_cost(xb))
    cost = np.linalg.norm(mid-elbow,axis=1)**2+2200*np.maximum(.008-d,0.)**2
    if a in prior:
        cost += 11.*np.linalg.norm(mid-start-prior[a]@u,axis=1)**2
    k = np.argmin(cost)
    return {a:upper[k],b:lower[k]}


def _pose(body,joints,rot,cam,track,plan,prior):
    root,basis,strike,release,phase = track
    axis,up,face = basis.T
    sign = plan['sign']
    lens = cam[:3,2]
    right = cam[:3,0]
    lift = cam[:3,1]
    result = {}
    for k,side in enumerate(('left_','right_')):
        a,b = side+'upper_arm',side+'forearm'
        start = joints[a]
        bend = joints[b]
        end = bend+rot[b]@(body.ends[b]-body.rest[b])
        if k==plan['side']:
            # Ease out when the fretting hand leaves the board.
            amount = _smoothstep((release-.25)/.63)
            below = -sign*np.cross(lens,axis)
            goal = root+axis*(.414+.097*np.sin(np.pi*phase)) + below*(.059+.02*phase)+lens*(.061-.02*phase)
            goal = goal*(1.-amount)+end*amount
            bend = bend+sign*right*.065*(1.-amount)+.16*lens*(1.-amount)
        else:
            # Strumming changes to support under the body when the wrist
            # disappears and the instrument shows its back.
            goal = root+axis*(.083*release+.022)-sign*up*np.clip(strike+.138-.016*phase,-.165,.165)*(.56-.07*phase)+face*(.091+.013*phase)
            bend = bend+(.25-.47*phase)*face-.24*lift-.2*lens*release
        arm = _arm(body,side,start,bend,goal,rot,prior,root,basis)
        if phase<1.:
            # Seat the closest corner of the actual flat cap at the surface,
            # allowing a small tolerance for interpolated, editable keys.
            vertices = body.skin[b]
            cap = vertices[np.argsort(vertices[:,2])[:4]]
            mid = start+arm[a]@(body.rest[b]-body.rest[a])
            local = ((cap-body.rest[b])@arm[b].T+mid-root)@basis
            if k==plan['side']:
                toward = np.clip(local,[.095,-.021,.002],[.543,.021,.041])-local
                delta = toward[np.linalg.norm(toward,axis=1).argmin()]
            else:
                delta = np.array([0.,0.,.030-local[:,2].min()])
            amount = max(0.,min(.010,np.linalg.norm(delta)-.004))
            if amount>0.:
                guided = goal+(1.-phase)*amount*(basis@_unit(delta))
                u,v = body.rest[b]-body.rest[a],body.ends[b]-body.rest[b]
                d = guided-start
                length = np.linalg.norm(d)
                direction = _unit(d)
                along = (u@u-v@v+length*length)/(2*max(length,1.e-8))
                pole = _unit(mid-start-((mid-start)@direction)*direction)
                if abs(along)<np.linalg.norm(u):
                    joint = start+direction*along+pole*np.sqrt(u@u-along*along)
                    arm[a] = _align(arm[a],u,(joint-start)[None])[0]
                    arm[b] = _align(arm[b],v,(guided-joint)[None])[0]
        result.update(arm)
    return result


def _pieces(collection,root):
    from .previs_prop_mesh import _Geometry, _material
    body = _Geometry()
    rim = _Geometry()
    neck = _Geometry()
    wood = _material('Soundboard','E5BC7D')
    edge = _material('Rim','90533B')
    dark = _material('Wood','533634')
    hole = _material('Hole','281D1A')
    # One open cavity, no overlapping decal. Keep the inner wall and sound
    # hole inset separate from the neck so all three can be edited in place.
    profile = [(.125,0),(.12,.063),(.098,.097),(.067,.113),(.031,.115),(-.020,.099),
               (-.059,.09),(-.105,.103),(-.152,.128),(-.196,.139),(-.245,.134),
               (-.291,.112),(-.321,.08),(-.341,.04),(-.346,0)]
    outline = profile+[(u,-v) for u,v in profile[-2:0:-1]]
    front,back,opening,cavity = [],[],[],[]
    for x,y in outline:
        u,v = .049*_unit(np.array([x,y]))
        front.append(body.point((x,y,.030)))
        back.append(body.point((x,y,-.031)))
        opening.append(body.point((u,v,.030)))
        cavity.append(body.point((u,v,-.018)))
    for i in range(len(outline)):
        body.face((back[i-1],back[i],front[i],front[i-1]),1,False)
        body.face((front[i-1],front[i],opening[i],opening[i-1]),0,False)
        body.face((opening[i-1],opening[i],cavity[i],cavity[i-1]),2,False)
    body.face(back[::-1],1,False)
    rim.face([rim.point(body.verts[i]) for i in cavity],0,False)
    def board(x0,x1,y,z0,z1):
        for x in (x0,x1):
            row = [neck.point((x,d,e)) for d,e in [(-y,z0),(y,z0),(y,z1),(-y,z1)]]
            if x==x0:
                first = row
                neck.face(row[::-1],0,False)
            else:
                for i in range(4):
                    neck.face((first[i-1],first[i],row[i],row[i-1]),0,False)
                neck.face(row,0,False)
    board(.095,.543,.021,.002,.041)
    board(.543,.647,.033,-.003,.043)
    body.attach(collection,root,'琴身',wood,edge,hole)
    rim.attach(collection,root,'音孔',hole)
    neck.attach(collection,root,'琴颈',dark)


def _clear(scene,graph,frames,mesh,root):
    """Reject hidden or unsafe takes after interpolation on evaluated geometry."""
    from mathutils.bvhtree import BVHTree
    faces = [p.vertices[:] for p in mesh.data.polygons]
    groups = {g.index:g.name for g in mesh.vertex_groups}
    labels = [groups[max(v.groups,key=lambda g:g.weight).group] for v in mesh.data.vertices]
    head = [face for face in faces if labels[face[0]]=='head']
    arms = [face for face in faces if labels[face[0]].endswith(('upper_arm','forearm'))]
    forearms = [face for face in faces if labels[face[0]].endswith('forearm')]
    chest = [face for face in faces if labels[face[0]] in ('hips','upper_chest')]
    parts = [(obj,[p.vertices[:] for p in obj.data.polygons]) for obj in root.children]
    if not (head and arms and forearms and chest):
        return False
    for frame in frames:
        scene.frame_set(frame)
        evaluated = mesh.evaluated_get(graph)
        if mesh.hide_render or root.hide_render or len(evaluated.data.vertices)!=len(labels):
            return False
        points = [evaluated.matrix_world@v.co for v in evaluated.data.vertices]
        body = BVHTree.FromPolygons(points,faces)
        if (BVHTree.FromPolygons(points,head).overlap(BVHTree.FromPolygons(points,arms))
                or BVHTree.FromPolygons(points,chest).overlap(BVHTree.FromPolygons(points,forearms))):
            return False
        for part,polys in parts:
            vs = [part.matrix_world@v.co for v in part.data.vertices]
            if part.hide_render or body.overlap(BVHTree.FromPolygons(vs,polys)):
                return False
    return True


def _build(scene,data,cam,rig,shot,plan):
    import bpy
    from mathutils import Matrix
    from . import previs_acro_support as ac,previs_prop_scene as props
    from .previs_finish_ground import _GroundActionTrials
    from .previs_prop_mesh import _root
    body_mesh = ac._geometry(rig)
    if not body_mesh or not rig.animation_data or not rig.animation_data.action:
        return
    body,mesh = body_mesh
    first = int(shot['first'])+1
    frames = range(first,int(shot['end'])+1)
    if len(frames)!=len(plan.get('path',())):
        return
    size = (int(data['width']),int(data['height']))
    graph = bpy.context.evaluated_depsgraph_get()
    names = ['left_upper_arm','right_upper_arm','left_forearm','right_forearm']
    bones = [rig.pose.bones[n] for n in names]
    if (any(b.rotation_mode!='QUATERNION' or b.constraints or len(body.skin[b.name])!=8 for b in bones)
            or cam.data.type!='PERSP' or not np.isfinite(plan['path']).all()):
        return
    from .previs_prop_posture import _local,_record
    values,prior = [],{}
    rotations = {b.name:[] for b in bones}
    previous = None
    for index,frame in enumerate(frames):
        scene.frame_set(frame)
        if rig.hide_render or mesh.hide_render:
            return
        world = rig.matrix_world
        joints = {name:np.array(world@rig.pose.bones[name].head) for name in [*names,'head','hips']}
        rot = {b.name:np.array((world@b.matrix@b.bone.matrix_local.inverted()).to_3x3()) for b in [*bones,rig.pose.bones['head']]}
        head = joints['head']+rot['head']@(body.skin['head'].mean(0)-body.rest['head'])
        proj = np.array(cam.calc_matrix_camera(graph,x=size[0],y=size[1])@cam.matrix_world.inverted())
        view = np.array(cam.matrix_world)
        if float((view[:3,3]-head)@view[:3,2])<.52:
            return
        track = _track(head,view,proj,plan,index,size,data['fps'])
        if values and np.linalg.norm(track[0]-values[-1][:3])>.21:
            return
        rotation = Matrix(track[1].tolist()).to_quaternion()
        if previous is not None:
            rotation.make_compatible(previous)
        previous = rotation
        values.append([*track[0],*rotation])
        update = _pose(body,joints,rot,view,track,plan,prior)
        if prior and any(np.linalg.norm(r-prior[name])>.90 for name,r in update.items()):
            return
        prior = update
        for bone in bones:
            rotation = Matrix(prior[bone.name].tolist())
            if bone.parent.name in prior:
                anchor = bone.bone.matrix_local.to_3x3()
                parent = Matrix(prior[bone.parent.name].tolist())
                local = (anchor.transposed()@parent.transposed()@rotation@anchor).to_quaternion()
            else:
                local = _local(bone,rotation.to_quaternion(),rig)
            rotations[bone.name].append(local)
    collection = rig.users_collection[0]
    root = None
    complete = False
    try:
        with _GroundActionTrials(scene,rig,bones) as trial:
            action = trial.copy(trial.original)
            trial.bind(action)
            if not all(_record(rig,b,frames,rotations[b.name]) for b in bones):
                return
            root = _root(collection,'演奏 · 吉他')
            _pieces(collection,root)
            keys = props._keys(root,first,np.array(values),.001)
            for obj in (root,*root.children):
                obj['octap_previs_shot_id'] = str(shot['id'])
                obj['octap_string_instrument'] = str(plan['actor'])
                props._show(obj,first,[True]*len(frames))
            if not _clear(scene,graph,frames,mesh,root):
                return
            trial.commit(action)
        complete = True
        return {'shot':shot['id'],'keys':int(keys),'samples':plan['samples']}
    finally:
        if not complete and root is not None:
            for obj in (*tuple(root.children),root):
                mesh_data = obj.data
                bpy.data.objects.remove(obj,do_unlink=True)
                if mesh_data and not mesh_data.users:
                    bpy.data.meshes.remove(mesh_data)


def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    before = scene.frame_current
    result = []
    try:
        for cam,rig,shot,actor in current_cast(scene,data):
            plan = shot.get('string_instrument')
            if not plan or plan.get('kind')=='seated_strings' or str(actor['id'])!=plan['actor'] or shot.get('held_props'):
                continue
            if plan.get('continuation') and not any(
                    o.get('octap_string_instrument') and o.get('octap_previs_shot_id')==plan['previous']
                    for o in scene.objects):
                continue
            if retake and str(shot['id'])!=str(retake):
                continue
            if any(o.get('octap_string_instrument')==plan['actor']
                   and o.get('octap_previs_shot_id')==str(shot['id']) for o in scene.objects):
                continue
            row = _build(scene,data,cam,rig,shot,plan)
            if row:
                result.append(row)
    finally:
        scene.frame_set(before)
    return result
