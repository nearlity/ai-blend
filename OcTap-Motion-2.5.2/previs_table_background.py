"""Separate nearby, intermittently screened background diners in a fixed wide shot."""
import numpy as np


def _anchor(person,shot,wh,fps):
    pose = person['pose']
    actor = shot['actors'][person['segment']]
    if (len(actor.get('source_person_ids',()))!=1
            or any(actor.get(k) for k in ('presence','continuity_segments','hand_supports','support',
                                          'schematic','seat_event','raw_segments','edge_framing'))
            or not np.isfinite(pose).all() or np.any(pose[:,13:,2]>.55)):
        return
    valid = (pose[:,:3,2].min(1)>.53)
    indices = np.flatnonzero(valid)
    if (not max(9,.43*fps)<=len(indices)<=.48*len(pose) or np.max(np.diff(indices))>2
            or np.sum((pose[:,5:7,2].max(1)>.54)&valid)<.25*fps):
        return
    eyes = pose[valid,1:3,:2].mean(1)
    extent = np.linalg.norm(pose[valid,1,:2]-pose[valid,2,:2],axis=1)
    x,y = np.median(eyes,axis=0)
    span = float(np.median(extent))
    if (not 8.<=span<.035*min(wh) or np.ptp(eyes,axis=0).max()>1.8*span
            or np.min([x,y,wh[0]-x,wh[1]-y])<4.*span or np.ptp(extent)>span*.6):
        return
    sample = dict(segment=int(person['segment']),start=int(indices[0]),stop=int(indices[-1]+1),
                  eyes=[float(x),float(y)],span=span,unseen_lower=bool(np.max(pose[:,11:,2])<.5))

    sample['wrists'] = []
    for s in (0,1):
        good = valid & (pose[:,9+s,2]>.55)
        marks = pose[good,9+s,:2]
        evidence = []
        if (len(marks)>=max(8,.35*fps) and np.ptp(marks,axis=0).max()<4.*span
                and np.max(abs(marks[:,0]-x))<4.*span and np.all((y<marks[:,1])&(marks[:,1]<y+9.*span))):
            evidence = [[int(i),float(a),float(b)] for i,(a,b) in zip(np.flatnonzero(good),marks)]
        sample['wrists'].append(evidence)
    return sample


def _runs(mask,minimum,hole=0):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    return [[int(g[0]),int(g[-1]+1)] for g in np.split(indices,np.flatnonzero(np.diff(indices)>hole+1)+1)
            if len(g)>=minimum]


def _match(crops,first,last,r,d,score,level):
    import cv2
    ref = np.median(crops[first:last,d:d+2*r,d:d+2*r],axis=0).astype('uint8')
    passed = np.zeros(len(crops),dtype=bool)
    if ref.std() < 6.:
        return passed
    gray = cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)
    for i,im in enumerate(crops):
        image = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        _,ncc,_,(u,v) = cv2.minMaxLoc(cv2.matchTemplate(image,gray,cv2.TM_CCOEFF_NORMED))
        if ncc>=score:
            diff = abs(im[v:v+2*r,u:u+2*r].astype(float)-ref)
            passed[i] = np.mean(diff)<level
    return passed


def _regions(person,sample,wh):
    x,y = sample['eyes']
    scale = sample['span']
    # Check both sides of the upper face so that a foreground silhouette
    # cannot supply the only matching feature.
    def box(cx,cy,r,d):
        a,b,r,d = map(round,(cx,cy,r,d))
        if min(a,b,wh[0]-a,wh[1]-b)>r+d:
            return a,b,r,d
    regions = [('face',box(x,y,scale,.6*scale))]
    for side in (-1,1):
        regions.append(('brow',box(x+side*.30*scale,y-.30*scale,.7*scale,.6*scale)))
        regions.append(('brow',box(x+side*.62*scale,y-.94*scale,.63*scale,.55*scale)))
    for s in (5,6):
        points = person['pose'][:,s]
        valid = points[:,2]>.55
        if valid.sum()<8:
            continue
        sx,sy = np.median(points[valid,:2],axis=0)
        for t in (.72,.87):
            for dy in (.95,1.75):
                regions.append(('shoulder',box(x+t*(sx-x),sy+dy*scale,.64*scale,.90*scale)))
    return [(key,b) for key,b in regions if b]


def collect(shot,people,table,images,wh,fps):
    """Only pair non-overlapping pose tracks with *simultaneous* visual support."""
    if not all(table.get(k) for k in ('reaching','guest')) or not 12<=fps<=120:
        return
    ignore = {table['segment'],table['guest']['segment'],table['reaching']['segment']}
    entries = [(p,a) for p in people if p['segment'] not in ignore and (a:=_anchor(p,shot,wh,fps))]
    if len(entries)!=2:
        return
    entries.sort(key=lambda row:row[1]['start'])
    (_,left),(_,right) = entries
    dist = np.linalg.norm(np.subtract(left['eyes'],right['eyes']))
    if (left['stop']>right['start'] or not 1.55*max(left['span'],right['span'])<dist<5.*min(left['span'],right['span'])
            or abs(left['eyes'][1]-right['eyes'][1])>1.7*max(left['span'],right['span'])):
        return
    count = shot['end']-shot['first']
    if count>20.*fps:
        return
    patches = [[(key,box,[]) for key,box in _regions(p,a,wh)] for p,a in entries]
    for index,image in images(True):
        if image.shape[:2]!=(wh[1],wh[0]):
            return
        for group in patches:
            for _,(x,y,r,d),samples in group:
                if index!=len(samples):
                    return
                h = r+d
                samples.append(image[y-h:y+h,x-h:x+h].copy())
    support = []
    for (_,a),group in zip(entries,patches):
        lo,hi = a['start'],a['stop']
        witness = {name:np.zeros(count,int) for name in ('face','brow','shoulder')}
        for key,(_,_,r,d),values in group:
            if len(values)!=count:
                return
            face = key!='shoulder'
            witness[key] += _match(np.asarray(values),lo,hi if face else lo+round(.7*(hi-lo)),
                                   r,d,.83 if face else .78,26. if face else 20.)
        upper = (witness['face']+witness['brow'])>=2
        seen = upper | (witness['shoulder']>=2)
        support.append(upper)
        marginal = (witness['face']+witness['brow']+witness['shoulder'])>=1
        for a0,b0 in _runs(marginal,3,1):
            if np.sum(seen[a0:b0])>=max(.3*(b0-a0),4):
                seen[a0:b0] = True
        seen[lo:hi] = True
        a['runs'] = _runs(seen,max(4,round(.16*fps)),round(.12*fps))
    common = np.flatnonzero(support[0]&support[1])
    if len(common)<max(5,.2*fps) or sum(left['start']<=i<left['stop'] for i in common)<.15*fps:
        return
    return [a for _,a in entries]


def _visibility(objects,frames,desired):
    """Keep existing exposure keys outside this shot intact."""
    from .compat import action_curves
    for obj in objects:
        anim = obj.animation_data
        curves = [c for c in action_curves(anim.action,anim.action_slot)
                  if c.data_path in ('hide_render','hide_viewport')]
        if len(curves)!=2:
            return False
        for curve in curves:
            start,end = int(frames[0]),int(frames[-1])
            prior = [curve.evaluate(start-1),curve.evaluate(end+1)]
            for i in reversed(range(len(curve.keyframe_points))):
                if start<=curve.keyframe_points[i].co.x<=end:
                    curve.keyframe_points.remove(curve.keyframe_points[i],fast=True)
            for index in np.r_[0,np.flatnonzero(np.diff(desired))+1]:
                curve.keyframe_points.insert(int(frames[index]),float(not desired[index]))
            for f,v in zip((start-1,end+1),prior):
                curve.keyframe_points.insert(f,v)
            for key in curve.keyframe_points:
                if start-1<=key.co.x<=end+1:
                    key.interpolation = 'CONSTANT'
            curve.update()
    return True


def _sole(mesh,graph):
    skin = mesh.evaluated_get(graph)
    if not skin.data.vertices:
        return np.nan
    vertices = np.empty((len(skin.data.vertices),3),dtype='f')
    skin.data.vertices.foreach_get('co',vertices.ravel())
    z = np.asarray(skin.matrix_world)[2]
    return float((vertices@z[:3]+z[3]).min())




def _turn(axis,angle):
    t = np.eye(3)
    i,j = (axis+1)%3,(axis+2)%3
    c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    t[i,i] = t[j,j] = c
    t[i,j],t[j,i] = -s,s
    return t


def _reach(sample,side,m,projection,wh):
    # Fit one bounded chest-local correction over the full observed interval.
    # No individual wrist can pull the arm toward another diner for one frame.
    witness = np.asarray(sample['wrists'][side])
    if not len(witness):
        return
    indices = witness[:,0].astype(int)
    m = m[indices]
    target = witness[:,1:]
    span = sample['span']
    sign = 1-2*side
    p = m[:,9,:3,3]
    r = m[:,9,:3,:3]
    r = r/np.maximum(np.linalg.norm(r,axis=1)[:,None],1.e-8)
    arm = m[:,:,:3,3][:,[13+side,16+side,18+side,20+side]]
    a,b,c,d = ((arm-p[:,None,:])@r).transpose(1,0,2)
    clip = projection[indices]
    def error(local):
        world = p + (r@local[:,:,None])[:,:,0]
        uv = (clip[:,:,:3]@world[:,:,None])[:,:,0]+clip[:,:,3]
        xy = (.5+.5*uv[:,:2]/np.maximum(uv[:,3:],1.e-6)*(1.,-1.))*wh
        return np.percentile(np.linalg.norm(xy-target,axis=1),[50,90])
    before = error(d)
    best = before[0]+.25*before[1]
    result = None
    for yaw in range(0,56,5):
        # Share protraction with the clavicle to avoid pushing the upper
        # sleeve into the chest. The final check uses the evaluated skin.
        collar = min(32.,.65*yaw+3.)
        shoulder = a+(b-a)@_turn(1,-sign*collar).T
        elbow = shoulder+(c-b)@_turn(1,-sign*yaw).T
        for bend in range(0,36,5):
            inward = _turn(1,-sign*bend)
            for down in range(0,31,5):
                tip = elbow+(d-c)@(inward@_turn(0,down)).T
                if np.min(sign*tip[:,0])<-.06:
                    continue
                med,p90 = error(tip)
                loss = med+.25*p90+span*.003*(yaw+1.6*bend+down)
                if loss<best and med<before[0]-.25*span and p90<=before[1]:
                    best = loss
                    result = collar,yaw,bend,down
    return result



def _align(context,rig,bones,frames,camera,sample,wh):
    from mathutils import Quaternion
    from . import previs_finish_ground as ground
    from .previs_sole_guard import _local_quaternions
    if not any(sample.get('wrists',())):
        return
    scene = context.scene
    matrices,projections = [],[]
    for f in frames:
        scene.frame_set(int(f))
        matrices.append([np.array(rig.matrix_world@b.matrix) for b in bones])
        graph = context.evaluated_depsgraph_get()
        c = camera.calc_matrix_camera(graph,x=int(wh[0]),y=int(wh[1]))
        projections.append(np.asarray(c@camera.matrix_world.inverted()))
    adjustments = [_reach(sample,s,np.asarray(matrices),np.asarray(projections),wh) for s in (0,1)]
    if not any(adjustments):
        return
    previous,keys = {},[]
    for f in frames:
        scene.frame_set(int(f))
        chest = (rig.matrix_world@bones[9].matrix).to_3x3().normalized()
        values = []
        for side,adjustment in enumerate(adjustments):
            if not adjustment:
                continue
            collar,yaw,bend,down = adjustment
            def turn(angle):
                return Quaternion(chest.col[1],(2*side-1)*np.deg2rad(angle))
            shifts = [turn(collar),turn(yaw),turn(bend)@Quaternion(chest.col[0],np.deg2rad(down))]
            chain = [bones[j+side] for j in (13,16,18,20)]
            for b,q in zip(chain,_local_quaternions(rig,chain,[np.array(k.to_matrix()) for k in shifts])):
                q.make_compatible(previous.get(b.name,b.rotation_quaternion))
                previous[b.name] = q
                values.append((b,q))
        keys.append((int(f),None,values))
    ground._insert(rig,keys,write_root=False)


def _stance(scene,rig,bones,frames,sample):
    """Retain the typical lower pose only for clearly unsupported hip jumps."""
    from . import previs_finish_ground as ground
    if not sample.get('unseen_lower'):
        return
    lower = [bones[j] for j in (0,1,2,4,5,7,8,10,11)]
    keys,positions = [],[]
    for f in frames[sample['start']:sample['stop']]:
        scene.frame_set(int(f))
        keys.append([(b,b.rotation_quaternion.copy()) for b in lower])
        orientation = rig.matrix_world.to_3x3()
        positions.append([(orientation@(bones[j].head-bones[0].head))[:] for j in (7,8,10,11,15)])
    poses = np.asarray(positions)
    if (not np.isfinite(poses).all() or np.ptp(poses,axis=0).max()<.12
            or np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=2).max()<.10):
        return
    gap = np.linalg.norm(poses-np.median(poses,axis=0),axis=2).max(1)
    if np.sum(gap<.09) < .45*len(poses):
        return
    representative = keys[int(np.argmin(gap))]
    ground._insert(rig,[(int(f),None,representative) for f in frames],write_root=False)


def _fit(context,cam,rig,mesh,bones,frames,wh,sample):
    from mathutils import Quaternion
    from . import previs_finish_ground as ground
    from .previs_stage_scene import _head,_ray
    from .previs_sole_guard import _local_quaternions
    scene = context.scene
    lo,hi = sample['start'],sample['stop']
    samples = []
    for f in frames[lo:hi]:
        scene.frame_set(int(f))
        head = cam.matrix_world.inverted()@_head(rig)
        samples.append((-head.z,_sole(mesh,context.evaluated_depsgraph_get())))
    depth,floor = np.percentile(samples,[50,10],axis=0).diagonal()
    if not np.isfinite(samples).all() or not 2.5<depth<15.:
        return
    _stance(scene,rig,bones,frames,sample)
    # A stationary seat cannot follow a partial detection's apparent scale
    # change. Use the observed screen anchor and a single robust depth.
    x,y = sample['eyes']
    previous,keys = {},[]
    for f in frames:
        scene.frame_set(int(f))
        point = cam.matrix_world.translation+_ray(scene,cam,x/wh[0],y/wh[1])*float(depth)
        offset = point-_head(rig)
        offset.z = floor-_sole(mesh,context.evaluated_depsgraph_get())
        if not np.isfinite(offset).all() or offset.length > .42*depth:
            return
        # Swing the elbows in the chest's own frame. The observed forearms
        # retain their world rotations, including the existing utensil motion.
        chest = (rig.matrix_world@bones[9].matrix).to_3x3().normalized()
        values = []
        for s,sign in enumerate((1,-1)):
            turn = Quaternion(chest.col[2],sign*np.deg2rad(14.))@Quaternion(chest.col[0],-np.deg2rad(25.))
            chain = [bones[16+s],bones[18+s]]
            for b,q in zip(chain,_local_quaternions(rig,chain,[np.array(turn.to_matrix())])):
                q.make_compatible(previous.get(b.name,b.rotation_quaternion))
                previous[b.name] = q
                values.append((b,q))
        keys.append((int(f),rig.delta_location+offset,values))
    ground._insert(rig,keys)
    _align(context,rig,bones,frames,cam,sample,wh)
    return float(depth),float(floor)


def _validate(context,cam,rig,mesh,bones,frames,wh,sample,visible,level):
    from bpy_extras.object_utils import world_to_camera_view
    from . import previs_finish_hinges as hinges,previs_table_diner as diner
    from .previs_stage_scene import _head
    mapping = {k:k for k in ('left_thigh','right_thigh')}
    forward = [hinges._rest_direction(rig,bones[j],mapping) for j in (16,17)]
    scene = context.scene
    for lo,hi in _runs(visible,1):
        axes,points = [],[]
        for f in frames[lo:hi]:
            scene.frame_set(int(f))
            if rig.hide_render or mesh.hide_render or not mesh.visible_get():
                return False
            graph = context.evaluated_depsgraph_get()
            uv = world_to_camera_view(scene,cam,_head(rig))
            x,y = sample['eyes']
            if (uv.z<=0. or abs(uv.x*wh[0]-x)>.65*sample['span']
                    or abs((1.-uv.y)*wh[1]-y)>1.85*sample['span']
                    or abs(_sole(mesh,graph)-level)>.002 or diner._conflicts(context,rig,mesh)!=set()):
                return False
            world = rig.matrix_world
            axes.append([((world@bones[16+s].matrix).to_3x3()@v)[:] for s,v in enumerate(forward)])
            points.append([[(world@bones[j+s].head)[:] for j in (16,18,20)] for s in (0,1)])
        xyz = np.asarray(points)
        if (not np.isfinite(xyz).all() or (len(xyz)>1 and
                np.linalg.norm(np.diff(xyz[:,:,2],axis=0),axis=-1).max()>.12)
                or any(hinges.readings(xyz[:,s],np.asarray(axes)[:,s],1.)[1].any() for s in (0,1))):
            return False
    return True


def install(scene,shot,camera,table,frames,wh):
    """Trial both authenticated subjects together, preserving every original exposure."""
    from contextlib import ExitStack
    import bpy
    from . import previs_finish_ground as ground
    from .base_bodies import NAMES
    from .previs_table_dialogue import _stock

    context = bpy.context
    items = table.get('background') or ()
    if (len(items)!=2 or scene!=context.scene or camera.data.type!='PERSP'
            or any(shot.get(k) for k in ('held_props','contact_groups','grasp_segments','fixed_support'))):
        return
    frames = np.asarray(frames)
    protected = {table['segment'],table['guest']['segment'],table['reaching']['segment']}
    if len({a['segment'] for a in items}-protected)!=2:
        return
    saved = scene.frame_current,scene.frame_subframe
    try:
        with ExitStack() as stack:
            actors,trials = [],[]
            for a in items:
                try:
                    rig = _stock(scene,shot,a)
                except ValueError:
                    return
                meshes = [o for o in rig.children_recursive if o.type=='MESH' and o.find_armature()==rig]
                bones = [rig.pose.bones.get(k) for k in NAMES]
                if (len(meshes)!=1 or rig.mode!='OBJECT' or rig.data.library or rig.data.animation_data
                        or rig.get('octap_previs_character_family')!='BLOCK'
                        or any(not b or b.constraints or b.rotation_mode!='QUATERNION' for b in bones)):
                    return
                mesh = meshes[0]
                for obj in (rig,mesh):
                    anim = obj.animation_data
                    if (not anim or not anim.action or not anim.action_slot or obj.library or obj.constraints
                            or anim.drivers or anim.nla_tracks or anim.action.users>1):
                        return
                    trial = stack.enter_context(ground._GroundActionTrials(scene,obj,bones if obj==rig else []))
                    new = trial.copy(trial.original)
                    trial.bind(new)
                    trials.append((trial,new))
                visible = np.zeros(len(frames),dtype=bool)
                for lo,hi in a['runs']:
                    visible[lo:hi] = True
                for i,f in enumerate(frames):
                    scene.frame_set(int(f))
                    visible[i] |= not rig.hide_render
                if not _visibility([rig,mesh],frames,np.ones(len(frames),dtype=bool)):
                    return
                placement = _fit(context,camera,rig,mesh,bones,frames,wh,a)
                if not placement or not _visibility([rig,mesh],frames,visible):
                    return
                actors.append((rig,mesh,bones,a,visible,*placement))
            if abs(actors[0][5]-actors[1][5])<.55:
                return
            for rig,mesh,bones,a,visible,depth,floor in actors:
                if not _validate(context,camera,rig,mesh,bones,frames,wh,a,visible,floor):
                    return
            for trial,new in trials:
                trial.commit(new)
            return [dict(segment=a['segment'],runs=_runs(visible,1),depth=depth,floor=floor)
                    for _,_,_,a,visible,depth,floor in actors]
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
