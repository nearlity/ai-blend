"""Keep a clipped reverse-angle foreground actor at the observed scale."""

import numpy as np


def evidence(observed, partner, width, height, fps):
    if observed is None or partner is None:
        return
    box,k = observed
    other,peer = partner
    if min(len(box),len(other)) < max(.48*fps,8):
        return
    # A single close talking face or a clearly visible torso on the far side.
    face = (peer[:,0:3,2].min(1)>.60) & (peer[:,5:7,2].max(1)>.53)
    if face.mean()<.76 or np.median(other[:,3]-other[:,1])<.65*height:
        return
    if np.mean(k[:,:5,2].max(1)>.5)>.21:
        return
    sign = 1 if np.median(box[:,0]) < np.median(width-box[:,2]) else -1
    margin = box[:,0] if sign>0 else width-box[:,2]
    extent = box[:,2] if sign>0 else width-box[:,0]
    separation = np.median(other[:,0] if sign>0 else width-other[:,2])-np.max(extent)
    if separation<.09*width:
        return
    clipped = ((margin<.017*width) & (box[:,1]<.085*height) & (box[:,3]>.93*height)
               & (extent>.042*width) & (extent<.217*width))
    if clipped.mean()<.91 or np.ptp(extent)>.075*width:
        return
    # A genuine full-height bystander has separated distal joints. At this
    # crop the left and right landmarks collapse onto the same visible edge.
    fused = []
    for j in (5,7,9,11,13,15):
        pair = k[:,j:j+2]
        fused.append((pair[:,:,2].min(1)>.38)
                     & (np.linalg.norm(pair[:,0,:2]-pair[:,1,:2],axis=1)<.037*height))
    if np.mean(np.any(fused,axis=0))<.60:
        return
    if np.mean((k[:,15:17,2].min(1)>.55)&(~fused[-1]))>.2:
        return
    # Reject actual hand gestures. A stable single visible shoulder, elbow
    # and wrist can be used to position the folded arm on that side.
    upper = np.max(k[:,5:7,2],1)>.55
    elbow = np.max(k[:,7:9,2],1)>.55
    if np.mean(upper|elbow)<.60:
        return
    chain = k[:,[5,7,9]] if np.median(k[:,5,2])>np.median(k[:,6,2]) else k[:,[6,8,10]]
    seen = chain[:,:,2].min(1)>.47
    sleeve = None
    if np.mean(seen)>.50:
        span = chain[seen,:,:2]
        if np.max(np.ptp(span,axis=0))>.16*height:
            return
        y = np.median(span[:,:,1],axis=0)
        if not (.25*height<y[1]-y[0]<.65*height and .025*height<y[2]-y[1]<.43*height):
            return
        sleeve = y
    if np.mean(k[:,9:11,2].max(1)>.62)>.33 and sleeve is None:
        return
    return sign,extent,sleeve,upper.mean()<.24


def _pose(rig,sample,cameras,intrinsic,data):
    from . import base_bodies,previs_cropped_dialogue
    width,height=data['width'],data['height']
    side,extent,sleeve,profile = sample
    rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
    basis = previs_cropped_dialogue._basis(cameras,-1.,side*(1.75 if profile else .06))
    posed = np.repeat(basis[:,None],24,axis=1)
    from mathutils import Vector
    shoulder_y = .06*height if sleeve is None else sleeve[0]
    height_px = .55*height if sleeve is None else sleeve[1]-sleeve[0]
    which = 0 if rest[16,0]*side<0 else 1
    joint = 16+which
    upper = np.linalg.norm(rest[joint+2]-rest[joint])
    lower = np.linalg.norm(rest[joint+4]-rest[joint+2])
    px = height_px/upper
    for arm in (16,17):
        outward = np.sign(rest[arm,0])
        for bone in (arm,arm+2):
            toward = [outward*.305,-1.,0.]
            if bone==joint+2 and sleeve is not None:
                drop = np.clip((sleeve[2]-sleeve[1])/(px*lower),.16,.985)
                toward = [outward*.04,-drop,np.sqrt(1.-drop**2)]
            q = Vector(rest[bone+2]-rest[bone]).rotation_difference(Vector(toward))
            posed[:,bone] = basis@np.asarray(q.to_matrix())
        posed[:,arm+4] = posed[:,arm+6] = posed[:,arm+2]
    depth = intrinsic[:,1,1]/px
    if not np.all((depth>.42)&(depth<2.4)):
        return
    edge = .72*np.median(extent)+.28*extent
    x = (0. if side==1 else width)+side*(edge-(.218 if sleeve is not None else .161)*px)
    xy = (np.column_stack((x,np.full(len(x),shoulder_y)))-intrinsic[:,:2,2])/intrinsic[:,[0,1],[0,1]]
    local = np.column_stack((xy*depth[:,None],depth))*[1.,-1.,-1.]
    arm = np.einsum('tij,tj->ti',cameras[:,:3,:3],local)+cameras[:,:3,3]
    result = arm-basis@(rest[joint]-rest[0])
    if not np.all(np.isfinite(result)):
        return
    return posed,result

def lower_edge(observed, width, height, fps):
    """A broad rear skull cropped at the bottom, with no articulated body."""
    if observed is None:
        return
    box, k = observed
    if len(box) < max(.48*fps, 10) or not np.isfinite(box).all() or not np.isfinite(k).all():
        return
    span = box[:, 2]-box[:, 0]
    ears = k[:, 3:5]
    rear = ((ears[:, :, 2].min(1) > .53) & (k[:, :3, 2].max(1) < .53)
            & (np.abs(ears[:, 0, 0]-ears[:, 1, 0]) > .48*span)
            & (np.abs(ears[:, :, 0].mean(1)-box[:, [0, 2]].mean(1)) < .21*span)
            & (ears[:, :, 1].min(1) > box[:, 1]+.27*span))
    clipped = ((box[:, 3] > .975*height) & (box[:, 1] > .52*height)
               & (box[:, 1] < .86*height) & (span > .22*height) & (span < .62*height)
               & (box[:, 0] > .015*width) & (box[:, 2] < .985*width))
    if (not clipped.all() or rear.mean() < .78 or np.mean(k[:, 7:, 2].max(1) > .54) > .06
            or np.any(k[:, 5:7, 2].min(1) > .54) or np.ptp(span) > .45*np.median(span)):
        return
    xyw = np.column_stack((box[:, [0, 2]].mean(1), box[:, 1], span))
    if np.max(abs(np.diff(xyw, axis=0))) > .22*height:
        return
    window = np.pad(xyw, ((3, 3), (0, 0)), mode='edge')
    return sum(window[i:i+len(box)]*w for i, w in enumerate((1,2,3,4,3,2,1)))/16.


def _low_seat(pose, roots, rest, up, front, sole):
    """Floor-height spectator with both heels down; never stretch the legs."""
    from pathlib import Path
    from . import previs_contact_gap, previs_geometry
    seat = roots[:, 2]-sole
    if seat.min() < .045 or seat.max() > .13 or np.ptp(seat) > .075:
        return
    _, template = previs_contact_gap._resources(Path(__file__).parent)
    local = template['vertices'] @ previs_geometry.MODEL_TO_BODY
    local *= rest[0, 1]/template['joints'][0, 2]
    labels = template['weights'].argmax(1)
    def pitch(bone, angle):
        c, d = np.cos(angle)[:, None], np.sin(angle)[:, None]
        pose[:, bone, :, 1] = up*c-front*d
        pose[:, bone, :, 2] = up*d+front*c
    for hip in (1, 2):
        shin = hip+3
        # Keep thighs just above horizontal. Solve the lower leg against its
        # actual block heel rather than treating the ankle joint as a sole.
        pitch(hip, np.full_like(seat, np.deg2rad(102.)))
        knee = seat+rest[hip, 1]-rest[0, 1]+pose[:,hip,2]@(rest[shin]-rest[hip])
        vertices = local[labels == shin]-rest[shin]
        def gap(angle):
            return knee+(np.cos(angle)[:, None]*vertices[:,1]
                         + np.sin(angle)[:, None]*vertices[:,2]).min(1)
        lo, hi = np.zeros_like(seat), np.full_like(seat, np.pi/2)
        if np.any(gap(lo) >= 0.) or np.any(gap(hi) <= 0.):
            return
        for _ in range(15):
            mid = (lo+hi)*.5
            below = gap(mid) < 0.
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        pitch(shin, hi)
        pose[:, shin+3] = pose[:, shin+6] = pose[:, shin]
        # Bend the hidden forearms forward so they cannot prop up the body.
        # Give each upper arm clearance from the square torso before flexing.
        shoulder = 15+hip
        angle = np.sign(rest[shoulder,0])*np.deg2rad(14.)
        lateral = pose[:,0,:,0]
        pose[:,shoulder,:,0] = lateral*np.cos(angle)+up*np.sin(angle)
        pose[:,shoulder,:,1] = up*np.cos(angle)-lateral*np.sin(angle)
        elbow = shoulder+2
        pitch(elbow, np.full_like(seat, np.deg2rad(82.)))
        pose[:, elbow+2] = pose[:, elbow+4] = pose[:, elbow]
    return pose, roots


def _rear_pose(sample, cameras, K, rest, center, diameter, sole):
    # Project the head, not the pelvis. Preserve stature and solve the missing
    # knee flexion in gravity space, keeping shins upright and arms at rest.
    x, top, span = sample.T
    depth = K[:, 0, 0]*diameter/span
    xy = (np.column_stack((x, top+.52*span))-K[:, :2, 2])/K[:, [0,1], [0,1]]
    ray = np.column_stack((xy*depth[:, None], depth))*[1.,-1.,-1.]
    head = np.einsum('tij,tj->ti', cameras[:, :3, :3], ray)+cameras[:, :3, 3]
    front = -cameras[:, :3, 2].copy()
    front[:, 2] = 0.
    if np.min(np.linalg.norm(front, axis=1)) < .94 or np.min(depth) < .65:
        return
    front /= np.linalg.norm(front, axis=1)[:, None]
    up = np.tile([0.,0.,1.], (len(x), 1))
    basis = np.stack((np.cross(up, front), up, front), axis=-1)
    pose = np.repeat(basis[:, None], 24, axis=1)
    roots = head-basis@(center-rest[0])
    rise = sole + rest[0, 1] - roots[:, 2]
    if rise.min() > .41:
        return _low_seat(pose, roots, rest, up, front, sole)
    if rise.min() < -.02 or rise.max() > .41:
        return
    for hip in (1,2):
        _, y, z = rest[hip+3]-rest[hip]
        theta = np.arccos(np.clip((-y-rise)/np.hypot(y,z), -1., 1.))-np.arctan2(z,-y)
        c, d = np.cos(theta), np.sin(theta)
        pose[:, hip, :, 1] = up*c[:, None]-front*d[:, None]
        pose[:, hip, :, 2] = up*d[:, None]+front*c[:, None]
    return pose, roots


def _attempt(context, data, group, j):
    from . import previs_stationary_clearance as st, previs_closeup
    from . import previs_finish_collision as collision
    from .previs_scene import bake, _visibility
    from .previs_finish_ground import _GroundActionTrials
    scene = context.scene
    cam,rig,shot,actor = group[j]
    other = group[1-j][-1]
    if any(actor.get(k) for k in ('hand_supports','cropped_sleeve','support','schematic','foreground_pass',
                                  'interaction_heads','edge_framing','complete_partial','seated_profile')):
        return
    def read(item):
        with np.load(item['data'],allow_pickle=False) as f:
            ix = f['indices']
        return previs_closeup.observations(shot,item,ix,data['fps'],min_seconds=.45),ix
    own,ix = read(actor)
    rear = len(group) > 2
    if rear:
        sample = lower_edge(own,data['width'],data['height'],data['fps'])
    else:
        other_obs,_ = read(other)
        sample = evidence(own,other_obs,data['width'],data['height'],data['fps'])
    if sample is None or not np.all(np.diff(ix)==1):
        return
    first,last = int(shot['first']+1),int(shot['end'])
    orig = st._samples(context,group,data,first,last)
    if not np.array_equal(np.flatnonzero(orig['visible'][:,j]),ix):
        return
    cameras = orig['camera'][ix]
    K = (orig['projection'][ix]@cameras)[:,:,:3]*np.array([1.,-1.,-1.])
    frames = first+ix
    if rear:
        from . import base_bodies
        from .previs_sole_guard import _ground_object
        floor = _ground_object(scene,shot['id'])
        if not floor or len(floor.data.vertices)!=8:
            return
        sole = max((floor.matrix_world@v.co).z for v in floor.data.vertices)+.004
        rest = np.array([rig.data.bones[n].head_local[:] for n in base_bodies.NAMES]) @ base_bodies.MODEL_TO_BODY
        center = np.array(rig['octap_previs_head_center']) @ base_bodies.MODEL_TO_BODY
        result = _rear_pose(sample,cameras,K,rest,center,rig['octap_previs_head_width'],sole)
    else:
        result = _pose(rig,sample,cameras,K,data)
    if result is None:
        return
    posed,target = result
    scene.frame_set(int(frames[0]))
    if np.max(abs(np.asarray(rig.matrix_world)[:3,:3]-np.eye(3)))>.0001:
        return
    with _GroundActionTrials(scene,rig,list(rig.pose.bones)) as trial:
        rig.delta_location=(0.,0.,0.)
        roots=target-np.array(rig.location)
        action = bake(context,rig,posed,roots,frames)
        trial.copies.add(action)
        trial.bind(action)
        rig.delta_location=(0.,0.,0.)
        rig.keyframe_insert('delta_location',frame=int(frames[0]))
        _visibility([rig],int(frames[0]),int(frames[-1])+1)
        final=st._samples(context,group,data,first,last)
        from .previs_sole_guard import _ground_object
        floor=_ground_object(scene,shot['id'])
        if floor:
            if floor.modifiers or floor.constraints or floor.parent or len(floor.data.vertices)!=8:
                return
            corners=np.array([tuple(floor.matrix_world@v.co) for v in floor.data.vertices])
            top=corners[:,2].max()
            if np.sum(corners[:,2]>top-.001)!=4:
                return
            delta=np.zeros_like(target)
            delta[:,2]=top+.004-final['meshes'][ix,j,:,2].min(1)
            if np.max(np.abs(delta))>.83 or np.max(np.abs(np.diff(delta[:,2])))>.08:
                return
            from .previs_elevated_walk import _write
            _write(scene,rig,int(frames[0]),delta)
            final=st._samples(context,group,data,first,last)
            if not np.allclose(final['meshes'][ix,j,:,2].min(1),top+.004,atol=.001):
                return
        mesh=final['meshes'][ix,j]
        v=(final['projection'][ix,:,:3] @ mesh.transpose(0,2,1))+final['projection'][ix,:,3:]
        if not np.isfinite(v).all() or np.min(v[:,2])<.08:
            return
        x,y = (v[:,:2]/v[:,2:]).transpose(1,0,2)
        if not np.array_equal(orig['visible'],final['visible']):
            return
        if rear:
            error = abs(y.min(1)-sample[:,1])
            if np.max(error)>.065*data['height'] or np.max(abs(np.diff(y.min(1))))>.065*data['height']:
                return
        else:
            side,extent,_,_=sample
            inner=np.max(np.where((y>-.05*data['height'])&(y<1.05*data['height']),
                                 x if side==1 else data['width']-x,0.),axis=1)
            if np.any(inner<.02*data['width']) or np.max(abs(inner-extent))>.12*data['width']:
                return
        scan=collision.scan(context,group,dict(data,shots=[shot])).get(str(shot['id']))
        if not scan or scan.get('unmeasured') or any(rig.name in str(hit) for hit in scan.get('contacts',())):
            return
        trial.commit(action)
        return dict(shot=str(shot['id']),name=rig.name,samples=len(frames))


def install(context,cast,data):
    from . import previs_finish_collision as collision
    scene=context.scene
    initial=(scene.frame_current,scene.frame_subframe)
    records=[]
    try:
        for shot in data['shots']:
            if (len(shot.get('actors',()))<2 or not .45*data['fps']<=shot['end']-shot['first']<5*data['fps']
                    or any(shot.get(k) for k in ('held_props','contact_groups','grasp_segments','vehicle_view',
                           'layered_profiles','carried_flag','string_instrument','paired_heads','edge_reach'))):
                continue
            group=[row for row in cast if str(row[2]['id'])==str(shot['id'])]
            if len(group)!=len(shot['actors']) or any(not collision._editable(rig) or rig.parent or rig.constraints
                        or rig.get('octap_previs_actor_segments') or rig.get('octap_block_preset')!='REFERENCE'
                        or rig.get('octap_custom_character') or cam!=group[0][0] for cam,rig,_,_ in group):
                continue
            for j in range(len(group)):
                try:
                    item=_attempt(context,data,group,j)
                except (OSError,TypeError,IndexError,ValueError,RuntimeError,KeyError):
                    continue
                if item:
                    records.append(item)
                    break
    finally:
        scene.frame_set(initial[0],subframe=initial[1])
    return records
