"""Recover missing lower-body motion on tracked, paired street walks.

A cropped ankle has no measured strike. Use the common vertical frequency
of the observed faces to infer a gait, then solve the skinned sole against
one ground plane. Do not replace visible steps or alter the hand rig.
"""
import math

import numpy as np


def rhythm(rows, fps, height):
    """Independent head oscillation above the slowly changing camera crop."""
    if len(rows)!=2 or fps<=0 or height<=0:
        return
    profiles = []
    for row in rows:
        samples = np.asarray(row.get('face', ()), dtype=float)
        if (samples.ndim != 2 or samples.shape[1] != 3 or len(samples)<12
                or not np.isfinite(samples).all()):
            return
        t = (samples[:,0]-row['first'])/fps
        if t[-1]-t[0]<1.55 or np.max(np.diff(t))>.27 or np.min(np.diff(t))<=0:
            return
        y = samples[:,2] / height
        residual = y - np.polyval(np.polyfit(t,y,2),t)
        if not .006<np.std(residual)<.065:
            return
        frequencies = np.linspace(1.25,2.45,61)
        response = 2*np.exp(-2j*math.pi*frequencies[:,None]*t) @ residual / len(t)
        profiles.append(response)
    power = np.abs(profiles)
    k = int(np.argmax(np.min(power,axis=0)))
    if (np.min(power[:,k])<.008 or np.any(power[:,k]<.6*power.max(axis=1))
            or np.max(np.abs(np.angle(profiles[0][k]/profiles[1][k])))<.36):
        return
    return float(frequencies[k]), [float(np.angle(p[k])/(2*math.pi)) for p in profiles]


def _keys(obj,path,rows,first,tol):
    from .compat import action_curves
    from .previs_detail_gait import _key_channel
    owner = obj.id_data
    name = obj.path_from_id(path) if owner!=obj else path
    values = np.asarray(rows)
    for axis, value in enumerate(values[0]):
        getattr(obj,path)[axis] = value
    obj.keyframe_insert(path,frame=first)
    ad = owner.animation_data
    for c in action_curves(ad.action,ad.action_slot,require_slot=True):
        if c.data_path==name:
            channel = values[:,c.array_index]
            c.keyframe_points.clear()
            c.keyframe_points.insert(first,float(channel[0]))
            _key_channel(c,first,channel,tol)


def _path(center, clock, offset):
    # Plant at the midpoint of each stance. At the cropped ends continue
    # forward at the observed mean speed, instead of snapping to a stop.
    phase = (clock-offset)%2
    left = clock-phase-.55
    right = left+2
    t = np.minimum(phase/.9,1.)
    p = t**3*(10.-15*t+6*t*t)
    def at(u):
        sample = np.column_stack([np.interp(u,clock,a) for a in center.T])
        return sample+(u-np.clip(u,clock[0],clock[-1]))[:,None]*(center[-1]-center[0])/(clock[-1]-clock[0])
    return (1.-p[:,None])*at(left)+p[:,None]*at(right), np.sin(math.pi*t)**2


def _ease(values, radius):
    """Regularize jerk over one shot, preserving position and endpoint slope continuity."""
    line = np.linspace(values[0],values[-1],len(values))
    offset = values-line
    mirrored = np.concatenate((offset,-offset[-2:0:-1]))
    # Odd reflection avoids joining a cropped stride to a different phase.
    # In frequency space the third difference penalty is |1-exp(i*w)|^6.
    sine = np.sin(np.pi*np.fft.rfftfreq(len(mirrored)))
    penalty = (2*radius*sine)**6
    filtered = np.fft.irfft(np.fft.rfft(mirrored)/(1+penalty))
    return line+filtered[:len(values)]


def _stride(leg, shin, dx, d, arc, frames):
    """Solve thigh and shin pitch and hip height on a rigid two-edge sole."""
    if (not np.isfinite((dx,d,arc)).all() or not np.isfinite(shin).all()
            or np.max(abs(d))>.58*leg.height or np.max(abs(dx))>.14*leg.length):
        return
    # A soft knee at stance and free flexion in swing. Once the bend
    # fixes the relative pitches, each candidate pivot gives the equation
    # a*sin(pitch)+b*cos(pitch) = pivot-d for the forward foot position.
    radius = np.sqrt(leg.length**2-dx**2)
    bend = np.radians(8.+35.*arc)
    delta = np.arctan2(shin[1], -shin[2])-bend
    solutions = []
    for x,z,pivot,_ in leg.edges:
        a = radius + z*np.cos(delta) - x*np.sin(delta)
        b = x*np.cos(delta) + z*np.sin(delta)
        reach = a*a+b*b-(pivot-d)**2
        if np.any(reach<=0):
            return
        angle = np.arctan2(pivot-d,np.sqrt(reach))-np.arctan2(b,a)
        solutions.append((reach,angle))
    toe,heel = solutions
    alpha = np.where(toe[0]>=heel[0],toe[1],heel[1])
    # Smooth flexion separately. Reimpose the planted poses while
    # minimizing jerk, allowing the swing to absorb the correction.
    half = _ease(-.5*delta,.125*frames)
    direction = raw = alpha+.5*delta
    swing = np.minimum(5.*arc,1.)
    for _ in range(16):
        direction = _ease(raw+swing*(direction-raw),.065*frames)
    dx = _ease(dx,.065*frames)
    alpha,beta = direction+half,direction-half
    radius = np.sqrt(leg.length**2-dx**2)
    # Re-evaluate both corners after easing to keep the lowest on the floor.
    height = radius*np.cos(alpha) + np.maximum(*(
        z*np.cos(beta)-x*np.sin(beta) for x,z,_,_ in leg.edges))
    return dx,alpha,beta,height


def _support_height(steps):
    """Decline a stride if a moving foot would carry the person through swing."""
    # A steep hip roll or yaw can put the intended swing foot below
    # the planted sole. The inferred stride would then drag it forward.
    level = np.maximum(*(height for height,_ in steps))
    if any(np.any((arc>.2) & (level-height<.0016)) for height,arc in steps):
        return
    return level+.0016


def _travel(path, sigma):
    """Keep endpoints and constant velocity on short moving shots."""
    from .previs_prop_fit import smooth
    line = np.linspace(path[0],path[-1],len(path))
    filtered = smooth(path-line,sigma)
    return line+filtered-np.linspace(filtered[0],filtered[-1],len(path))


def _plan(rig, hips, inherited, camera, progress, axes, phase, freq, fps, floor, factor, poses):
    from mathutils import Quaternion, Vector
    from .previs_detail_gait import _Leg
    clock = phase + np.arange(len(hips))*freq/fps
    basis = Quaternion((0,0,1), math.atan2(axes[0,1],axes[0,0]))
    origins = (hips.mean(1)-camera)*factor+progress
    center = _travel(origins[:,:2],.060*fps)@axes.T
    points = (hips[:,:,:2]-hips[:,:,:2].mean(1,keepdims=True))*factor@axes.T+center[:,None]
    try:
        legs = [_Leg(rig,side) for side in ('left','right')]
    except ValueError:
        return
    plan = {}
    dz = hips[:,:,2]-hips[:,:,2].mean(1,keepdims=True)
    for k,leg in enumerate(legs):
        target, arc = _path(center,clock,k)
        target[:,0] += factor*leg.side*leg.width*(.65+.16*arc)
        # Place the transfer slightly behind the hips for toe-off.
        target[:,1] += factor*leg.half*.5
        dx,d = ((target-points[:,k])/factor).T
        shin = rig.data.bones[leg.shin.replace('_shin','_foot')].head_local-leg.knee
        stride = _stride(leg,shin,dx,d,arc,fps/freq)
        if stride is None:
            return
        dx,alpha,beta,height = stride
        plan[leg] = (dx,alpha,beta,height-dz[:,k],arc)
    # The longest leg bears the load. Allow the second one to lift freely.
    height = _support_height([item[-2:] for item in plan.values()])
    if height is None:
        return
    for leg,(dx,alpha,beta,_,_) in plan.items():
        for i in range(len(clock)):
            radius = math.sqrt(leg.length**2-dx[i]**2)
            axis = Vector((dx[i],-radius*math.sin(alpha[i]),-radius*math.cos(alpha[i])))
            upper = (leg.knee-leg.hip).rotation_difference(axis)
            lower = upper.inverted() @ Quaternion((1,0,0),-beta[i])
            for name, rotation in ((leg.thigh,inherited[i].inverted()@basis@upper),(leg.shin,lower)):
                bone = rig.pose.bones[name]
                rest = bone.bone.matrix_local.to_quaternion()
                q = rest.inverted()@rotation@rest
                values = poses.setdefault(name,[])
                if values and q.dot(values[-1])<0:
                    q.negate()
                values.append(q)
    delta = progress-camera*factor
    delta[:,:2] += center@axes-origins[:,:2]
    delta[:,2] = floor+(height-hips[:,:,2].mean(1))*factor
    return delta


def _editable(obj, extra_users=0):
    from . import previs_prop_scene as props
    ad = obj.animation_data
    return bool(not obj.library and not props._locked(obj) and ad and ad.action
                and not ad.nla_tracks and not ad.action.library
                and all(obj.type=='ARMATURE' and '.constraints[' in driver.data_path
                        and driver.data_path.endswith('].influence') for driver in ad.drivers)
                and not ad.action.get('octap_local_edits')
                and ad.action.users-int(ad.action.use_fake_user)<=1+extra_users)


def _ankle_track(rows, fps):
    """Carry the original local foot roll without inheriting exposure jitter."""
    from .previs_prop_fit import smooth
    values = np.array(rows,dtype=float)
    # Consecutive quaternions may represent the same rotation as q or -q.
    dots = np.sum(values[1:]*values[:-1],axis=1)
    signs = np.cumprod(np.where(dots<0.,-1.,1.))
    values[1:] *= signs[:,None]
    values = smooth(values,.09*fps)
    norms = np.linalg.norm(values,axis=1,keepdims=True)
    if np.isfinite(norms).all() and norms.min()>1.e-6:
        return values/norms



def _smooth_upper(values, fps, radius, rotation=False):
    """Keep endpoint timing and avoid attenuating deliberate fast turns."""
    original = np.asarray(values,dtype=float)
    if len(original)<6:
        return original
    if rotation:
        dots = np.sum(original[1:]*original[:-1], axis=1)
        original = original*np.r_[1., np.cumprod(np.where(dots<0.,-1.,1.))][:,None]
    filtered = np.array([_ease(col, radius*fps) for col in original.T]).T
    if rotation:
        lengths = np.linalg.norm(filtered,axis=1,keepdims=True)
        if np.any(lengths<1e-6):
            return None
        filtered /= lengths
        if np.max(np.linalg.norm(filtered-original,axis=1))>.09:
            return None
    elif np.max(np.linalg.norm(filtered-original,axis=1))>.04:
        return None
    return filtered

def _free_swing(actor, phase, freq, fps):
    """Add counter-swing only to a lowered, otherwise motionless free arm."""
    from mathutils import Quaternion, Vector
    name = actor['arm']
    if not name:
        return
    bone = actor['rig'].pose.bones[name]
    wrist = np.asarray(actor['wrist'])
    if (bone.rotation_mode!='QUATERNION' or any(bone.lock_rotation)
            or np.max(wrist[:,2])>-.34 or np.ptp(wrist[:,1])>.115):
        return
    axis = bone.bone.matrix_local.to_quaternion().inverted() @ Vector((1.,0.,0.))
    poses = actor['pose'][name] = []
    for i,original in enumerate(actor['arm_poses']):
        clock = phase+i*freq/fps-int(name.startswith('right'))
        rotation = Quaternion(axis,.155*math.sin(math.pi*(clock-.35)))@original
        if poses and rotation.dot(poses[-1])<0:
            rotation.negate()
        poses.append(rotation)


def install(scene,data,shot,entries):
    from . import previs_prop_scene as props
    rows=shot.get('held_props',())
    street=shot.get('street_context') or {}
    first,last=shot['first']+1,shot['end']
    fps=float(data['fps'])
    if (len(rows)!=2 or len(shot.get('actors',()))!=2 or shot.get('contact_groups')
            or rows[0].get('actor')==rows[1].get('actor') or shot.get('detail_view')
            or not street.get('road') or not street.get('facade') or street.get('fence')
            or last-first<1.6*fps or last-first>18*fps or data.get('block_model')!='REFERENCE'
            or any(row.get('kind')!='umbrella' or not row.get('posture',{}).get('paired_shaft')
                   or row['posture'].get('standing') or row['posture'].get('seated')
                   or row.get('confidence',0)<.7 or row['first']!=first or row['last']!=last for row in rows)):
        return
    result=rhythm(rows,fps,data['height'])
    if not result:
        return
    freq,phases=result
    camera=props._camera(scene,shot)
    if not camera or camera.parent or camera.constraints or camera.get('octap_walk_rate'):
        return
    ad = camera.animation_data
    lens_ad = camera.data.animation_data
    paired_slot = int(bool(ad and lens_ad and lens_ad.action==ad.action and lens_ad.action_slot!=ad.action_slot))
    if not _editable(camera,paired_slot) or camera.data.type!='PERSP':
        return
    scene.frame_set(first)
    ground=[o for o in scene.objects if o.type=='MESH' and not o.hide_render and
            (str(o.get('octap_set_asset','')).endswith('/ground') or
             (str(o.get('octap_blockout_shot'))==str(shot['id']) and o.name.split('.')[0]=='地面'))]
    if len(ground)!=1:
        return
    floor=max((ground[0].matrix_world@v.co).z for v in ground[0].data.vertices)
    actors=[]
    for row in rows:
        rig=props._carrier(scene,shot,row)
        key=next((e['key'] for e in entries if e['new'] and e['summary']['id']==str(row['id'])
                  and e['summary']['shot']==str(shot['id'])),None)
        if not key or not rig or rig.get('octap_generated_custom_cast') or rig.get('octap_block_preset')!='REFERENCE':
            return
        controls=props._controls(scene,key)
        if rig.parent!=controls.get('offset') or not rig.parent or rig.get('octap_custom_character'):
            return
        if (not _editable(rig) or rig.get('octap_previs_initial_action') or rig.get('octap_sparse_action')
                or any(abs(s-1.)>1e-4 for s in rig.scale)):
            return
        bones=rig.pose.bones
        for side in ('left','right'):
            for suffix in ('thigh','shin','foot','toe'):
                p=bones.get(side+'_'+suffix)
                if not p or p.constraints or p.rotation_mode!='QUATERNION' or any(p.lock_rotation):
                    return
        channels={v:[] for k,v in controls.items() if k in ('root','offset') or k.startswith('pole')}
        arm=next((s+'_upper_arm' for s in ('left','right') if s not in row['hands']),None)
        actors.append(dict(rig=rig,controls=controls,channels=channels,hips=[],inherited=[],
                           upper={},prop_angles=[],key=key,arm=arm,arm_poses=[],wrist=[],
                           ankles={s+'_'+part:[] for s in ('left','right') for part in ('foot','toe')}))
    positions=[]
    locations=[]
    for f in range(first,last+1):
        scene.frame_set(f)
        if scene.camera!=camera or abs(camera.matrix_world.col[2].z)>.35:
            return
        positions.append(tuple(camera.matrix_world.translation))
        locations.append(tuple(camera.location))
        for a in actors:
            rig=a['rig']; m=rig.matrix_world; bones=rig.pose.bones
            if rig.hide_render:
                return
            parent=bones['left_thigh'].parent
            a['inherited'].append((m@parent.matrix@parent.bone.matrix_local.inverted()).to_quaternion())
            a['hips'].append([(m@bones[side+'_thigh'].head)[:]for side in ('left','right')])
            view=camera.matrix_world.inverted()@m
            lens=data['width']*camera.data.lens/camera.data.sensor_width
            for side in ('left','right'):
                ankle=view@bones[side+'_shin'].tail
                if ankle.z>=-.1:
                    return
                y=data['height']*.5+data['width']*camera.data.shift_y+ankle.y*lens/ankle.z
                if y<1.02*data['height']:
                    return
            for name in ('head','neck','spine','chest','upper_chest','left_shoulder','right_shoulder',
                         'left_forearm','right_forearm','left_hand','right_hand','left_palm','right_palm',
                         'left_upper_arm','right_upper_arm'):
                bone=bones.get(name)
                if bone and bone.rotation_mode=='QUATERNION' and not any(bone.lock_rotation):
                    a['upper'].setdefault(name,[]).append(tuple(bone.rotation_quaternion))
            root=a['controls']['root']
            if root.rotation_mode=='QUATERNION':
                a['prop_angles'].append(tuple(root.rotation_quaternion))
            for name,values in a['ankles'].items():
                values.append(tuple(bones[name].rotation_quaternion))
            if a['arm']:
                arm=bones[a['arm']]
                forearm=bones[a['arm'].replace('upper_arm','forearm')]
                a['wrist'].append(tuple(forearm.tail-arm.head))
                a['arm_poses'].append(arm.rotation_quaternion.copy())
            for ctrl,vals in a['channels'].items():
                vals.append(ctrl.location[:])
    cam=np.asarray(positions)
    across=np.array(camera.matrix_world.col[0][:2])
    across/=np.linalg.norm(across)
    axes=np.array([across,[-across[1],across[0]]])
    if (cam[0,:2]-cam[-1,:2])@axes[1]<.12:
        return
    distances=[]
    for a in actors:
        a['hips']=np.asarray(a['hips'])
        # Neutral hip height of the upright REFERENCE mannequin, in metres.
        distances.append(np.median(cam[:,2]-a['hips'][:,:,2].mean(1))+.87)
    # Scale uniformly about the camera. This reconciles separate depth
    # estimates on a shared floor without changing each silhouette.
    level=np.mean(distances)
    if not 1.<level<1.9 or np.max(np.abs(level/np.asarray(distances)-1.))>.17:
        return
    path=np.mean([(a['hips'].mean(1)-cam)*(level/dist) for a,dist in zip(actors,distances)],axis=0)
    progress=cam.copy()
    # Keep the tracked zoom and framing, adding the common translation
    # unconstrained by person-only projection. The cropped stride is a prior.
    # Estimate framing from the low-frequency drift. Individual steps and
    # repeated exposures must not drive the background.
    travel=(np.arange(len(cam))*freq*.46/fps)[:,None]*axes[1]
    progress[:,:2]=cam[0,:2]-travel-_travel(path[:,:2],.12*fps)+path[0,:2]
    progress[:,2]+=floor+level-np.median(cam[:,2])
    for a,distance,phase in zip(actors,distances,phases):
        a['scale']=float(level/distance)
        a['pose']={name:_ankle_track(values,fps) for name,values in a['ankles'].items()}
        if any(track is None for track in a['pose'].values()):
            return
        a['delta']=_plan(a['rig'],a['hips'],a['inherited'],cam,progress,axes,phase,freq,fps,floor,a['scale'],a['pose'])
        if a['delta'] is None:
            return
        _free_swing(a,phase,freq,fps)
    # The torso and prop share the actor's travel. Regularize their relative
    # motion together only on a repeating conversion cadence. Do not smooth
    # the parent offset or the solved feet will lift off the floor.
    ticks=np.unique(shot.get('repeated_exposures',()))
    if len(ticks)>=3 and np.all(np.diff(ticks)>1) and np.median(np.diff(ticks))<=fps*.35:
        corrections=[]
        for a in actors:
            pose={n:_smooth_upper(a['pose'].get(n,vals),fps,.075,True) for n,vals in a['upper'].items()}
            rotation=_smooth_upper(a['prop_angles'],fps,.075,True) if a['prop_angles'] else None
            center=a['hips'].mean(axis=1)
            shifts={ctrl:_smooth_upper(np.asarray(vals)-center,fps,.11)
                    for ctrl,vals in a['channels'].items() if ctrl!=a['controls'].get('offset')}
            if (any(v is None for v in (*pose.values(),*shifts.values()))
                    or (a['prop_angles'] and rotation is None)):
                break
            corrections.append((pose,rotation,{c:center+v for c,v in shifts.items()}))
        if len(corrections)==len(actors):
            for a,(pose,rotation,channels) in zip(actors,corrections):
                a['pose'].update(pose)
                if rotation is not None:
                    a['rotation']=rotation
                a['channels'].update(channels)
    for a in actors:
        rig=a['rig']
        for name,poses in a['pose'].items():
            _keys(rig.pose.bones[name],'rotation_quaternion',poses,first,.00003)
        if 'rotation' in a:
            _keys(a['controls']['root'],'rotation_quaternion',a['rotation'],first,.00002)
        for ctrl,values in a['channels'].items():
            ctrl.scale*=a['scale']
            _keys(ctrl,'location',np.asarray(values)*a['scale']+a['delta'],first,.00015)
    _keys(camera,'location',np.asarray(locations)+progress-cam,first,.00015)
    camera['octap_walk_rate']=freq
    for a in actors:
        entry=next(e for e in entries if e['key']==a['key'])
        entry['digest']=props._signature(a['controls'],[a['rig']])
    return freq
