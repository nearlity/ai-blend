"""Small positive clearance on generated, continuously observed FK performers."""
import numpy as np

from .compat import action_curves
from .previs_block_motion import align
from .previs_finish_ground import LEGS, _floor, _insert
from .previs_floor_contact import observed_points
from .previs_limb_ground import solve_chain
from .previs_sole_guard import _local_quaternions
from .previs_source_joints import observations


def _feet(rig):
    # Include twist/segment groups reparented to canonical shins and feet.
    sides = {'left_'+n:0 for n in ('shin','foot','toe')}
    sides.update({'right_'+n:1 for n in ('shin','foot','toe')})
    for obj in rig.children:
        if obj.type != 'MESH' or obj.find_armature() != rig:
            continue
        groups = {}
        for group in obj.vertex_groups:
            b = rig.data.bones.get(group.name)
            while b and b.name not in sides:
                b = b.parent
            if b:
                groups[group.index] = sides[b.name]
        if not groups:
            continue
        ids = [[], []]
        for vertex in obj.data.vertices:
            weight = [0., 0.]
            for link in vertex.groups:
                if link.group in groups:
                    weight[groups[link.group]] += link.weight
            for side in (0, 1):
                if weight[side] > .5:
                    ids[side].append(vertex.index)
        if any(ids):
            yield obj, ids


def _gap(graph, meshes, floor, axis, limits):
    low = np.full(2, np.inf)
    for mesh, ids in meshes:
        obj = mesh.evaluated_get(graph)
        if obj.hide_render or len(obj.data.vertices) != len(mesh.data.vertices):
            continue
        xyz = np.empty(3 * len(obj.data.vertices), np.float32)
        obj.data.vertices.foreach_get('co', xyz)
        matrix = np.asarray(obj.matrix_world)
        for side, group in enumerate(ids):
            if not group:
                continue
            pts = xyz.reshape(-1,3)[group] @ matrix[:3,:3].T + matrix[:3,3]
            point = pts[pts[:,2].argmin()]
            # The instep, heel and toes bound the usable closing distance.
            edge = pts[pts[:,2] <= point[2]+.095] @ axis
            limits[side,0] = min(limits[side,0], edge.min())
            limits[side,1] = max(limits[side,1], edge.max())
            ground = floor.at(point[None])[0]
            if np.isfinite(ground):
                low[side] = min(low[side], point[2]-ground)
    return low


def _exposures(count, holds):
    group = np.ones(count, dtype=int)
    for i in holds:
        if 0 < i < count:
            group[i] = 0
    return group.cumsum()-1


def _lift(gap, fps, holds):
    # Bound correction velocity on distinct exposures.
    group = _exposures(len(gap), holds)
    need = np.zeros(group[-1]+1)
    np.maximum.at(need, group, .001-gap)
    lift = need.copy()
    step = .18/max(fps, 1.)
    for order in (range(1,len(lift)), range(len(lift)-2,-1,-1)):
        for i in order:
            lift[i] = max(lift[i], lift[i-order.step]-step)
    smooth = np.convolve(np.pad(lift,2,mode='edge'),np.array([1,2,3,2,1])/9.,mode='valid')
    return np.maximum(need, smooth)[group]


def _landing_drop(obs, gaps, fps, holds):
    """Measure both sole corrections on independently observed bilateral landings."""
    group = _exposures(len(gaps), holds)
    ids = np.flatnonzero(np.r_[True, np.diff(group)])
    ankles = obs[ids,15:17,:2]
    hips = obs[ids,11:13]
    spans = ankles[:,:,1]-hips[:,:,1]
    lengths = spans[(hips[:,:,2] >= .6) & np.isfinite(spans) & (spans > 0)]
    if len(ids) < 3 or not len(lengths):
        return np.zeros_like(gaps)
    leg = np.median(lengths)
    y = ankles[:,:,1]
    radius = max(1,round(.16*fps))
    peak = np.lib.stride_tricks.sliding_window_view(
        np.pad(y, ((radius,radius),(0,0)),mode='edge'), 2*radius+1, axis=0).max(-1)
    speed = np.linalg.norm(np.gradient(ankles, ids/fps, axis=0),axis=2)
    still = ((peak-y < .055*leg) & (speed < 1.65*leg)
             & (spans > .6*leg) & (hips[:,:,2] >= .6)).all(1)
    still &= (np.abs(y[:,0]-y[:,1]) < .06*leg)
    width = ankles[:,0,0]-ankles[:,1,0]
    wide = np.abs(width) > .35*leg
    together = (np.abs(width) >= .07*leg) & (np.abs(width) < .25*leg)
    low = gaps[ids].min(1)
    high = gaps[ids].max(1)
    # Shorter legs can leave *both* feet clear of the floor after retargeting.
    # Accept this only for level, well-observed ankles after a measured fall.
    still &= (obs[ids,15:17,2] >= .6).all(1)
    contact = still & ((wide & (low <= .060) & (high < .105))
                       | (together & (low <= .040) & (high < .075)))
    weight = np.zeros(len(ids))
    for start,end in np.flatnonzero(np.diff(np.r_[False,contact,False])).reshape(-1,2):
        # A stationary wide pose alone is not a landing. Require an earlier
        # exposure with both soles clear and both observed ankles higher.
        prior = slice(max(0,start-round(.35*fps)),start)
        descent = (y[start:end].max(0)-y[prior] > .035*leg).all(1)
        if together[start]:
            # Feet together can also be a passing step. Require the two
            # ankles to have converged from a wider, uncrossed flight.
            descent &= width[prior]*np.sign(width[start]) > .35*leg
            if np.any(width[start:end]*width[start] <= 0):
                continue
        if end-start < 2 or not np.any((low[prior] > max(.022, low[start:end].min()+.010)) & descent):
            continue
        distance = np.minimum(np.arange(1,end-start+1), np.arange(end-start,0,-1))
        weight[start:end] = np.minimum(1.,distance/max(1,round(.07*fps)))
    from .previs_custom_reach import _cycles
    if _cycles(obs) is not None:
        # Preserve measured flight. The outside ankle still slides laterally
        # on a wide landing, so check descent separately from horizontal speed.
        for start,end in np.flatnonzero(np.diff(np.r_[False,weight>0,False])).reshape(-1,2):
            if wide[start] and start>0:
                target = np.max(y[start:end],axis=0)
                for i in range(start-1,max(-1,start-1-round(.09*fps)),-1):
                    if (abs(width[i]) < .80*abs(width[start]) or high[i]>.103 or low[i]>.085
                            or np.max(target-y[i])>.083*leg or np.any(y[i]>y[i+1]+.01*leg)):
                        break
                    weight[i] = .85 if start-i==1 else .42
                weight[start] = 1.
            if together[start] and len(ids)-end <= round(.12*fps):
                # At a cut there need not be another airborne sample. Keep
                # the observed closing stance while the shoe line stays level.
                for i in range(end,len(ids)):
                    if (not together[i] or np.max(abs(y[i]-y[end-1]))>.025*leg
                            or abs(width[i]-width[end-1])>.045*leg or high[i]>.085):
                        break
                    weight[i] = 1.
                if weight[-1]:
                    weight[end-1] = 1.
        # Ease into the first measured touch instead of switching the pelvis
        # correction on at the speed threshold. Already airborne feet stay clear.
        for start in np.flatnonzero(np.diff(np.r_[False,weight>0])==1):
            if start and wide[start] and weight[start]>.50:
                weight[start-1] = .40*weight[start]
    # Leave clearance for small skin deformations and subsequent curve reduction.
    return weight[group,None] * np.maximum(0.,gaps-.005)


def _close_step(obs, drops, limits, axes, holds):
    """Approach only confirmed two-foot contacts. Keep a visible shoe margin."""
    group = _exposures(len(obs), holds)
    ids = np.flatnonzero(np.r_[True, np.diff(group)])
    ankles = obs[ids,15:17]
    span = np.maximum(1.,(ankles[:,:,1]-obs[ids,11:13,1]).mean(1))
    width = np.nan_to_num((ankles[:,0,0]-ankles[:,1,0])/span)
    landed = (drops[ids].max(1) > 0.) & (np.abs(width) < .25)
    approach = np.r_[landed[1:] & (width[1:]*width[:-1]>0)
                     & (np.abs(width[1:]) < np.abs(width[:-1])), False]
    valid = (landed|approach) & (np.abs(width) > .07) & (ankles[:,:,2].min(1) >= .6)
    scale = valid*np.clip((.34-np.abs(width))/.17,0.,1.)
    side = np.sign(width[group])
    left = limits[:,0,0]-limits[:,1,1]
    right = limits[:,1,0]-limits[:,0,1]
    clear = np.where(side>0,left,right)
    # Open a small existing shoe overlap, but never separate crossed legs.
    travel = np.where(clear > -.035, np.clip((clear-.009)*.48, -.016, .032), 0.)
    return axes*(side*travel*scale[group])[:,None]


def _approach(width, obs, limits, axes, meters, holds):
    """Correct early opening while the shoes are separated, including at a cut."""
    group = _exposures(len(obs), holds)
    ids = np.flatnonzero(np.r_[True, np.diff(group)])
    signed = obs[ids,15,0]-obs[ids,16,0]
    side = np.sign(signed)
    predicted = (limits[ids,0].mean(1)-limits[ids,1].mean(1))*side
    clear = np.where(side>0,limits[ids,0,0]-limits[ids,1,1],limits[ids,1,0]-limits[ids,0,1])
    delta = .5*(predicted-abs(signed)*meters[ids])
    travel = np.clip(delta,0.,np.clip(.48*(clear-.014),0.,.068))
    travel *= np.clip((.66-width[ids])/.24,0.,1.)*np.clip((width[ids]-.16)/.08,0.,1.)
    travel[meters[ids]<=0] = 0.
    return axes*(side*travel)[group,None]


def _reach_lift(obs, projected, joints, meters, lift, leg_drop, holds, fps):
    """Share a high reach with both loaded knees, preserving both ankle targets."""
    # A straight arm cannot satisfy a longer source skeleton. Only use the
    # remaining extension if hip, shoulder and wrist reprojections allow it.
    valid = ((obs[:,[0,5,6,7,8,9,10,11,12],2].min(1) > .6)
             & (obs[:,9:11,1].max(1) < obs[:,0,1]) & (meters > 0.))
    raw = obs[:,[11,12,5,6,9,10],1]
    errors = (projected-raw)*meters[:,None]-lift[:,None]
    height = (obs[:,15:17,1]-obs[:,11:13,1]).mean(1)*meters
    # A balanced reprojection fit gives the hips two votes, including the
    # change in the adjacent knees. Do not trade the entire crouch for height.
    rise = (errors.sum(1)+errors[:,:2].sum(1))/8.
    rise = np.minimum(rise,errors[:,:2].mean(1)+.09*height)
    hip,knee,ankle = np.moveaxis(joints,2,0)
    a = np.linalg.norm(knee-hip,axis=2)
    b = np.linalg.norm(ankle-knee,axis=2)
    reach2 = a*a+b*b+2*a*b*np.cos(np.deg2rad(15.))
    vertical = np.sqrt(np.maximum(0.,reach2-np.sum((hip[:,:,:2]-ankle[:,:,:2])**2,axis=2)))
    spare = np.maximum(0.,(vertical-hip[:,:,2]+ankle[:,:,2]-leg_drop).min(1))
    valid &= (errors[:,4:].min(1)>0.) & (errors[:,2:4].mean(1)>0.)
    group = _exposures(len(obs),holds)
    ids = np.flatnonzero(np.r_[True,np.diff(group)])
    cap = np.full(len(ids),np.inf)
    np.minimum.at(cap,group,np.where(valid,spare,0.))
    fitted = np.where(valid[ids],np.maximum(rise[ids],0.),0.)
    # Ease into the available range over real exposures, not duplicate frames.
    radius = max(1,round(.055*fps))
    kernel = np.r_[1:radius+2,radius:0:-1]
    smooth = np.convolve(np.pad(fitted,radius,mode='edge'),kernel/kernel.sum(),'valid')
    fitted = np.minimum(smooth,cap)
    # Respect the tighter reach on either side of a fast change in stance.
    for order in (range(1,len(ids)),range(len(ids)-2,-1,-1)):
        for i in order:
            j = i-order.step
            fitted[i] = min(fitted[i],fitted[j]+.6*abs(ids[i]-ids[j])/fps)
    return fitted[group]


def _lower_leg(hip, knee, ankle, amount, offset=None):
    # Keep the selected ankle target and the original bend plane. Stop
    # before full extension instead of moving the pelvis or scaling the leg.
    a, b = np.linalg.norm(knee-hip), np.linalg.norm(ankle-knee)
    reach2 = a*a+b*b+2*a*b*np.cos(np.deg2rad(12.))
    if offset is None:
        offset = np.zeros(3)
    vertical = np.sqrt(max(0.,reach2-np.sum((ankle[:2]+offset[:2]-hip[:2])**2)))
    if amount >= 0.:
        amount = min(amount, vertical-(hip[2]-ankle[2]))
        if amount < 0.:
            return None
    if abs(amount) <= .0005 and np.linalg.norm(offset) <= .0005:
        return None
    down = offset + np.array([0.,0.,-amount])
    return solve_chain(hip,knee,ankle,ankle+down,knee+.5*down,ankle[2]-amount)


def _settle(scene, rig, frames, drops, steps):
    keys = []
    for i,side in np.argwhere((abs(drops) > .0005) | (np.linalg.norm(steps,axis=1,keepdims=True) > .0005)):
        bones = [rig.pose.bones.get(name) for name in LEGS[side]]
        if (any(not b or b.constraints or b.rotation_mode!='QUATERNION' for b in bones)
                or bones[1].parent != bones[0] or bones[2].parent != bones[1]):
            continue
        frame = int(frames[i])
        scene.frame_set(frame)
        hip,knee,ankle = [np.array(rig.matrix_world @ b.head) for b in bones]
        solved = _lower_leg(hip,knee,ankle,drops[i,side],steps[i]*(2*side-1))
        if solved is None:
            continue
        middle,end = solved
        rotation = align(knee-hip,middle-hip), align(ankle-knee,end-middle)
        keys.append((frame,None,list(zip(bones,_local_quaternions(rig,bones,rotation)))))
    if keys:
        _insert(rig,keys,write_root=False)
    return len(keys)


def apply(context, generated, data):
    """Called before remember_generated. Skip partial, held, coupled or sparse actions."""
    scene = context.scene
    frame, sub = scene.frame_current, scene.frame_subframe
    reports = []
    try:
        for rig in generated:
            if (rig.type!='ARMATURE' or not rig.get('octap_generated_custom_cast') or rig.parent
                    or not rig.get('octap_previs_cast_scale') or rig.constraints
                    or rig.get('octap_previs_detail_anchor') or rig.get('octap_previs_door_hand')):
                continue
            sid = str(rig.get('octap_previs_shot_id'))
            shot = next((s for s in data['shots'] if str(s['id']) == sid), None)
            if (not shot or len(shot.get('actors',()))!=1 or shot.get('held_props')
                    or shot.get('contact_groups') or (shot.get('stage_roles') or {}).get('status')=='accepted'):
                continue
            actor = shot['actors'][0]
            if any(actor.get(k) for k in ('support','schematic','complete_partial','hand_supports')):
                continue
            hips = rig.data.bones.get('hips')
            ad = rig.animation_data
            if not hips or hips.parent or not ad or not ad.action or ad.nla_tracks or ad.drivers:
                continue
            frames = np.arange(shot['first']+1, shot['end']+1)
            curves = {c.array_index:c for c in action_curves(ad.action,ad.action_slot)
                      if c.data_path=='pose.bones["hips"].location' and not c.mute and not c.modifiers}
            if (len(frames)<8 or len(curves)!=3 or any(len(c.keyframe_points)!=len(frames)
                    or not np.allclose([p.co.x for p in c.keyframe_points],frames,atol=.002,rtol=0) for c in curves.values())):
                continue
            obs = observations(shot,actor,(data['width'],data['height']),data['fps'])
            if obs is None or len(obs)!=len(frames) or not observed_points(obs[:,15:17],data['width'],data['height'],.6,.005).all():
                continue
            scene.frame_set(int(frames[0]))
            floor = _floor(scene,sid,{})
            if not floor.surface:
                continue
            meshes = list(_feet(rig))
            if not meshes:
                continue
            gaps = []
            limits = np.tile([np.inf,-np.inf],(len(frames),2,1))
            axes = np.zeros((len(frames),3))
            meters = np.zeros(len(frames))
            from .previs_custom_reach import _cycles
            cycles = _cycles(obs)
            reach = (cycles is not None and rig.get('octap_custom_raised_samples')
                     and all(rig.pose.bones.get(name) for name in
                             ('left_upper_arm','right_upper_arm','left_hand','right_hand')))
            if reach:
                from bpy_extras.object_utils import world_to_camera_view
                joints = np.zeros((len(frames),2,3,3))
                projected = np.zeros((len(frames),6))
            for i,f in enumerate(frames):
                scene.frame_set(int(f))
                if scene.camera:
                    axes[i,:2] = np.array(scene.camera.matrix_world)[:2,0]
                    axes[i] /= max(1.e-6,np.linalg.norm(axes[i]))
                    cam = scene.camera
                    if cam.data.type=='PERSP' and cam.data.sensor_fit=='HORIZONTAL':
                        depth = -(cam.matrix_world.inverted() @ rig.matrix_world @ rig.pose.bones['hips'].head).z
                        meters[i] = depth*cam.data.sensor_width/(data['width']*cam.data.lens)
                        if reach:
                            def head(name):
                                return rig.matrix_world @ rig.pose.bones[name].head
                            joints[i] = [[tuple(head(name)) for name in chain] for chain in LEGS]
                            names = (LEGS[0][0], LEGS[1][0], 'left_upper_arm', 'right_upper_arm',
                                     'left_hand', 'right_hand')
                            projected[i] = [(1.-world_to_camera_view(scene,cam,head(name)).y)*data['height']
                                            for name in names]
                if rig.hide_render or rig.hide_viewport:
                    break
                gaps.append(_gap(context.evaluated_depsgraph_get(), meshes, floor, axes[i], limits[i]))
            gaps = np.asarray(gaps)
            if len(gaps)!=len(frames) or not np.isfinite(gaps).all() or gaps.min()<-.055:
                continue
            gap = gaps.min(1)
            holds = shot.get('repeated_exposures') or ()
            lift = (_lift(gap,data['fps'],holds) if np.count_nonzero(gap<-.002)>=2
                    else np.zeros_like(gap))
            drops = _landing_drop(obs, gaps+lift[:,None], data['fps'], holds)
            # Share the common height error between the pelvis and both legs.
            # Never move the pelvis farther than the lower shoe can travel.
            common = drops.min(1)*(.94 if cycles is not None else 1./3.)
            lift -= common
            steps = _close_step(obs,drops,limits,axes,holds)
            if cycles is not None:
                approach = _approach(cycles,obs,limits,axes,meters,holds)
                take = np.linalg.norm(approach,axis=1)>np.linalg.norm(steps,axis=1)
                steps[take] = approach[take]
            # Wide landings may exhaust one leg's reach. Lower the pelvis
            # slightly and flex the loaded leg by the same amount. Both
            # chains must be writable or the support foot could sink.
            balance = np.zeros(len(frames))
            if cycles is not None and all(
                    (b:=rig.pose.bones.get(name)) and not b.constraints and b.rotation_mode=='QUATERNION'
                    and (not k or b.parent==rig.pose.bones.get(chain[k-1]))
                    for chain in LEGS for k,name in enumerate(chain)):
                wide = (cycles>.78) & (drops.min(1)>.001)
                balance[wide] = np.clip(np.ptp(drops[wide],axis=1)-.009,0.,.029)
                lift -= balance
                if reach:
                    rise = _reach_lift(obs,projected,joints,meters,lift,drops-(common+balance)[:,None],holds,data['fps'])
                    rise[np.linalg.norm(steps,axis=1)>.0005] = 0.
                    balance -= rise
                    lift += rise
            count = _settle(scene,rig,frames,drops-(common+balance)[:,None],steps)
            if count:
                rig['octap_custom_stance_frames'] = count
            elif not lift.any():
                continue
            direction = np.linalg.inv(np.array((rig.matrix_world @ hips.matrix_local).to_3x3()))[:,2]
            for axis, curve in curves.items():
                for p,delta in zip(curve.keyframe_points, lift*direction[axis]):
                    if delta:
                        p.co.y += delta
                        p.handle_left.y += delta
                        p.handle_right.y += delta
                curve.update()
            rig.update_tag()
            rig['octap_custom_sole_lift_m'] = float(lift.max())
            reports.append((rig.name,float(gap.min()),float(lift.max())))
    finally:
        scene.frame_set(frame,subframe=sub)
    return reports
