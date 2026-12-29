"""Frame the factory character's articulated legs using close-up source observations."""
import json
from pathlib import Path

import numpy as np

from .base_bodies import NAMES
from .previs_detail_back import _aim, _rotation
from .previs_detail_hand import _rig_points, _unit


def _measure(contour):
    low, high = contour.min(0), contour.max(0)
    width, height = high-low
    cuff = contour[contour[:, 1] <= low[1]+.23*height, 0]
    cuff_x = .5*(cuff.min()+cuff.max())
    # A shoe entering from a side may have its ankle still outside the image.
    clipped = (cuff.max() < .045 or cuff.min() > .955)
    centre_x = cuff_x if clipped else .8*cuff_x+.2*(low[0]+width*.5)
    sole = contour[np.abs(contour[:, 0]-centre_x) < max(.24*width,.025), 1]
    bottom = sole.max() if len(sole) else high[1]
    gauge = np.clip(np.ptp(cuff)*1.12, .27*width, .74*width)
    direction = ((low[0]+width*.5)-cuff_x)/max(.01,width*.38)
    return np.array([centre_x,bottom,gauge,direction,float(clipped)])


def _heel_roll(contours, samples, aspect):
    """Recover rocking about a planted heel from a single side-on silhouette."""
    direction = np.median(samples[:,3])
    if len(samples) < 8 or abs(direction)*.38 < .15:
        return None
    sign = np.sign(direction)
    ticks, angles, anchors = [], [], []
    for t, contour in enumerate(contours):
        x,y = contour.T
        span = np.ptp(x)
        if x.min() <= .02 or x.max() >= .98 or span < .12 or samples[t,3]*sign < .2:
            continue
        u = .5+sign*(x-(x.max()+x.min())*.5)/span
        ends = []
        for lo,hi in ((.06,.24),(.75,.95)):
            keep = np.flatnonzero((u >= lo) & (u <= hi))
            if not len(keep):
                keep = np.flatnonzero((u >= lo-.08) & (u <= hi+.08))
            if len(keep):
                ends.append(keep[np.argmax(y[keep])])
        if len(ends) != 2:
            continue
        heel,toe = ends
        dx = abs(x[heel]-x[toe])
        if dx < .43*span:
            continue
        ticks.append(t)
        angles.append(np.degrees(np.arctan2((y[heel]-y[toe])*aspect,dx)))
        anchors.append([x.min()+(.14 if sign>0 else .86)*span,y[heel]])
    if len(ticks) < .7*len(samples) or max(np.diff(ticks)) > 4:
        return None
    # Do not pin a travelling foot or extrapolate past a long occlusion.
    spread = np.ptp(np.percentile(anchors,[10,90],axis=0),axis=0)
    if ticks[0]>2 or ticks[-1]<len(samples)-3 or spread.max()>.08:
        return None
    slope = np.interp(np.arange(len(samples)),ticks,angles)
    median = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(slope,2,mode='edge'),5),axis=1)
    clean = np.convolve(np.pad(median,2,mode='edge'),np.array([1,2,3,2,1])/9,'valid')
    lift = np.clip(clean-np.percentile(clean,10)-.6,0.,25.)
    if np.percentile(lift,90)<6.:
        return None
    return sign, np.median(anchors,axis=0), sign*lift


def _tracks(shot):
    tracks = []
    for row in json.loads(Path(shot['footwear_detail']).read_text('utf8')):
        contours = np.asarray(row['contours'])
        samples = np.array([_measure(points) for points in contours])
        if not len(samples):
            continue
        padded = np.pad(samples, ((2,2),(0,0)), mode='edge')
        smoothed = np.median(np.stack([padded[i:i+len(samples)] for i in range(5)]),axis=0)
        samples[:, :2] = .65*samples[:, :2]+.35*smoothed[:, :2]
        complete = samples[:,4] < .5
        samples[:,2] = np.median(samples[complete if complete.any() else slice(None),2])
        tracks.append(dict(start=row['start'],end=row['start']+len(samples),samples=samples,contours=contours,
                           color=np.asarray(row['color']),size=float(np.median(np.prod(np.ptp(contours,axis=1),axis=1)))))
    return tracks


def _owners(data, index):
    shot = data['shots'][index]
    places = {str(v['shot']):v.get('place') for v in (data.get('scene_continuity') or {}).get('views',[])}
    adjacent = []
    for step in (-1,1):
        j = index+step
        while 0 <= j < len(data['shots']):
            other = data['shots'][j]
            if places.get(str(other['id'])) != places.get(str(shot['id'])):
                break
            if not other.get('footwear_detail'):
                ids = [str(a.get('display_color_id') or a.get('color_id') or a['id'])
                       for a in other['actors'] if not a.get('schematic')]
                if ids:
                    adjacent.append(list(dict.fromkeys(ids)))
                break
            j += step
    primary = []
    if len(adjacent)==2:
        common = [p for p in adjacent[0] if p in adjacent[1]]
        if len(common)==1:
            primary = common
    actual = [str(a.get('color_id') or a['id']) for a in shot['actors'] if not a.get('schematic')]
    neighbors = [p for row in adjacent for p in row]
    return list(dict.fromkeys(primary+(neighbors+actual if primary else actual+neighbors)+['0']))


def _mask_observed_legs(made, sides):
    # A reversible mask on the existing skinned body also handles entrances.
    # It leaves all rest vertices, skin weights, bones and materials intact.
    names = {NAMES[i+side] for side in sides for i in (1,4,7,10)}
    for mesh in made['objects']:
        if mesh.type != 'MESH':
            continue
        ids = {g.index for g in mesh.vertex_groups if g.name in names}
        visible = [v.index for v in mesh.data.vertices if sum(g.weight for g in v.groups if g.group in ids)>.5]
        group = mesh.vertex_groups.new(name='特写可见下肢')
        group.add(visible,1.,'REPLACE')
        mask = mesh.modifiers.new('原片下肢取景','MASK')
        mask.vertex_group = group.name


def _pose(made, observations, camera_views, frames, roll=None):
    rest, vertices, weights = _rig_points(made)
    sides = list(observations)
    bottom = {}
    for side in sides:
        part = vertices[weights[:,[4+side,7+side,10+side]].sum(1)>.7]
        cap = part[part[:,1] <= part[:,1].min()+.012]
        bottom[side] = (cap,np.ptp(part[:,0]))
    turn = np.clip(np.median([np.median(values[:,3]) for values in observations.values()]),-.8,.8)
    up = _unit(np.array([0.,1.,-.18]))
    front = _unit(np.array([turn,0.,np.sqrt(1-turn*turn)]))
    right = _unit(np.cross(up,front))
    body = np.stack((right,up,np.cross(right,up)),axis=1)
    for side,(cap,width) in bottom.items():
        sole = cap.mean(0)
        if roll is not None:
            # The reference block ends at the shin. Its ankle bones do not
            # deform the sole, so pivot the existing block on its rear corner.
            sign,anchor,pitch = roll
            sole = cap[np.argmin(sign*(cap@body.T)[:,0])]
        bottom[side] = (sole,width)
    rotations = np.tile(body,(len(frames),24,1,1))
    roots = np.empty((len(frames),3))
    for t,(world,span,mid) in enumerate(camera_views):
        knees = {}
        for side, values in observations.items():
            x,y,gauge = values[t,:3]
            sole, width = bottom[side]
            lower = body
            if roll is not None:
                lower = _rotation(2,pitch[t])@body
                rotations[t,[4+side,7+side,10+side]] = lower
                x,y = anchor
            depth = max(.08,width/(max(.035,gauge)*span[0]))
            foot = (mid+np.array([(x-.5)*span[0],(.5-y)*span[1],0.]))*depth
            knees[side] = foot+lower@(rest[4+side]-sole)
        # Place the pelvis where both real thighs can reach the measured knees.
        centres = [knees[s]-body@(rest[1+s]-rest[0]) for s in sides]
        length = np.linalg.norm(rest[4+sides[0]]-rest[1+sides[0]])
        hip_up = up
        if len(centres)==2:
            axis = _unit(centres[1]-centres[0])
            hip_up = _unit(up-axis*(up@axis))
            length = np.sqrt(max(.0001,length**2-np.sum((centres[1]-centres[0])**2)/4))
        root = np.mean(centres,axis=0)+hip_up*length
        for side in sides:
            hip = root+body@(rest[1+side]-rest[0])
            rotations[t,1+side] = _aim(body@(rest[4+side]-rest[1+side]),knees[side]-hip)@body
        roots[t] = world[:3,:3]@root+world[:3,3]
        rotations[t] = world[:3,:3]@rotations[t]
    return rotations,roots


def support_views(matrices, mode):
    """Level the support plane once, preserving the complete relative camera move."""
    if mode not in ('paired_jump','stair_descent') or not len(matrices):
        return matrices
    initial=matrices[0,:3,:3]
    pitch=np.degrees(np.arcsin(np.clip(initial[2,2],-1.,1.)))
    if 12.<pitch<58.:
        return matrices
    # The foot detector requires a stationary field with a downward view.
    # Do not rotate the legs into a horizontal floor below a level camera.
    target=34. if mode=='paired_jump' else 21.
    world=initial @ _rotation(0,pitch-target) @ initial.T
    views=matrices.copy()
    views[:,:3,:3]=world@matrices[:,:3,:3]
    center=matrices[0,:3,3]
    views[:,:3,3]=(matrices[:,:3,3]-center)@world.T+center
    return views


def _contact_pose(rest, caps, goals, bend, *, torso=False):
    """Solve against the original block's four sole corners, with no mesh edits."""
    from .previs_detail_hand import _elbow
    roots = np.empty((len(goals),3))
    rotations = np.tile(np.eye(3),(len(goals),24,1,1))
    origin = rest[1:3]-rest[0]
    soles = caps.mean(1)
    upper = rest[4:6]-rest[1:3]
    lower = soles-rest[4:6]
    lengths = np.linalg.norm(upper,axis=1)+np.linalg.norm(lower,axis=1)
    if torso:
        # The unposed reference block has the inner forearm inside its hip.
        # Keep each cuff outside the trunk when it enters the close shot.
        for side in (0,1):
            outward = np.sign(rest[16+side,0]-rest[0,0])
            upper_arm = _aim(rest[18+side]-rest[16+side],[.20*outward,-1.,-.065])
            forearm = _aim(rest[20+side]-rest[18+side],[.03*outward,-1.,.095])
            rotations[:,16+side] = upper_arm
            rotations[:,[18+side,20+side,22+side]] = forearm
    for i,targets in enumerate(goals):
        base = targets-origin
        root = base.mean(0)
        root[2] -= .03
        spread = np.sum((base[:,[0,2]]-root[[0,2]])**2,axis=1)
        root[1] = np.min(base[:,1]+np.sqrt(np.maximum(.01,lengths**2-spread)))-bend[i]
        roots[i] = root
        for side in range(2):
            hip = root+origin[side]
            goal = targets[side].copy()
            corners = caps[side]-soles[side]
            for _ in range(12):
                knee,base_point = _elbow(hip,goal,hip+[0.,0.,1.],
                                        np.linalg.norm(upper[side]),np.linalg.norm(lower[side]))
                shin = _aim(lower[side],base_point-knee)
                anchor = targets[side,1]-np.min(corners@shin[1])
                if abs(anchor-goal[1])<1.e-6:
                    break
                goal[1] = anchor
            rotations[i,1+side] = _aim(upper[side],knee-hip)
            rotations[i,[4+side,7+side,10+side]] = shin
    return rotations,roots


def _jump_goals(plan, ticks, fps, rays, scale, toe_extent=0., *, applied=None):
    # Intersect the contact rays with one floor. Clipping is a lower bound
    # on apparent shoe height, never a stationary foot at the frame boundary.
    samples = np.array(plan['contacts'])[:,::-1]
    viewing_rays = rays
    rays = rays(samples)
    seen = samples[:,:,1]<.98
    level = np.median(rays[:,:,1][seen]*scale/samples[:,:,2][seen])
    depth = level/np.minimum(-.02,rays[:,:,1])
    clipped = np.minimum(depth,scale/samples[:,:,2])
    depth = np.where(seen,depth,clipped)
    feet = rays*depth[:,:,None]
    feet[:,:,1] = level
    # The lowest observed pixel is the front sole edge. Aiming the centre
    # there puts the visible toe below the frame in close downward views.
    feet[:,:,2] -= toe_extent
    flights = plan['flights']
    if plan.get('jump_edge'):
        from .previs_jump_edge import fit
        result = fit(plan,feet,viewing_rays,fps,toe_extent)
        if result is not feet:
            feet = result
            flights = [(t,b) for t,(_,b) in zip(plan['jump_edge']['starts'],flights)]
    if applied is not None:
        applied.extend([[int(a),int(b)] for a,b in flights])
    goals = np.tile(feet[0],(len(ticks),1,1))
    bend = np.full(len(ticks),.018)
    for j,(start,end) in enumerate(flights):
        phase = np.clip((ticks-start)/(end-start),0.,1.)
        ease = phase*phase*(3.-2.*phase)
        goals += ease[:,None,None]*(feet[j+1]-feet[j])
        goals[:,:,1] += (.5*9.81*((end-start)/fps)**2*phase*(1.-phase))[:,None]
        for contact in (start-.07*fps,end+.06*fps):
            bend += .042*np.exp(-((ticks-contact)/(.065*fps))**2)
    return goals,bend


def _descending_swing(phase,step):
    """Advance the sole clear of the higher tread before lowering the shin."""
    advance = np.clip(phase/.8,0.,1.)
    drop = np.clip((phase-.32)/.68,0.,1.)
    move = (advance**2*(3-2*advance))[:,None]*step
    move[:,1] = drop**2*(3-2*drop)*step[1]+.07*np.sin(np.pi*phase)**2
    return move


def _stair_goals(plan,ticks,rays,scale):
    # Use the two independently visible ends to fit the flight, with equal
    # risers between them. Keep each foot pinned until the next swing starts.
    stations = np.array(plan['stations'])
    samples = stations[:,2:]
    depth = scale/np.median(samples[:2,2])
    end_depth = scale/np.median(samples[-2:,2])
    start = rays(samples)[0]*depth
    end = rays(samples)[-1]*end_depth
    delta = (end-start)/(len(stations)-1)
    delta[1] = np.clip(delta[1],-.23,-.09)
    delta[2] = np.clip(delta[2],.21,.37)
    flight = start+np.arange(len(stations))[:,None]*delta
    # Lateral residuals alternate at successive landings. The first visible
    # support is not necessarily the same anatomical side in a mirrored shot.
    lateral = (rays(samples)*np.linspace(depth,end_depth,len(stations))[:,None]-flight)[:,0]
    first = int(np.mean(lateral[::2])<np.mean(lateral[1::2]))
    goals = np.empty((len(ticks),2,3))
    for side in (0,1):
        foot = side^first
        offset = np.array([.086*(-1)**side,0.,0.])
        base = flight[0]+offset-delta*foot
        path = np.tile(base,(len(ticks),1))
        for j in range(foot or 2,len(stations),2):
            a = max(stations[j-2,1],stations[j-1,0]) if j>=2 else stations[0,1]
            b = stations[j,0]
            phase = np.clip((ticks-a)/max(1.,b-a),0.,1.)
            target = flight[j]+offset
            path += _descending_swing(phase,target-base)
            base = target
        if plan.get('rear_exit') and (len(stations)-1)%2!=foot:
            # The second shoe is still moving as it crosses the lower border.
            # Match the observed release, without claiming a further landing.
            a = stations[-1,0]
            phase = np.clip((ticks-a)/max(1.,plan['rear_exit']-a),0.,1.)
            # The moving foot passes the support, rather than stopping beside
            # it. Once clipped, use the measured step spacing for reach only.
            path += _descending_swing(phase,flight[-1]+delta+offset-base)
        goals[:,side] = path
    # Beyond the last visible support only a near-field crossing is measured.
    # Keep the intact torso and the actor's exit. Do not emit more stair treads.
    depart = stations[-1,1]
    turn = plan['turn']
    approach = np.clip((ticks-depart)/max(1.,turn-depart),0.,1.)
    leave = np.clip((ticks-turn)/max(1.,plan['exit']-turn),0.,1.)
    # End the approach at the moving torso, not at an extrapolated step.
    # The exit follows the camera's horizontal axis so an oblique stair
    # cannot drive the body through the lens as it leaves the picture.
    across = np.array([[plan.get('turn_x',.5),.5],[.5+plan['direction']*.94,.5]])
    near,far = rays(across)*(scale/.18)-[0.,1.04,0.]
    # The actor reaches the landing. Passing close to a downward-looking
    # lens must never drive the feet below that landing or back up the steps.
    landing = flight[-1]+delta
    near[1]=far[1]=landing[1]
    near[2]=max(near[2],landing[2]+.12)
    far[2]=max(far[2],landing[2]+.12)
    exit_offset = far-near
    # End the final step with the trailing sole on the landing. The
    # opposite foot bears weight until the descending foot reaches it.
    lead = ((len(stations)-1)%2)^first
    for side in (0,1):
        goal = near+[.086*(-1)**side,0.,0.]
        phase=approach
        if plan.get('rear_exit'):
            phase=np.clip(approach*2. - int(side!=lead),0.,1.)
        goals[:,side] += _descending_swing(phase,goal-goals[-1,side])
        goals[:,side] += leave[:,None]*exit_offset
    return goals,np.full(len(ticks),.026),flight,delta


def _register_support(camera, world, transform, ground, support):
    """One common translation for the new camera and its entire insert.

    Do not move the floor or external animation. Camera-relative positions
    and every measured contact pixel are invariant under this change.
    """
    if ground is None or camera.parent or camera.constraints:
        return
    from .compat import action_curves
    action = camera.animation_data.action if camera.animation_data else None
    if not action or transform[2,1]<.999:
        return
    dz = float(ground - world[2,3] - transform[2]@support)
    if not np.isfinite(dz) or abs(dz)<1.e-5:
        return
    curves = [c for c in action_curves(action) if c.data_path=='location' and c.array_index==2]
    if len(curves)!=1 or not curves[0].keyframe_points:
        return
    for point in curves[0].keyframe_points:
        point.co[1]+=dz
        point.handle_left[1]+=dz
        point.handle_right[1]+=dz
    curves[0].update()
    world[2,3]+=dz


def _add_contacts(context,camera,data,index,plan,ground=None):
    from mathutils import Matrix
    from . import previs_characters,previs_project
    from .previs_scene import bake,_visibility
    scene = context.scene
    shot = data['shots'][index]
    jump = plan['kind']=='paired_jump'
    first = 0 if jump else plan['stations'][0][0]
    end = shot['end']-shot['first'] if jump else plan['exit']+1
    ticks = np.arange(first,end)
    frames = shot['first']+1+ticks
    actor=shot['actors'][0] if len(shot['actors'])==1 else None
    identity = str(actor['id']) if actor else _owners(data,index)[0]
    color = str(actor.get('display_color_id') or actor.get('color_id') or identity) if actor else identity
    made = previs_characters.create(context,'BLOCK','BASE_1',color,preset='REFERENCE')
    rig = made['armature']
    rig.name = f"镜头 {shot['id']} · 人物 {identity} · 落脚"
    rig['octap_previs_actor'] = identity
    rig['octap_previs_identity'] = identity if identity!='0' else 'unknown:'+rig.name
    rig['octap_previs_detail_role'] = plan['kind']
    if actor:
        rig['octap_previs_actor_segment'] = 0
    rig['octap_previs_character_model'] = 'BASE_1'
    rig[previs_project.PROFILE] = scene[previs_project.PROFILE]
    rest,vertices,weights = _rig_points(made)
    caps = []
    for side in (0,1):
        shin = vertices[weights[:,4+side]>.99]
        caps.append(shin[shin[:,1]<shin[:,1].min()+.025])
    caps = np.array(caps)
    scene.frame_set(int(frames[0]))
    world = np.array(camera.matrix_world)
    view = np.array(camera.data.view_frame(scene=scene))
    span = np.ptp(view[:,:2],axis=0)/abs(view[0,2])
    mid = view.mean(0)/abs(view[0,2])
    scale = np.ptp(caps[0,:,0])/span[0]
    # Fix the local support basis in the first measured view. Do not key or
    # follow the camera, including when a later solver has authored a move.
    pitch = np.degrees(np.arcsin(np.clip(world[2,2],-1.,1.)))
    if not 12.<pitch<58.:
        pitch = 34. if jump else 21.
    basis = _rotation(0,pitch)
    if not jump:
        yaw = np.degrees(np.arctan2(-np.median(plan['edges']),np.sin(np.deg2rad(pitch))))
        basis = basis@_rotation(1,np.clip(yaw,-38.,38.))
    def rays(values):
        uv = values[...,:2]
        return (mid+np.concatenate(((uv-.5)*[span[0],-span[1]],np.zeros_like(uv[...,:1])),axis=-1))@basis
    transform = world[:3,:3]@basis
    if jump:
        _mask_observed_legs(made,(0,1))
        extent = float(np.median(np.ptp(caps[:,:,2],axis=1))*.5)
        applied = []
        goals,bend = _jump_goals(plan,ticks,data['fps'],rays,scale,extent,applied=applied)
        if plan.get('airborne_soles'):
            from .previs_jump_edge import tuck
            goals,bend = tuck(plan,ticks,data['fps'],rays,goals,bend,extent)
        shot['foot_contact_events'] = applied
        _register_support(camera,world,transform,ground,goals[0].mean(axis=0))
    else:
        goals,bend,flight,delta = _stair_goals(plan,ticks,rays,scale)
        if 'edge_entry' in plan:
            from . import previs_stair_entry
            parts = [o for o in made['objects'] if o.type=='MESH']
            if len(parts)==1:
                trial = previs_stair_entry.solve(plan,ticks,data['fps'],rays,scale,rest,caps,
                                                vertices,weights,parts[0],basis,
                                                (goals,bend,flight,delta),_contact_pose)
                if trial is not None:
                    ticks,goals,bend = trial
                    frames = shot['first']+1+ticks
        _register_support(camera,world,transform,ground,flight[-1]+delta)
        # Leave a submillimetre allowance for the baked shin interpolation.
        goals[:,:,1]+=.0008
        if data.get('include_blockout',True) and len(plan['edges'])==len(flight):
            from .compat import solid_material
            from .previs_stage_scene import _new_piece
            mat = solid_material('台阶',(.43,.44,.46,1.))
            for i,center in enumerate(flight):
                height = -delta[1]*(len(flight)-i)
                location = transform@(center-[0.,height*.5,0.])+world[:3,3]
                stair = _new_piece(scene,shot,'台阶','stairs',location,(2.3,height,delta[2]),mat)
                stair.rotation_euler = Matrix(transform).to_euler()
    rotations,roots = _contact_pose(rest,caps,goals,bend,torso=not jump)
    bake(context,rig,transform@rotations,roots@transform.T+world[:3,3],frames)
    _visibility(made['objects'],int(frames[0]),int(frames[-1])+1)
    rig.show_in_front = False


def add(context, camera, data, index, *, blockout=None):
    from . import previs_characters, previs_project
    from .previs_scene import bake, _visibility
    scene = context.scene
    shot = data['shots'][index]
    if shot.get('foot_contact_mode') in ('paired_jump','stair_descent'):
        plan = json.loads(Path(shot['footwear_detail']).read_text('utf8'))
        planes=[row for row in (blockout or {}).get('objects',())
                if str(row.get('shot_id'))==str(shot['id']) and row.get('name')=='地面'
                and row.get('kind')=='BOX' and not any(row.get('rotation',()))]
        ground=planes[0]['location'][2]+.5*planes[0]['size'][2] if len(planes)==1 else None
        return _add_contacts(context,camera,data,index,plan,ground)
    tracks = _tracks(shot)
    boundaries = sorted({k for tr in tracks for k in (tr['start'],tr['end'])})
    owners = _owners(data,index)
    for first,end in zip(boundaries,boundaries[1:]):
        active = sorted((tr for tr in tracks if tr['start']<=first<tr['end']),key=lambda tr:-tr['size'])
        if not active:
            continue
        frames = np.arange(first,end)+shot['first']+1
        views = []
        for frame in frames:
            scene.frame_set(int(frame))
            corners = np.array(camera.data.view_frame(scene=scene))
            views.append((np.array(camera.matrix_world),np.ptp(corners[:,:2],axis=0)/abs(corners[0,2]),
                          corners.mean(0)/abs(corners[0,2])))
        groups = []
        for tr in active:
            pair = next((group for group in groups if len(group)==1
                         and np.mean(abs(group[0]['color']-tr['color']))<55),None)
            if pair is None:
                groups.append([tr])
            else:
                pair.append(tr)
        from . import previs_step_overlap as overlap
        contact=overlap.order(groups,first,end)
        support=None
        for person,group in enumerate(groups):
            identity = owners[person] if person<len(owners) else '0'
            group.sort(key=lambda tr:np.median(tr['samples'][:,0]),reverse=True)
            observed = {side:tr['samples'][first-tr['start']:end-tr['start']] for side,tr in enumerate(group)}
            made = previs_characters.create(context,'BLOCK','BASE_1',identity)
            rig = made['armature']
            rig.name = f"镜头 {shot['id']} · 人物 {identity} · 下肢"
            rig['octap_previs_actor'] = identity
            rig['octap_previs_identity'] = identity if identity!='0' else 'unknown:'+rig.name
            rig['octap_previs_detail_role'] = 'lower_limbs'
            rig['octap_previs_character_model'] = 'BASE_1'
            rig[previs_project.PROFILE] = scene[previs_project.PROFILE]
            _mask_observed_legs(made,observed.keys())
            roll = None
            if len(tracks)==1 and rig.get('octap_block_preset')=='REFERENCE':
                span = views[0][1]
                roll = _heel_roll(group[0]['contours'],observed[0],span[1]/span[0])
            rotations,roots = _pose(made,observed,views,frames,roll)
            if contact is not None and rig.get('octap_block_preset')=='REFERENCE':
                fixed,plan=contact
                if person==0:
                    side=next(s for s,tr in enumerate(group) if tr is fixed)
                    support=(overlap.geometry(made,side),rotations.copy(),roots.copy())
                elif support is not None:
                    overlap.fit(support,(overlap.geometry(made,0),rotations,roots),plan,views)
            bake(context,rig,rotations,roots,frames)
            _visibility(made['objects'],int(frames[0]),int(frames[-1])+1)
            rig.show_in_front = False
