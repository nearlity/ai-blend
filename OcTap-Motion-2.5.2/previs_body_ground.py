"""Apply a source-supported floor gauge and protect the measured torso."""
from pathlib import Path
import numpy as np

from .compat import action_curves
from .previs_floor_contact import ground_faces, observed_points
from .previs_limb_ground import floor_at
from .previs_source_joints import observations
from .previs_ground_camera import height_step_bounds, smooth_height
from .previs_ground_curves import support_curve, limiting_ray_delta, vertical_curve
from .storage import read_json

TORSO = ('hips', 'spine', 'chest', 'spine_01', 'spine_02', 'upper_chest')
FEET = tuple(tuple(side + '_' + name for name in ('shin','foot','toe')) for side in ('left','right'))
CLEARANCE = .003
ROOT_SPEED = 1.797


def _horizontal_detections(shot, actor, tracks, fps):
    # A steep crop or a roll can defeat COCO shoulders/hips while the same
    # detector still has consecutive observations of the body on the floor.
    count = shot['end']-shot['first']
    rate = float(tracks.get('fps',0))
    output = np.full((count,4),np.nan)
    if rate <= 0 or min(tracks.get('width',0),tracks.get('height',0)) <= 0:
        return output
    selected = set(map(str,actor.get('source_person_ids',[])))
    ticks = np.rint(np.arange(count)*rate/fps).astype(int)
    origin_count = np.zeros(count,int)
    dimensions = np.array([tracks['width'],tracks['height']])
    for track in tracks.get('tracks',[]):
        if str(track['id']) not in selected:
            continue
        for run in track.get('runs',[]):
            boxes = np.asarray(run.get('boxes',[]))
            measured = np.asarray(run.get('observed',[]),bool)
            if boxes.shape!=(len(measured),4) or len(boxes)<5:
                continue
            span = boxes[:,2:]-boxes[:,:2]
            sideways = (measured & np.isfinite(boxes).all(1) &
                        (span[:,0]>=1.05*span[:,1]) & (span>=.06*dimensions).all(1))
            stable = np.convolve(sideways,np.ones(5,int),'same')
            take = np.flatnonzero((ticks>=run['first'])&(ticks<run['first']+len(boxes)))
            local = ticks[take]-run['first']
            chosen = sideways[local] & (stable[local]>=3)
            take,local = take[chosen],local[chosen]
            output[take] = boxes[local]/np.tile(dimensions,2)
            origin_count[take] += 1
    output[origin_count!=1] = np.nan
    return output


def _box_supports_torso(row, box, view):
    joints = row['joints']
    body = joints[-1]-joints[0]
    if abs(body[2]) > .7*np.linalg.norm(body):
        return False
    location, depth = _screen(joints,view)
    center = location.mean(0)
    # The preserved actor should project to the observed part of the frame.
    tolerance = .35*(box[2:]-box[:2])
    return bool((depth>view['near']).all() and (center>=box[:2]-tolerance).all()
                and (center<=box[2:]+tolerance).all())


def _mesh_masks(rig, actor):
    if (any(actor.get(k) for k in ('schematic','support','hand_supports','complete_partial','role_type'))
            or any(name not in rig.pose.bones for name in ('hips','spine','chest'))):
        return None
    meshes = [o for o in rig.children_recursive if o.type == 'MESH' and o.find_armature() == rig]
    if len(meshes) != 1:
        return None
    mesh = meshes[0]
    owners = [mesh.vertex_groups[max(v.groups,key=lambda g:g.weight).group].name if v.groups else ''
              for v in mesh.data.vertices]
    torso = np.isin(owners,TORSO)
    feet = tuple(np.isin(owners,names) for names in FEET)
    return (mesh,torso,feet) if torso.any() and all(mask.any() for mask in feet) else None


def _points(mesh, deps):
    obj = mesh.evaluated_get(deps)
    source = obj.to_mesh()
    try:
        xyzw = np.empty(len(source.vertices)*3, np.float32)
        source.vertices.foreach_get('co',xyzw)
        world = np.asarray(obj.matrix_world)
        return xyzw.reshape(-1,3) @ world[:3,:3].T + world[:3,3]
    finally:
        obj.to_mesh_clear()


def _screen(world, view):
    points = world @ view['view'][:3,:3].T + view['view'][:3,3]
    depth = -points[:,2]
    scale = view['unit'] / np.maximum(depth,.001)
    xy = np.c_[(points[:,0]*scale-view['left'])/view['span_x'],
               (view['top']-points[:,1]*scale)/view['span_y']]
    return xy, depth


def _visible(xy, depth, near):
    return (depth>near) & np.isfinite(xy).all(1) & (xy>=0).all(1) & (xy<1).all(1)


def _skin_samples(vertices, joints, masks, view, faces):
    torso,feet = masks
    screen,depth = _screen(vertices,view)
    inside = _visible(screen,depth,view['near'])
    # The fixed-length torso pieces use their actual skinned geometry.
    observed_torso = np.concatenate([vertices[inside & torso],joints])
    soles = []
    for foot in feet:
        points = vertices[foot]
        lowest = np.min(points[:,2])
        soles.append(points[points[:,2] <= lowest+.004].mean(axis=0))
    soles = np.asarray(soles)
    floor = floor_at(soles,faces)
    feet_delta = np.where(np.isfinite(floor),soles[:,2]-floor,np.nan)
    return dict(vertices=vertices,joints=joints,torso=observed_torso,soles=soles,feet_delta=feet_delta)


def _foot_samples(rows, observed, fps, common):
    output = np.full(len(rows),np.nan)
    for i,(row,previous) in enumerate(zip(rows[1:],rows[:-1]),1):
        if row is None or previous is None:
            continue
        side = int(row['soles'][:,2].argmin())
        sole = row['soles'][side]
        hips,_,chest = row['joints']
        if not observed[i,15+side] or chest[2]-hips[2]<=.22 or hips[2]-sole[2]<=.33:
            continue
        step = sole-previous['soles'][side]
        step[2] += common[i]-common[i-1]
        if np.linalg.norm(step)*fps<.60:
            output[i] = row['feet_delta'][side]
    return output


def _minimum_clearance(points, faces):
    floor = floor_at(points,faces)
    good = np.isfinite(floor)
    return float((points[good,2]-floor[good]).min()) if good.any() else np.inf


def _ray_cap(vertices, direction, view):
    xy, depth = _screen(vertices,view)
    good = depth>view['near']
    if not good.all() or (np.ptp(xy,axis=0)<1e-6).any():
        return 0.
    extent = np.ptp(xy,axis=0)
    change = float(direction @ view['view'][2,:3])
    if change<=0.:
        return 0.
    low = 0.
    high = min(.15/1.15, (np.min(depth)-view['near'])/change)
    for _ in range(13):
        mid = (low+high)*.5
        projected,_ = _screen(vertices+mid*direction,view)
        if np.max(np.ptp(projected,axis=0)/extent)<=1.15:
            low=mid
        else:
            high=mid
    return low


def _write_curves(scene, targets, initial, common, moves, first):
    count = len(common)
    # Supply matching transform channels to all fragments of a shot so
    # downstream identity merging remains possible after a local correction.
    offsets = np.zeros_like(initial)
    offsets[:,:,2] = common[None,:]
    offsets[1:] += moves
    moving = np.any(np.abs(moves)>1e-7,axis=(0,1))
    for j,obj in enumerate(targets):
        axes = (2,) if j==0 else tuple(axis for axis in range(3) if moving[axis] or axis==2)
        if not (np.any(abs(offsets[j])>1e-7) or j and np.any(moving)):
            continue
        values = initial[j] + offsets[j]
        for axis in axes:
            keep = np.r_[True,np.abs(np.diff(values[:,axis],n=2))>1e-7,True] if count>2 else np.ones(count,bool)
            for i in np.flatnonzero(keep):
                obj.delta_location[axis] = float(values[i,axis])
                obj.keyframe_insert('delta_location',index=axis,frame=first+int(i),group='地面校准')
        if obj.animation_data and obj.animation_data.action:
            for curve in action_curves(obj.animation_data.action,obj.animation_data.action_slot):
                if curve.data_path=='delta_location' and curve.array_index in axes:
                    for key in curve.keyframe_points:
                        if first <= key.co.x <= first+count-1:
                            key.interpolation='LINEAR'


def apply(scene, entries, shot, data, blockout):
    import bpy
    from .agent_screen_pose import Projection

    camera = entries[0][0]
    if camera.parent or camera.data.type!='PERSP' or any(rig.get('octap_close_pair_clearance') for _,rig,_,_ in entries):
        return None
    faces = ground_faces(blockout,shot['id'])
    first,count = shot['first']+1, shot['end']-shot['first']
    if not faces or count<4:
        return None
    width,height,fps = data['width'],data['height'],data['fps']
    size = np.array([width,height])
    targets = [camera,*[rig for _,rig,_,_ in entries]]
    initial = np.empty((len(targets),count,3))
    roots = np.full((len(entries),count,3),np.nan)
    masks = [_mesh_masks(rig,actor) for _,rig,_,actor in entries]
    evidence = [observations(shot,actor,(width,height),fps) if mask else None
                for (_,_,_,actor),mask in zip(entries,masks)]
    seen = [observed_points(points,width,height,confidence=.65,margin=0.) if points is not None else None
            for points in evidence]
    tracks = read_json(Path(shot['camera']).parent.parent/'people.json',{}) or {}
    boxes = [_horizontal_detections(shot,actor,tracks,fps) for _,_,_,actor in entries]
    samples = [[None]*count for _ in entries]
    views = []
    for i in range(count):
        scene.frame_set(first+i)
        deps = bpy.context.evaluated_depsgraph_get()
        pr = Projection(scene,camera.evaluated_get(deps))
        view = dict(view=np.asarray(pr.view),eye=np.asarray(pr.world.translation),unit=pr.unit,near=pr.near,
                    left=pr.left,top=pr.top,span_x=pr.span_x,span_y=pr.span_y)
        views.append(view)
        initial[:,i] = [tuple(obj.delta_location) for obj in targets]
        for k,(_,rig,_,_) in enumerate(entries):
            if rig.hide_render:
                continue
            pose = rig.evaluated_get(deps)
            if 'hips' in pose.pose.bones:
                roots[k,i] = pose.matrix_world @ pose.pose.bones['hips'].head
            if not masks[k]:
                continue
            mesh,torso,feet = masks[k]
            if mesh.hide_render or not (seen[k][i,5:].any() or np.isfinite(boxes[k][i]).all()):
                continue
            joints = np.asarray([pose.matrix_world @ pose.pose.bones[name].head for name in ('hips','spine','chest')])
            samples[k][i] = _skin_samples(_points(mesh,deps),joints,(torso,feet),view,faces)
    steps = np.diff(roots,axis=1)
    low,high = height_step_bounds(fps,steps,count,root_speed=ROOT_SPEED)
    common = np.zeros(count)
    supports = np.full((len(entries),count),np.nan)
    for _ in range(2):
        revised = np.stack([_foot_samples(rows,valid,fps,common) if valid is not None else np.full(count,np.nan)
                            for rows,valid in zip(samples,seen)])
        supports = np.where(np.isfinite(revised),revised,supports)
        target = np.full(count,np.nan)
        for i,vertical in enumerate(supports.T):
            valid = vertical[np.isfinite(vertical)]
            if len(valid) and np.ptp(valid) < .15:
                target[i] = -float(np.median(valid))
        if np.isfinite(target).sum()<max(4,round(.15*fps)):
            return None
        common = support_curve(target,smooth_height(target,fps,steps),low,high,fps)
    moves = np.zeros_like(roots)
    lift_report = []
    radius = max(1,round(.10*fps))
    kernel = np.ones(2*radius+1)/(2*radius+1)
    common_world = np.c_[np.zeros((count,2)),common]
    for k,rows in enumerate(samples):
        if seen[k] is None:
            continue
        observed = seen[k]
        credible = observed[:,5:7].any(1)&observed[:,11:13].any(1)
        box_supported = np.asarray([row is not None and np.isfinite(box).all() and _box_supports_torso(row,box,view)
                                    for row,box,view in zip(rows,boxes[k],views)])
        credible |= box_supported
        anchors = np.flatnonzero(credible)
        for left,right in zip(anchors,anchors[1:]):
            if 1<right-left<=3 and all(row is not None for row in rows[left:right+1]):
                credible[left:right+1] = True
        direction = np.zeros((count,3))
        desired = np.zeros(count)
        caps = np.zeros(count)
        clear = np.full(count,np.inf)
        for i,row in enumerate(rows):
            if row is None or not credible[i]:
                continue
            clear[i] = _minimum_clearance(row['torso']+common_world[i],faces)
            if clear[i] >= CLEARANCE:
                continue
            direction[i] = views[i]['eye']-row['joints'].mean(0)
            if direction[i,2] > .01:
                caps[i] = _ray_cap(row['vertices'],direction[i],views[i])
                desired[i] = (CLEARANCE-clear[i])/direction[i,2]
        wanted = np.minimum(caps,desired)
        ramp = np.minimum(caps,np.convolve(np.pad(wanted,(radius,radius),mode='edge'),kernel,'valid'))
        root_track = roots[k]+common_world
        ray_move = limiting_ray_delta(ramp,direction,root_track,fps,root_speed=ROOT_SPEED)
        requirement = np.zeros(count)
        for i in np.flatnonzero(np.isfinite(clear)):
            if clear[i] < CLEARANCE:
                surface_gap = _minimum_clearance(rows[i]['torso']+common_world[i]+ray_move[i],faces)
                requirement[i] = max(0.,CLEARANCE-surface_gap)
        low,high = height_step_bounds(fps,[np.diff(root_track+ray_move,axis=0)],count,root_speed=ROOT_SPEED)
        vertical = vertical_curve(requirement,low,high)
        moves[k] = ray_move
        moves[k,:,2] += vertical
        recorded = np.flatnonzero((np.linalg.norm(ray_move,axis=1)>1e-7)|(vertical>1e-7))
        for i in recorded:
            row = rows[i]
            if row is None:
                continue
            before,_ = _screen(row['vertices'],views[i])
            ray_xy,_ = _screen(row['vertices']+ray_move[i],views[i])
            base, _ = _screen(row['joints'],views[i])
            final, _ = _screen(row['joints']+moves[k,i],views[i])
            original = evidence[k][i,11:13]
            source_px = original[observed[i,11:13],:2]
            error_before = error_after = None
            if len(source_px):
                source = source_px.mean(0)
                error_before = float(np.linalg.norm(base[0]*size-source))
                error_after = float(np.linalg.norm(final[0]*size-source))
            lift_report.append(dict(frame=first+int(i),actor=entries[k][3]['id'], box_supported=bool(box_supported[i]),
                                    ray_m=float(np.linalg.norm(ray_move[i])),vertical_m=float(vertical[i]),
                                    size_change=float(max(0.,np.max(np.ptp(ray_xy,axis=0)/
                                                                   np.maximum(np.ptp(before,axis=0),1e-8)-1.))),
                                    pelvis_shift_px=float(np.linalg.norm((final[0]-base[0])*size)),
                                    pelvis_before_px=error_before,pelvis_after_px=error_after))
    _write_curves(scene,targets,initial,common,moves,first)
    return dict(shot=shot['id'],observed_frames=int(np.isfinite(target).sum()),
                maximum_height_correction_m=float(np.max(np.abs(common))),projection_preserved_for_common=True,
                support_fit_peak_m=float(max(0.,np.max(common[np.isfinite(target)]-target[np.isfinite(target)]))),
                body_lift=lift_report)

