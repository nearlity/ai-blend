"""Turn shot-local visual measurements into editable Blender object actions."""
import math
from pathlib import Path
from statistics import median

import numpy as np


def region_hints(items, shot, width, height):
    """Convert review frame numbers and normalized image rectangles to worker coordinates."""
    if not isinstance(items,list) or not 1<=len(items)<=4:
        raise ValueError('请选择 1 到 4 个可见物体或部件')
    regions = []
    for item in items:
        if not isinstance(item,dict) or set(item)-{'frame','box','category','label'}:
            raise ValueError('物体提示格式无效')
        f,box,category = (item.get(k) for k in ('frame','box','category'))
        label = item.get('label',category)
        if type(f) is not int or not shot['first']<f<=shot['end']:
            raise ValueError('物体提示帧须位于本镜头内')
        if category not in ('vehicle','aircraft','machine') or not isinstance(label,str) or not 0<len(label.strip())<=64:
            raise ValueError('请选择车辆、飞行器或机械，并填写简短的部件名称')
        if (not isinstance(box,list) or len(box)!=4 or
                any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in box) or
                box[0]>=box[2] or box[1]>=box[3]):
            raise ValueError('物体框使用原片左上为原点的 0 至 1 坐标')
        regions.append(dict(shot=int(shot['id']),frame=f-shot['first']-1,category=category,
                            label=label.strip(),box=[a*b for a,b in zip(box,(width,height,width,height))]))
    return regions


def measure_depths(shot, folder, size):
    """Reuse DA3 measurements only inside the observed moving subject's silhouette."""
    tracks = [t for t in shot.get('object_tracks',()) if t['motion']=='moving']
    raw = Path(folder)/f"shot-{int(shot['id']):02d}"/'da3-raw.npz'
    if not tracks or not raw.is_file():
        return
    import cv2
    try:
        from .previs_solid_observation import _depth
    except ImportError:
        from previs_solid_observation import _depth
    with np.load(raw,allow_pickle=False) as archive:
        if list(archive['original_hw']) != list(reversed(size)):
            return
        indices = {int(f):n for n,f in enumerate(archive['indices'])}
        depths = archive['depth']
        for track in tracks:
            for sample in track['samples']:
                outline = sample.get('outline')
                index = indices.get(sample['frame'])
                if index is None or not outline:
                    continue
                mask = np.zeros(depths[index].shape,np.uint8)
                polygon = np.rint(np.asarray(outline)*np.array(mask.shape[::-1])/size).astype(np.int32)
                cv2.fillPoly(mask,[polygon],1)
                z = _depth(depths[index],mask,shot.get('metric_scale',1.))
                if z is not None:
                    sample['depth'] = round(z,5)


def _relative_depths(samples):
    """Use depth and apparent scale together, without bridging an occlusion."""
    values = {}
    runs = []
    for s in samples:
        if not runs or s['frame'] != runs[-1][-1]['frame']+1:
            runs.append([])
        runs[-1].append(s)
    for run in runs:
        anchors = [s for s in run if s.get('depth',0) > 0]
        if len(anchors) < 2:
            continue
        def span(s):
            box = s['box']
            return math.sqrt(max(1.,(box[2]-box[0])*(box[3]-box[1])))
        sizes = np.asarray([s['depth']*span(s) for s in anchors])
        ref = np.median(sizes)
        supported = [s for s,w in zip(anchors,sizes) if .70*ref <= w <= 1.40*ref]
        if len(supported) < max(2,len(anchors)*.6):
            continue
        at = [s['frame'] for s in supported]
        depth = [s['depth'] for s in supported]
        # Maintain one continuous scale before and after the outer samples.
        for s in run:
            values[s['frame']] = float(np.interp(s['frame'],at,depth))
    return values


def review(scene, shot, frames=()):
    first = int(shot['first'])+1
    objects = {str(obj.get('octap_object_track_id')):obj for obj in scene.objects
               if 'octap_object_track_id' in obj and str(obj.get('octap_previs_shot_id'))==str(shot['id'])}
    requested = set(frames)
    rows = []
    for track in shot.get('object_tracks',()):
        obj = objects.get(str(track['id']))
        rows.append(dict(id=track['id'],category=track['category'],label=track['label'],motion=track['motion'],
                         visible_ranges=[[first+a,first+b] for a,b in track['visible_ranges']],
                         object=obj.name if obj else None,
                         space=obj.get('octap_object_track_space') if obj else None,
                         measurements=[dict(frame=first+v['frame'],box=v['box'],source=v['source'])
                                       for v in track['samples'] if first+v['frame'] in requested]))
    return rows


def _restore_segmented_intervals(motor, views, fps):
    """Keep a moving vehicle visible between repeated independent mask detections."""
    samples={s['frame']:s for s in motor['samples']}
    observed=sorted((v for v in views if len(v.get('outline',()))>=3),key=lambda v:v['frame'])
    if len(observed)<3:
        return
    for v in observed:
        samples.setdefault(v['frame'],dict(frame=v['frame'],box=v['box'],outline=v['outline'],
                                           confidence=v.get('confidence',0.),source='detector'))
    for a,b in zip(observed,observed[1:]):
        gap=b['frame']-a['frame']
        if gap<=1 or gap>max(2,round(.22*fps)):
            continue
        left,right=np.asarray(a['box']),np.asarray(b['box'])
        intersection=np.maximum(0.,np.minimum(left[2:],right[2:])-np.maximum(left[:2],right[:2])).prod()
        if intersection<.60*min(np.prod(left[2:]-left[:2]),np.prod(right[2:]-right[:2])):
            continue
        for frame in range(a['frame']+1,b['frame']):
            if frame not in samples:
                fraction=(frame-a['frame'])/gap
                samples[frame]=dict(frame=frame,box=(left+(right-left)*fraction).tolist(),
                                    confidence=min(a.get('confidence',0.),b.get('confidence',0.)),
                                    source='between_vehicle_masks')
    motor['samples']=[samples[f] for f in sorted(samples)]
    ranges=[]
    for frame in sorted(samples):
        if ranges and ranges[-1][1]==frame:
            ranges[-1][1]=frame+1
        else:
            ranges.append([frame,frame+1])
    motor['visible_ranges']=ranges


def separate_moving_vehicles(shot, profile=None, fps=30):
    """Keep the parked-vehicle fitter from fitting the same moving silhouette."""
    motors=[t for t in shot.get('object_tracks',()) if t['category']=='vehicle']
    if profile and len(motors)==1:
        motor=motors[0]
        motor['vehicle_view']=profile
        if (profile.get('travel')=='parked' and motor['motion']=='moving'
                and len(shot.get('vehicle_observations',()))==1):
            motor['motion']='static'
            motor['motion_evidence']='parked_exterior_and_repeated_segmentation'
    moving = [(track,{s['frame']:s['box'] for s in track['samples']}) for track in shot.get('object_tracks', ())
              if track['category'] == 'vehicle' and track['motion'] == 'moving']
    if not moving:
        return
    keep = []
    for static in shot.get('vehicle_observations', ()):
        views = static['views']
        for motor,boxes in moving:
            shared = []
            for view in views:
                other = boxes.get(view['frame'])
                if other is None:
                    continue
                a, b = np.asarray(other), np.asarray(view['box'])
                intersection = np.maximum(0, np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
                union = (a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - intersection
                shared.append(intersection/max(1.,union))
            if sum(iou >= .55 for iou in shared) >= max(3, .6*len(views)):
                motor['exterior_views']=views
                _restore_segmented_intervals(motor,views,fps)
                break
        else:
            keep.append(static)
    shot['vehicle_observations'] = keep


def _profile(sample, depth, view, size):
    """Use an observed contour in its first view, with a shallow editable thickness."""
    a,b,c,d = sample['box']
    outline = sample.get('outline')
    if not outline or len(outline) < 3:
        outline = [(a,b),(c,b),(c,d),(a,d)]
    pixel = np.asarray([(a+c)/2,(b+d)/2])
    center = view.unproject(pixel/size, depth)
    basis = view.world.to_quaternion()
    points = [basis.inverted() @ (view.unproject(np.asarray(p)/size,depth)-center) for p in outline]
    thickness = max(.01, .04*max(v.length for v in points))
    vertices = [(p.x,p.y,z) for z in (-thickness,thickness) for p in points]
    n = len(points)
    faces = [list(reversed(range(n))),list(range(n,2*n))]
    faces.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
    return vertices,faces


def _car(label):
    from .set_parts import catalog
    key = {'bus':'bus','truck':'truck','van':'van','pickup truck':'pickup','motorcycle':'motorcycle',
           'suv':'suv','race car':'sedan','sports car':'sedan','car':'sedan','vehicle':'sedan',
           'motor vehicle':'sedan','muscle car':'sedan','racing car':'sedan'}.get(label)
    part = 'vehicle.'+key if key else ''
    return part if part in catalog() else ''


def vehicle_road_samples(road, part, floor, frames):
    """Interpolate absolute, shot-local road poses for the installed catalog body."""
    if not isinstance(road, dict) or road.get('part') != part or floor is None:
        return {}
    if not isinstance(road.get('ground'), (float, int)) or not abs(road['ground']-floor) <= .04:
        return {}
    knots = road.get('poses', ())
    try:
        times = np.asarray([row[0] for row in knots], dtype=float)
        centers = np.asarray([row[1] for row in knots], dtype=float)
        angles = np.asarray([row[2] for row in knots], dtype=float)
    except (IndexError, TypeError, ValueError):
        return {}
    if (len(times) < 2 or centers.shape != (len(times), 3) or not np.isfinite(centers).all()
            or not np.isfinite(angles).all() or not np.all(np.diff(times) > 0)):
        return {}
    xyz = np.column_stack([np.interp(frames, times, axis) for axis in centers.T])
    yaw = np.interp(frames, times, np.unwrap(angles))
    return {f: (p, float(a)) for f, p, a in zip(frames, xyz, yaw)}


def _install_track(scene, camera, shot, track, data, floor, road=None):
    import bpy
    from mathutils import Quaternion, Vector
    from .agent_screen_pose import Projection
    from .compat import action_curves, solid_material
    from .set_parts import catalog, geometry

    samples = track['samples']
    if track['motion'] != 'moving' or len(samples) < 3:
        return
    size = np.array([data['width'],data['height']])
    first = int(shot['first'])+1
    profile=track.get('vehicle_view',{})
    part = _car(track['label']) if track['category'] == 'vehicle' else ''
    if part and 'vehicle.'+profile.get('body','') in catalog():
        part='vehicle.'+profile['body']
    dims = catalog()[part]['dimensions'] if part else None
    poses = vehicle_road_samples(road, part, floor, [s['frame'] for s in samples])
    parked = bool(dims and not poses and track.get('parked_background'))
    observed_depth = _relative_depths(samples) if not dims else {}
    # A single camera determines a ray. Without a ground contact or known
    # dimensions keep one reference depth, so zoom does not invent 3D travel.
    records = []
    for sample in samples:
        f = int(sample['frame'])
        if not 0 <= f < int(shot['end'])-int(shot['first']):
            continue
        scene.frame_set(first+f)
        view = Projection(scene,camera)
        box = np.asarray(sample['box'],dtype=float)
        extent = box[2:]-box[:2]
        if not np.all(np.isfinite(box)) or min(extent) < 1 or view.unit is None:
            continue
        center = (box[:2]+box[2:])*.5/size
        up = Vector((0,0,1))
        image_height = view.span_y * extent[1]/size[1] / view.unit
        depth = dims[2]/image_height if dims else observed_depth.get(f,8.)
        pos = view.unproject(center,depth)
        on_floor = False
        if f in poses:
            pos = Vector(poses[f][0])
            depth = -(view.view @ pos).z
            on_floor = True
        elif parked and floor is not None:
            # A distant tyre ray can almost graze the horizon. Use the body
            # height for range, then place the wheels on the measured floor.
            pos.z = floor + dims[2] / 2
            on_floor = True
        elif dims and floor is not None:
            eye = view.world.translation
            ray = view.unproject((center[0],box[3]/size[1]),1.)-eye
            t = (floor-eye.z)/ray.z if ray.z < -1.e-4 else -1
            if .55*depth < t < 1.7*depth and view.near < t < view.far:
                pos = eye+ray*t+up*(dims[2]/2)
                on_floor = True
        if not view.near < depth < view.far:
            continue
        records.append((f,sample,pos,view,depth,on_floor))
    if len(records) < 3:
        return
    runs = []
    for row in records:
        if not runs or row[0] != runs[-1][-1][0]+1:
            runs.append([])
        runs[-1].append(row)
    if parked:
        # Maintain one world-space object behind foreground actors and props.
        # Never extrapolate screen samples into a cut or animate detector jitter.
        center = Vector(np.median([tuple(r[2]) for r in records], axis=0).tolist())
        _, sample, _, view, depth, on_floor = records[len(records)//2]
        runs = [[(0, sample, center, view, depth, on_floor)]]
    if part:
        verts,faces = geometry(part,dims,0)
    else:
        # The first shape with a segmentation outline is a better reference
        # than a rectangular region propagated by optical flow.
        anchor = next((r for r in records if len(r[1].get('outline',()))>=3),records[0])
        verts,faces = _profile(anchor[1],anchor[4],anchor[3],size)
    prefix = {'vehicle':'车辆','aircraft':'飞行器','machine':'机械'}[track['category']]
    name = f"{prefix} · {track['label']} · {shot['id']}-{track['id']}"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    obj = bpy.data.objects.new(name,mesh)
    scene.collection.objects.link(obj)
    if poses:
        obj.scale = (road.get('scale', 1.),)*3
    mesh.materials.append(solid_material('运动主体 · '+prefix,(.46,.55,.63,1.)))
    obj['octap_previs_shot_id'] = str(shot['id'])
    obj['octap_object_track_id'] = str(track['id'])
    obj['octap_object_track_label'] = track['label']
    obj['octap_object_track_space'] = ('wheel_contact' if poses else 'ground' if all(r[-1] for r in records) else
                                       'size_estimate' if dims else 'relative_depth' if observed_depth else 'image_plane')
    if parked:
        obj['octap_parked_background'] = True
    if part:
        obj['octap_object_track_asset'] = part
        from .blockout_library_fit import shade_vehicle
        shade_vehicle(mesh,part)
        if part=='vehicle.pickup' and profile.get('livery')=='police':
            from .previs_pickup_surface import apply
            apply(mesh,dims)
        if part=='vehicle.pickup' and track.get('exterior_views'):
            from .previs_vehicle_framing import pickup_trim
            import bmesh
            base=dict(id='body',size=dims,location=[0,0,0],rotation=[0,0,0],set_part={'id':part},
                      vehicle_livery=profile.get('livery'))
            edit=bmesh.new()
            try:
                edit.from_mesh(mesh)
                for detail in pickup_trim(base,{'views':track['exterior_views']}):
                    material=solid_material('汽车 · '+detail['name'],(*detail['color'],1.))
                    mesh.materials.append(material)
                    verts=[edit.verts.new(co) for co in detail['vertices']]
                    for face in detail['faces']:
                        edit.faces.new([verts[i] for i in face]).material_index=len(mesh.materials)-1
                edit.to_mesh(mesh)
                mesh.update()
            finally:
                edit.free()
    obj.rotation_mode = 'QUATERNION'
    visibility = {0:True}
    for run in runs:
        visibility[first+run[0][0]] = False
        visibility[int(shot['end'])+1 if parked else first+run[-1][0]+1] = True
        previous = None
        heading = None
        for index,(f,sample,pos,view,depth,on_floor) in enumerate(run):
            obj.location = pos
            obj.keyframe_insert('location',frame=first+f,group='主体位移')
            if f in poses:
                rotation = Quaternion((0,0,1), poses[f][1])
            elif part:
                # The car's library forward is +Y. Fit the direction of travel
                # over a short measured interval; hold it when travel is tiny.
                radius = max(2, round(data['fps']*.18))
                before = run[max(0,index-radius)][2]
                after = run[min(len(run)-1,index+radius)][2]
                delta = after-before
                if math.hypot(delta.x,delta.y) > .10:
                    heading = math.atan2(-delta.x,delta.y)
                if profile.get('near_end') in ('rear','front','side'):
                    from .previs_vehicle_framing import _angle
                    magnitude={'rear':.42,'front':2.72,'side':1.57}[profile['near_end']]
                    if profile.get('nose_side')=='left':magnitude=-magnitude
                    if profile.get('nose_side') in ('left','right') or profile['near_end']!='side':
                        heading=_angle(np.asarray(view.world),magnitude)
                rotation = Quaternion((0,0,1),heading or 0.)
            else:
                # Retain first-view orientation; only measured texture rotation
                # changes this rigid proxy. Do not add unobserved pitch or yaw.
                rotation = previous.copy() if previous is not None else view.world.to_quaternion()
                turn = sample.get('rotation_delta_deg')
                if index and turn is not None:
                    axis = view.world.to_quaternion() @ Vector((0,0,1))
                    rotation = Quaternion(axis,-math.radians(turn)) @ rotation
            if previous is not None:
                rotation.make_compatible(previous)
            previous = rotation.copy()
            obj.rotation_quaternion = rotation
            obj.keyframe_insert('rotation_quaternion',frame=first+f,group='主体朝向')
    for frame,hidden in sorted(visibility.items()):
        obj.hide_viewport = obj.hide_render = hidden
        for channel in ('hide_viewport','hide_render'):
            obj.keyframe_insert(channel,frame=frame)
    for curve in action_curves(obj.animation_data.action,obj.animation_data.action_slot):
        mode = 'CONSTANT' if curve.data_path.startswith('hide_') else 'LINEAR'
        for key in curve.keyframe_points:
            key.interpolation = mode
    return obj


def install(scene, data, blockout=None, retake=None):
    original,sub = scene.frame_current,scene.frame_subframe
    try:
        cameras = {m.frame:m.camera for m in scene.timeline_markers if m.camera}
        for shot in data['shots']:
            if retake and int(shot['id']) != int(retake):
                continue
            camera = cameras.get(1+shot['first'])
            if camera is None:
                continue
            floors = [row['location'][2]+row['size'][2]/2 for row in (blockout or {}).get('objects',())
                      if str(row.get('shot_id'))==str(shot['id']) and row.get('name')=='地面' and row['kind']=='BOX']
            roads = {str(road['track']): road for report in (blockout or {}).get('reports', ())
                     if str(report['shot_id']) == str(shot['id']) for road in report.get('moving_vehicle_roads', ())}
            for track in shot.get('object_tracks',()):
                _install_track(scene,camera,shot,track,data,median(floors) if floors else None,roads.get(str(track['id'])))
    finally:
        scene.frame_set(original,subframe=sub)
