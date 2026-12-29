"""Install single rigid prop meshes using source silhouettes and calibrated shot cameras."""
import numpy as np

from .previs_solid_profile import surface


NAMES = {'sports ball':'球', 'bottle':'瓶', 'cup':'杯', 'vase':'花瓶', 'wine glass':'高脚杯'}


def interpolate(times, values, frames):
    """Shape-preserving interpolation, including stationary and reversing objects."""
    times, values = np.asarray(times,float), np.asarray(values,float)
    slopes = np.diff(values,axis=0)/np.diff(times)[:,None]
    a,b = slopes[:-1],slopes[1:]
    middle = np.divide(2*a*b,a+b,out=np.zeros_like(a),where=(a*b>0))
    tangents = np.concatenate((slopes[:1],middle,slopes[-1:]))
    index = np.clip(np.searchsorted(times,frames,side='right')-1,0,len(times)-2)
    span = (times[index+1]-times[index])[:,None]
    u = (np.asarray(frames)[:,None]-times[index,None])/span
    return ((2*u**3-3*u**2+1)*values[index] + (u**3-2*u**2+u)*span*tangents[index]
            + (-2*u**3+3*u**2)*values[index+1] + (u**3-u**2)*span*tangents[index+1])


def _trajectory(scene, shot, part, size):
    from mathutils import Vector
    from .agent_screen_pose import Projection
    from .previs_grasp_mesh import _fixed_axis

    rows = part['views']
    first = shot['first']+1
    xs = [first+v['frame'] for v in rows]
    samples = [v['center']+[v['height']]+v['direction'] for v in rows]
    rays, priors, heights, anchors = [], [], [], []
    for frame,row in zip(xs,rows):
        scene.frame_set(frame)
        cam = scene.camera
        if not cam or cam.data.type!='PERSP' or str(cam.get('octap_previs_shot_id',''))!=str(shot['id']):
            return None
        view = Projection(scene,cam)
        xy = np.asarray(row['center'])/size
        offset = .5*row['height']*np.asarray(row['direction'])/size
        origin = view.unproject(xy,view.near)
        direction = (view.unproject(xy,view.near+1.)-origin).normalized()
        rays.append(([list(origin)],[list(direction)]))
        anchors.append((view,xy))
        depth = row.get('depth')
        if depth and view.near < depth < view.far:
            priors.append([list(view.unproject(xy,depth))])
            heights.append((view.unproject(xy+offset,depth)-view.unproject(xy-offset,depth)).length)
    if len(heights)<2 or np.percentile(heights,90)>1.65*np.percentile(heights,10):
        return None
    height = float(np.median(heights))
    fixed = Vector(_fixed_axis(rays,priors)[0])
    for (view,xy),row in zip(anchors,rows):
        try:
            projected,depth = view.project(fixed)
        except ValueError:
            fixed = None
            break
        offset = .5*row['height']*np.asarray(row['direction'])/size
        fitted = (view.unproject(xy+offset,depth)-view.unproject(xy-offset,depth)).length
        if np.linalg.norm((projected-xy)*size)>max(2.,.04*row['height']) or abs(fitted-height)>.10*height:
            fixed = None
            break
    frames = range(xs[0],xs[-1]+1)
    poses = []
    for frame, sample in zip(frames,interpolate(xs,samples,frames)):
        scene.frame_set(frame)
        camera = scene.camera
        if not camera or str(camera.get('octap_previs_shot_id',''))!=str(shot['id']):
            return None
        view = Projection(scene,camera)
        xy,offset = sample[:2]/size,sample[3:]*.5*sample[2]/size
        per_meter = (view.unproject(xy+offset,1.)-view.unproject(xy-offset,1.)).length
        if per_meter < 1e-7:
            return None
        depth = height/per_meter
        if not view.near < depth < view.far:
            return None
        center = fixed if fixed is not None else view.unproject(xy,depth)
        axis = (view.unproject(xy-offset,depth)-view.unproject(xy+offset,depth)).normalized()
        rotation = Vector((0.,0.,1.)).rotation_difference(axis)
        poses.append((frame,center,rotation))
    return height, poses, fixed is not None


def _visible_checks(scene, shot, part, obj, size):
    import bpy
    from .agent_screen_pose import Projection

    result = []
    for check in part.get('checks',()):
        frame = shot['first']+1+check['frame']
        scene.frame_set(frame)
        view = Projection(scene,scene.camera)
        graph = bpy.context.evaluated_depsgraph_get()
        bounds = np.asarray(check['grid']['bounds']).reshape(2,2)
        low,high = bounds
        points = low+(np.arange(17)[:,None]+.5)*(high-low)/17
        expected = np.unpackbits(np.frombuffer(bytes.fromhex(check['grid']['bits']),dtype='uint8'))[:17*17].astype(bool)
        rendered = []
        for y in points[:,1]:
            for x in points[:,0]:
                xy = np.array([x,y])/size
                start = view.unproject(xy,view.near)
                direction = (view.unproject(xy,view.near+1)-start).normalized()
                hit,_,_,_,first,_ = scene.ray_cast(graph,start,direction,distance=view.far)
                rendered.append(bool(hit and first.original==obj))
        actual = np.asarray(rendered)
        matched = np.count_nonzero(actual & expected)
        result.append(dict(frame=frame, held=check['held'],
                           visible_iou=round(matched/max(1,np.count_nonzero(actual|expected)),4),
                           visible_recall=round(matched/max(1,expected.sum()),4)))
    return result


def _discard(obj):
    import bpy
    mesh = obj.data
    material = mesh.materials[0]
    action = obj.animation_data.action
    bpy.data.objects.remove(obj,do_unlink=True)
    for block,pool in ((mesh,bpy.data.meshes),(material,bpy.data.materials),(action,bpy.data.actions)):
        if block.users==0:
            pool.remove(block)


def verified_range(checks, depth_frames):
    def fits(check):
        return check['visible_iou']>=.65 and check['visible_recall']>=.70
    anchors = [c['frame'] for c in checks if not c['held'] and fits(c)]
    if len(anchors)<4:
        return None
    first,last = min(anchors),max(anchors)
    remaining = [c for c in checks if first<=c['frame']<=last]
    if (not any(c['held'] for c in remaining) or not all(fits(c) for c in remaining)
            or sum(first<=f<=last for f in depth_frames)<2):
        return None
    return first,last


def held_owner(shot,part):
    # One image can contain a held cup and a second cup on a table.
    # Require both temporal and image-space agreement with the moving grip.
    kind='cup' if part['kind']=='wine glass' else part['kind']
    if kind not in ('cup','bottle'):
        return None
    for row in shot.get('held_props',()):
        if row.get('kind')!=kind or row.get('status','accepted')!='accepted':
            continue
        track=np.asarray(row.get('keys',()),dtype=float)
        if track.ndim!=2 or track.shape[1]<5 or len(track)<2:
            continue
        hits=0
        for view in part['views']:
            frame=shot['first']+1+int(view['frame'])
            if not row['first']<=frame<=row['last']:
                continue
            targets=np.array([np.interp(frame,track[:,0],track[:,i]) for i in range(1,5)]).reshape(2,2)
            distance=np.linalg.norm(targets.mean(axis=0)-view['center'])
            if distance<=max(7.,view['height']*.54):
                hits+=1
        if hits>=max(3,len(part['views'])*.70):
            return row['id']
    return None


def install(scene, data, visibility, retake=None):
    import bpy
    from .compat import action_curves, solid_material

    original, subframe = scene.frame_current,scene.frame_subframe
    size = np.array([data['width'],data['height']])
    report = {}
    try:
        for shot in data['shots']:
            if retake and int(shot['id'])!=int(retake):
                continue
            for part in shot.get('observed_solids',()):
                record = dict(kind=part['kind'], clipped_bottom=part['clipped_bottom'],
                              emitted=False, checks=[], first=shot['first']+1+part['views'][0]['frame'])
                report.setdefault(str(shot['id']),[]).append(record)
                if data.get('held_prop_mode') in ('AUTO','OBSERVE') and data.get('motion_profile')=='SIMPLIFIED':
                    owner=held_owner(shot,part)
                    if owner and not any(data.get('cast_signature',())) and data.get('block_model')!='RIGIFY':
                        record.update(reason='held_track',held_id=owner)
                        continue
                fit = _trajectory(scene,shot,part,size)
                if fit is None:
                    continue
                height,poses,fixed = fit
                name = NAMES[part['kind']]
                mesh = bpy.data.meshes.new(name)
                verts,faces = surface(part['radii'],height,part['clipped_bottom'])
                mesh.from_pydata(verts,[],faces)
                mesh.update()
                for poly in mesh.polygons:
                    poly.use_smooth = len(poly.vertices)<=4
                obj = bpy.data.objects.new(name,mesh)
                scene.collection.objects.link(obj)
                mat = solid_material(name, (*part['color'],1.))
                mesh.materials.append(mat)
                obj['octap_previs_shot_id'] = str(shot['id'])
                obj['octap_blockout_shot'] = str(shot['id'])
                obj['octap_blockout_kind'] = 'measured_prop'
                obj['octap_prop_source'] = part['kind']
                obj['octap_prop_clipped_bottom'] = part['clipped_bottom']
                obj['octap_prop_fixed_in_world'] = fixed
                obj['octap_prop_source_frames'] = [1+shot['first']+v['frame'] for v in part['views']]
                obj.rotation_mode = 'QUATERNION'
                for frame,center,rotation in poses:
                    obj.location = center
                    if not fixed:
                        obj.keyframe_insert('location',frame=frame)
                    if part['kind']!='sports ball':
                        obj.rotation_quaternion = rotation
                        obj.keyframe_insert('rotation_quaternion',frame=frame)
                visibility([obj],poses[0][0],poses[-1][0]+1)
                for curve in action_curves(obj.animation_data.action,obj.animation_data.action_slot):
                    if curve.data_path in {'location','rotation_quaternion'}:
                        for key in curve.keyframe_points:
                            key.interpolation = 'LINEAR'
                record['checks'] = _visible_checks(scene,shot,part,obj,size)
                depth_frames = [1+shot['first']+v['frame'] for v in part['views'] if v.get('depth')]
                interval = verified_range(record['checks'],depth_frames)
                if interval is None:
                    _discard(obj)
                else:
                    first,last = interval
                    if first!=poses[0][0] or last!=poses[-1][0]:
                        # Replace the new object's leading visibility key before
                        # narrowing its range. Its geometry and body actions stay fixed.
                        obj.hide_render = obj.hide_viewport = True
                        for path in ('hide_render','hide_viewport'):
                            obj.keyframe_insert(path,frame=poses[0][0])
                        visibility([obj],first,last+1)
                    obj['octap_prop_visible_frames'] = [first,last]
                    record.update(emitted=True,object=obj.name,fixed_in_world=fixed,visible_frames=[first,last])
            for kind,times in shot.get('source_prop_observations',{}).items():
                ranges = [r['visible_frames'] for r in report.get(str(shot['id']),()) if r['kind']==kind and r['emitted']]
                frames = [shot['first']+1+t for t in times]
                missing = [frame for frame in frames if not any(a<=frame<=b for a,b in ranges)]
                if len(missing)>=3:
                    report.setdefault(str(shot['id']),[]).append(dict(kind=kind,emitted=False,checks=[],
                        first=missing[0],unmodeled_source_frames=missing))
    finally:
        scene.frame_set(original,subframe=subframe)
    return report
