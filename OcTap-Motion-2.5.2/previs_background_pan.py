"""Last-resort horizontal pan on an otherwise stationary, unconstrained shot.

Use only motion seen across both sides of the image, away from the cast.
A common world-up rotation preserves the group's bearings and contact distances.
"""
import math
from pathlib import Path

import numpy as np


def _static(shot, total):
    path = shot.get('camera')
    if not path or not Path(path).is_file():
        return
    try:
        with np.load(path, allow_pickle=False) as z:
            poses = z['camera_to_world']
            focals = z['intrinsics_frames'][:,0,0]
        return (poses.shape==(total,4,4) and focals.shape==(total,) and min(focals)>0
                and np.ptp(focals)<.018*np.median(focals)
                and np.max(np.linalg.norm(poses[:,:3,3]-poses[0,:3,3],axis=1))<.07
                and np.max(np.linalg.norm(poses[:,:3,2]-poses[0,:3,2],axis=1))<.022)
    except (KeyError,ValueError,IndexError,OSError):
        return False


def _estimate(images, rows, start, w, fps):
    import cv2
    if __package__:
        from .previs_view_motion import _smooth, _step
    else:
        from previs_view_motion import _smooth, _step
    stream = []
    old = None
    for i,image in images:
        if i != len(stream):
            return
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        height,width = gray.shape
        mask = np.full_like(gray,255)
        for row in rows:
            if row['first']<=start+i<=row['last']:
                box = np.asarray(row['box'],float)*width/w
                x,y,r,b = np.rint(box+np.array([-.07,-.04,.07,.04])*[width,height,width,height]).astype(int)
                mask[max(0,y):b,max(0,x):r] = 0
        sample = None
        if old is not None:
            both = cv2.bitwise_and(mask,previous)
            # Counter-moving spectators, zooms and foreground parallax
            # should not be allowed to drive the whole camera.
            sides = []
            for cut in (slice(0,width//2),slice(width//2,None)):
                selected = both.copy()
                selected[:,cut] = 0
                step = _step(old,gray,selected,width*1.2)
                if step is None or step[3]<9:
                    break
                sides.append(step[0:3])
            if len(sides)==2:
                diff = np.abs(np.subtract(*sides))
                dx,dy,roll = np.mean(sides,axis=0)
                if (max(diff[:2])<max(.75,abs(dx)*.31) and abs(roll)<.009
                        and abs(dx)<width*.046 and abs(dy)<height*.012):
                    sample = dx/width,dy/height
        stream.append(sample)
        old,previous = gray,mask
    indices = [i for i,r in enumerate(stream) if r is not None]
    if len(indices)<max(8,len(stream)*.73) or max(np.diff([0,*indices,len(stream)]))>max(3,.18*fps):
        return
    steps = np.stack([np.interp(np.arange(len(stream)),indices,v) for v in np.array([stream[i] for i in indices]).T],1)
    trace = _smooth(np.cumsum(steps,axis=0),.055*fps)
    dx,dy = np.ptp(trace,axis=0)
    if not .069 < dx < .48 or dy>.35*dx or dx < .6*np.abs(np.diff(trace[:,0])).sum():
        return
    return (trace[:,0]-trace[0,0]).round(6)


def prepare(data, shot, cancel):
    if __package__:
        from .previs_view_motion import _images
    else:
        from previs_view_motion import _images
    stage = shot.get('stage_roles') or {}
    rows = stage.get('actors') or ()
    total = shot['end']-shot['first']
    if (stage.get('kind')!='unknown' or stage.get('view') not in ('unknown','portrait')
            or not data.get('source') or not data.get('fps') or not data.get('width')
            or not 12<=total<=min(660,20*data['fps'])
            or len(rows)!=len(shot.get('actors',())) or len(rows)>3
            or shot.get('vehicle_view') or shot.get('held_props') or shot.get('detail_view')
            or stage.get('low_stance') or shot.get('contact_groups')
            or any(len(r.get('box') or ())!=4 or not r.get('first') or not r.get('last') for r in rows)
            or not _static(shot,total)):
        return
    motion = _estimate(_images(data,shot,cancel),rows,shot['first']+1,data['width'],data['fps'])
    if motion is None or len(motion)!=total:
        return
    first = shot['first']+1
    shot['view_motion'] = dict(kind='background_pan',offset=motion.tolist(),
        review_frames=[first+int(np.argmax(np.abs(np.gradient(motion)))), first+total//2])
    return True


def install(scene, shot, actors, cam, width):
    from mathutils import Quaternion
    from . import previs_stage_scene as st
    plan = shot['view_motion']
    start = shot['first']+1
    group = [cam]+[rig for rig,_ in actors]
    # Never rotate edited rigs, cameras shared across cuts, existing offsets
    # or constraints that would immediately undo the correction.
    if (cam.data.type!='PERSP' or [m.frame for m in scene.timeline_markers if m.camera==cam]!=[start]
            or any(o.parent or o.constraints or o.rotation_mode=='AXIS_ANGLE'
                   or str(o.get('octap_previs_shot_id',shot['id']))!=str(shot['id'])
                   or any(abs(d-1.)>1.e-5 for d in o.delta_scale)
                   or o.delta_location.length>1.e-5 or o.delta_rotation_quaternion.angle>1.e-5
                   or max(abs(a) for a in o.delta_rotation_euler)>1.e-5
                   or any(c.data_path.startswith('delta_') for c in st._curves(o))
                   or (o.animation_data and (o.animation_data.drivers or o.animation_data.nla_tracks))
                   for o in group)
            or any(not st._ground(scene,str(shot['id']))[0] or any(b.constraints for b in rig.pose.bones)
                   for rig,_ in actors)):
        return
    offsets = plan['offset']
    if len(offsets)!=shot['end']-shot['first']:
        return
    samples = []
    for i,x in enumerate(offsets):
        scene.frame_set(start+i)
        pivot = cam.matrix_world.translation.copy()
        rot = cam.matrix_world.to_quaternion()
        if i==0:
            origin,orientation,focal = pivot,rot,st._pixel_focal(scene,cam,width)
        if ((pivot-origin).length>.07 or orientation.rotation_difference(rot).angle>.022
                or abs(st._pixel_focal(scene,cam,width)-focal)>.02*focal):
            return
        theta = math.atan(x*width/focal)
        if abs(theta)>.37:
            return
        yaw = Quaternion((0,0,1),theta)
        locations = [pivot+yaw@(obj.matrix_world.translation-pivot)-obj.matrix_world.translation
                     for obj in group[1:]]
        samples.append([i,theta,*[coord for delta in locations for coord in delta]])
    keep = st._simple_keys(samples,.0015)
    for i in keep:
        t = int(i)+start
        theta = samples[i][1]
        for j,obj in enumerate(group):
            if obj.rotation_mode=='QUATERNION':
                obj.delta_rotation_quaternion = Quaternion((0,0,1),theta)
                key = 'delta_rotation_quaternion'
            else:
                obj.delta_rotation_euler = (0.,0.,theta)
                key = 'delta_rotation_euler'
            obj.keyframe_insert(key,frame=t)
            if j:
                obj.delta_location = samples[i][3*j-1:3*j+2]
                obj.keyframe_insert('delta_location',frame=t)
    for obj in group:
        for curve in st._curves(obj):
            if curve.data_path.startswith('delta_'):
                for key in curve.keyframe_points:
                    key.interpolation = 'LINEAR'
                curve.update()
    return dict(changed=True,kind=plan['kind'],camera_keys=len(keep))
