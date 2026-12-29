"""Settle a newly fitted prop tracking camera while retaining its observed composition."""
import numpy as np

from . import previs_finish_camera as fc


def _register(prior, projected, intrinsics, size):
    """A single scale and film shift, estimated across all visible body landmarks."""
    valid = np.isfinite(prior).all(-1)
    if (len(prior)!=1 or not np.array_equal(valid,np.isfinite(projected).all(-1))
            or (valid.sum(2)<5).any()):
        return
    a,b = [v-np.nanmean(v,axis=2,keepdims=True) for v in (prior,projected)]
    norm = np.nansum(b*b,axis=(0,2,3))
    if (norm < (.08*min(size))**2).any():
        return
    ratio = np.nansum(a*b,axis=(0,2,3))/norm
    if np.max(abs(ratio-1.))>.06:
        return
    ratio += .25*(fc.lowpass(ratio,2)-ratio)
    film = intrinsics.copy()
    film[:,:2] *= ratio[:,None]
    center = intrinsics[None,:,None,2:]*size
    scaled = center+(projected-center)*ratio[None,:,None,None]
    film[:,2:] += np.nanmean(prior-scaled,axis=2)[0]/size
    return film


def _stops(source, before, after, frames, fps, height):
    """Reduce small changes at measured turns without moving the underlying rig."""
    delta = np.zeros((len(frames),2))
    for _ in range(4):
        current = after+delta[None,:,None]
        changed = fc._reversal_budget(source,before,current,frames,fps,height)
        if not changed:
            return delta
        errors = before-current
        step = max(1,int(np.ceil(fps/30.)))
        for row in changed:
            i = row['frame']-int(frames[0])
            joints = row['joints']
            if step>i or i+step>=len(frames):
                return
            gap = errors[0,i,joints]-.5*(errors[0,i-step,joints]+errors[0,i+step,joints])
            delta[i] += .75*gap.mean(0)
        if not np.isfinite(delta).all() or np.abs(delta).max()>height*.001:
            return


def _validate(reference, target, film):
    from .previs_acceptance import _camera_comparison
    base,fl,actual,original,focal,points,prior,src,windows,evidence,frames,size,fps = reference
    revised = focal*film[:,0]/original[:,0]
    _,failures = _camera_comparison(base,target,fl,revised,int(frames[0]),size[1])
    if failures or not np.isfinite(film).all() or not np.isfinite(target).all():
        return
    screen = fc._project(points,target,film,size)
    if not np.array_equal(np.isfinite(prior),np.isfinite(screen)):
        return
    dist = np.linalg.norm(prior-screen,axis=3)
    if (np.nanmax(dist)>.004*min(size) or np.nanpercentile(dist,95)>.0015*min(size)
            or fc._reversal_budget(src,prior,screen,frames,fps,size[1])):
        return
    maximum,rejected = fc._projection_budget(windows,points,evidence,target,film,size)
    if not rejected:
        return dict(peak_change_px=float(np.nanmax(dist)),p95_px=float(np.nanpercentile(dist,95)),
                    source_change_px=float(maximum))


def _fits(reference):
    base,fl,actual,intrinsics,focal,points,prior,src,windows,evidence,frames,size,fps = reference
    if not windows or len(frames)<fps or not np.isfinite(actual).all():
        return
    # Smooth only scene assembly's added translation, in the original camera gauge.
    gauge = actual[0,:3,:3]@base[0,:3,:3].T
    original = base[:,:3,3]@gauge.T
    offset = actual[:,:3,3]-original
    for radius in sorted({max(2,round(fps*x)) for x in (.16,.24,.30,.37,.44,.55)}):
        target = actual.copy()
        target[:,:3,3] = original+fc.lowpass(offset,radius)
        if np.linalg.norm(target[:,:3,3]-actual[:,:3,3],axis=1).max()>.15:
            continue
        projected = fc._project(points,target,intrinsics,size)
        film = _register(prior,projected,intrinsics,size)
        if film is None:
            continue
        adjusted = fc._project(points,target,film,size)
        delta = _stops(src,prior,adjusted,frames,fps,size[1])
        if delta is None:
            continue
        film[:,2:] += delta/size
        if _validate(reference,target,film):
            yield target,film,radius


def _channels(owner, channels, frames, tolerance):
    from .compat import action_curves
    from .previs_prop_fit import sparse
    action = owner.animation_data
    if (not action or not action.action or action.action.library or action.drivers
            or not action.action_slot or any(not track.mute for track in action.nla_tracks)):
        raise ValueError('unsupported camera animation')
    original = action.action
    index = list(original.slots).index(action.action_slot)
    keys = sparse(np.column_stack(list(channels.values()))/np.asarray(tolerance),1.)
    copy = original.copy()
    rollback = (owner,original,copy,index)
    try:
        remaining = set(channels)
        for curve in action_curves(copy,copy.slots[index],require_slot=True):
            key = curve.data_path,curve.array_index
            if key not in channels:
                continue
            if (key not in remaining or curve.lock or curve.mute or curve.modifiers or curve.sampled_points
                    or any(not frames[0]<=p.co.x<=frames[-1] for p in curve.keyframe_points)):
                raise ValueError('unsupported tracking curve')
            remaining.remove(key)
            curve.keyframe_points.clear()
            for i in keys:
                p = curve.keyframe_points.insert(float(frames[i]),float(channels[key][i]),options={'FAST'})
                p.interpolation = 'LINEAR'
            curve.update()
        if remaining:
            raise ValueError('incomplete tracking curves')
        copy.update_tag()
        action.action = copy
        action.action_slot = copy.slots[index]
        return rollback
    except BaseException:
        fc._restore(*rollback)
        raise


def _apply(context, row, data):
    from .previs_acceptance import _camera_comparison
    from .previs_source_joints import observations
    scene = context.scene
    camera,rig,shot,actor = row
    sensor = camera.data
    fps = data['fps']
    if (not 12<=fps<=60 or camera.parent or camera.constraints or camera.library or sensor.library
            or sensor.users!=1 or sensor.type!='PERSP' or sensor.sensor_fit!='HORIZONTAL'
            or camera.rotation_mode!='QUATERNION' or any(camera.lock_location)
            or scene.render.pixel_aspect_x!=scene.render.pixel_aspect_y):
        return
    size = np.array([data['width'],data['height']])
    frames = np.arange(shot['first']+1,shot['end']+1)
    base,fl = fc._baseline(shot,len(frames),fps)
    (actual,lens,position,intrinsics),points = fc._capture(scene,camera,frames,[row])
    focal = lens*size[0]/sensor.sensor_width
    _,failures = _camera_comparison(base,actual,fl,focal,int(frames[0]),size[1])
    if {x['channel'] for x in failures}!={'translation_m'}:
        return
    evidence = observations(shot,actor,size,fps)[None]
    windows = list(fc._source_windows(points,evidence,actual,intrinsics,size,fps))
    src = evidence[...,:2].copy()
    src[(evidence[...,2]<.65)|(src<0).any(-1)|(src>=size).any(-1)] = np.nan
    prior = fc._project(points,actual,intrinsics,size)
    reference = base,fl,actual,intrinsics,focal,points,prior,src,windows,evidence,frames,size,fps
    for target,film,radius in _fits(reference):
        loc = position+target[:,:3,3]-actual[:,:3,3]
        props = {('lens',0):lens*film[:,0]/intrinsics[:,0],
                 ('shift_x',0):.5-film[:,2], ('shift_y',0):(film[:,3]-.5)*size[1]/size[0]}
        rollback = []
        adopted = False
        try:
            rollback.append(_channels(camera,{('location',k):loc[:,k] for k in range(3)},frames,[.00005]*3))
            rollback.append(_channels(sensor,props,frames,[.00045,.000002,.000002]))
            (new,f,_,k),_ = fc._capture(scene,camera,frames)
            report = _validate(reference,new,k)
            if not report or not np.allclose(k,film,atol=1.e-5,rtol=0.):
                continue
            for _,old,_,_ in rollback:
                old.use_fake_user = True
            adopted = True
            return dict(report,radius=radius,before=len(failures),
                        restore=[dict(action=old.name,slot=i) for _,old,_,i in rollback])
        finally:
            if not adopted:
                for values in reversed(rollback):
                    fc._restore(*values)


def settle(context,cast,data,framing):
    """Operate only on new single-carrier takes whose portrait orbit was fitted."""
    scene = context.scene
    saved = scene.frame_current,scene.frame_subframe
    reports = {}
    try:
        for row in cast:
            camera,rig,shot,actor = row
            key = str(shot['id'])
            if (not (framing.get(key) or {}).get('orbit') or not camera.get('octap_prop_image_ruler')
                    or len(shot.get('actors',()))!=1 or rig.get('octap_block_preset')!='REFERENCE'
                    or sum(c[0]==camera for c in cast)!=1):
                continue
            try:
                result = _apply(context,row,data)
            except (ValueError,IndexError,KeyError,OSError):
                continue
            if result:
                reports[key] = result
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
    return reports
