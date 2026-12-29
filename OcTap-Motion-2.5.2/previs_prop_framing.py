"""Reject a runaway monocular zoom only with independent rigid scale witnesses."""
import json
import numpy as np


def evidence(shot, lens, fps, width):
    # Features on separate subjects must span the shot. A close object, brief
    # crossing or real pull-back shared by the subjects cannot constrain a zoom.
    n = shot['end'] - shot['first']
    if n < 3*fps or len(lens) < 8 or not np.isfinite(lens).all():
        return None
    span = max(1, len(lens)//8)
    a,b = float(np.median(lens[:span])), float(np.median(lens[-span:]))
    if a < 23 or b <= 0 or b >= 16 or a/b < 2.2:
        return None
    witnesses = {}
    for item in shot.get('held_props',()):
        if item['kind']!='umbrella' or float(item.get('confidence',0)) < .55:
            continue
        rows=np.asarray(item.get('keys',()),dtype=float)
        if rows.ndim!=2 or len(rows)<4 or rows.shape[1]<6:
            continue
        valid=rows[np.isfinite(rows).all(axis=1) & (rows[:,5]>.12*width)]
        start=valid[valid[:,0]<=shot['first']+.25*n,5]
        end=valid[valid[:,0]>shot['end']-.25*n,5]
        if len(start) and len(end):
            ratio=float(np.median(end)/np.median(start))
            if ratio <= max(.55, b/a*1.45):
                return None
            witnesses[str(item['actor'])]=round(ratio,4)
    if len(witnesses)<2:
        return None
    return dict(initial_mm=round(a,3),end_mm=round(b,3),scale_ratios=witnesses)


def guard(scene,data,retake=None):
    from . import agent_camera
    from .compat import action_curves
    results={}
    for shot in data['shots']:
        if not shot.get('held_props') or (retake and int(shot['id'])!=int(retake)):
            continue
        first,end,marker=agent_camera._range(scene,shot)
        source=marker.camera
        if source.parent or source.constraints or source.get('octap_camera_previous'):
            continue
        row = _observed_portrait(shot) or _close_grip(shot)
        if row is not None:
            result = _portrait(scene,data,shot,source,row)
            if result:
                results[str(shot['id'])]=result
            continue
        frames=np.linspace(first,end,min(80,end-first+1))
        check=evidence(shot,agent_camera._values(source.data,'lens',frames).ravel(),
                       data['fps'],data['width'])
        if not check:
            continue
        # Preserve the unmodified solver camera for restoration. The camera
        # translation still drives the tracking shot. Only generated channels
        # with a constant correction need the two boundary keys.
        candidate=agent_camera.preview(scene,shot,dict(mode='LOCK',anchor_frame=first,
                                                       channels=['LENS','ORIENTATION']))
        try:
            camera=marker.camera
            for owner in (camera,camera.data):
                ad=owner.animation_data
                if ad and ad.action:
                    for curve in action_curves(ad.action,ad.action_slot,require_slot=True):
                        if curve.data_path not in ('lens','rotation_quaternion','delta_rotation_quaternion'):
                            continue
                        k=curve.keyframe_points
                        if len(k)>2 and k[0].co.x>=first and k[-1].co.x<=end:
                            value=curve.evaluate(first)
                            k.clear()
                            for frame in (first,end):
                                k.insert(frame,value).interpolation='LINEAR'
                            curve.update()
            camera['octap_prop_framing']=json.dumps(check)
            results[str(shot['id'])]=check
        except Exception:
            agent_camera.finish(scene,False,candidate['preview_id'])
            raise
        agent_camera.finish(scene,True,candidate['preview_id'])
    return results

def _observed_portrait(shot):
    """A repeated shaft/fabric fit supplies an independent perspective ruler."""
    rows = shot.get('held_props', ())
    if len(rows) != 1 or len(shot.get('actors', ())) != 1:
        return None
    row = rows[0]
    ev = row.get('evidence') or {}
    if (row.get('kind') != 'umbrella' or ev.get('method') != 'reflective_shaft_and_pattern'
            or row.get('status') != 'accepted' or len(row.get('hands', ())) != 1
            or len(row.get('face', ())) < 5 or len(row.get('keys', ())) < 5
            or len((ev.get('pattern_fit') or {}).get('shaft', ())) < 5):
        return None
    return row


def _ruler(row, frames, width, height, fps):
    """Return face x/y and local image scale, without extrapolating a lost wrist."""
    from .previs_prop_fit import observe, smooth
    try:
        face = observe(row['face'], frames)
        diam = observe(row['keys'], frames)[:,4]
    except (ValueError, IndexError):
        return None
    if (not np.isfinite(face).all() or not np.isfinite(diam).all()
            or np.median(diam) < .09*width or np.any(diam <= 0)):
        return
    radius = max(1, int(round(fps*.2)))
    med = np.array([np.median(diam[max(0,i-radius):i+radius+1]) for i in range(len(diam))])
    scale = smooth(np.clip(med, .075*width, 1.55*width), fps*.23) / 1.04
    desired = smooth(face, fps*.15)
    margin = np.minimum(.40*height, scale*.139)
    desired[:,1] = np.clip(desired[:,1],margin,height-margin)
    desired[:,0] = np.clip(desired[:,0],margin,width-margin)
    return desired, scale


def _close_grip(shot):
    rows = shot.get('held_props', ())
    if len(rows) != 1 or len(shot.get('actors', ())) != 1:
        return None
    row = rows[0]
    ev = row.get('evidence') or {}
    if (row.get('kind') == 'shaft' and row.get('status') == 'accepted'
            and ev.get('method') == 'near_face_two_hand_contour'
            and len(ev.get('observed', ())) >= 7 and len(row.get('hands', ())) == 2):
        return row


def _face_ruler(points, physical, width, height, rate, crop=None):
    """A cropped shaft no longer measures zoom. Track the bilateral face instead."""
    from .previs_prop_fit import smooth
    p = np.asarray(points, float)
    if p.ndim != 3 or p.shape[1:] != (17, 3) or not (.05 < physical < .6):
        return
    eyes = p[:,1:3,:2].mean(1)
    ears = p[:,3:5,:2].mean(1)
    span = np.linalg.norm(p[:,3,:2]-p[:,4,:2],axis=1)
    separation = np.linalg.norm(p[:,1,:2]-p[:,2,:2],axis=1)
    valid = ((p[:,1:3,2].min(1)>.48) & (p[:,3:5,2].min(1)>.24)
             & (span>.075*min(width,height)) & (span<1.2*max(width,height))
             & (separation>.18*span) & (separation<.55*span)
             & (np.linalg.norm(eyes-ears,axis=1)<.55*span))
    ix = np.flatnonzero(valid)
    if (len(ix)<max(8,.60*len(p)) or ix[0]>.45*rate
            or np.diff(ix).max()>.55*rate or np.median(span[ix])<.15*min(width,height)):
        return
    samples = np.column_stack((eyes*.6+ears*.4,span))
    filled = np.stack([np.interp(np.arange(len(p)),ix,v[ix]) for v in samples.T],axis=1)
    if ix[-1]<len(p)-1-.45*rate:
        # Only a measured continuation to the crop may carry the last face
        # offset. Reject an exit, release or an interior dropout.
        j = ix[-1]
        if crop is None or j<len(p)-1-1.4*rate or not np.isfinite(crop[j:]).all():
            return
        filled[j:,:2] += crop[j:] - crop[j]
    r = max(1,round(rate*.075))
    median = np.array([np.median(filled[max(0,i-r):i+r+1],axis=0) for i in range(len(p))])
    fitted = smooth(median,rate*.16)
    diameter = np.minimum(fitted[:,2]*1.06,.93*min(width,height))
    margin = diameter[:,None]*.34
    target = np.clip(fitted[:,:2],margin,np.array([width,height])-margin)
    return target,diameter/physical


def _portrait(scene,data,shot,camera,row):
    from . import previs_prop_scene as props
    from .previs_prop_fit import smooth, sparse
    from .compat import action_curves
    close = row.get('kind') == 'shaft'
    if (any(data.get('cast_signature') or ()) or camera.data.users!=1 or camera.data.library
            or camera.get('octap_prop_image_ruler') or camera.data.type!='PERSP'
            or camera.data.sensor_fit=='VERTICAL' or (not close and data['width']<data['height'])):
        return
    try:
        rig=props._carrier(scene,shot,row)
    except ValueError:
        return
    if rig.get('octap_generated_custom_cast') or props._locked(rig):
        return
    anchor=props._face_anchor(rig)
    if anchor is None:
        return
    head=rig.pose.bones['head']
    local=head.bone.matrix_local.inverted() @ anchor
    frames=list(range(shot['first']+1,shot['end']+1))
    width,height,rate=data['width'],data['height'],float(data['fps'])
    if len(frames)<rate or row['last']-row['first']<.6*len(frames):
        return
    if close:
        from .previs_source_joints import observations
        points=observations(shot,shot['actors'][0],(width,height),rate).copy()
        for f,*values in row.get('face_landmarks',()):
            if frames[0]<=f<=frames[-1] and len(values)==12:
                points[f-frames[0],1:5]=np.reshape(values,(4,3))
        crop=None
        clipped = row.get('evidence',{}).get('cropped',())
        if clipped and clipped[-1]>=frames[-1]-.10*rate and row['last']>=frames[-1]-.10*rate:
            from .previs_prop_fit import observe
            crop=observe(row['keys'],frames)[:,:2]
        solve=_face_ruler(points,float(rig.get('octap_previs_head_width',0)),width,height,rate,crop)
    else:
        solve=_ruler(row,frames,width,height,rate)
    if solve is None:
        return
    target,ppm=solve
    saved,sub=scene.frame_current,scene.frame_subframe
    xyz=[]
    views=[]
    try:
        for f in frames:
            scene.frame_set(f)
            if scene.camera != camera or rig.hide_render:
                return
            pos = camera.matrix_world.inverted() @ rig.matrix_world @ head.matrix @ local
            xyz.append(pos[:])
            views.append((camera.matrix_world.translation.copy(), camera.matrix_world.to_quaternion(), camera.delta_location.copy()))
    finally:
        scene.frame_set(saved,subframe=sub)
    x,y,z=np.asarray(xyz).T
    if np.min(-z)<.15 or not np.isfinite(xyz).all():
        return
    # Lens and distance must agree at each frame. Independent smoothing
    # made an isolated depth outlier appear as a jump in subject scale.
    sensor=camera.data.sensor_width
    film=max(width,height) if camera.data.sensor_fit=='AUTO' else width
    estimate=_top_view(row,frames,rate,ppm)
    staged = None
    if estimate is not None:
        from .previs_source_joints import observations
        observed=observations(shot,shot['actors'][0],(width,height),rate)
        target,ppm=_framing_landmarks(target,ppm,observed,height,rate)
        staged = _steady_view(np.asarray(xyz), ppm, sensor, width, rate)
    if close:
        # Keep the original viewing angle and broad distance, including real push-ins.
        staged = _steady_view(np.asarray(xyz), ppm, sensor, film, rate)
        estimate = np.full(len(frames),-np.pi/2)
    def solve_film(local):
        x,y,z=np.asarray(local).T
        lens = np.clip(ppm*(-z)*sensor/film,16.,150.)
        factor = lens*film/sensor/(-z)
        return np.column_stack((lens,(.5*width+x*factor-target[:,0])/film,
                                (target[:,1]-.5*height+y*factor)/film))
    values=solve_film(xyz if staged is None else staged)
    if not np.isfinite(values).all() or np.abs(values[:,1:]).max()>.95:
        return
    orbit=_orbit(camera,views,frames,xyz,estimate,rate,staged)
    if not orbit and staged is not None:
        values=solve_film(xyz)
    if not np.isfinite(values).all() or np.abs(values[:,1:]).max()>.95:
        return
    names=('lens','shift_x','shift_y')
    keep=sparse(values/np.array([.08,.0007,.0007]),1.)
    ad=camera.data.animation_data
    if ad and ad.action:
        for curve in action_curves(ad.action,ad.action_slot):
            if curve.data_path in names:
                for k in reversed(list(curve.keyframe_points)):
                    if frames[0]<=k.co.x<=frames[-1]:
                        curve.keyframe_points.remove(k,fast=True)
                curve.update()
    for i in keep:
        for name,value in zip(names,values[i]):
            setattr(camera.data,name,float(value))
            camera.data.keyframe_insert(name,frame=frames[i])
    ad=camera.data.animation_data
    for curve in action_curves(ad.action,ad.action_slot):
        if curve.data_path in names:
            for k in curve.keyframe_points:
                if frames[0]<=k.co.x<=frames[-1]:
                    k.interpolation='LINEAR'
    scene.frame_set(saved,subframe=sub)
    report=dict(measurement='bilateral_face' if close else 'face_and_canopy',samples=len(frames),keys=len(keep),orbit=orbit)
    if close and orbit:
        from . import previs_prop_seat
        try:
            seat=previs_prop_seat.install(scene,data,shot,rig,camera,frames,points)
            if seat:
                report['seat']=seat
        finally:
            scene.frame_set(saved,subframe=sub)
    camera['octap_prop_image_ruler']=json.dumps(report)
    return report

def _top_view(row, frames, fps, ppm):
    """Infer a high view only for an upright, foreshortened open dome.
    An edge-on canopy or a visible underside alone does not constrain pitch.
    """
    fit = row.get('evidence',{}).get('pattern_fit',{})
    spans = np.asarray(fit.get('fabric',()),float)
    rod = np.asarray(fit.get('shaft',()),float)
    if (spans.ndim!=2 or spans.shape[1]<5 or len(spans)<8 or rod.ndim!=2
            or rod.shape[1]<2 or len(rod)<8 or not np.isfinite(spans).all()
            or not np.isfinite(rod).all()):
        return
    ix = np.abs(np.interp(spans[:,0],rod[:,0],rod[:,1])) < 19.
    fx,fy = np.asarray(row['face'],float).T[1:]
    ft = np.asarray(row['face'],float)[:,0]
    dx = spans[:,3]-spans[:,1]
    dy = spans[:,4]-spans[:,2]
    center = np.interp(spans[:,0],ft,fx)
    face = np.interp(spans[:,0],ft,fy)
    ratio = dy/np.maximum(1.,dx)
    good = (ix & (dx>0) & (spans[:,2]>0) & (spans[:,1]<center) & (center<spans[:,3])
            & (spans[:,2]<face) & (face<=spans[:,4]+.045*dx) & (ratio>.25) & (ratio<.71))
    if good.sum()<8 or np.ptp(spans[good,0])<fps*.48:
        return
    # A projected circular rim has a minor/major ratio approaching sin(pitch).
    # Include the curved crown. Ease the prior as the framing becomes tight.
    pitch=np.clip(np.arcsin(np.median(ratio[good]))+.155,.34,.67)
    baseline=np.median(np.interp(spans[good,0],frames,ppm))
    factor=np.clip((baseline/ppm)**.68,.42,1.)
    # After a sustained approach, a receding lower edge no longer
    # measures the viewing angle. Ease into the closer framing.
    if fit.get('exit')=='bottom' and len(fit.get('exit_edge', ()))>=8:
        tighten=np.clip((ppm/baseline-1.85)/1.05,0.,1.)
        factor*=1.-.54*tighten*tighten*(3.-2.*tighten)
    return pitch*factor


def _steady_view(xyz, ppm, sensor, width, rate):
    from .previs_prop_fit import smooth
    dist = -xyz[:,2]
    # Retain broad dolly motion, regularize the ray and focal length.
    # A limited focal length alone changes the projected head size, so
    # dolly in by the same factor before projecting the measured face.
    radius = max(1,round(rate*.17))
    med = np.array([np.median(dist[max(0,i-radius):i+radius+1]) for i in range(len(dist))])
    lens = smooth(np.clip(med*ppm*sensor/width,24.,115.),rate*.36)
    depth = lens*width/(sensor*ppm)
    xy = smooth(xyz[:,:2]/dist[:,None],rate*.30)
    return np.column_stack((xy*depth[:,None],-depth))


def _orbit(camera, samples, frames, xyz, estimate, rate, staged=None):
    """Rotate the solved view around the measured head. Synchronize dolly
    distance with the film fit, including lens shifts.
    """
    from mathutils import Vector, Quaternion
    from .previs_prop_fit import smooth,sparse
    from .compat import action_curves
    if (estimate is None or camera.rotation_mode!='QUATERNION' or any(camera.lock_rotation)
            or any(camera.lock_location) or camera.delta_rotation_quaternion.angle>.001
            or not camera.animation_data or not camera.animation_data.action):
        return
    ad=camera.animation_data
    curves=list(action_curves(ad.action,ad.action_slot))
    if any(c.data_path.startswith('delta_rotation') for c in curves):
        return
    pitches=np.array([np.arcsin(np.clip((q@Vector((0,0,1))).z,-1.,1.)) for _,q,_ in samples])
    correction=smooth(np.maximum(0.,estimate-pitches),rate*.23)
    if staged is None and float(np.max(correction))<.06:
        return
    previous = None
    orientations = []
    for (_,q,_),angle in zip(samples,correction):
        rot=q@Quaternion((1.,0.,0.),-float(angle))
        if previous is not None:
            rot.make_compatible(previous)
        orientations.append(tuple(rot))
        previous = rot
    # Remove one-frame roll spikes before evaluating the orbit pivot. Filtering
    # a position separately would drag the head out of the measured framing.
    if staged is not None:
        orientations=smooth(np.asarray(orientations),rate*.16)
    result=[]
    for (position,q,delta),local,rotation in zip(samples,xyz,orientations):
        rot=Quaternion(rotation).normalized()
        point=Vector(local)
        wanted=point if staged is None else Vector(staged[len(result)])
        loc=position+q@point-rot@wanted-delta
        if result:
            rot.make_compatible(Quaternion(result[-1][3:]))
        result.append([*loc,*rot])
    selected=sparse(np.asarray(result)/[.002,.002,.002,.00018,.00018,.00018,.00018],1.)
    fields=('location','rotation_quaternion')
    for c in curves:
        if c.data_path in fields:
            for k in reversed(list(c.keyframe_points)):
                if frames[0]<=k.co.x<=frames[-1]:
                    c.keyframe_points.remove(k,fast=True)
            c.update()
    for i in selected:
        camera.location=result[i][:3]
        camera.rotation_quaternion=result[i][3:]
        for name in fields:
            camera.keyframe_insert(name,frame=frames[i])
    for c in action_curves(ad.action,ad.action_slot):
        if c.data_path in fields:
            for k in c.keyframe_points:
                if frames[0]<=k.co.x<=frames[-1]:
                    k.interpolation='LINEAR'
    return dict(start=float(np.rad2deg(pitches[0]+correction[0])),end=float(np.rad2deg(pitches[-1]+correction[-1])))


def overhead_placeholder(shot, rows, report, fps):
    row = _observed_portrait(shot)
    if row is None or len(rows)!=2 or not any(
            o['kind']=='BOX' and o['name']=='地面' for o in rows):
        return None
    panel = next((o for o in rows if o['kind']=='HULL' and o['name']=='背景占位'), None)
    if (panel is None or panel.get('set_part') or panel.get('set_asset')
            or panel['id'] in report.get('source_palette_frames',{})
            or report.get('structures') or report.get('residential_driveway')):
        return None
    frames = [shot['first']+1,shot['end']]
    estimate = _top_view(row,frames,fps,np.ones(2))
    if estimate is not None and estimate[0] >= np.deg2rad(30.):
        return panel


def _framing_landmarks(target, ppm, points, height, fps):
    # An eye is a poor substitute for the centre of a head in profile. The
    # near ear stays usable as the face looks up and the eyes move sideways.
    from .previs_prop_fit import smooth
    p=np.asarray(points,dtype=float)
    if p.shape!=(len(ppm),17,3) or not np.isfinite(p).all():
        return target,ppm
    target=target.copy()
    ears=p[:,3:5]
    ear=ears[np.arange(len(p)),np.argmax(ears[:,:,2],axis=1)]
    eyes=p[:,1:3]
    nose=p[:,0]
    spread=np.abs(eyes[:,0,0]-eyes[:,1,0])
    baseline=nose[:,0]-ear[:,0]
    valid=((ear[:,2]>.55)&(nose[:,2]>.5)&(eyes[:,:,2].min(axis=1)>.4)
           &(spread<.042*ppm)&(np.abs(baseline)>.06*ppm)&(np.abs(baseline)<.19*ppm))
    if valid.sum()>=fps*.4:
        delta=np.clip(ear[:,0]-.20*baseline-target[:,0],-.115*ppm,.115*ppm)
        profile=smooth(valid.astype(float),fps*.24)
        adjust=smooth(delta*valid,fps*.24)/np.maximum(.01,profile)
        target[:,0]+=adjust*np.clip((profile-.24)/.48,0.,1.)
        target[:,1]+=np.clip((profile-.45)/.48,0.,1.)*.019*ppm
    # In an overhead shot the apparent canopy diameter can understate the
    # walking scale. The hips and shoulders provide an independent bound.
    torso=p[:,[5,6,11,12]]
    shoulder=torso[:,:2,1].mean(axis=1)
    hips=torso[:,2:,1].mean(axis=1)
    amount=(hips-shoulder)/ppm
    trusted=((torso[:,:,2].min(axis=1)>.44)&(hips<.935*height)
             &(amount>.39)&(amount<.75)&(shoulder>target[:,1]-.04*ppm))
    weight=smooth(trusted.astype(float),fps*.32)
    enlargement=smooth(np.where(trusted,np.clip(amount/.455-1.,0.,.235),0.),fps*.32)
    change=enlargement*np.clip(weight/.50,0.,1.)
    # Leave additional headroom when a tilted canopy is visible at the top.
    target[:,1]+=np.clip(shoulder-target[:,1],0,.19*ppm)*change
    return target,ppm*(1.+change)
