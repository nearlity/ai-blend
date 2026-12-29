"""Reconcile cropped cast bearings when a moving camera solve becomes unstable."""

import numpy as np


def prepare(shot,members,w,h,fps):
    stage = shot.get('stage_roles') or {}
    if (stage.get('kind')!='unknown' or len(members)<2 or len(members)>6
            or len(members)!=len(shot['actors']) or shot.get('contact_groups')
            or shot.get('vehicle_observations') or any(p.get('kind')!='round' for p in shot.get('held_props',()))):
        return
    n = shot['end']-shot['first']
    if n<fps or not all(r['share']>.84 and r['face']>.64 and r['witness'] is None for r in members):
        return
    if not any(r['border'] and r['leg']<.12 and r['box'][3]>.91*h for r in members):
        return
    if __package__:
        from .previs_stage_roles import lowpass
    else:
        from previs_stage_roles import lowpass
    for r in members:
        init = r['screen'].copy()
        j = r['joints']
        mid = j[:,5:7,:2].mean(1)
        hip = j[:,11:13,:2].mean(1)
        lens = np.linalg.norm(mid-hip,axis=1)
        valid = (np.min(j[:,[5,6,11,12],2],axis=1)>.32)&r['valid']&(lens>.09*h)
        if valid.sum()<.3*n:
            continue
        body = np.interp(np.arange(n),np.where(valid)[0],lens[valid])
        # Smooth confidence drop-outs before thinning to body-scale changes.
        span = max(1,round(.15*fps))
        for k in range(2):
            sig = init[:,k]
            med = np.median(np.lib.stride_tricks.sliding_window_view(
                np.pad(sig,span,mode='edge'),2*span+1),axis=1)
            init[:,k] = np.clip(sig,med-.045*h,med+.045*h)
        init[:,2] = lowpass(body[:,None],span)[:,0]
        sm = lowpass(init,max(1,round(.08*fps)))
        row = stage['actors'][r['segment']]
        fold = _kneel(j,h,fps)
        if fold:
            a,b,i = fold
            row['ground_knee'] = [a+shot['first']+1,b+shot['first']+1,i]
        row['body_anchors'] = [[int(i+shot['first']+1),*sm[i,:3].round(3).tolist()]
             for i in sorted(set(range(r['first'],r['last']+1,max(1,round(fps/10))))|{r['last']})]


def _kneel(j,h,fps):
    # A kneeling shin and the opposite thigh remain nearly level together.
    for i in (0,1):
        hip,knee,ankle,other,opposite = (j[:,k]for k in (11+i,13+i,15+i,12-i,14-i))
        valid = (knee[:,2]>.55)&(hip[:,2]>.55)&(opposite[:,2]>.5)&(other[:,2]>.45)
        low = (knee[:,1]>hip[:,1]+.115*h)&(knee[:,1]>.76*h)&(hip[:,1]>.55*h)
        fold = (abs(opposite[:,1]-other[:,1])<.077*h)&(abs(opposite[:,0]-other[:,0])>.108*h)
        contact = (ankle[:,2]>.43)&(abs(ankle[:,1]-knee[:,1])<.084*h)&(abs(ankle[:,0]-knee[:,0])>.13*h)
        obs = np.where(valid&low&fold&contact)[0]
        if len(obs)<max(2,.45*fps) or np.max(np.diff(obs))>.32*fps:
            continue
        a,b = int(obs[0]),int(obs[-1])
        continuation = low&fold&(knee[:,2]>.33)&(opposite[:,2]>.4)
        window = max(2,round(.28*fps))
        while b+1<len(j):
            if continuation[b+1]:
                b+=1
                continue
            # Bridge only a short confidence gap inside a low pose. A positive
            # observation of the pelvis rising ends support immediately.
            if not low[b+1] or continuation[b+1:b+1+window].mean()<=.46:
                break
            b+=1
        if b-a<.88*fps:
            continue
        return a,b,i


def _maintain(scene,rig,row,fps):
    # Prefer a complete low pose from this actor over synthesized foot targets.
    from . import previs_stage_scene as st
    a,b,leg = row['ground_knee']
    side = ('left','right')[leg]
    quality = []
    for t in range(a,min(b+1,a+round(.78*fps))):
        scene.frame_set(t)
        foot = rig.matrix_world@rig.pose.bones[side+'_foot'].head
        knee = rig.matrix_world@rig.pose.bones[side+'_shin'].head
        quality.append((abs(knee.z-foot.z)+abs(st._hip(rig).z-st._bottom(rig)-.46),t))
    if not quality or min(quality)[0]>.24:
        return
    _,anchor = min(quality)
    paths = {rig.pose.bones[s+'_'+name].path_from_id('rotation_quaternion')
             for s in ('left','right') for name in ('thigh','shin','foot')}
    for c in st._curves(rig):
        if c.data_path not in paths:
            continue
        value = c.evaluate(anchor)
        for key in list(c.keyframe_points)[::-1]:
            if anchor-.01<=key.co.x<=b+.01:
                c.keyframe_points.remove(key,fast=True)
        for t in (anchor,b):
            k = c.keyframe_points.insert(t,value,options={'FAST'})
            k.interpolation = 'LINEAR'
        c.update()


def _bridge_crouch(scene,rig,row,fps,h):
    from . import previs_stage_scene as st
    ticks = np.arange(row['first'],row['last']+1)
    track = np.asarray(row['body_anchors'])
    y = np.interp(ticks,track[:,0],track[:,2])/h
    z = []
    for t in ticks:
        scene.frame_set(int(t))
        z.append(st._head(rig).z-st._bottom(rig))
    # In a shoulder crop, reject a very brief down-up leg switch with no
    # corresponding source head drop. Keep the original arms and gait.
    for lo in np.where(np.diff(z)<-.23)[0]:
        hi = next((i+1 for i in range(lo+1,min(len(z)-1,lo+1+round(.32*fps)))
                   if z[i+1]-z[i]>.23 and abs(z[lo]-z[i+1])<.13),None)
        if hi is None or np.ptp(y[lo:hi+1])>.11:
            continue
        a,b = int(ticks[lo]),int(ticks[hi])
        for c in st._curves(rig):
            if not (c.data_path.endswith('.rotation_quaternion')
                    and any('_'+k+'"]' in c.data_path for k in ('thigh','shin','foot'))):
                continue
            values = [(t,c.evaluate(t)) for t in (a,b)]
            for k in list(c.keyframe_points)[::-1]:
                if a-.01<=k.co.x<=b+.01:
                    c.keyframe_points.remove(k,fast=True)
            for t,val in values:
                c.keyframe_points.insert(t,val,options={'FAST'}).interpolation='LINEAR'
            c.update()


def install(scene,shot,actors,cam,w,h,fps):
    from bpy_extras.object_utils import world_to_camera_view
    from . import previs_stage_scene as stage
    if (cam.parent or cam.constraints or cam.data.type!='PERSP' or
            any(not r.get('body_anchors') or any(c.data_path=='location' for c in stage._curves(a))
                for a,r in actors)):
        return
    pts = []
    for rig,row in actors:
        samples = []
        for t,x,y,scale in row['body_anchors']:
            scene.frame_set(t)
            if rig.hide_render:
                continue
            uv = world_to_camera_view(scene,cam,stage._head(rig))
            samples.append((t,x,y,scale,uv.z,abs(1.-uv.y-y/h),cam.matrix_world.translation.z))
        if len(samples)<fps*.4:
            return
        pts.append(np.asarray(samples))
    if (max(np.ptp(a[:,6]) for a in pts)<1.2 or
            sum((a[:,5]>.29).mean()>.17 for a in pts)<2):
        return
    if any(c.data_path=='delta_location' for c in stage._curves(cam)):
        return
    scene.frame_set(shot['first']+1)
    _,floor = stage._ground(scene,str(shot['id']))
    if floor is None:
        return
    focus = stage._pixel_focal(scene,cam,w)
    camera = []
    for t in range(shot['first']+1,shot['end']+1):
        scene.frame_set(t)
        pitch = stage._ray(scene,cam,.50,.50).z
        height = floor+.845-2.54*pitch
        height += cam.delta_location.z
        camera.append([t,*cam.delta_location[:2],height-cam.matrix_world.translation.z])
    for i in stage._simple_keys(camera,.008):
        t,*point = camera[i]
        cam.delta_location = point
        cam.keyframe_insert('delta_location',frame=t,group='镜头高度')
    for (rig,row),samples in zip(actors,pts):
        first,last = int(samples[0,0]),int(samples[-1,0])
        if row.get('ground_knee'):
            _maintain(scene,rig,row,fps)
        offsets = []
        base = float(np.median(samples[:,4]))
        cropped = row['evidence']['feet_ratio']<.1 and row['box'][3]>.91*h
        if not cropped and not row.get('ground_knee') and row['evidence']['feet_ratio']<.35:
            _bridge_crouch(scene,rig,row,fps,h)
        if not cropped:
            base = min(focus*.67/max(.18*h,np.median(samples[:,3])),base*1.16)
        for t in range(first,last+1):
            scene.frame_set(t)
            x,y,scale = [np.interp(t,samples[:,0],col)for col in samples[:,1:4].T]
            if cropped:
                x += np.sign(x-w*.5)*.20*scale
            head = stage._head(rig)
            ray = stage._ray(scene,cam,x/w,y/h)
            depth = np.clip(.60*focus/max(.2*h,scale),base*.78,base*1.22)
            goal = cam.matrix_world.translation+ray*depth
            ground = head.z-stage._bottom(rig)+floor
            if not cropped:
                goal.z = ground
            shift = goal-head
            offsets.append([t,*(rig.location+shift)])
        for i in stage._simple_keys(offsets,.012):
            t,*pos = offsets[i]
            rig.location = pos
            rig.keyframe_insert('location',frame=t,group='角色取景')
        for c in stage._curves(rig):
            if c.data_path=='location':
                for p in c.keyframe_points:
                    p.interpolation='LINEAR'
    return dict(shot=str(shot['id']),changed=True,view='bearing_recovery')
