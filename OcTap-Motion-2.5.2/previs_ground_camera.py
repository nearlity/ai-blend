"""Calibrate unresolved camera height from source-confirmed ground contact.

Move camera and generated actors together: the measured actor projections and
rig shapes remain unchanged. This does not claim to recover metric translation.
"""
import json
from pathlib import Path
import numpy as np


def unresolved_translation(quality):
    return bool(quality.get('rotation_only') and 'translation unresolved' in quality.get('motion_policy',''))


def posture_mask(observations, evidence, first, fps, width):
    """Associate sparse semantic observations only to a unique measured actor."""
    count=len(evidence[0]) if evidence else 0
    votes=[[] for _ in evidence]
    positions={'left':.2,'middle':.5,'right':.8}
    for row in observations:
        frame=int(row['frame'])-first-1
        if not 0<=frame<count:continue
        centers=[]
        for points in evidence:
            valid=points[frame,:,2]>.45
            centers.append(float(np.median(points[frame,valid,0]))/width if valid.sum()>=4 else np.nan)
        for person in row['people']:
            if person.get('posture')!='lying' or person.get('position') not in positions:continue
            target=positions[person['position']]
            ranked=sorted((abs(x-target),i) for i,x in enumerate(centers) if np.isfinite(x))
            if not ranked or ranked[0][0]>.29:continue
            if len(ranked)>1 and ranked[1][0]-ranked[0][0]<.10:continue
            votes[ranked[0][1]].append(frame)
    masks=[]
    for anchors in votes:
        mask=np.zeros(count,bool)
        for f in anchors:mask[max(0,f-round(.7*fps)):min(count,f+round(.7*fps)+1)]=True
        for a,b in zip(anchors,anchors[1:]):
            if b-a<=4*fps:mask[a:b+1]=True
        masks.append(mask)
    return masks


def height_step_bounds(fps, root_steps, count, *, root_speed=1.8):
    """Limit the common gauge to the velocity budget of every visible rig."""
    low=np.full(count-1,-.7/fps)
    high=np.full(count-1,.7/fps)
    for steps in root_steps:
        available=np.isfinite(steps).all(axis=1)
        velocity=steps[available]
        speed_squared=(velocity*velocity).sum(axis=1)
        limit=np.maximum((root_speed/fps)**2,speed_squared)
        allowance=np.sqrt(np.maximum(0.,limit-(velocity[:,:2]**2).sum(axis=1)))
        low[available]=np.maximum(low[available],np.minimum(0.,-velocity[:,2]-allowance))
        high[available]=np.minimum(high[available],np.maximum(0.,-velocity[:,2]+allowance))
    return low,high


def smooth_height(samples,fps,root_steps=()):
    """Bound calibration speed, retaining unsupported spans as uncalibrated."""
    out=np.zeros(len(samples));valid=np.flatnonzero(np.isfinite(samples))
    if len(valid)<max(4,round(.15*fps)):return out
    low,high=height_step_bounds(fps,root_steps,len(samples))
    cuts=np.r_[0,np.flatnonzero(np.diff(valid)>fps)+1,len(valid)]
    for a,b in zip(cuts,cuts[1:]):
        ids=valid[a:b]
        if len(ids)<max(4,round(.15*fps)):continue
        start,end=ids[0],ids[-1]+1
        values=np.interp(np.arange(start,end),ids,np.asarray(samples)[ids]).clip(-.65,.65)
        radius=max(1,round(.12*fps));kernel=np.ones(2*radius+1)/(2*radius+1)
        values=np.convolve(np.pad(values,(radius,radius),mode='edge'),kernel,'valid')
        # Blend only at an unobserved boundary, never across a cut.
        fade=max(2,round(.3*fps))
        if start:values[:min(fade,len(values))]*=np.linspace(0,1,min(fade,len(values)))
        if end<len(out):values[-min(fade,len(values)):]*=np.linspace(1,0,min(fade,len(values)))
        # Bound the curve after the fade. The backward pass limits how far
        # the curve can move before returning to its unsupported boundary.
        if end<len(out):
            tail=slice(start,end-1)
            values=np.clip(values,np.r_[-np.cumsum(high[tail][::-1])[::-1],0.],
                           np.r_[-np.cumsum(low[tail][::-1])[::-1],0.])
        for i in range(1,len(values)):
            step=start+i-1
            values[i]=np.clip(values[i],values[i-1]+low[step],values[i-1]+high[step])
        if end<len(out):values[-1]=0.
        out[start:end]=values
    return out


def apply(scene,cast,data,blockout,*,limit_root_speed=False):
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from .previs_source_joints import observations
    from .compat import action_curves
    temporal={str(s['shot']):s.get('temporal_observations',[]) for s in
              data.get('scene_continuity',{}).get('performance_candidates',{}).get('shots',[])}
    report=[];old_frame=scene.frame_current
    try:
        for shot in data['shots']:
            quality=json.loads(Path(shot['quality']).read_text('utf8'))
            if not unresolved_translation(quality):continue
            entries=[r for r in cast if r[2]['id']==shot['id']]
            if not entries or any(r[1].parent or r[1].get('octap_custom_character') for r in entries):continue
            floors=[o for o in blockout.get('objects',[]) if o.get('shot_id')==shot['id'] and o.get('name')=='地面' and o.get('kind')=='BOX' and not any(o.get('rotation',[]))]
            if len(floors)!=1:continue
            floor=floors[0]['location'][2]+floors[0]['size'][2]/2
            camera = entries[0][0]
            if camera.get('octap_trusted_support_floor'):
                from .previs_body_ground import apply as protect_torso
                calibrated = protect_torso(scene,entries,shot,data,blockout)
                if calibrated is not None:
                    report.append(calibrated)
                    continue
            if not temporal.get(shot['id']):
                continue
            evidence=[observations(shot,r[3],(data['width'],data['height']),data['fps']) for r in entries]
            masks=posture_mask(temporal[shot['id']],evidence,shot['first'],data['fps'],data['width'])
            if not any(m.any() for m in masks):continue
            camera=entries[0][0];count=shot['end']-shot['first'];samples=np.full(count,np.nan)
            for i in np.flatnonzero(np.any(masks,axis=0)):
                scene.frame_set(shot['first']+int(i)+1);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
                contacts=[];confirmed=False
                for k,(_,rig,_,_) in enumerate(entries):
                    if rig.hide_render:continue
                    pts=evidence[k][i]
                    if (pts[:,2]>.55).sum()<4:continue
                    verts=[]
                    for obj in rig.children_recursive:
                        if obj.type=='MESH' and not obj.hide_render:
                            ev=obj.evaluated_get(deps);verts.extend(ev.matrix_world@v.co for v in ev.data.vertices)
                    if not verts:continue
                    low=min(verts,key=lambda p:p.z);uv=world_to_camera_view(scene,camera,low)
                    if uv.z<=0 or not .01<uv.x<.99 or not .01<uv.y<.99:continue
                    if masks[k][i]:confirmed=True
                    elif not (pts[15:17,2]>.65).any():continue
                    contacts.append(float(low.z-floor))
                if confirmed and contacts and np.ptp(contacts)<.23:
                    samples[i]=-float(np.median(contacts))
            if np.count_nonzero(np.isfinite(samples))<max(4,round(.15*data['fps'])):continue
            # Delta translation is in the common parent-free world gauge.
            # Record every actor, including currently hidden segments.
            targets=[camera]+[r[1] for r in entries]
            bases=[]
            root_tracks=np.full((len(entries),count,3),np.nan) if limit_root_speed else None
            for i in range(count):
                scene.frame_set(shot['first']+i+1)
                bases.append([float(o.delta_location.z) for o in targets])
                if root_tracks is not None:
                    for k,(_,rig,_,_) in enumerate(entries):
                        if not rig.hide_render and rig.pose.bones.get('hips'):
                            root_tracks[k,i]=rig.matrix_world@rig.pose.bones['hips'].head
            steps=() if root_tracks is None else np.diff(root_tracks,axis=1)
            shifts=smooth_height(samples,data['fps'],steps)
            if abs(shifts).max(initial=0)<.015:continue
            for i,shift in enumerate(shifts):
                scene.frame_set(shot['first']+i+1)
                for obj,base in zip(targets,bases[i]):
                    obj.delta_location.z=base+float(shift)
                    obj.keyframe_insert('delta_location',index=2,frame=shot['first']+i+1)
            for obj in targets:
                if obj.animation_data and obj.animation_data.action:
                    for curve in action_curves(obj.animation_data.action):
                        if curve.data_path=='delta_location' and curve.array_index==2:
                            for key in curve.keyframe_points:key.interpolation='LINEAR'
            report.append(dict(shot=shot['id'],observed_frames=int(np.isfinite(samples).sum()),
                               maximum_height_correction_m=float(abs(shifts).max()),projection_preserved=True))
    finally:scene.frame_set(old_frame)
    scene['octap_ground_camera_review']=json.dumps(report)
    return report
