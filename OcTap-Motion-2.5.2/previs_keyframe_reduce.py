"""Automatic sparse generated actions, accepted against evaluated motion."""
import json
import math
import numpy as np


def _exposure_contacts(times, positions, exposed, fps, foot):
    """Never infer planted limbs from the hidden part of a track."""
    contact=np.zeros(len(times)-1,dtype=bool)
    valid=exposed & np.isfinite(positions).all(axis=1)
    for start,stop in np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2):
        if stop-start<2:continue
        xyz=positions[start:stop]
        speed=np.linalg.norm(np.diff(xyz,axis=0),axis=1)/np.diff(times[start:stop])*fps
        stable=speed<.12
        if foot:
            stable &= xyz[1:,2]<np.percentile(xyz[:,2],25)+.04
        contact[start:stop-1]=stable
    return [(a,b) for a,b in np.flatnonzero(np.diff(np.r_[False,contact,False])).reshape(-1,2)
            if times[b]-times[a]>=.07*fps]


def _support_regressions(truth, actual, support, unit):
    # Preserve the original support height on stable contacts, including half frames.
    # No assumption that the support is at world Z=0 (steps and moving platforms).
    return support & ((truth[:,:,2]-actual[:,:,2])*unit>.001)


def indices(times, values, tolerance, pinned=()):
    """Linear error reduction with explicit event boundaries, in original time."""
    times, values = np.asarray(times), np.asarray(values)
    if len(times) < 3:return np.arange(len(times))
    keep = {0, len(times)-1}
    keep.update(int(i) for i in np.flatnonzero(np.isin(times,list(pinned))))
    spans = list(zip(sorted(keep)[:-1],sorted(keep)[1:]))
    while spans:
        a,b = spans.pop()
        if b-a < 2:continue
        error = abs(values[a+1:b]-np.interp(times[a+1:b],times[[a,b]],values[[a,b]]))
        at = int(np.argmax(error))+a+1
        if error[at-a-1] > tolerance:
            keep.add(at);spans.extend(((a,at),(at,b)))
    return np.array(sorted(keep))


def curve_knots(times, values, tolerance, pinned=()):
    """Shared transform knots with bounded cubic interpolation between exposures."""
    slopes=np.gradient(values,times,axis=0,edge_order=2)
    keep={0,len(times)-1,*map(int,np.flatnonzero(np.isin(times,list(pinned))))}
    spans=list(zip(sorted(keep)[:-1],sorted(keep)[1:]));linear=set()
    check=np.sort(np.r_[times,(times[:-1]+times[1:])*.5])
    truth=np.stack([np.interp(check,times,v) for v in values.T],axis=1)
    while spans:
        a,b=spans.pop();inside=(check>times[a])&(check<times[b])
        ticks=check[inside];dt=times[b]-times[a];u=((ticks-times[a])/dt)[:,None]
        predicted=((2*u**3-3*u**2+1)*values[a]+(u**3-2*u**2+u)*dt*slopes[a]
                   +(-2*u**3+3*u**2)*values[b]+(u**3-u**2)*dt*slopes[b])
        error=(abs(predicted-truth[inside])/tolerance).max(1)
        if error.max(initial=0)<=1:continue
        if b-a==1:
            linear.add((a,b));continue
        worst=ticks[int(error.argmax())]
        at=a+1+int(np.argmin(abs(times[a+1:b]-worst)))
        keep.add(at);spans.extend(((a,at),(at,b)))
    return np.array(sorted(keep)),slopes,linear


def _reduce_root_offsets(source_curve, target, markers, shared_ticks=None):
    """Keep adjacent native Bézier segments and certify longer linear spans."""
    keys=list(source_curve.keyframe_points)
    if (len(keys)<3 or target.lock or target.mute or target.modifiers or target.sampled_points
            or any(k.interpolation not in {'LINEAR','BEZIER'} for k in keys[:-1])):
        return 0
    ts=np.array([k.co.x for k in keys]);ys=np.array([k.co.y for k in keys])
    keep={0,len(keys)-1}
    keep.update(i for i,k in enumerate(keys) if k.type not in {'KEYFRAME','GENERATED'} or ts[i] in markers)
    if shared_ticks is not None:
        keep.update(np.flatnonzero(np.isin(ts,list(shared_ticks))).tolist())
    else:
        mids=(ts[:-1,None]+np.diff(ts)[:,None]*[.25,.5,.75]).ravel()
        checks=np.sort(np.r_[ts,mids])
        actual=np.array([source_curve.evaluate(float(t)) for t in checks])
        spans=list(zip(sorted(keep)[:-1],sorted(keep)[1:]))
        while spans:
            a,b=spans.pop()
            if b-a<2:continue
            inside=(checks>ts[a])&(checks<ts[b])
            ticks=checks[inside]
            error=abs(actual[inside]-np.interp(ticks,ts[[a,b]],ys[[a,b]]))
            if error.max()<=.00035:continue
            at=a+1+int(np.argmin(abs(ts[a+1:b]-ticks[error.argmax()])))
            keep.add(at);spans.extend(((a,at),(at,b)))
    indices=sorted(keep)
    if len(indices)==len(keys):return 0
    for i in reversed(range(len(keys))):
        if i not in keep:target.keyframe_points.remove(target.keyframe_points[i],fast=True)
    for j,(key,i) in enumerate(zip(target.keyframe_points,indices)):
        original=keys[i]
        key.handle_left_type=key.handle_right_type='FREE'
        key.handle_left=original.handle_left;key.handle_right=original.handle_right
        if j+1<len(indices) and indices[j+1]!=i+1:key.interpolation='LINEAR'
    target.update()
    return len(keys)-len(indices)


def _finish(steps):
    while True:
        try: next(steps)
        except StopIteration as done: return done.value


def _sample_steps(scene, rig, camera, times, names, size):
    import bpy
    from .agent_screen_pose import Projection
    positions=[];rotations=[];pixels=[];visible=[];exposures=[]
    for i,tick in enumerate(times):
        if i%12==0:yield f'{rig.name}  {i+1}/{len(times)}'
        scene.frame_set(math.floor(tick),subframe=float(tick%1))
        exposures.append(camera is None or (not rig.hide_render and not rig.hide_viewport))
        posed=rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mats=[posed.matrix_world@posed.pose.bones[n].matrix for n in names]
        points=np.array([m.translation[:] for m in mats])
        positions.append(points);rotations.append([m.to_quaternion()[:] for m in mats])
        if camera is None:
            pixels.append(np.zeros((len(names),2)))
            visible.append(np.zeros(len(names),dtype=bool))
            continue
        projection=Projection(scene,camera);view=np.asarray(projection.view)
        local=points@view[:3,:3].T+view[:3,3]
        valid=(-local[:,2]>projection.near)&(-local[:,2]<projection.far)&(not rig.hide_render)
        factor=projection.unit/np.maximum(-local[:,2],projection.near) if projection.unit else 1.
        xy=np.c_[(local[:,0]*factor-projection.left)/projection.span_x,
                 (projection.top-local[:,1]*factor)/projection.span_y]*size
        pixels.append(xy);visible.append(valid&(xy>=-size*.1).all(1)&(xy<=size*1.1).all(1))
    return np.array(positions),np.array(rotations),np.array(pixels),np.array(visible),np.array(exposures)


def _keyed_times(rig, raw, editable, identifier, names):
    from .compat import action_curves
    counts={}
    paths={rig.pose.bones[name].path_from_id() for name in names}
    for label,action in (('raw',raw),('editable',editable)):
        slot=next(s for s in action.slots if s.identifier==identifier)
        for curve in action_curves(action,slot,require_slot=True):
            if not curve.data_path.startswith('pose.bones['):continue
            group=curve.data_path.rsplit('.',1)[0]
            if group not in paths:continue
            counts.setdefault(group,{}).setdefault(label,set()).update(float(k.co.x) for k in curve.keyframe_points)
    return {name:{k:len(v) for k,v in counts.get(rig.pose.bones[name].path_from_id(),{}).items()} for name in names}


def source_regression(baseline, residual, old_turns, new_turns, fps, height):
    """Require changed motion, not a float32 change of a reversal label."""
    threshold=max(1.5,.005*height)
    changes=np.nan_to_num(np.linalg.norm(residual-baseline,axis=2),nan=0.)
    triplet_change=changes.copy()
    for gap in range(1,max(1,int(np.ceil(fps/30.)))+1):
        triplet_change[gap:]=np.maximum(triplet_change[gap:],changes[:-gap])
        triplet_change[:-gap]=np.maximum(triplet_change[:-gap],changes[gap:])
    turns_worse=((new_turns>old_turns+.5)|((old_turns<=threshold)&(new_turns>threshold)))
    return ((turns_worse&(triplet_change>.02))
            |(np.linalg.norm(residual,axis=2)>np.linalg.norm(baseline,axis=2)+.75))


def reduce_generated(scene, rig, camera, first, last, size, fps, evidence=None, *, spacing=0, refit=False):
    return _finish(_reduce_steps(scene,rig,camera,first,last,size,fps,evidence,spacing=spacing,refit=refit))


def _limb(name):
    name=name.casefold()
    side=('L' if name.startswith('left_') or name.endswith('.l') else
          'R' if name.startswith('right_') or name.endswith('.r') else '')
    if not side:return None
    for kind,parts in (('LEG',('thigh','shin','foot','ankle','toe')),('ARM',('upper_arm','forearm','hand','wrist'))):
        if any(part in name for part in parts):return side,kind
    return None


def _recovery_groups(rig,names,groups,*,limb_only=True):
    chains={}
    for bone in rig.pose.bones:
        group=bone.path_from_id()
        chain=_limb(bone.name)
        if chain and group in groups:
            chains.setdefault(chain,set()).add(group)
    result=[]
    for name in names:
        bone=rig.pose.bones[name]
        changed=set()
        while bone:
            group=bone.path_from_id()
            if group in groups:changed.add(group)
            chain=_limb(bone.name)
            if limb_only and chain:
                changed.update(chains.get(chain,()))
                break
            bone=bone.parent
        result.append(changed)
    return result


def _restore_spans(source_ticks,restored,shared,failed,attempt):
    anchors=source_ticks[np.isin(source_ticks,list(shared.union(restored)))]
    if len(anchors)>1:
        segment=np.clip(np.searchsorted(anchors,failed,side='right')-1,0,len(anchors)-2)
        for j in np.unique(segment):
            inside=source_ticks[(source_ticks>anchors[j])&(source_ticks<anchors[j+1])]
            if len(inside):
                restored.update(inside if attempt>=-3 else inside[len(inside)//2:len(inside)//2+1])
    if attempt>=-2:
        pos=np.searchsorted(source_ticks,failed)
        for j in range(-4,5):
            restored.update(source_ticks[np.clip(pos+j,0,len(source_ticks)-1)])


def _member_values(ticks, spec, original_curve=None):
    """Sample added anchors on a failed branch using Blender's actual key-time rules."""
    times, values = spec[:2]
    result = np.interp(ticks, times, values)
    if original_curve is not None:
        # Blender can evaluate a nearby float32 key exactly at an integer frame.
        # Linear interpolation across that tiny gap can change the measured root speed.
        added = (ticks > times[0]) & (ticks < times[-1]) & ~np.isin(ticks, times)
        for index in np.flatnonzero(added):
            result[index] = original_curve.evaluate(float(ticks[index]))
    return result


def _reduce_steps(scene, rig, camera, first, last, size, fps, evidence=None, *, spacing=0, refit=False,
                  event_mode=False, events=None, detached=False):
    import bpy
    from .compat import action_curves
    from .previs_sparse import RAW, EDIT, _assign
    ad=rig.animation_data
    from . import motion_curve_fit, motion_curve_publish
    if (not ad or not ad.action or (rig.get(EDIT) and not refit and not detached) or rig.library
            or (rig.get('octap_custom_character') and not (detached or rig.get('octap_rigify_native')
                or (rig.get('octap_generated_custom_cast') and 'octap_previs_actor' in rig
                    and rig.get(GENERATED_ACTION) and rig[GENERATED_ACTION]==action_signature(rig))))
            or (ad.use_nla and ad.nla_tracks and any(not t.mute for t in ad.nla_tracks))):
        return dict(status='preserved',reason='not_new_native_action')
    source=ad.action;slot=ad.action_slot
    if slot is None:return dict(status='preserved',reason='missing_action_slot')
    identifier=slot.identifier;specs={};pinned={first,last};root_offsets={};native_curves={}
    for curve in action_curves(source,slot,require_slot=True):
        if curve.data_path=='delta_location' and 'octap_previs_actor' in rig:
            root_offsets[curve.array_index]=curve
        prop=curve.data_path.rsplit('.',1)[-1]
        if (not curve.data_path.startswith('pose.bones[') or curve.lock or curve.mute or curve.modifiers
                or prop not in {'location','rotation_quaternion','rotation_euler','scale'}):continue
        keys=list(curve.keyframe_points)
        if len(keys)<3 or any(k.interpolation!='LINEAR' for k in keys[:-1]):continue
        times=np.array([k.co.x for k in keys]);values=np.array([k.co.y for k in keys])
        manual={float(k.co.x):k.type for k in keys if k.type not in {'KEYFRAME','GENERATED'}}
        # Decomposing a rigid pose can encode unit scale with float32 roundoff.
        # Keep intentional scale animation verbatim, without forcing dense keys
        # on every controller whose scale is constant at Blender precision.
        if prop=='scale' and np.ptp(values)>(1.e-4 if event_mode else 1.e-6) and not rig.get('octap_rigify_native'):
            continue
        specs[curve.data_path,curve.array_index]=(times,values,manual,prop)
        if event_mode:native_curves[curve.data_path,curve.array_index]=curve
    if not specs:return dict(status='preserved',reason='no_linear_samples')
    times=np.unique(np.concatenate([s[0] for s in specs.values()]))
    if len(times)>9000:return dict(status='preserved',reason='long_action_requires_chunks')
    pinned.update(m.frame for m in [*source.pose_markers,*scene.timeline_markers])
    animated={path.rsplit('.',1)[0] for path,_ in specs}
    names=[b.name for b in rig.pose.bones if b.bone.use_deform or b.path_from_id() in animated]
    if not names:return dict(status='preserved',reason='no_deform_bones')
    # Fractional exposure keys may sit either side of an integer due to float32
    # storage. Keep them for interpolation checks, but witness each source frame
    # exactly once so a near-duplicate cannot become a zero-duration triplet.
    integer_ticks=np.arange(max(first,math.ceil(times[0])),min(last,math.floor(times[-1]))+1)
    checks=np.unique(np.r_[times,(times[:-1]+times[1:])*.5,integer_ticks])
    if event_mode:
        checks=np.unique(np.r_[checks,(integer_ticks[:-1]+integer_ticks[1:])*.5])
    for c in root_offsets.values():
        root_t=np.array([k.co.x for k in c.keyframe_points])
        if len(root_t)>1:
            checks=np.unique(np.r_[checks,root_t,(root_t[:-1]+root_t[1:])*.5])
    frame,sub=scene.frame_current,scene.frame_subframe;candidate=None
    root_keys=sum(len(c.keyframe_points) for c in root_offsets.values())
    count=sum(len(s[0]) for s in specs.values())+root_keys
    try:
        truth=yield from _sample_steps(scene,rig,camera,checks,names,size)
        exposed=truth[4]
        if not exposed.any():return dict(status='preserved',reason='no_visible_exposure')
        exposure_at_keys=exposed[np.searchsorted(checks,times)]
        for edge in np.flatnonzero(np.diff(exposure_at_keys.astype(int))):
            pinned.update(times[max(0,edge-1):min(len(times),edge+3)])
        unit=float(scene.unit_settings.scale_length) if event_mode else 1.
        points=truth[0][np.searchsorted(checks,times)]*unit
        # Keep sustained contact entry/exit; exact shape and visibility stay native.
        contact_pins={}
        support=np.zeros((len(checks),len(names)),dtype=bool)
        for j,name in enumerate(names):
            lower=name.lower()
            foot=any(s in lower for s in ('foot','ankle','toe'))
            if not foot and not any(s in lower for s in ('hand','wrist')):continue
            for a,b in _exposure_contacts(times,points[:,j],exposure_at_keys,fps,foot):
                if camera is not None and foot and event_mode:
                    support[:,j] |= (checks>=times[a])&(checks<=times[b])&exposed
                bone=rig.pose.bones[name]
                while bone:
                    contact_pins.setdefault(bone.path_from_id(),set()).update((times[a],times[b]))
                    bone=bone.parent
                    if event_mode and bone and not _limb(bone.name):break
        limits=np.array([.004 if any(s in n.lower() for s in ('foot','ankle','toe')) else .008 for n in names])
        hip_column=names.index('hips') if 'hips' in names else None
        root_rows=np.searchsorted(checks,integer_ticks)
        root_pairs=exposed[root_rows[:-1]]&exposed[root_rows[1:]]
        if hip_column is not None and root_pairs.any():
            source_speed=np.linalg.norm(np.diff(truth[0][root_rows,hip_column],axis=0),axis=1)
            # Positional interpolation tolerance alone can create a new peak
            # between two correctly placed frame samples on a fast track.
            speed_limit=np.minimum(source_speed[root_pairs].max(),np.maximum(1.8/fps,source_speed))
        else:
            speed_limit=None
        witness=None
        if evidence is not None:
            from .previs_pose_constraints import CHAINS
            from .previs_temporal_review import reversals
            ticks=integer_ticks[integer_ticks<first+len(evidence)].astype(int)
            rows=np.searchsorted(checks,ticks)
            source_points=evidence[ticks-first]
            source_pixels=source_points[:,:,:2]
            mapping={j:names.index(n) for ids,chain in CHAINS for j,n in zip(ids,chain) if n in names}
            baseline=np.full(source_pixels.shape,np.nan)
            for j,column in mapping.items():
                valid=(source_points[:,j,2]>.6)&truth[3][rows,column]
                baseline[valid,j]=truth[2][rows[valid],column]-source_pixels[valid,j]
            witness=(rows,ticks,source_pixels,mapping,baseline,
                     reversals(source_pixels,baseline,fps,ticks))
        groups={}
        for key,spec in specs.items():groups.setdefault(key[0].rsplit('.',1)[0],[]).append((key,spec))
        event_pins={key:set(pinned) for key in groups}
        for group,members in groups.items():
            event_pins[group].update(contact_pins.get(group,()))
            if event_mode:
                bone_name=rig.path_resolve(group).name
                event_pins[group].update((events or {}).get(bone_name,()))
            event_pins[group].update(t for _,spec in members for t in spec[2])
            event_pins[group].update(float(t) for _,spec in members for t in (spec[0][0],spec[0][-1]))
        force_linear={key:set() for key in groups}
        baseline_pins={key:set(pins) for key,pins in event_pins.items()}
        originals={group:np.unique(np.concatenate([s[0] for _,s in members])) for group,members in groups.items()}
        all_times=np.unique(np.r_[times,[k.co.x for c in root_offsets.values() for k in c.keyframe_points]])
        fixed_ticks=set(pinned).union(*(event_pins.values()))
        restore_ticks={group:set() for group in groups}
        root_restored=set()
        recovery=_recovery_groups(rig,names,groups)
        legacy_recovery=_recovery_groups(rig,names,groups,limb_only=False)
        legacy_restored=set()
        attempts=[(i,False) for i in range(-5,-1)] + [(i,True) for i in range(-4,8)]
        if event_mode:
            attempts=[(i,False) for i in range(5)]
            recovery=motion_curve_publish.dependencies(rig,names,groups)
            recovered={}
            local_unit=unit*max(abs(v) for v in rig.matrix_world.to_scale())
            if not local_unit:return dict(status='preserved',reason='degenerate_target_scale')
        for attempt,legacy in attempts:
            if attempt==0:
                event_pins=baseline_pins
                force_linear={key:set() for key in groups}
            candidate=source.copy();_assign(rig,candidate,identifier);written=root_keys
            fitted={}
            step=spacing or (4 if attempt==-5 else 2)
            shared_ticks=fixed_ticks.union(all_times[np.isclose(
                all_times/step,np.rint(all_times/step),atol=1.e-6,rtol=0)])
            if legacy:shared_ticks.update(legacy_restored)
            for group,members in groups.items():
                ts=np.unique(np.concatenate([s[0] for _,s in members]))
                ts=np.unique(np.r_[ts,[t for t in event_pins[group] if ts[0]<=t<=ts[-1]]])
                native=event_mode and restore_ticks[group]
                values=np.stack([_member_values(ts,s,native_curves[k] if native else None) for k,s in members],axis=1)
                tolerances=np.array([{'location':.002,'rotation_quaternion':.005,
                    'rotation_euler':.01,'scale':1e-6}[s[3]] for _,s in members])
                pins=event_pins[group]
                if event_mode:
                    tolerances=motion_curve_publish.limits(rig.path_resolve(group).name,members,local_unit)
                    if attempt>=3 and recovered.get(rig.path_resolve(group).name,{}).get('tighten'):
                        tolerances*=.4
                    if not attempt:
                        pins.update(motion_curve_fit.hold_edges(ts,values,tolerances,fps))
                    pins=pins.union(restore_ticks[group])
                if attempt<0:pins=pins.union(shared_ticks,() if legacy else restore_ticks[group])
                if spacing:
                    # Add editable handles to moving controllers at the requested cadence.
                    # The same cubic fit and full-rig checks decide where extra keys are needed.
                    grid=ts[np.minimum(np.searchsorted(ts,np.arange(ts[0],ts[-1],spacing)),len(ts)-1)]
                    pins=pins.union(grid)
                if attempt<0:
                    # A common scene-frame grid keeps the timeline editable across
                    # bones. Add contact/marked keys, then recover only excursions
                    # found by measuring the evaluated rig between these handles.
                    grid=np.arange(math.ceil(ts[0]/step)*step,ts[-1]+1.e-3,step)
                    near=np.minimum(np.searchsorted(ts,grid),len(ts)-1)
                    prev=np.maximum(near-1,0)
                    near=np.where(abs(ts[prev]-grid)<abs(ts[near]-grid),prev,near)
                    keep=np.unique(np.r_[0,len(ts)-1,near,np.flatnonzero(np.isin(ts,list(pins)))])
                    slopes=np.gradient(values,ts,axis=0,edge_order=2)
                    # Restored adjacent source keys reproduce native linear interpolation.
                    linear={(a,b) for a,b in zip(keep[:-1],keep[1:]) if b==a+1}
                elif event_mode:
                    keep,slopes,linear=motion_curve_fit.fit(ts,values,tolerances,pins)
                    if attempt:
                        linear.update((a,b) for a,b in zip(keep[:-1],keep[1:]) if b==a+1 and
                                      (ts[a] in restore_ticks[group] or ts[b] in restore_ticks[group]))
                else:
                    keep,slopes,linear=curve_knots(ts,values,tolerances,pins)
                linear.update((a,b) for a,b in zip(keep[:-1],keep[1:])
                              if any(lo<=ts[a] and ts[b]<=hi for lo,hi in force_linear[group]))
                for column,(key,spec) in enumerate(members):
                    fitted[key]=(ts,values[:,column],keep,slopes[:,column],linear,tolerances[column])
            for curve_no,curve in enumerate(action_curves(candidate,ad.action_slot,require_slot=True)):
                if curve_no%24==0:yield f'{rig.name}  拟合控制器'
                if curve.data_path=='delta_location' and curve.array_index in root_offsets and attempt<5 and not (event_mode and attempt):
                    written-=_reduce_root_offsets(root_offsets[curve.array_index],curve,pinned,
                        shared_ticks.union(() if legacy else root_restored) if attempt<0 else None)
                    continue
                spec=specs.get((curve.data_path,curve.array_index))
                if spec is None:continue
                group=curve.data_path.rsplit('.',1)[0]
                original_t,original_y,manual,prop=spec
                ts,ys,keep,slopes,linear,tolerance=fitted[curve.data_path,curve.array_index]
                keep=keep[(ts[keep]>=original_t[0])&(ts[keep]<=original_t[-1])]
                span=np.ptp(original_y)
                constant=span<=tolerance
                if event_mode:
                    roundoff=1.e-6 if prop.startswith('rotation') else 1.e-5
                    if span<=roundoff:
                        keep=np.asarray([i for i in keep if ts[i] in (original_t[0],original_t[-1]) or ts[i] in manual])
                    elif attempt:
                        constant=False
                if -5<attempt<0:
                    # Keep scalar channels editable without duplicating every handle on
                    # static axes. Subsequent evaluated checks include constrained bones.
                    constrained=set(manual).union(pinned,() if legacy else restore_ticks[group])
                    if spacing and span>tolerance:constrained.update(np.arange(ts[0],ts[-1]+1.e-4,spacing))
                    root_chain=group in {'pose.bones["motion_root"]','pose.bones["hips"]'}
                    axis_tol=0. if root_chain else min(tolerance*.04,1.e-5) if span>1.e-6 else 1.e-6
                    keep=keep[indices(ts[keep],ys[keep],axis_tol,constrained)]
                elif constant:
                    # Tiny quaternion components still carry motion. Keep any
                    # protected/recovered samples on near-flat channels, too;
                    # otherwise a failed joint could never restore its source.
                    roundoff=1e-6 if prop.startswith('rotation') else 1e-5
                    keep=np.array([i for i in keep if ts[i] in (original_t[0],original_t[-1])
                        or ts[i] in manual or (span>roundoff and ts[i] in event_pins[group])])
                curve.keyframe_points.clear()
                curve.keyframe_points.add(len(keep))
                curve.keyframe_points.foreach_set('co',np.c_[ts[keep],ys[keep]].ravel())
                for index,key in zip(keep,curve.keyframe_points):
                    key.interpolation='LINEAR' if constant or -5<attempt<0 else 'BEZIER'
                    key.handle_left_type=key.handle_right_type='FREE'
                    if ts[index] in manual:key.type=manual[ts[index]]
                if not constant and not -5<attempt<0:
                    for n,(a,b) in enumerate(zip(keep[:-1],keep[1:])):
                        dt=ts[b]-ts[a];secant=(ys[b]-ys[a])/dt
                        da,db=(secant,secant) if (a,b) in linear else (slopes[a],slopes[b])
                        curve.keyframe_points[n].handle_right=(float(ts[a]+dt/3),float(ys[a]+da*dt/3))
                        curve.keyframe_points[n+1].handle_left=(float(ts[b]-dt/3),float(ys[b]-db*dt/3))
                curve.update();written+=len(curve.keyframe_points)
            if written>=count:
                _assign(rig,source,identifier);bpy.data.actions.remove(candidate);candidate=None
                if not event_mode and attempt!=-5 and not legacy:continue
                return dict(status='preserved',reason='no_redundancy',before=count,after=count,
                            bone_keyed_times=_keyed_times(rig,source,source,identifier,names))
            actual=yield from _sample_steps(scene,rig,camera,checks,names,size)
            shift=np.linalg.norm(actual[0]-truth[0],axis=2)*unit
            a=actual[1]/np.linalg.norm(actual[1],axis=2,keepdims=True)
            b=truth[1]/np.linalg.norm(truth[1],axis=2,keepdims=True)
            angle=np.degrees(2*np.arccos(np.clip(abs((a*b).sum(2)),0,1)))
            screen=np.linalg.norm(actual[2]-truth[2],axis=2)
            observed=truth[3]
            pixel=float(screen[observed].max(initial=0))
            source_bad=np.zeros(shift.shape,dtype=bool)
            speed_bad=np.zeros(shift.shape,dtype=bool)
            support_bad=_support_regressions(truth[0],actual[0],support,unit)
            if speed_limit is not None:
                speed=np.linalg.norm(np.diff(actual[0][root_rows,hip_column],axis=0),axis=1)
                increased=root_pairs&(speed>speed_limit+1.e-6)
                speed_bad[root_rows[:-1][increased],hip_column]=True
                speed_bad[root_rows[1:][increased],hip_column]=True
            if witness is not None:
                rows,ticks,source_pixels,mapping,baseline,old_turns=witness
                measured=np.isfinite(baseline).all(2)
                residual=np.full(baseline.shape,np.nan)
                for j,column in mapping.items():
                    valid=measured[:,j]
                    residual[valid,j]=actual[2][rows[valid],column]-source_pixels[valid,j]
                new_turns=reversals(source_pixels,residual,fps,ticks)
                # The reversal classifier has a cosine threshold. Float32
                # evaluation can cross it with virtually identical positions;
                # require a measurable change in the triplet, not just its label.
                regress=source_regression(baseline,residual,old_turns,new_turns,fps,size[1])
                for j,column in mapping.items():source_bad[rows,column]=regress[:,j]
            if ((shift[exposed]<=limits).all() and angle[exposed].max()<=1.5 and pixel<=2.
                    and np.array_equal(actual[3],observed) and np.array_equal(actual[4],exposed)
                    and not source_bad.any() and not speed_bad.any() and not support_bad.any()):
                candidate.name=source.name+' · 自动精简'
                report=dict(status='reduced',before=count,after=written,removed_fraction=1-written/count,
                    max_position_m=float(shift[exposed].max()),max_angle_deg=float(angle[exposed].max()),max_screen_px=pixel,
                    checked_samples=len(checks),visible_pose_samples=int(exposed.sum()),
                    contact_boundaries=len(set().union(*contact_pins.values())),target_spacing=spacing)
                report['source_motion_triplets']=int(np.isfinite(witness[5]).sum()) if witness is not None else 0
                report['source_motion_checked']=report['source_motion_triplets']>0
                report['recovery']='legacy_global' if legacy else 'limb_only'
                report['bone_keyed_times']=_keyed_times(rig,source,candidate,identifier,names)
                if event_mode:
                    report['max_foot_m']=float(shift[exposed][:,limits==.004].max(initial=0.))
                    report['screen_checked']=camera is not None
                    motion_curve_publish.record(rig,source,candidate,identifier,event_pins,recovered,report,fps,first,last)
                if not detached:
                    rig[RAW]=source;rig[EDIT]=candidate;rig['octap_sparse_slot']=identifier
                    rig['octap_sparse_result']=[count,written,float(shift[exposed].max()),float(angle[exposed].max())]
                    rig['octap_keyframe_review']=json.dumps(report)
                candidate=None
                return report
            _assign(rig,source,identifier);bpy.data.actions.remove(candidate);candidate=None
            bad=((shift>limits)|(angle>1.5))&exposed[:,None]
            bad|=(screen>2.)&observed
            bad|=(actual[3]!=observed)
            bad|=speed_bad|support_bad
            bad[actual[4]!=exposed]=True
            # A changed endpoint also affects the triplet centred on its neighbour.
            source_rows,source_columns=np.where(source_bad)
            for offset in (-2,-1,0,1,2):
                dest=source_rows+offset;valid=(dest>=0)&(dest<len(checks))
                bad[dest[valid],source_columns[valid]]=True
            if event_mode:
                motion_curve_publish.recover(rig,names,checks,bad,recovery,originals,restore_ticks,recovered,attempt)
                continue
            if attempt<0:
                if attempt==-5:continue
                if legacy:
                    # An existing take can require coupled controller keys to
                    # preserve its source alignment. Keep the verified 1.0.54 path.
                    _restore_spans(all_times,legacy_restored,shared_ticks,checks[bad.any(axis=1)],attempt)
                    continue
                failures={group:set() for group in groups}
                for column in np.flatnonzero(bad.any(axis=0)):
                    ticks=checks[bad[:,column]]
                    for group in recovery[column]:failures[group].update(ticks)
                    if root_offsets and names[column] in {'motion_root','root','hips','DEF-spine','torso'}:
                        _restore_spans(all_times,root_restored,shared_ticks,ticks,attempt)
                for group,failed in failures.items():
                    if failed:_restore_spans(originals[group],restore_ticks[group],shared_ticks,sorted(failed),attempt)
                continue
            for column in np.flatnonzero(bad.any(axis=0)):
                ticks=checks[bad[:,column]]
                for group in (legacy_recovery if legacy else recovery)[column]:
                    original=originals[group]
                    if attempt>=5:
                        event_pins[group].update(original)
                        force_linear[group].add((original[0],original[-1]))
                    else:
                        at=np.searchsorted(original,ticks)
                        lo=original[np.clip(at-1,0,len(original)-1)]
                        hi=original[np.clip(at+1,0,len(original)-1)]
                        event_pins[group].update(np.r_[lo,original[np.clip(at,0,len(original)-1)],hi])
                        force_linear[group].update(zip(lo,hi))
        return dict(status='preserved',reason='evaluated_error',before=count,after=count,
                    attempted_position_m=float(shift[exposed].max()),attempted_angle_deg=float(angle[exposed].max()),
                    attempted_screen_px=pixel,visibility_changed=int(np.count_nonzero(actual[3]!=observed)),
                    root_speed_conflicts=int(increased.sum()) if speed_limit is not None else 0,
                    support_height_conflicts=int(support_bad.sum()),
                    source_motion_conflicts=int(source_bad.sum()),
                    bone_keyed_times=_keyed_times(rig,source,source,identifier,names))
    finally:
        if candidate:
            _assign(rig,source,identifier);bpy.data.actions.remove(candidate)
        scene.frame_set(frame,subframe=sub)


GENERATED_ACTION = 'octap_previs_initial_action'


def action_signature(owner):
    """Fingerprint the bound slot without changing or sampling the scene."""
    ad=owner.animation_data
    if not ad or not ad.action:return ''
    return slot_signature(ad.action,ad.action_slot)


def slot_signature(action,slot):
    import hashlib
    from .compat import action_curves
    h=hashlib.sha256()
    for c in sorted(action_curves(action,slot,require_slot=True),
                    key=lambda item:(item.data_path,item.array_index)):
        count=len(c.keyframe_points)
        h.update(repr((c.data_path,c.array_index,count,c.extrapolation,c.lock,c.mute,len(c.modifiers))).encode())
        for prop,width,kind in [('co',2,np.float32),('handle_left',2,np.float32),('handle_right',2,np.float32),
                                ('interpolation',1,np.int32),('type',1,np.int32)]:
            values=np.empty(count*width,dtype=kind)
            c.keyframe_points.foreach_get(prop,values)
            h.update(values.tobytes())
    return h.hexdigest()


def remember_generated(scene, owners=None):
    """Record only newly generated owners; retakes pass their new owners explicitly."""
    from .previs_sparse import _scene_members, EDIT
    for owner in (_scene_members(scene) if owners is None else owners):
        if owner.animation_data and owner.animation_data.action and not owner.get(EDIT):
            if not owner.get(GENERATED_ACTION):
                owner[GENERATED_ACTION]=action_signature(owner)


def from_project_steps(scene, rig, data, *, spacing=0, refit=False, embedded_only=False):
    """Resolve the generated actor through its saved shot and segment identifiers."""
    from .previs_cast_segments import bindings
    from .previs_source_joints import observations

    first = scene.frame_start
    shots = [s for s in data.get('shots', []) if str(s.get('id')) == str(rig.get('octap_previs_shot_id'))]
    if len(shots) != 1:
        return dict(status='preserved', reason='missing_shot_evidence')
    shot = shots[0]
    cameras = {m.camera for m in scene.timeline_markers
               if m.camera and m.frame == first + shot['first'] and
               str(m.camera.get('octap_previs_shot_id')) == str(shot['id'])}
    if len(cameras) != 1:
        return dict(status='preserved', reason='ambiguous_camera_binding')
    size = np.array([data['width'], data['height']])
    if (not np.isfinite(size).all() or min(size) < 2 or not 0 < data['fps'] < np.inf or
            abs(data['fps'] - scene.render.fps / scene.render.fps_base) > 1.e-4):
        return dict(status='preserved', reason='changed_source_clock')
    if embedded_only:
        result=yield from _reduce_steps(scene,rig,next(iter(cameras)),first+shot['first'],first+shot['end']-1,
                                size,data['fps'],spacing=spacing,refit=refit)
        result['evidence']='embedded_shot_and_evaluated_action'
        return result
    actor_id = str(rig['octap_previs_actor'])
    segments = bindings(rig)
    all_actors = shot.get('actors', [])
    if segments:
        spans = sorted(segments, key=lambda v:v[1])
        if any(a[2] >= b[1] for a, b in zip(spans, spans[1:])):
            return dict(status='preserved', reason='overlapping_actor_segments')
    else:
        idx = rig.get('octap_previs_actor_segment')
        if type(idx) is not int:
            matching = [i for i,a in enumerate(all_actors) if str(a.get('id')) == actor_id]
            if len(matching) != 1:
                return dict(status='preserved', reason='ambiguous_actor_segment')
            idx = matching[0]
        spans = [(idx, first + shot['first'], first + shot['end'] - 1)]
    count = shot['end'] - shot['first']
    evidence = np.zeros((count, 17, 3), dtype=np.float32)
    for idx, start, end in spans:
        if (not 0 <= idx < len(all_actors) or str(all_actors[idx].get('id')) != actor_id or
                not first + shot['first'] <= start <= end < first + shot['end']):
            return dict(status='preserved', reason='unresolved_actor_evidence')
        rows = slice(start - first - shot['first'], end - first - shot['first'] + 1)
        evidence[rows] = observations(shot, all_actors[idx], size, data['fps'])[rows]
    return (yield from _reduce_steps(scene, rig, next(iter(cameras)), first + shot['first'],
                            first + shot['end'] - 1, size, data['fps'], evidence,spacing=spacing,refit=refit))


def apply(scene, cast, data):
    from .previs_source_joints import observations
    reports=[]
    for camera,rig,shot,actor in cast:
        evidence=observations(shot,actor,(data['width'],data['height']),data['fps'])
        report=reduce_generated(scene,rig,camera,shot['first']+1,shot['end'],
                                np.array([data['width'],data['height']]),data['fps'],evidence)
        reports.append(dict(rig=rig.name,shot=str(shot['id']),actor=str(actor['id']),**report))
    scene['octap_keyframe_review']=json.dumps(dict(schema=1,automatic=True,actors=reports))
    return reports
