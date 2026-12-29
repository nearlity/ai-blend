"""Reduce unsupported leg reversals after measured floor correction.

Use a three-exposure filter only where the source disagrees with the generated
turn. Preserve the hip and foot orientation, then verify evaluated geometry.
"""
import numpy as np
from . import previs_assembly_motion as motion
from . import previs_finish_jitter as jitter

def _polar(R):
    u,s,v=np.linalg.svd(R)
    u[...,:,-1]*=np.linalg.det(u@v)[...,None]
    return u@v

def _score(source, screen, frames, size, fps):
    pts=source[...,:2].copy()
    pts[(source[...,2]<.65)|(pts<0.).any(-1)|(pts>=size).any(-1)] = np.nan
    exc,limit = jitter._scores(pts,screen,frames,fps,size[1])
    return pts,exc,limit

def _project(proj, xyz):
    mat=proj[:,:,:3]
    xy=np.einsum("nkj,nij->nki",xyz,mat)+proj[:,None,:,3]
    return xy[...,:2]/np.where(xy[...,2:3]>.01,xy[...,2:3],np.nan)

def plan(sample, shot, data, source, screen, proj, shin, rapid, *, width=1, high=.9):
    # A rigid shin includes the visible shoe. The lowest vertex can change
    # when the knee rotates, so estimate clearance using the whole shell.
    frames=sample['frames']
    fps=data['fps']
    size=(data['width'],data['height'])
    pts,exc,limit=_score(source,screen,frames,size,fps)
    flags=exc>limit
    changed={}
    preview=screen.copy()
    rotations=sample['leg_rotations']
    orig=sample['legs']
    witness=sample['seen']
    fixed=sample['support']|sample.get('original_support',False)
    old_gap=sample['foot_gap']
    repeats=shot.get('repeated_exposures',[])
    rep=np.isin(frames-shot['first']-1,repeats)
    avoid=rep|np.r_[rep[1:],False]
    avoid |= sample['constructed']|~sample['present']|~sample['ground_editable']
    safe=~avoid
    safe[[0,-1]]=False
    for side in (0,1):
        keys=[13+side,15+side]
        cols=slice(3*side,3*side+2)
        suspect=flags[:,keys].any(1)
        nearby=motion.lowpass(suspect.astype(float),1)
        editable=(nearby>0)&safe&witness[:,side]&~rapid[:,cols].any(1)
        editable &= np.isfinite(orig[:,side]).all((1,2)) & ~sample["posture_exempt"]
        if not editable.any():
            continue
        orig_R=rotations[:,cols]
        target=_polar(motion.lowpass(orig_R,width))
        a=orig[:,side,0]
        prev=orig[:,side,1:]
        links=np.diff(orig[:,side],axis=1)
        old=screen[:,keys]
        obs=pts[:,keys]
        errors=np.linalg.norm(old-obs,axis=2)
        bend=sample['angles'][:,side]
        gap=old_gap[:,side]
        foot_verts=shin[:,side]
        floor=sample['soles'][:,side,2]-gap
        cap=np.where(sample['gait']&sample.get('original_gait',True),14.8,9.8)
        local=editable.copy()
        for alpha in np.linspace(high,.05,12):
            idx=np.flatnonzero(local)
            if len(idx)==0:break
            blend=_polar(orig_R[idx]+(target[idx]-orig_R[idx])*alpha)
            delta=blend@orig_R[idx].swapaxes(-1,-2)
            vec=np.einsum('nkij,nkj->nki',delta,links[idx])
            output=a[idx,None]+np.cumsum(vec,axis=1)
            update=_project(proj[idx],output)
            vis=np.isfinite(update).all(axis=(1,2))&(np.max(np.linalg.norm(update-obs[idx],axis=2)-errors[idx],axis=1)<.0095*size[1])
            shift=np.linalg.norm(output-prev[idx],axis=2)
            clearance=np.einsum('nkj,nj->nk',foot_verts[idx]-prev[idx,:1],delta[:,1,2])+output[:,0,None,2]-floor[idx,None]
            bottom=np.min(clearance,axis=1)
            cosine=np.sum(vec[:,0]*vec[:,1],axis=1)/np.prod(np.linalg.norm(vec,axis=2),axis=1)
            angle=np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
            contact=(bottom>=np.minimum(0.,gap[idx]-.00002))&(bottom<=np.maximum(.008,gap[idx]+.001))
            contact&=(np.abs(bottom-gap[idx])<=.004)
            valid=vis&contact&(shift.max(1)<.045)&(~fixed[idx,side]|(angle<np.maximum(cap[idx],bend[idx])))
            rows=idx[valid]
            if not len(rows):continue
            local[rows]=False
            preview[rows[:,None],keys]=update[valid]
            for f,turn in zip(rows,delta[valid]):
                changed[int(f),side]=turn
    _prune(changed,preview,screen,pts,flags,exc,frames,fps,size[1],limit)
    xyz=orig.copy()
    for (i,side),turn in changed.items():
        links=np.diff(orig[i,side],axis=0)
        xyz[i,side,1:]=orig[i,side,:1]+np.cumsum(np.einsum('kij,kj->ki',turn,links),axis=0)
    return xyz,changed


def _prune(changed,preview,screen,pts,flags,exc,frames,fps,height,limit):
    # Revert a correction if it transfers the reversal to a neighbouring
    # exposure or the other joint.
    while changed:
        now,_=jitter._scores(pts,preview,frames,fps,height)
        bad=(now>limit)&(~flags|(now>exc+.01))
        if not bad.any():
            return
        reverted=[]
        for (i,side) in changed:
            keys=[13+side,15+side]
            if bad[max(0,i-2):i+3,keys].any():
                preview[i,keys]=screen[i,keys]
                reverted.append((i,side))
        if not reverted:
            changed.clear()
            preview[:]=screen
            return
        for key in reverted:
            del changed[key]
def _write(action,slot,keys):
    # A native timebase can put a key a few thousandths of a frame away.
    # Pin each requested sample and both joins on the private trial curves.
    from .compat import action_curves
    channels={}
    for frame,_,values in keys:
        for bone,quat in values:
            channels.setdefault(bone.path_from_id('rotation_quaternion'),{})[frame]=tuple(quat)
    for curve in action_curves(action,slot,require_slot=True):
        if curve.data_path not in channels:
            continue
        for frame,quat in channels[curve.data_path].items():
            value=quat[curve.array_index]
            key=curve.keyframe_points.insert(frame,value,options={'FAST'})
            key.co=(float(frame),value)
            key.interpolation='LINEAR'
        curve.update()
    action.update_tag()

def _screen(legs,proj):
    screen=np.full((len(legs),17,2),np.nan)
    screen[:,13:17]=_project(proj,legs[:,:,1:].transpose(0,2,1,3).reshape(len(legs),4,3))
    return screen


def _keyframes(scene,rig,sample,changes):
    from .previs_sole_guard import _local_quaternions
    active=np.array(sorted({i for i,_ in changes}))
    out=[]
    for i in np.unique(np.r_[active-1,active,active+1]):
        frame=int(sample['frames'][i])
        scene.frame_set(frame)
        values=[]
        for side in (0,1):
            bones=sample['bones'][4+3*side:7+3*side]
            delta=changes.get((i,side))
            if delta is None:
                values.extend((b,b.rotation_quaternion.copy()) for b in bones)
            else:
                values.extend(zip(bones,_local_quaternions(rig,bones,delta)))
        out.append((frame,None,values))
    return out


def _contacts(context,mesh,frames):
    from . import previs_contact_shells as shells, previs_finish_collision as collision
    from .agent_restore_animation import _ContactExposure
    cache={}
    depths={}
    for frame in frames:
        context.scene.frame_set(int(frame))
        exposure=_ContactExposure(context)
        surface=exposure.evaluated_surface(mesh)
        if surface is None:
            return None
        parts=collision._closed_parts(mesh,surface,exposure.graph,cache)
        legs=[[p for p in parts if p['part'] in (side+'_thigh',side+'_shin')]for side in ('left','right')]
        if any(len(leg)!=2 or any(not p['closed']for p in leg)for leg in legs):
            return None
        others=[p for p in parts if collision._arm_side(p['part']) or p['part'] in ('head','upper_chest')]
        for a,b in collision._shell_candidates(legs[0],legs[1]+others):
            depth=shells.deepest(a,b)
            if depth>1.e-6:
                depths[int(frame),a['part'],b['part']]=depth
        for a,b in collision._shell_candidates(legs[1],others):
            depth=shells.deepest(a,b)
            if depth>1.e-6:
                depths[int(frame),a['part'],b['part']]=depth
    return depths


def _eligible(rig,shot,actor,before,sample):
    if (rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_walk_support')
        or rig.get('octap_custom_character') or rig.parent
        or any(shot.get(k) for k in ('contact_groups','held_props','detail_view','vehicle_view',
            'mobile_support','fixed_support','foot_contact_mode','lane_release','stack_contact','hand_detail'))
        or any(actor.get(k) for k in ('schematic','support','complete_partial','role_type',
            'seated_profile','continuity_subject','hand_supports'))
        or before['contact_ground_owned'] or before['constructed'].any()
        or not before['present'].all() or not sample['present'].all()
        or len(sample['frames'])<6 or len(sample['meshes'])!=1
        or not np.isfinite(sample['leg_rotations']).all() or not np.isfinite(sample['legs']).all()
        or sample['floor'].source!='evaluated_ground_mesh'
        or any(b.constraints or b.rotation_mode!='QUATERNION' for b in sample['bones'][4:])):
        return False
    floor=sample['soles'][...,2]-sample['foot_gap']
    mesh,probes=sample['meshes'][0]
    return (np.isfinite(floor).all() and np.ptp(floor)<.001
            and all(len(shin) and not foot for shin,foot in probes)
            and all(shells is not None and all(len(shin)==len(probes[k][0]) and not len(shoe)
                for k,(shin,shoe) in enumerate(shells)) for shells in sample['shells']))


def _attempt(context,cast,data,shot,rig,before,action,current,actions,measure,details,rapid,paired=False):
    """Try one measured correction inside the existing ground-action transaction."""
    from . import previs_finish_ground as ground
    from .previs_finish_ground_smoothing import _hinge_failures, _projection_deltas
    entry=next((entry for entry in cast if entry[1]==rig),None)
    if entry is None or not _eligible(rig,shot,entry[3],before,current):
        return action,current
    scene=context.scene
    camera=entry[0]
    if camera.type!='CAMERA' or camera.data.type!='PERSP':
        return action,current
    size=(data['width'],data['height'])
    source=current['source'][0]
    frames=current['frames']
    fps=data['fps']
    actions.bind(action)
    proj=[]
    for frame in frames:
        scene.frame_set(int(frame))
        mat=np.asarray(camera.calc_matrix_camera(context.evaluated_depsgraph_get(),x=size[0],y=size[1])
                       @ camera.matrix_world.inverted())
        proj.append([(mat[3]+mat[0])*size[0]*.5,(mat[3]-mat[1])*size[1]*.5,mat[3]])
    proj=np.asarray(proj)
    screen=_screen(current['legs'],proj)
    shin=np.asarray([[pair[0]for pair in shells]for shells in current['shells']])
    _,old,limit=_score(source,screen,frames,size,fps)
    if not np.any(old>limit):
        return action,current
    evidence=dict(current,original_gait=before['gait'],original_support=before['support'])
    if paired:
        from . import previs_support_balance as pair
        evidence['transition']=entry[3]['seat_event']['transition_range']
        select=pair._surface_filter(context,current['meshes'][0][0],current)
        expected,changes=pair.plan(evidence,shot,data,source,screen,proj,shin,rapid,select)
    else:
        expected,changes=plan(evidence,shot,data,source,screen,proj,shin,rapid)
    if not changes:
        return action,current
    active=np.isin(np.arange(len(frames)),[j for j,_ in changes])
    mesh=current['meshes'][0][0]
    prior_depths=_contacts(context,mesh,frames[active])
    if prior_depths is None:
        return action,current
    prior=_hinge_failures(scene,entry,fps)
    trial=None
    accepted=False
    try:
        # Revert only the side and exposure creating a new or deeper contact.
        # After that one retry reject the entire trial if any violation remains.
        for iteration in range(2):
            keys=_keyframes(scene,rig,current,changes)
            trial=actions.copy(action)
            actions.bind(trial)
            _write(trial,rig.animation_data.action_slot,keys)
            depths=_contacts(context,mesh,frames[active])
            if depths is None:
                return action,current
            tolerance=1.e-6 if paired else .0002
            bad={key for key,val in depths.items() if key not in prior_depths or val>prior_depths[key]+tolerance}
            if not bad:
                break
            if iteration:
                return action,current
            actions.bind(action)
            if trial is not None:
                actions.remove(trial)
            trial=None
            omit=set()
            for frame,a,b in bad:
                for part in (a,b):
                    if part.endswith(('_thigh','_shin')):
                        omit.add((int(frame-frames[0]),int(part.startswith('right_'))))
            for i,side in omit:
                changes.pop((i,side),None)
                expected[i,side]=current['legs'][i,side]
            if not changes:
                return action,current
            active=np.isin(np.arange(len(frames)),[j for j,_ in changes])
        new=measure()
        _,check,_=_score(source,_screen(new['legs'],proj),frames,size,fps)
        previous=ground._leg_shake(current,rapid)
        after=ground._leg_shake(new,rapid)
        grounds=ground._preserves_ground_samples(before,current,new)
        hinge=_hinge_failures(scene,entry,fps)<=prior
        loss=float(np.max(_projection_deltas(current,new),initial=0.))
        if (not np.allclose(expected,new['legs'],rtol=0.,atol=1.e-5)
            or not np.allclose(current['leg_rotations'][~active],new['leg_rotations'][~active],rtol=0.,atol=1.e-5)
            or not np.allclose(current['joints'][:,:4],new['joints'][:,:4],rtol=0.,atol=1.e-6)
            or loss>.01*size[1]
            or np.any((check>limit)&((old<=limit)|(check>old+.01)))
            or np.sum(check>limit)>=np.sum(old>limit)
            or np.sum(np.maximum(check-limit,0.))>=np.sum(np.maximum(old-limit,0.))
            or np.any(after>previous+1.e-5) or (previous-after).sum()<.01
            or np.any(ground._leg_shake(new)>ground._leg_shake(current)+1.e-5)
            or not grounds or not hinge
            or ground._contact_regression(context,cast,data,shot,dict(current,present=active),action,trial,actions.bind).any()):
            return action,current
        details['paired_reversals' if paired else 'support_reversals']=dict(before=int(np.sum(old>limit)),after=int(np.sum(check>limit)),
                                         max_source_error_increase_px=loss,frames=ground._runs(frames,active))
        accepted=True
        return trial,new
    finally:
        if not accepted:
            actions.bind(action)
            if trial is not None:
                actions.remove(trial)

def steady(context,cast,data,shot,rig,before,action,current,actions,measure,details,rapid):
    action,current=_attempt(context,cast,data,shot,rig,before,action,current,actions,measure,details,rapid)
    entry=next((entry for entry in cast if entry[1]==rig),None)
    if entry is None or len(shot.get('actors',[]))!=1 or shot.get('repeated_exposures'):
        return action,current
    event=entry[3].get('seat_event') or {}
    span=event.get('transition_range')
    if (rig.get('octap_sitting_transition')!='sit' or not rig.get('octap_seated_contact_id')
        or event.get('transition')!='sit' or not isinstance(span,(list,tuple)) or len(span)!=2
        or not 0<=span[0]<span[1]<shot['end']-shot['first']):
        return action,current
    return _attempt(context,cast,data,shot,rig,before,action,current,actions,measure,details,rapid,True)
