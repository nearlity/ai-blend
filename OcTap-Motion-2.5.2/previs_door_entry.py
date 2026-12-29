"""Recover the hidden start of an interior track behind a measured physical doorway."""
import numpy as np


def _project_x(points, views, ks):
    eye = np.einsum('tji,tj->ti', views[:,:3,:3], points-views[:,:3,3])
    depth = -eye[:,2]
    return ks[:,0,0]*eye[:,0]/np.maximum(.01,depth)+ks[:,0,2], depth


def _limit_early_exposure(positions, times, head_x, diameter, boundary, hidden_side, measured, views, ks, fps):
    # A partial face observed through the doorway bounds how far its 3-D
    # head may have crossed that edge. Move the root on the ground plane
    # until the physical wall/leaf provides the measured occlusion.
    first = int(measured['first'])
    ix = np.searchsorted(times,first)
    # The original track already fits the visible person after the reveal.
    # Correct its earlier bearing once at the first measured sliver and
    # release that offset as more of the face becomes observable. Re-solving
    # per-frame from noisy face coverage would move a standing person back
    # and forth as highlights and shadows change.
    near = .35*diameter
    displacement = max(0.,near-hidden_side*(head_x[ix]-boundary[first]))
    levels = np.asarray(measured['levels'])
    clear = np.flatnonzero(levels>=.82)
    finish = first+max(.18*fps,int(clear[0]) if len(clear) else .30*fps)
    use = np.flatnonzero(times<finish)
    t = times[use]
    phase = np.clip((t-first)/(finish-first),0,1)
    weight = (1-phase)**2*(1+2*phase)
    # Cover the shoulder that can project past the face during a side entry.
    shoulder = np.clip((first-t)/(.13*fps),0,1)*.65*diameter
    offset = weight*displacement+shoulder
    _,depth = _project_x(positions[use],views[t],ks[t])
    positions[use,:2] += (hidden_side*offset*depth/ks[t,0,0])[:,None]*views[t,:2,0]


def extend(blockout, shot, actor, tracked, rotations, roots, indices, views, ks, fps):
    reference, _, edge = tracked
    start = int(indices[0])
    if edge or start < .60*fps or len(indices) < .55*fps:
        return None
    if actor.get('presence',{}).get('visible_range',[start])[0] != start:
        return None
    # An animated leaf and its fixed side walls supply actual occlusion.
    # Only the builder which measured the opening from multiple frames can
    # establish this relationship; an arbitrary door proxy is insufficient.
    report = next((r for r in blockout.get('reports',[]) if str(r.get('shot_id'))==str(shot['id'])),{})
    structure = report.get('structures',{})
    if not isinstance(structure,dict) or len(structure.get('confirmations',[])) < 3:
        return None
    doors = [o for o in blockout.get('objects',[]) if str(o.get('shot_id'))==str(shot['id'])
             and o.get('kind')=='DOOR' and o.get('swing',{}).get('keys')]
    if len(doors)!=1:
        return None
    door = doors[0]
    yaw = door['rotation'][2]
    direction = np.array([np.cos(yaw),np.sin(yaw),0])
    center = np.asarray(door['location'])
    half = door['size'][0]*door['opening'][0]*.5
    left,depth = _project_x(center-direction*half,views,ks)
    right,_ = _project_x(center+direction*half,views,ks)
    _,actor_depth = _project_x(roots[:1],views[start:start+1],ks[start:start+1])
    width = right[start]-left[start]
    head_width = reference[0,2]
    x = reference[0,0]
    if (depth[start]<.15 or actor_depth[0]<depth[start]+.16 or width <= 1.2*head_width
            or not left[start]-.4*head_width < x < right[start]+.4*head_width):
        return None
    knots,angles = np.asarray(door['swing']['keys']).T
    local = knots-shot['first']-1
    angle = np.interp(start,local,angles)
    earlier = np.interp(max(0,start-.45*fps),local,angles)
    if angle > earlier+12:
        # If the leaf is still revealing this person, keep the standing
        # pose behind it from the last closed frame. The leaf reveals the
        # mesh in the render without any independent material transition.
        closed = local[(local<start)&(angles<5)]
        if not len(closed) or start-closed[-1]>2.*fps:
            return None
        prefix = np.arange(max(0,int(closed[-1])),start)
        positions = np.broadcast_to(roots[0],(len(prefix),3)).copy()
        # Match the small measured motion at the join, with bounded travel
        # while the person's lower body remains completely unobservable.
        speed = np.median(np.diff(roots[:max(3,round(.18*fps)),:2],axis=0),axis=0)
        travel = np.minimum(start-prefix,.12*fps)
        positions[:,:2] -= travel[:,None]*speed
        reason = 'opening_leaf'
    elif angle>=65 and abs(angle-earlier)<8:
        # Follow measured motion relative to a fixed jamb. A subsequent
        # detection in the middle of an open doorway alone proves no entry.
        sign = 1 if x-left[start] <= right[start]-x else -1
        jamb = left if sign==1 else right
        count = max(4,round(.32*fps))
        if not np.all(np.diff(indices[:count])==1):
            return None
        sample = sign*(reference[:count,0]-jamb[indices[:count]])
        rate = float(np.median(np.diff(sample)))
        distance = sign*(x-jamb[start])
        if (distance > .48*width or rate <= 0 or (sample[-1]-sample[0])<.45*head_width
                or (np.diff(sample)>0).mean()<.70):
            return None
        duration = int(np.ceil((max(0.,distance)+1.9*head_width)/rate))
        if duration>1.75*fps:
            return None
        prefix = np.arange(max(0,start-duration),start)
        root_x,root_d = _project_x(roots[0],views,ks)
        desired = jamb[prefix]+(root_x[start]-jamb[start])-sign*rate*(start-prefix)
        axis = views[prefix,:2,0]
        positions = np.broadcast_to(roots[0],(len(prefix),3)).copy()
        positions[:,:2] += (desired-root_x[prefix])[:,None]*(root_d[prefix]/ks[prefix,0,0])[:,None]*axis
        reason = 'behind_jamb'
    else:
        return None
    times = np.r_[prefix,indices]
    all_positions = np.concatenate((positions,roots))
    observed = structure.get('face_arrivals',{}).get(str(actor.get('id')))
    if observed and observed.get('levels') and prefix[0] <= observed['first'] < start:
        if reason=='opening_leaf':
            hidden_side = 1 if door['swing']['side']=='RIGHT' else -1
            turn = -hidden_side*np.deg2rad(np.interp(np.arange(len(views)),local,angles))
            if door['swing'].get('toward'):
                turn = -turn
            normal = np.array([-direction[1],direction[0],0.])
            hinge = center+direction*half*hidden_side
            blade = np.cos(turn)[:,None]*direction+np.sin(turn)[:,None]*normal
            free_edge = hinge-1.99*half*hidden_side*blade
            boundary,_ = _project_x(free_edge,views,ks)
        else:
            boundary,hidden_side = jamb,-sign
        # Root and head do not project to exactly the same X. Preserve the
        # observed head bearing from the first posed frame when extrapolating.
        moved_x,_ = _project_x(positions,views[prefix],ks[prefix])
        anchor_x,_ = _project_x(roots[0],views[start:start+1],ks[start:start+1])
        head_x = np.r_[x+moved_x-anchor_x,reference[:,0]]
        _limit_early_exposure(all_positions,times,head_x,head_width,boundary,hidden_side,observed,views,ks,fps)
    return (times,np.concatenate((np.repeat(rotations[:1],len(prefix),axis=0),rotations)),all_positions,reason)
