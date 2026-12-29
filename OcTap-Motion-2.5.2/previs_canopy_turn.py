"""Recover a measured late turn of a two-hand shaft in a cropped walking shot."""
import numpy as np

from . import previs_prop_fit as fit


def _evidence(row,shot,pose,wh,rate):
    p = row.get('posture') or {}
    e = row.get('evidence') or {}
    if (row.get('kind')!='umbrella' or set(row.get('hands',()))!={'left','right'}
            or not p.get('paired_shaft') or not p.get('shaft_slope') or not p.get('turn_keys')
            or not p.get('profile') or p.get('covered_stance') or p.get('standing')
            or e.get('contact')!='two_hands' or e.get('contour_score',0)<.55
            or len(row.get('keys',()))<10 or not row.get('face')
            or row['first']!=shot['first']+1 or row['last']!=shot['end']
            or shot.get('contact_groups') or not 18<=rate<=60):
        return
    n = round(.53*rate)
    if len(pose)<3*n or pose.shape!=(row['last']-row['first']+1,17,3):
        return
    frames = np.arange(row['last']-n,row['last']+1)
    samples = set(e.get('observed',()))-set(e.get('inferred',()))
    times = np.asarray([r[0] for r in row['keys'] if r[0] in samples and r[0]>=frames[0]])
    if (len(times)<5 or np.diff(np.r_[frames[0],times,frames[-1]]).max()>.15*rate
            or len([f for f,*_ in p['profile'] if frames[0]<=f<=frames[-1]])<.15*rate
            or set(frames[-4:]).intersection(e.get('face_inferred',()))):
        return
    obs = fit.observe(row['keys'],frames)
    face = fit.observe(row['face'],frames)
    tilt = fit.observe(p['shaft_slope'],frames)[:,0]
    turns = fit.observe(p['turn_keys'],frames)[:,0]
    q = pose[-len(frames):]
    paired = q[:,9:11,2].min(1)>.67
    if (not all(np.isfinite(a).all() for a in (obs,face,tilt,turns,q))
            or paired.mean()<.86 or not paired[-1] or np.any(q[:,13:,2]>.5)
            or np.ptp(turns)<.65 or np.min(obs[:,4])<.22*wh[0]
            or np.ptp(obs[:,4])>.18*np.mean(obs[:,4])
            or np.any((obs[:,:4:2]<0.) | (obs[:,:4:2]>=wh[0]))
            or np.any((obs[:,1:4:2]<0.) | (obs[:,1:4:2]>=wh[1]))):
        return
    average = q[:,9:11,:2].mean(1)
    if (np.max(np.linalg.norm(average-obs[:,:2],axis=1)[paired]/obs[paired,4])>.10
            or np.min((obs[:,1]-obs[:,3])/obs[:,4])<.30):
        return
    direction = np.sign(obs[-1,2]-obs[-1,0])
    lateral = (obs[:,2]-obs[:,0])*direction/obs[:,4]
    # The canopy moves across the grip. A fitted line that stays on the
    # old side can be a garment edge or an extrapolated sparse detection.
    if (lateral[0]>-.045 or lateral[-1]<.27 or (np.diff(lateral)<-.025).any()
            or not (tilt[-4:]*direction<-.12).all()
            or np.median((obs[-4:,2]-obs[-4:,0])*direction/obs[-4:,4])<.24):
        return
    return frames,obs,face


def _ease(v):
    x = np.clip(v,0.,1.)
    return x*x*(3.-2.*x)


def _reconstruct(obs,face,grip,axis,lens,center,tip,scale):
    if not .55<tip<1.04 or not .48<scale<.68 or np.any(grip[:,2]>-.65):
        return
    anchor = fit.project(grip,lens)
    hub = fit.project(grip+axis*tip,lens)
    # Avoid another pass over a valid solve even if the shaft detector is noisy.
    if (np.linalg.norm(anchor[-1]-obs[-1,:2])<.17*obs[-1,4]
            or (hub[-1,0]-anchor[-1,0])*(obs[-1,2]-obs[-1,0])>=0.):
        return
    phase = np.linspace(0.,1.,len(obs))
    # Hold the rigid grip-to-hub length and solve its intersection with the
    # observed hub ray. The back solution keeps the canopy behind the face.
    d = -grip[:,2]-.285*scale
    target = fit.ray(obs[:,:2],lens)*d[:,None]
    ray = fit.unit(fit.ray(obs[:,2:4],lens))
    along = (target*ray).sum(1)
    disc = along**2+tip**2-(target*target).sum(1)
    if np.min(disc)<.005 or np.min(d)<1.:
        return
    goal = fit.unit((along+np.sqrt(disc))[:,None]*ray-target)
    amount = _ease(phase)[:,None]
    location = grip + amount*(target-grip)
    # The old shaft may travel sideways in the opposite direction. Follow
    # the measured grip with a decaying initial offset, preserving depth.
    reference = obs[:,:2]+(1.-amount)*(anchor[:1]-obs[:1,:2])
    location[:,0] += .75 * (-fit.ray(reference,lens)[:,0]*location[:,2]-location[:,0])
    normal = fit.unit(axis+amount*(goal[-1:]-axis))
    # A receding edge of a turning rim should not drag the actor sideways.
    # Undo only the component corroborated by the face still in frame.
    residual = (face[:,0]-fit.project(center,lens)[:,0])*(-center[:,2])/lens[:,0]
    shift = np.clip(.72*np.median(residual[-4:]),-.15*scale,.15*scale)
    movement = _ease((phase-.125)/.75)*shift
    cap = fit.project(location+tip*normal,lens)
    radius = obs[:,4]
    if (np.max(np.linalg.norm(cap-obs[:,2:4],axis=1)/radius)>.15
            or np.linalg.norm(np.diff(normal,axis=0),axis=1).max()>.15
            or np.linalg.norm(np.diff(location,axis=0),axis=1).max()>.10):
        return
    return location,normal,movement


def _sample(scene,cam,rig,controls,frames,wh):
    from . import previs_prop_scene as props
    bones = rig.pose.bones
    head = bones['head']
    anchor = props._face_anchor(rig)
    if anchor is None:
        return
    local = head.bone.matrix_local.inverted()@anchor
    views,lenses,grip,axis,center,offset = [],[],[],[],[],[]
    root = controls['root']
    for f in frames:
        scene.frame_set(int(f))
        if cam!=scene.camera or rig.hide_render or root.hide_render:
            return
        m = cam.matrix_world.inverted()
        p = m@root.matrix_world
        lenses.append([wh[0]*cam.data.lens/cam.data.sensor_width,
                       wh[0]*(.5-cam.data.shift_x),wh[1]*.5+wh[0]*cam.data.shift_y])
        views.append(np.array(cam.matrix_world))
        grip.append(p.translation[:])
        axis.append(p.col[2].to_3d().normalized()[:])
        center.append((m@rig.matrix_world@head.matrix@local)[:])
        offset.append(controls['offset'].location[:])
    return tuple(map(np.asarray,(views,lenses,grip,axis,center,offset)))


def _surface(obj,graph):
    from mathutils.bvhtree import BVHTree
    ob = obj.evaluated_get(graph)
    geo = ob.data
    geo.calc_loop_triangles()
    points = [ob.matrix_world@v.co for v in geo.vertices]
    faces = [tuple(p.vertices[:]) for p in geo.loop_triangles]
    return BVHTree.FromPolygons(points,faces,all_triangles=True),points,faces


def _measure(scene,rig,skin,controls,frames,*,detailed=False,seam=None,neighbours=()):
    import bpy
    from . import previs_finish_collision as col,previs_finish_hinges as hinges
    sides = ('left','right')
    bones = rig.pose.bones
    shoulder = [bones[s+'_upper_arm'] for s in sides]
    fore = [bones[s+'_forearm'] for s in sides]
    ref = [hinges._rest_direction(rig,b,{k:k for k in ('left_thigh','right_thigh')}) for b in shoulder]
    labels = [skin.vertex_groups[max(v.groups,key=lambda g:g.weight).group].name for v in skin.data.vertices]
    arm,axes,contacts,gaps = [],[],[],[]
    for f in frames:
        scene.frame_set(int(f))
        world = rig.matrix_world
        arm.append([[(world@p)[:] for p in (a.head,b.head,b.tail)] for a,b in zip(shoulder,fore)])
        axes.append([((world@b.matrix).to_3x3()@v)[:] for b,v in zip(shoulder,ref)])
        gaps.extend([(controls['hand0'+s].matrix_world.translation-world@b.tail).length
                     for s,b in zip(sides,fore) if 'hand0'+s in controls])
        graph = bpy.context.evaluated_depsgraph_get()
        tree,points,faces = _surface(skin,graph)
        hit = set()
        seams = {'left','right'} if seam=='both' else {seam} if seam else set()
        attached = set()
        for i,j in tree.overlap(tree):
            a,b = labels[faces[i][0]],labels[faces[j][0]]
            if a.endswith('_upper_arm') and b in ('hips','upper_chest'):
                attached.add(col._arm_side(a))
            side = col._arm_side(a)
            if not side:
                continue
            if col._arm_side(b) and col._arm_side(b)!=side:
                hit.add('cross')
            elif col._torso(b) and a not in hit:
                if col._distal_arm_hit(rig,side,a,b,[points[k] for k in faces[i]],[points[k] for k in faces[j]]):
                    hit.add(a)
        if seams-attached:
            hit.add('disconnected')
        nearby = []
        for other in neighbours:
            if other.hide_render:
                continue
            target,_,_ = _surface(other,graph)
            nearby.append(target)
            if any(col._arm_side(labels[faces[i][0]]) in seams for i,_ in tree.overlap(target)):
                hit.add('other')
        for part in controls['root'].children:
            if part.type!='MESH':
                continue
            other,_,_ = _surface(part,graph)
            if seam=='both' and any(other.overlap(z) for z in nearby):
                hit.add('other')
            for i,j in tree.overlap(other):
                if not labels[faces[i][0]].endswith('_forearm'):
                    if detailed:
                        hit.add('canopy:'+labels[faces[i][0]])
                    else:
                        hit.add('canopy')
                        break
        contacts.append(hit)
    arm,axes = np.asarray(arm),np.asarray(axes)
    wrong = np.stack([hinges.readings(arm[:,s],axes[:,s],1.)[1] for s in range(2)])
    return arm,contacts,wrong,max(gaps)


def _adopt(before,after,view,lens,pose):
    old,contacts_old,hinges_old,_ = before
    arm,contacts,hinges,gap = after
    if (not np.isfinite(arm).all() or gap>.002 or np.any(hinges & ~hinges_old)
            or any('canopy' in h or 'cross' in h for h in contacts)):
        return False
    for name in set().union(*contacts):
        if sum(name in h for h in contacts)>sum(name in h for h in contacts_old):
            return False
    speed = np.linalg.norm(np.diff(arm[:,:,1:],axis=0),axis=-1)
    if speed.max()>.065:
        return False
    def error(points,side,k):
        seen = pose[:,k+side,2]>.60
        if not seen.any():
            return 0.
        cam = np.einsum('nji,nj->ni',view[:,:3,:3],points-view[:,:3,3])
        return np.mean(np.linalg.norm(fit.project(cam,lens)[seen]-pose[seen,k+side,:2],axis=1))
    for side in range(2):
        for j,k in ((1,7),(2,9)):
            if error(arm[:,side,j],side,k)>error(old[:,side,j],side,k)+2.:
                return False
    return True



def _swing(options,loss,rate):
    # Continuous pole swivel, using the previous path if a measured window is infeasible.
    width = max(1.,rate*.075)
    rolling = fit.smooth(loss,width*.7)
    costs = ((options[:,None]-options[None,:])*(rate/30.))**2 * 10.
    state = np.zeros(len(options))
    prev = []
    for row in rolling:
        m = state[:,None]+costs
        prev.append(m.argmin(axis=0))
        state = row+m.min(axis=0)
        state -= state.min()
    path = []
    end = state.argmin()
    for link in reversed(prev):
        path.append(end)
        end = link[end]
    return fit.smooth(options[path[::-1]],width)


def _release(path,options,loss,measure,rate,repeated):
    # The symmetric filter has no future frames at the cut. If a sustained
    # turn has opened a clear route back toward the observed elbow, remove
    # only its end lag. Keep one collision margin and the angular speed cap.
    n = round(.32*rate)+1
    if len(path)<n or not np.isfinite(measure[-n:]).all() or (measure[-n:,2]<.65).any():
        return path
    best = options[loss[-n:].argmin(1)]
    lag = path[-1]-np.median(best[-max(2,round(.08*rate)):])
    if lag<6. or np.ptp(best)<8. or np.max(np.diff(best))>4.:
        return path
    test = path.copy()
    count = np.cumsum(np.r_[False,~repeated[-n+1:]])
    if count[-1]<.60*n:
        return path
    test[-n:] -= _ease(count/count[-1])*min(16.,lag+4.)
    # The evaluated mesh still has final veto over the adjusted route.
    if np.max(np.abs(np.diff(test[-n:])))*rate>155. or test[-n:].min()<0.:
        return path
    return test


def _pole(scene,cam,rig,skin,upper,fore,pole,frames,measure,wh,rate,sign,repeated):
    from . import previs_canopy_elbow as kin,previs_finish_collision as col
    from mathutils.bvhtree import BVHTree
    import bpy
    options = np.arange(0.,53.,4.)
    labels = np.array([skin.vertex_groups[max(v.groups,key=lambda k:k.weight).group].name for v in skin.data.vertices])
    center = np.isin(labels,('hips','upper_chest'))
    shell = labels==upper.name
    if np.count_nonzero(shell)!=8 or np.count_nonzero(center)!=24:
        return
    losses,centers,axes,poles,projection = [],[],[],[],[]
    for i,f in enumerate(frames):
        scene.frame_set(int(f))
        if cam!=scene.camera or rig.hide_render or skin.hide_render:
            return
        graph = bpy.context.evaluated_depsgraph_get()
        o = skin.evaluated_get(graph)
        g = o.data
        g.calc_loop_triangles()
        world = rig.matrix_world
        s,e,w = np.asarray([tuple(world@p) for p in (upper.head,fore.head,fore.tail)])
        if np.linalg.norm(w-s)<.08 or np.linalg.norm(e-s)<.05:
            return
        axis = w-s
        rot = kin._rotate(axis,np.radians(sign*options))
        centers.append(s)
        axes.append(axis)
        poles.append(tuple(pole.matrix_world.translation))
        E = s+kin._mul(rot,e-s)
        p = np.asarray(cam.calc_matrix_camera(graph,x=wh[0],y=wh[1])@cam.matrix_world.inverted())
        projection.append(p)
        pix = E@p[:,:3].T+p[:,3]
        if (pix[:,3]<=.01).any():
            return
        xy = (.5+pix[:,:2]/pix[:,3:]*[.5,-.5])*wh
        loss = (options*.3)**2
        if measure[i,2]>=.65 and (measure[i,:2]>=0.).all() and (measure[i,:2]<wh).all():
            loss += np.sum((xy-measure[i,:2])**2,axis=1)
        body,trim = [],[]
        vec = e-s
        cut = min(.12,.42*np.linalg.norm(vec))
        m = o.matrix_world
        for t in g.loop_triangles:
            j = t.vertices[0]
            if shell[j] or center[j]:
                xyz = np.array([tuple(m@g.vertices[k].co) for k in t.vertices])
                if center[j]:
                    body.append(xyz)
                else:
                    d = (xyz-s)@kin._unit(vec)-cut
                    poly = col._distal_polygon(xyz,d)
                    if len(poly)>=3:
                        trim.append(np.asarray(poly))
        if not body or not trim:
            return
        trunk = BVHTree.FromPolygons(np.concatenate(body).tolist(),np.arange(3*len(body)).reshape(-1,3).tolist(),all_triangles=True)
        faces = []
        start = 0
        for poly in trim:
            faces.append(list(range(start,start+len(poly))))
            start += len(poly)
        points = np.concatenate(trim)-s
        for j,r in enumerate(rot):
            arm = BVHTree.FromPolygons((s+points@r.T).tolist(),faces)
            if trunk.overlap(arm):
                loss[j] += 100000.
        risk = loss>=100000.
        loss[1:] += risk[:-1]*100000.
        loss[2:] += risk[:-2]*100000.
        losses.append(loss)
    losses = np.array(losses)
    path = _release(_swing(options,losses,rate),options,losses,measure,rate,repeated)*sign
    shift = kin._rotate(np.asarray(axes),np.radians(path))
    if np.max(np.abs(np.diff(path)))*rate>155.:
        return
    return np.asarray(centers)+kin._mul(shift,np.array(poles)-centers),np.asarray(projection)


def _continuous(pose,wh,rate):
    # A socket offset is constant for the whole grip. A reliable turn alone
    # is insufficient to change the leading arm throughout the shot.
    if pose.ndim!=3 or not 2.*rate<=len(pose)<=min(30.*rate,1200):
        return False
    arms = pose[:,5:11]
    if arms.shape!=(len(pose),6,3):
        return False
    valid = (np.isfinite(arms).all(-1)&(arms[:,:,2]>=.65)&
             (arms[:,:,:2]>=0.).all(-1)&(arms[:,:,:2]<wh).all(-1))
    return (valid[[0,-1]].all() and valid.all(1).mean()>.90 and
            np.diff(np.flatnonzero(valid.all(1))).max()<=.25*rate)


def _socket_accept(before,after,pixels,observations,wh,rate,side,*,support=False):
    from .previs_temporal_review import reversals
    old,issues,wrong,_ = before
    current,hits,hinges,gap = after
    name = ('left','right')[side]+'_upper_arm'
    affected = np.array([name in h for h in issues])
    if support:
        # Require an actual run of contacts. Isolated uncertain touches
        # cannot justify moving an attachment for the whole hold.
        edges = np.flatnonzero(np.diff(np.r_[False,affected,False]))
        if not len(edges) or np.max(edges[1::2]-edges[::2])<.15*rate:
            return False
    elif affected.mean()<.85:
        return False
    if (gap>.002 or np.any(hinges & ~wrong)
            or any(name in h or not h.issubset(old_hit) for h,old_hit in zip(hits,issues))
            or not np.isfinite(current).all() or not np.isfinite(pixels).all()):
        return False
    if (np.linalg.norm(current[:,:,2]-old[:,:,2],axis=-1).max()>.002
            or np.linalg.norm(current[:,1-side]-old[:,1-side],axis=-1).max()>.002
            or np.linalg.norm(np.diff(current[:,side],axis=0),axis=-1).max()>.065
            or np.any(pixels<0.) or np.any(pixels>=wh)):
        return False
    evidence = observations[:,:,:2].copy()
    invalid = ((observations[:,:,2]<.65)|(evidence<0.).any(-1)|(evidence>=wh).any(-1))
    evidence[invalid] = np.nan
    errors = pixels-evidence
    stats = np.nanmedian(np.linalg.norm(errors,axis=-1),axis=1)
    threshold = .005*wh[1]
    if support:
        if stats[1,0]>=stats[0,0] or stats[1,1]>=stats[0,1] or stats[1,2]>stats[0,2]+.1:
            return False
    elif stats[1,0]>stats[0,0]+threshold or stats[1,1]>stats[0,1]-2.*threshold:
        return False
    a,b = [np.nan_to_num(reversals(evidence,r,rate)) for r in errors]
    return np.all(b<=np.maximum(max(1.5,threshold),a+.01))


def _pixels(before,after,projection,index,wh):
    projected = []
    for arm in (before,after):
        p = np.einsum('nij,nkj->nki',projection[:,:,:3],arm[:,index])+projection[:,None,:,3]
        if (p[:,:,3]<=.01).any():
            return
        projected.append((.5+p[:,:,:2]/p[:,:,3:]*[.5,-.5])*wh)
    return np.asarray(projected)


def _support(scene,rig,skin,controls,frames,before,neighbours,projection,pose,wh,rate,index):
    # A second arm may intersect the torso only intermittently. A single
    # lateral shoulder correction is enough if it improves both projections.
    from mathutils import Vector
    from . import previs_prop_scene as props
    side = ('left','right')[index]
    target = controls['hand0'+side]
    upper,fore = (rig.pose.bones[side+'_'+n] for n in ('upper_arm','forearm'))
    if (sum(upper.name in h for h in before[1])<.15*rate or upper.constraints
            or upper.location.length>1.e-6 or upper.bone.use_connect
            or len(fore.constraints)!=1 or fore.constraints[0].type!='IK'
            or fore.constraints[0].target!=target or fore.constraints[0].use_stretch
            or fore.constraints[0].chain_count!=2 or not props._sleeve_probes(rig,upper)):
        return
    delta = Vector(((1.-2.*index)*.07,0.,0.))*upper.bone.length
    slide = props._set_slide(upper,upper.bone.matrix_local.to_3x3().inverted_safe()@delta)
    adopted = False
    try:
        props._contact_driver(slide,target)
        after = _measure(scene,rig,skin,controls,frames,detailed=True,seam=side,neighbours=neighbours)
        pixels = _pixels(before[0],after[0],projection,index,wh)
        if pixels is not None and _socket_accept(before,after,pixels,pose[:,5+index:11:2],wh,rate,index,support=True):
            adopted = True
            return after
    finally:
        if not adopted:
            slide.driver_remove('influence')
            upper.constraints.remove(slide)


def _clear_socket(scene,data,shot,row,rig,cam,skin,controls,pose,wh,rate,overlaps):
    from mathutils import Vector
    from . import previs_prop_scene as props,previs_finish_ground as ground
    if (data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or any(data.get('cast_signature') or ()) or shot.get('detail_view')
            or len(shot.get('actors',()))>2 or not _continuous(pose,wh,rate)):
        return
    sides = [s for s in ('left','right') if all(s+'_upper_arm' in h for h in overlaps)]
    if len(sides)!=1:
        return
    side = sides[0]
    index = ('left','right').index(side)
    sign = 1.-2.*index
    upper,fore = (rig.pose.bones[side+'_'+n] for n in ('upper_arm','forearm'))
    pole = controls.get('pole0'+side)
    target = controls['hand0'+side]
    if (not pole or pole.parent or pole.constraints or props._locked(pole)
            or pole.delta_location.length>1.e-6 or upper.location.length>1.e-6
            or upper.constraints or upper.bone.use_connect or len(fore.constraints)!=1
            or fore.constraints[0].type!='IK' or fore.constraints[0].target!=target
            or fore.constraints[0].pole_target!=pole or fore.constraints[0].use_stretch
            or fore.constraints[0].chain_count!=2 or not props._sleeve_probes(rig,upper)):
        return
    ad = pole.animation_data
    if (not ad or not ad.action or not ad.action_slot or ad.action.library or ad.action.users>1
            or ad.drivers or ad.nla_tracks or pole.rotation_mode!='QUATERNION'):
        return
    neighbours = []
    seen = set()
    for _,key,rows in props._groups(data,shot['id']):
        if len(rows)!=1:
            return
        entry = rows[0]
        if entry['actor']==row['actor']:
            if entry['id']!=row['id']:
                return
            continue
        other = props._carrier(scene,shot,entry)
        parts = props._controls(scene,key)
        if not other or not parts or not props._skins(other):
            return
        neighbours.extend(props._skins(other))
        neighbours.extend(o for o in parts.values() if o.type=='MESH')
        seen.add(entry['actor'])
    if len(seen)!=len(shot['actors'])-1:
        return
    frames = np.arange(row['first'],row['last']+1)
    before = _measure(scene,rig,skin,controls,frames,detailed=True)
    if sum(side+'_upper_arm' in h for h in before[1])<.85*len(frames):
        return
    # Keep a single anatomical attachment throughout contact. The forward
    # limit is the same as in _fit_socket. Never grant it on a detached seam.
    delta = Vector((sign*.02,-.30,0.))*upper.bone.length
    offset = upper.bone.matrix_local.to_3x3().inverted_safe()@delta
    slide = props._set_slide(upper,offset)
    adopted = False
    try:
        props._contact_driver(slide,target)
        repeated = np.isin(frames-shot['first']-1,shot.get('repeated_exposures',()))
        solution = _pole(scene,cam,rig,skin,upper,fore,pole,frames,pose[:,7+index],wh,rate,sign,repeated)
        if solution is None:
            return
        points,projection = solution
        with ground._GroundActionTrials(scene,pole,[]) as trial:
            candidate = trial.copy(trial.original)
            trial.bind(candidate)
            props._keys(pole,int(frames[0]),points,.0003,set(range(len(frames))))
            after = _measure(scene,rig,skin,controls,frames,detailed=True,seam=side,neighbours=neighbours)
            projected = _pixels(before[0],after[0],projection,index,wh)
            observed = pose[:,5+index:11:2]
            if projected is None or not _socket_accept(before,after,projected,observed,wh,rate,index):
                return
            trial.commit(candidate)
        adopted = True
    finally:
        if not adopted:
            slide.driver_remove('influence')
            upper.constraints.remove(slide)
    final = _support(scene,rig,skin,controls,frames,after,neighbours,projection,pose,wh,rate,1-index)
    return final or after,projection,neighbours


def _chest(scene,cam,rig,skin,controls,state,pose,shot,wh,rate):
    # A short brush between the shaft and the chest can be removed along
    # the observed grip ray, without shifting the grip in the shot.
    from . import previs_prop_scene as props,previs_finish_ground as ground
    from .previs_temporal_review import reversals
    before,P,neighbours = state
    hits = np.flatnonzero(['canopy:upper_chest' in h for h in before[1]])
    if not len(hits) or np.ptp(hits)>.4*rate:
        return
    pad = max(4,round(.25*rate))
    span = np.arange(hits[0]-pad,hits[-1]+pad+1)
    if (span[0]<0 or span[-1]>=len(pose) or not np.isfinite(pose[span,5:11]).all()
            or np.min(pose[span,5:11,2])<.65):
        return
    frames = span+shot['first']+1
    repeated = np.isin(span,shot.get('repeated_exposures',()))
    age = np.cumsum(~repeated)
    distance = np.maximum(age[pad]-age,age-age[-pad-1])
    weight = _ease(1.-distance/max(1,min(age[pad]-age[0],age[-1]-age[-pad-1])))
    root = controls['root']
    delta = .02*rig.pose.bones['left_upper_arm'].bone.length
    keys = []
    for f,w in zip(frames,weight):
        scene.frame_set(int(f))
        if scene.camera!=cam or root.hide_render or rig.hide_render:
            return
        ray = (cam.matrix_world.translation-root.matrix_world.translation).normalized()
        keys.append(tuple(root.location+ray*(float(w)*delta)))
    with ground._GroundActionTrials(scene,root,[]) as trial:
        candidate = trial.copy(trial.original)
        trial.bind(candidate)
        props._keys(root,int(frames[0]),np.asarray(keys),.0003,set(range(len(frames))))
        after = _measure(scene,rig,skin,controls,frames,detailed=True,seam='both',neighbours=neighbours)
        if any(after[1]) or np.any(after[2]&~before[2][:,span]) or after[3]>.002:
            return
        for index in range(2):
            pixels = _pixels(before[0][span],after[0],P[span],index,wh)
            if pixels is None or not np.isfinite(pixels).all() or np.any(pixels<0.) or np.any(pixels>=wh):
                return
            src = pose[span,5+index:11:2,:2]
            err = pixels-src
            old,new = [np.nan_to_num(reversals(src,r,rate)) for r in err]
            if (np.any(new>np.maximum(old+.01,max(1.5,.005*wh[1])))
                    or np.max(np.linalg.norm(pixels[1]-pixels[0],axis=2))>.008*wh[1]):
                return
        trial.commit(candidate)


def refine(scene,data,shot,row,rig,cam,controls):
    """For fresh generated controllers only, before signing their actions."""
    from contextlib import ExitStack
    from mathutils import Vector
    from . import previs_prop_scene as props,previs_source_joints as source,previs_finish_ground as ground
    posture = row.get('posture') or {}
    if (not posture.get('paired_shaft') or len(row.get('hands',()))!=2 or not posture.get('profile')
            or rig.get('octap_custom_character') or rig.get('octap_generated_custom_cast')
            or rig.get('octap_block_preset')!='REFERENCE' or not rig.get('octap_stable_shoulders')
            or cam.data.type!='PERSP' or cam.get('octap_walk_rate') or rig.constraints
            or cam.parent or not all(k in controls for k in ('root','offset','hand0right','hand0left'))):
        return
    root,offset = controls['root'],controls['offset']
    skins = props._skins(rig)
    if len(skins)!=1 or rig.parent!=offset or skins[0].data.shape_keys or any(not v.groups for v in skins[0].data.vertices):
        return
    for obj in (root,offset):
        ad = obj.animation_data
        if (obj.parent or obj.constraints or props._locked(obj) or not ad or not ad.action or not ad.action_slot
                or ad.action.library or ad.action.users>1 or ad.drivers or ad.nla_tracks or obj.rotation_mode!='QUATERNION'):
            return
    wh,rate = (data['width'],data['height']),float(data['fps'])
    actor = shot['actors'][row['segment']]
    pose = source.observations(shot,actor,wh,rate)
    evidence = _evidence(row,shot,pose,wh,rate)
    if evidence is None:
        return
    frames,obs,face = evidence
    state = scene.frame_current,scene.frame_subframe
    try:
        src = _sample(scene,cam,rig,controls,frames,wh)
        if src is None:
            return
        view,lens,grip,axis,center,original = src
        scale = sum(rig.pose.bones[s].bone.length for s in ('left_upper_arm','left_forearm'))
        solve = _reconstruct(obs,face,grip,axis,lens,center,root.get('octap_prop_tip',0.),scale)
        if solve is None:
            return
        points,normal,shift = solve
        repeated = set(shot.get('repeated_exposures',()))
        # Share the reconstructed shaft in camera space across a repeated
        # exposure. Keep the caller's actor framing motion independent.
        starts = [i for i,f in enumerate(frames) if i==0 or int(f)-shot['first']-1 not in repeated]
        if len(starts)<len(frames):
            if len(starts)<.66*len(frames):
                return
            grid = np.arange(len(frames))
            at = np.linspace(0.,grid[-1],len(starts))[np.searchsorted(starts,grid,side='right')-1]
            points = np.column_stack([np.interp(at,grid,v) for v in points.T])
            normal = fit.unit(np.column_stack([np.interp(at,grid,v) for v in normal.T]))
        before = _measure(scene,rig,skins[0],controls,frames)
        with ExitStack() as stack:
            actions = []
            for obj in (root,offset):
                trial = stack.enter_context(ground._GroundActionTrials(scene,obj,[]))
                new = trial.copy(trial.original)
                trial.bind(new)
                actions.append((trial,new))
            previous = None
            keys = []
            for i,f in enumerate(frames):
                scene.frame_set(int(f))
                x = view[i,:3,:3]
                turn = Vector(x@axis[i]).rotation_difference(Vector(x@normal[i]))
                q = turn@root.rotation_quaternion
                q.make_compatible(previous if previous is not None else root.rotation_quaternion)
                previous = q
                keys.append([*(view[i,:3,3]+x@points[i]),*q])
            pins = set(range(len(frames)))
            props._keys(root,int(frames[0]),np.asarray(keys),[.002]*7,pins)
            props._keys(offset,int(frames[0]),original+view[:,:3,0]*shift[:,None],[.002]*3,pins)
            after = _measure(scene,rig,skins[0],controls,frames)
            if not _adopt(before,after,view,lens,pose[-len(frames):]):
                return
            socket = _clear_socket(scene,data,shot,row,rig,cam,skins[0],controls,pose,wh,rate,after[1])
            for trial,new in actions:
                trial.commit(new)
        if socket:
            _chest(scene,cam,rig,skins[0],controls,socket,pose,shot,wh,rate)
        return True
    finally:
        scene.frame_set(state[0],subframe=state[1])
