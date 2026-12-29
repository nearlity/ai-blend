"""Source-observed riding and landing support for the native block actor.

The worker measures a moving deck independently of the body solve. In the
deck branch only the generated carrier's vertical translation can change. The camera,
other performers, the floor, horizontal travel and all joint curves are read-only.
Free jumps with measured terrain have a separate, mutually exclusive solver.
"""
from pathlib import Path
import json
import re

import numpy as np


def _suggested(semantic):
    phrases = [str(v) for r in semantic.get('subjects') or () for v in r.get('actions') or ()]
    phrases.extend(str(r.get('description','')) for r in semantic.get('entities') or ())
    words = ' '.join(phrases).lower()
    return bool(re.search(r'\bskate[ -]?board(?:s|er|ers|ing)?\b|滑板',words)
                and not re.search(r'\b(?:no|without|not)\s+(?:(?:a|any)\s+)?skate[ -]?board|没有滑板',words))


def _candidate(poly, score, shoes, ankles, size):
    import cv2
    (cx,cy),(w,h),theta = cv2.minAreaRect(np.float32(poly))
    length,width = max(w,h),min(w,h)
    if (score<.28 or length<.055*min(size) or width<4 or length/width<1.65
            or length/width>14 or score<.48 and length/width<2.5):
        return None
    angle = np.deg2rad(theta if w>h else theta-90)
    axis = np.array([np.cos(angle),np.sin(angle)])
    normal = axis[::-1]*[-1.,1.]
    center = np.array([cx,cy])
    along = (poly-center)@axis
    above = (poly-center)@normal
    u = (ankles[:,:2]-center)@axis/length
    v = (ankles[:,:2]-center)@normal/length
    matched = (ankles[:,2]>.5) & (abs(u)<.67) & (v>-.46) & (v<-.025)
    clipped = bool(np.any(poly<2) or np.any(poly>np.asarray(size)-3))
    link = bool(matched.all() and .22<abs(u[0]-u[1])<1.15 and length/width>2.65
                and not clipped and abs(angle)<1.24)
    # A detached shoe must be independently visible. A box above a board
    # is not a sole observation, and a low-confidence box cannot imply contact.
    gaps = [None,None]
    for side in np.flatnonzero(matched):
        candidates = []
        for p,shoe in shoes:
            if p<.04:
                continue
            distance = np.linalg.norm(shoe.mean(0)-ankles[side,:2])
            if distance>.24*length:
                continue
            q = shoe-center
            close = abs(along-np.median(q@axis)) < .15*length
            if not close.any():
                continue
            gap = np.quantile(above[close],.08)-np.quantile(q@normal,.94)
            candidates.append((distance/max(p,.05),float(gap)))
        if candidates:
            gaps[side] = min(candidates)[1]
    return dict(center=center.tolist(),length=length,width=width,angle=float(angle),score=score,
                bottom=float(poly[:,1].max()),paired=link,shoe_gap=gaps,clipped=clipped,
                ankles=ankles[:,:2].tolist(),observed=int(matched.sum()))


def _detect(model, frame, ankles):
    if __package__:
        from .compute_devices import predict_on_cpu
    else:
        from compute_devices import predict_on_cpu
    result = predict_on_cpu(model,frame,imgsz=640,conf=.02,iou=.58,verbose=False,max_det=20)[0]
    if result.masks is None:
        return None
    items = [(result.names[int(k)],float(p),poly)
             for k,p,poly in zip(result.boxes.cls,result.boxes.conf,result.masks.xy)
             if len(poly)>=3 and np.isfinite(poly).all()]
    shoes = [(p,poly) for k,p,poly in items if k=='shoe']
    boards = [_candidate(poly,p,shoes,ankles,frame.shape[1::-1]) for k,p,poly in items if k=='skateboard']
    return max((r for r in boards if r),key=lambda r:(r['paired'],r['score']),default=None)


def _measure(rows, ticks, fps):
    # Restrict to a single continuous traversal. Never interpolate over a cut
    # or associate several subjects by proximity.
    rows = [r for r in rows if r and r['observed']]
    linked = [r for r in rows if r['paired']]
    if len(linked)<max(7,.48*len(ticks)) or np.median([r['score'] for r in linked])<.48:
        return None
    frames = np.array([r['i'] for r in rows])
    if (np.max(np.diff(frames))>max(2,.12*fps) or frames[0]-ticks[0]>2 or ticks[-1]-frames[-1]>2
            or np.any(np.diff(ticks)!=1)):
        return None
    centers = np.array([r['center'] for r in linked])
    feet = np.array([r['ankles'] for r in linked]).mean(1)
    length = np.median([r['length'] for r in linked])
    travel = centers[-1]-centers[0]
    if abs(travel[0])<.85*length:
        return None
    relative = np.linalg.norm(np.diff(centers-feet,axis=0),axis=1)
    aligned = np.diff(centers[:,0])*np.diff(feet[:,0])>0
    if (np.median(relative)>.11*length or np.mean(aligned)<.72
            or np.quantile(relative,.9)>.27*length):
        return None
    contact = sum(any(g is not None and abs(g)<.1*r['length'] for g in r['shoe_gap']) for r in linked)
    if contact<max(4,.25*len(linked)):
        return None
    # The wheel envelope at both ends of the run defines a local rolling
    # baseline in this stationary camera. Tilt and flight are measured separately.
    level = [r for r in linked if abs(r['angle'])<.32]
    if len(level)<6:
        return None
    window = min(6,len(level)//3+1)
    a,b = (np.median([[r['center'][0],r['bottom']] for r in group],axis=0)
           for group in (level[:window],level[-window:]))
    if abs(a[0]-b[0])<.55*length:
        return None
    slope = (a[1]-b[1])/(a[0]-b[0])
    if abs(slope)>.50:
        return None
    for r in rows:
        x = r['center'][0]
        clearance = a[1]+(x-a[0])*slope-r['bottom']
        r['rise'] = float(clearance) if not r['clipped'] and clearance>.055*r['length'] else 0.
    return dict(kind='skateboard',method='source_deck_shoes_and_independent_ankles',
                indices=list(map(int,ticks)),paired=len(linked),shoe_frames=contact,rows=rows)


def collect(data,folder,cancel,retake=None):
    """Local CPU worker. A semantic description only enables independent pixel measurements."""
    if __package__:
        from . import previs_footwear, previs_source_joints
        from .previs_prop_observation import _images
    else:
        import previs_footwear, previs_source_joints
        from previs_prop_observation import _images
    candidates = (data.get('scene_continuity') or {}).get('performance_candidates') or {}
    hints = {str(r['shot']):r for r in candidates.get('shots',())}
    model = None
    results = []
    for shot in data.get('shots',()):
        sid = str(shot['id'])
        if retake is not None and sid!=str(retake):
            continue
        shot.pop('mobile_support',None)
        hint = hints.get(sid,{})
        if not _suggested(hint):
            if __package__:
                from . import previs_jump_support
            else:
                import previs_jump_support
            jump = previs_jump_support.observe(data,shot,folder,cancel)
            if jump:
                shot['mobile_support'] = jump
                results.append(dict(shot=sid,actor=jump['actor'],kind=jump['kind']))
            continue
        if (len(shot.get('actors',()))!=1
                or any(shot.get(k) for k in ('fixed_support','hand_detail','detail_proxy','near_seats'))
                or (hint.get('layout') or {}).get('camera')!='static'
                or data.get('held_prop_mode')=='OFF' or any(data.get('cast_signature') or ())):
            continue
        actor = shot['actors'][0]
        if actor.get('schematic') or actor.get('support') or len(actor.get('source_person_ids',()))!=1:
            continue
        with np.load(actor['data'],allow_pickle=False) as pose:
            ticks = np.asarray(pose['indices'],dtype=int)
        fps = data['fps']
        if (len(ticks)<7 or len(ticks)>max(240,8*fps) or np.any(np.diff(ticks)!=1)
                or ticks[0]<0 or ticks[-1]>=shot['end']-shot['first']):
            continue
        points = previs_source_joints.observations(shot,actor,(data['width'],data['height']),fps)
        if points is None or np.sum((points[ticks,15:17,2]>.5).all(1))<7:
            continue
        cancel()
        if model is None:
            try:
                model = previs_footwear._model({'skate','scooter','shoe','skateboard','skateboarder',
                                                 'snowboard','surfboard','wheel'})
            except (ImportError,OSError,ValueError,RuntimeError,KeyError,AttributeError):
                return results
            if model is None or 'skateboard' not in model.names.values():
                return results
        rows = []
        for i,frame in _images(data,shot['first'],set(ticks),cancel):
            cancel()
            try:
                row = _detect(model,frame,points[i,15:17])
            except (OSError,ValueError,RuntimeError,IndexError):
                continue
            if row:
                rows.append(dict(i=int(i),**row))
        plan = _measure(rows,ticks,fps)
        if plan:
            plan.update(actor=str(actor['id']),model_sha256=previs_footwear.MODEL_SHA)
            shot['mobile_support'] = plan
            results.append(dict(shot=sid,actor=plan['actor'],paired=plan['paired']))
    return results

def _project(points, trans, slopes, size):
    local = np.asarray(points)@trans[:3,:3].T+trans[:3,3]
    if np.any(local[:,2]>-.05):
        return None
    uv = (local[:,:2]/-local[:,2,None]-slopes.min(0))/np.ptp(slopes,axis=0)
    uv[:,1] = 1.-uv[:,1]
    return uv*size


def _fit_feet(feet, gaps):
    """Find a common tangent to the two actual sole meshes, allowing measured release."""
    feet = tuple(np.asarray(part) for part in feet)
    if any(len(part)<4 or not np.isfinite(part).all() for part in feet):
        return None
    ends = np.array([p[np.argsort(p[:,2])[:4]].mean(0) for p in feet])
    horizontal = ends[1]-ends[0]
    horizontal[2] = 0.
    if not .18<np.linalg.norm(horizontal)<.95:
        return None
    horizontal /= np.linalg.norm(horizontal)
    up = np.array([0.,0.,1.])
    low,high = -1.1,1.1
    for _ in range(20):
        slope = (low+high)*.5
        normal = up-horizontal*slope
        normal /= np.linalg.norm(normal)
        heights = np.array([(p@normal).min() for p in feet])-gaps
        if heights[1]>heights[0]:
            low = slope
        else:
            high = slope
    if abs(heights[0]-heights[1])>.002:
        return None
    cross = np.cross(up,horizontal)
    axis = np.cross(cross,normal)
    center = ends.mean(0)
    center += normal*(min(heights)-center@normal)
    basis = np.stack([axis,cross,normal],axis=1)
    return center,basis


def _geometry(length):
    """Board, trucks and wheels in metres. Local Z=0 is the deck's top."""
    from .previs_scene_landmarks import _tubes
    # Round both tips beyond the shoe-bearing middle section.
    ring = []
    for end in (1.,-1.):
        for theta in np.linspace(-np.pi/2,np.pi/2,13):
            ring.append([end*(length*.5-.085+.085*np.cos(theta)),end*.122*np.sin(theta)])
    n = len(ring)
    vertices = [[x,y,z] for z in (0.,-.017) for x,y in ring]
    faces = [list(range(n)),list(reversed(range(n,2*n)))]
    faces.extend((j,(j-1)%n,n+(j-1)%n,n+j) for j in range(n))
    slots = [0]+[1]*(len(faces)-1)

    def tube(a,b,radius,slot):
        verts,polys = _tubes([(a,b)],radius,16)
        offset = len(vertices)
        vertices.extend(verts)
        faces.extend(tuple(offset+i for i in p) for p in polys)
        slots.extend([slot]*len(polys))

    for x in (-.32*length,.32*length):
        tube((x,0.,-.012),(x,0.,-.057),.025,2)
        tube((x,-.104,-.055),(x,.104,-.055),.010,2)
        for y in (-.094,.094):
            tube((x,y-.018,-.055),(x,y+.018,-.055),.033,3)
    return np.array(vertices),faces,slots


def _motion(plan, samples, size, vertices):
    """Reconcile the measured wheel envelope with the existing pose on a flat floor."""
    direct = {r['i']:r for r in plan['rows']}
    indices = np.array(sorted(direct))
    records = []
    for i,sample in zip(plan['indices'],samples):
        row = direct[int(indices[np.argmin(abs(indices-i))])]
        feet,ground,trans,slopes = sample
        midpoint = np.mean([part[np.argmin(part[:,2])] for part in feet],axis=0)
        test = _project([midpoint,midpoint+[0.,0.,.1]],trans,slopes,size)
        if test is None:
            return None
        density = (test[0,1]-test[1,1])*10.
        if not np.isfinite(density) or density<.09*min(size):
            return None
        # Measure separation beyond the mask's edge uncertainty. Do not
        # constrain the actor when both independent shoe silhouettes are clear.
        # A clipped deck has no trustworthy end-to-sole clearance. Ignore
        # sub-pixel residuals on the visible portion of a rolling surface.
        tolerance = .045*row['length']
        gaps = np.array([max(0.,(g or 0.)-tolerance)/density if not row['clipped'] and
                         (g or 0.)>tolerance+2. else 0. for g in row['shoe_gap']])
        fit = _fit_feet(feet,gaps)
        if fit is None:
            return None
        center,basis = fit
        # A tilted block can touch at its far corner. Move only the deck
        # a small distance along its length to retain a real contact patch.
        contacts = [(p-center)@basis for p in feet]
        edge = np.array([p[np.argmin(p[:,2]),0] for p in contacts])
        margin = np.max(vertices[:,0])-.025
        center += basis[:,0]*np.clip(max(0.,edge.max()-margin)+min(0.,edge.min()+margin),-.04,.04)
        if records and basis[:,0]@records[-1]['basis'][:,0]<.38:
            return None
        bottom = (vertices@basis[2]).min()+center[2]
        target_y = row['center'][1]-.22*row['width']
        original = _project([center],trans,slopes,size)
        if original is None:
            return None
        # The scene's reconstructed floor can differ in perspective from the
        # real ground. During flight use the measured deck in the real image,
        # bounded by the reconstructed ground and the measured wheel clearance.
        dz = ground+.001-bottom
        if row['rise']:
            visible = (original[0,1]-target_y)/density
            dz = np.clip(visible,dz+.18*row['rise']/density,dz+row['rise']/density)
        # A wholly detached board moves independently under the observed shoes.
        shift = 0. if np.all(gaps>.0) else dz
        if np.all(gaps>.0):
            if bottom<ground:
                return None
            dz = min(0.,dz)
        shifted = center+[0.,0.,dz]
        projection = _project([center,shifted],trans,slopes,size)
        if (projection is None or not np.isfinite(projection).all()
                or abs(shift)>.19 or abs(shift)*density>.08*size[1]):
            return None
        residual = abs(projection[:,1]-target_y)
        records.append(dict(i=i,basis=basis,center=shifted,delta=float(shift),
                            residual=residual,clearance=float(bottom+dz-ground),
                            airborne=bool(row['rise']),gaps=gaps+(shift-dz)*basis[2,2]))
    if len(records)!=len(plan['indices']):
        return None
    errors = np.array([r['residual'] for r in records])
    if (np.mean(errors[:,1])>np.mean(errors[:,0])+2.
            or np.quantile(errors[:,1]-errors[:,0],.9)>.04*size[1]):
        return None
    return records


def _board(scene, shot, geometry, records):
    import bpy
    from mathutils import Matrix
    from .compat import solid_material, action_curves
    from .previs_scene import _visibility
    vertices,faces,slots = geometry
    name = f"镜头 {shot['id']} · 滑板"
    mesh = bpy.data.meshes.new(name)
    board = bpy.data.objects.new(name,mesh)
    try:
        mesh.from_pydata(vertices.tolist(),[],faces)
        for title,rgb in (('防滑面',(.065,.079,.102)),('层压木边',(.64,.33,.14)),
                          ('桥架',(.30,.35,.40)),('轮子',(.21,.26,.52))):
            mesh.materials.append(solid_material(title,(*rgb,1.)))
        for poly,index in zip(mesh.polygons,slots):
            poly.material_index = index
        mesh.update()
        scene.collection.objects.link(board)
        board['octap_previs_shot_id'] = str(shot['id'])
        board['octap_mobile_support'] = 'skateboard'
        board.rotation_mode = 'QUATERNION'
        prior = None
        for row in records:
            frame = shot['first']+row['i']+1
            rotation = Matrix(row['basis'].tolist()).to_quaternion()
            if prior is not None and rotation.dot(prior)<0.:
                rotation.negate()
            board.rotation_quaternion = prior = rotation
            board.location = row['center'].tolist()
            for field in ('location','rotation_quaternion'):
                board.keyframe_insert(field,frame=frame)
        for curve in action_curves(board.animation_data.action,board.animation_data.action_slot):
            for point in curve.keyframe_points:
                point.interpolation = 'LINEAR'
        _visibility([board],shot['first']+records[0]['i']+1,shot['first']+records[-1]['i']+2)
        return board
    except Exception:
        bpy.data.objects.remove(board,do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        raise


def _apply(scene,data,shot,cam,rig,plan,blockout):
    import bpy
    from . import previs_finish_ground as ground
    from .compat import action_curves

    floor = ground._floor(scene,shot['id'],blockout)
    meshes = list(ground._mesh_samples(rig))
    if not floor.measured or not meshes or rig.parent or not rig.animation_data or not rig.animation_data.action:
        return None
    size = np.array([data['width'],data['height']])
    samples,keys = [],[]
    for i in plan['indices']:
        frame = i+shot['first']+1
        scene.frame_set(frame)
        if rig.hide_render:
            return None
        soles,_,shells = ground._world_skin(bpy.context,meshes,floor,keep_shell=True)
        feet = [np.vstack(parts) for parts in shells]
        if not np.isfinite(soles).all() or any(len(p)<4 for p in feet):
            return None
        level = floor.at(soles)
        if not np.isfinite(level).all() or np.ptp(level)>.012:
            return None
        edges = np.array(cam.data.view_frame(scene=scene))
        slopes = edges[:,:2]/-edges[:,2,None]
        samples.append((feet,np.mean(level),np.array(cam.matrix_world.inverted()),slopes))
        keys.append((frame,float(rig.delta_location.z)))
    if np.ptp([s[1] for s in samples])>.025:
        return None
    geometry = _geometry(.94)
    records = _motion(plan,samples,size,geometry[0])
    if not records:
        return None
    # Evaluate a disposable copy. No pose keys, scene geometry or lens keys
    # are modified, even if this carrier fails the final contact check.
    with ground._GroundActionTrials(scene,rig,()) as trial:
        action = trial.copy(trial.original)
        trial.bind(action)
        for (frame,z),row in zip(keys,records):
            rig.delta_location.z = z+row['delta']
            rig.keyframe_insert('delta_location',index=2,frame=frame,group='地面接触')
        for curve in action_curves(action,rig.animation_data.action_slot):
            if curve.data_path=='delta_location' and curve.array_index==2:
                for key in curve.keyframe_points:
                    if keys[0][0]<=key.co.x<=keys[-1][0]:
                        key.interpolation = 'LINEAR'
        max_error = 0.
        rim = geometry[0][geometry[1][0],:2]
        edges = np.roll(rim,-1,axis=0)-rim
        inward = edges[:,::-1]*[-1.,1.]/np.linalg.norm(edges,axis=1,keepdims=True)
        for (frame,_),row,source in zip(keys,records,samples):
            scene.frame_set(frame)
            _,_,shells = ground._world_skin(bpy.context,meshes,floor,keep_shell=True)
            for (side,parts),original in zip(enumerate(shells),source[0]):
                points = np.vstack(parts)
                if points.shape!=original.shape or not np.allclose(points,original+[0.,0.,row['delta']],atol=.001):
                    return None
                local = (points-row['center'])@row['basis']
                contact = local[np.argmin(local[:,2])]
                if np.min(np.sum((contact[:2]-rim)*inward,axis=1))<.002:
                    return None
                max_error = max(max_error,abs(contact[2]-row['gaps'][side]))
        if max_error>.002:
            return None
        board = _board(scene,shot,geometry,records)
        trial.commit(action)
    residual = np.mean([r['residual'] for r in records],axis=0)
    return dict(shot=str(shot['id']),actor=plan['actor'],kind=plan['kind'],object=board.name,
                measured=plan['paired'],shoe_frames=plan['shoe_frames'],frames=len(records),
                flight_frames=sum(r['airborne'] for r in records),max_contact_error_m=float(max_error),
                max_vertical_correction_m=max(abs(r['delta']) for r in records),
                mean_vertical_error_px=residual.round(2).tolist())


def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    results = []
    if (data.get('motion_profile')!='SIMPLIFIED' or data.get('block_model')!='REFERENCE'
            or data.get('held_prop_mode','AUTO')!='AUTO' or any(data.get('cast_signature') or ())
            or not any(shot.get('mobile_support') for shot in data.get('shots',()))):
        return dict(changed=False,installed=0,shots=[])
    previous,sub = scene.frame_current,scene.frame_subframe
    try:
        cast = current_cast(scene,data)
        for cam,rig,shot,actor in cast:
            plan = shot.get('mobile_support')
            sid = str(shot['id'])
            if (not plan or plan.get('kind') not in ('skateboard','graded_landing') or plan['actor']!=str(actor['id'])
                    or sum(str(other['id'])==sid for _,_,other,_ in cast)!=1
                    or retake is not None and sid!=str(retake)
                    or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                    or _locked(rig) or rig.get('octap_fixed_support') or rig.get('octap_previs_actor_segments')
                    or any(ob.get('octap_mobile_support') and str(ob.get('octap_previs_shot_id'))==sid
                           for ob in scene.objects)):
                continue
            if plan['kind']=='graded_landing':
                from . import previs_jump_support
                result = previs_jump_support.apply(scene,data,shot,cam,rig,plan)
                if result:
                    results.append(result)
                continue
            blockout = data.get('blockout') or {}
            if isinstance(blockout,str):
                blockout = json.loads(Path(blockout).read_text(encoding='utf-8-sig'))
            result = _apply(scene,data,shot,cam,rig,plan,blockout)
            if result:
                results.append(result)
    finally:
        if scene.frame_current!=previous or scene.frame_subframe!=sub:
            scene.frame_set(previous,subframe=sub)
    return dict(changed=bool(results),installed=len(results),shots=results)
