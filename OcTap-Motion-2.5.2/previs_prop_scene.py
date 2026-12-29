"""Editable hand-held items. The original Action stays bound and FK resumes at release."""
from collections import defaultdict
import hashlib
import json
import math
import uuid

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import previs_prop_fit as fit
from . import previs_prop_mesh as mesh
from . import previs_prop_pattern as pattern
from . import previs_prop_posture as posture
from . import previs_prop_surface as surface
from .compat import action_curves
from .previs_keyframe_reduce import action_signature

PENDING = 'octap_agent_prop_preview'
SHOT = 'octap_previs_shot_id'
ROLE = 'octap_prop_role'
KEY = 'octap_prop_key'
LOCK = 'octap_prop_lock'
SUMMARY = 'octap_prop_summary'
ORIGINAL = 'octap_prop_restore_action'
ORIGINAL_TIP = 'octap_prop_restore_canopy_length'
DIGEST = 'octap_prop_digest'
HISTORY = 'octap_prop_prior_action'
CATALOG = 'octap_prop_catalog'
LABELS = dict(umbrella='雨伞', bottle='瓶子', cup='杯子', phone='手机', towel='毛巾', bag='提包', fan='扇子',round='圆形手持物',shaft='双手持杆')


def _groups(data, shot_id=None, prop_id=None):
    for shot in data.get('shots', ()):
        sid = str(shot['id'])
        if shot_id is not None and sid != str(shot_id):
            continue
        groups = defaultdict(list)
        for row in shot.get('held_props', ()):
            if row.get('status','accepted') != 'accepted':
                continue
            groups[str(row['id'])].append(row)
        for ident,rows in groups.items():
            if prop_id is not None and str(prop_id) != ident and all(str(prop_id) != r.get('instance') for r in rows):
                continue
            yield shot, json.dumps([sid,ident],separators=(',',':')), sorted(rows,key=lambda r:r['first'])


def _validate(shot, rows):
    for row in rows:
        if not (shot['first'] < row['first'] <= row['last'] <= shot['end']
                and row['kind'] == rows[0]['kind']
                and 1 <= len(row['hands']) <= 2 and set(row['hands']) <= {'left','right'}
                and len(set(row['hands'])) == len(row['hands'])
                and len(row.get('keys',())) >= 1 and len(row['keys'][0]) == 7):
            raise ValueError('道具区间、类别、手别或观测无效')


def _controls(scene, key):
    return {o[ROLE]:o for o in scene.objects if o.get(KEY)==key and ROLE in o}


def _locked(obj):
    return bool(obj.library or obj.override_library or len(obj.users_scene)!=1 or obj.get(LOCK)
                or obj.get('octap_agent_locked') or obj.get('octap_manual_lock')
                or any(obj.lock_location) or any(obj.lock_rotation) or any(obj.lock_scale))


def _carrier(scene, shot, row):
    rigs = [r for r in scene.objects if r.type=='ARMATURE'
            and (not r.get('octap_custom_character') or r.get('octap_generated_custom_cast'))
            and str(r.get(SHOT))==str(shot['id']) and str(r.get('octap_previs_actor'))==str(row['actor'])
            and not r.get('octap_previs_schematic') and 'octap_previs_actor' in r]
    if len(rigs)>1:
        def coverage(r):
            ad = r.animation_data
            if not ad or not ad.action:
                return 0
            curve = next((c for c in action_curves(ad.action,ad.action_slot) if c.data_path=='hide_render'),None)
            return sum(curve.evaluate(f)<.5 for f in range(row['first'],row['last']+1)) if curve else 0
        ranked = sorted(((coverage(r),r) for r in rigs),key=lambda x:x[0],reverse=True)
        if ranked[0][0]>ranked[1][0]:
            rigs = [ranked[0][1]]
    if len(rigs)!=1:
        raise ValueError('持物人物缺失或身份有歧义')
    rig = rigs[0]
    if (rig.get('octap_custom_character') and not rig.get('octap_generated_custom_cast')) or rig.get('octap_rigify_native') or _locked(rig):
        raise ValueError('已锁定或使用自定义骨架')
    if not all(s in rig.pose.bones for s in ('head','chest','hips','left_upper_arm','right_upper_arm',
                                             'left_forearm','right_forearm')):
        raise ValueError('缺少对应的手臂骨骼')
    return rig


def _camera(scene, shot):
    cameras = [m.camera for m in scene.timeline_markers if m.camera and m.frame == shot['first']+1]
    if len(cameras)!=1 or cameras[0].data.type != 'PERSP' or cameras[0].data.sensor_fit!='HORIZONTAL':
        raise ValueError('请先核对镜头的透视机位')
    return cameras[0]


def _skins(rig):
    return [o for o in rig.children if o.type=='MESH' and o.find_armature()==rig and len(o.data.vertices)]


def _face_anchor(rig):
    center=rig.get('octap_previs_head_center')
    if center is not None:
        return Vector(center)
    if not rig.get('octap_generated_custom_cast'):
        return None
    # The start of an imported head bone is often at the neck. Use the
    # weighted cranium in rig rest space, not the bone pivot or a hat.
    points=[]
    for obj in _skins(rig):
        group=obj.vertex_groups.get('head')
        if not group:continue
        transform=rig.matrix_world.inverted_safe()@obj.matrix_world
        points.extend((transform@v.co)[:] for v in obj.data.vertices
                      if any(i.group==group.index and i.weight>.5 for i in v.groups))
    if len(points)<6:
        return None
    lo,hi=np.percentile(points,[2,98],axis=0)
    if not np.isfinite([lo,hi]).all() or not .06<hi[2]-lo[2]<1.:
        return None
    return Vector((lo+hi)*.5)


def _support(scene, rig):
    floors = [o for o in scene.objects if o.type=='MESH' and not o.hide_render
              and str(o.get('octap_set_asset','')).endswith('/ground')]
    if len(floors)!=1 or not rig.children:
        return 0.
    floor = floors[0]
    level = max((floor.matrix_world@Vector(p)).z for p in floor.bound_box)
    bodies=_skins(rig)
    if not bodies:
        return 0.
    depsgraph=bpy.context.evaluated_depsgraph_get()
    low=min((evaluated.matrix_world@v.co).z for body in bodies
            for evaluated in [body.evaluated_get(depsgraph)] for v in evaluated.data.vertices)
    if rig.parent and rig.parent.get(ROLE)=='offset':
        low -= rig.parent.matrix_world.translation.z
    return float(np.clip(level-low,-1.,1.))


def _film(cam,width,height):
    # Blender AUTO uses the long side for a square-pixel raster but the
    # horizontal sensor size. Offsets on both axes share this same scale.
    mode = getattr(cam,'sensor_fit','AUTO')
    span = max(width,height) if mode=='AUTO' else height if mode=='VERTICAL' else width
    sensor = cam.sensor_height if mode=='VERTICAL' else cam.sensor_width
    return span*cam.lens/sensor,width*.5-span*cam.shift_x,height*.5+span*cam.shift_y


def _align(scene,data,shot):
    # Restrict the horizon adjustment to a newly generated shot, with every actor measured.
    rows = shot['held_props']
    if any(r.get('kind')!='umbrella' or not r.get('face') or r['first']!=shot['first']+1
           or r['last']!=shot['end'] or r.get('confidence',0.) < .7 for r in rows):
        return
    if {str(a['id']) for a in shot.get('actors',())} != {str(r['actor']) for r in rows}:
        return
    camera = _camera(scene,shot)
    cam = camera.data
    if camera.parent or camera.constraints or cam.users!=1 or 'octap_prop_horizon' in cam:
        return
    if cam.animation_data and cam.animation_data.action and any(
            curve.data_path=='shift_y' for curve in action_curves(cam.animation_data.action)):
        return
    width,height = data['width'],data['height']
    offsets = []
    for row in rows:
        rig = _carrier(scene,shot,row)
        anchor=_face_anchor(rig)
        if rig.parent or rig.constraints or anchor is None:
            return
        head = rig.pose.bones['head']
        center = head.bone.matrix_local.inverted() @ anchor
        frames = np.unique(np.linspace(row['first'],row['last'],25).astype(int))
        face = fit.observe(row['face'],frames)
        obs = fit.observe(row['keys'],frames)
        for i,f in enumerate(frames):
            if obs[i,5]<0 or face[i,1]+1.55*obs[i,4]/.98 > height*.94:
                continue
            scene.frame_set(int(f))
            if rig.hide_render:
                continue
            cm = camera.matrix_world
            scale,cx,cy = _film(cam,width,height)
            if cm[2][1] < .8:
                return
            lens = np.array([[scale,cx,cy]])
            pos = rig.matrix_world @ head.matrix @ center
            depth = fit.metric_scale(np.array([-(cm.inverted()@pos).z]),obs[i:i+1,4],lens,False)[0]
            goal = cm @ Vector(fit.ray(face[i:i+1],lens)[0]*depth)
            span = scale*(cam.sensor_height if cam.sensor_fit=='VERTICAL' else cam.sensor_width)/cam.lens
            offsets.append((pos.z+_support(scene,rig)-goal.z)*scale/(cm[2][1]*span*depth))
    if len(offsets)>=3 and np.std(offsets)<.045:
        correction = float(np.clip(np.median(offsets),-.27,.27))
        if abs(correction)>.012:
            cam['octap_prop_horizon'] = cam.shift_y
            cam.shift_y += correction


def _pole_length(data,ident):
    estimates = []
    for shot in data['shots']:
        for prop in shot.get('held_props',()):
            if prop.get('kind')!='umbrella' or prop['id']!=ident:
                continue
            for frame,x,y,hx,hy,diameter,tilt in prop['keys']:
                if diameter>data['width']*.08 and 0.<tilt<64.:
                    estimates.append(math.hypot(hx-x,hy-y)*1.02/(diameter*math.cos(math.radians(tilt))))
    return float(np.clip(np.median(estimates),.61,.78)) if len(estimates)>=3 else mesh.HUB_Z


def _trunk(rig):
    # A character's first mesh may be glasses, hair or a shoe.
    best=None,[]
    for body in _skins(rig):
        group = {g.index for g in body.vertex_groups if g.name in ('neck','upper_chest','chest','spine','hips')}
        if not group:continue
        indices = [v.index for v in body.data.vertices if any(i.group in group and i.weight>.18 for i in v.groups)]
        if len(indices)>len(best[1]):
            best=body,indices
    return best



def _cranium(rig):
    """Head-weighted vertices in head-bone space, including hair, hat and glasses."""
    inv=rig.data.bones['head'].matrix_local.inverted_safe()@rig.matrix_world.inverted_safe()
    points=[]
    for obj in _skins(rig):
        names = {'head',*(b.name for b in rig.data.bones['head'].children_recursive)}
        groups = {g.index for g in obj.vertex_groups if g.name in names}
        if not groups:continue
        to_local=inv@obj.matrix_world
        points.extend((to_local@v.co)[:] for v in obj.data.vertices
                      if any(g.group in groups and g.weight>.25 for g in v.groups))
    if len(points)<8:return None
    points=np.asarray(points)
    # For dense imports retain the outer support points, not a random subsample.
    if len(points)>768:
        angle=np.arange(192)*2.3999632297
        h=np.linspace(-1,1,len(angle))
        r=np.sqrt(1.-h*h)
        directions=np.stack((r*np.cos(angle),r*np.sin(angle),h),axis=1)
        ids=np.unique(np.concatenate([(points@x.T).argmax(0) for x in np.array_split(directions,12)]))
        points=points[ids]
    return points


def _sample(scene, data, shot, row, rig, camera, improve, allow_move):
    frames = range(row['first'],row['last']+1)
    width,height,rate = data['width'], data['height'], data['fps']
    obs = fit.observe(row['keys'],frames)
    bones = rig.pose.bones
    head = bones['head']
    anchor=_face_anchor(rig)
    center = head.bone.matrix_local.inverted() @ (anchor if anchor is not None else head.bone.head_local)
    hands = row['hands']
    shaft = row['kind']=='shaft'
    if shaft:
        if (rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                or len(hands)!=2 or anchor is None or not rig.get('octap_previs_head_width')):
            raise ValueError('缺少双臂方块或头部表面证据')
        mouth_axis = head.bone.matrix_local.to_3x3().inverted() @ Vector((0.,-1.,-.36))
        faces = []
    measured = pattern.active(shot,row) and not rig.get('octap_generated_custom_cast')
    indices = [('left','right').index(side) for side in hands]
    offsets = np.array([-.021,.044] if len(hands)==2 else [0.])
    if row['kind']=='umbrella' and len(hands)==2:
        # Reserve the diagonal cross section of each stock wrist block
        # along the pole, including when the canopy rotates in the hand.
        tilt = float(np.median(obs[:,5]))
        spread = float(np.clip((tilt-25.)/16.,0.,1.))
        offsets = np.array([.059,-.047])+spread*np.array([.031,-.029])
    if row['kind']=='towel':
        offsets = np.array([0.,-.51][:len(hands)])
    views,calibration,poses,visible,lengths = [],[],[],[],[]
    head_shape = None
    cranial = []
    paired = (row['kind']=='umbrella' and rig.get('octap_block_preset')=='REFERENCE'
              and not rig.get('octap_generated_custom_cast')
              and row.get('posture',{}).get('paired_shaft'))
    if paired:
        head_shape = _cranium(rig)
    if row['kind']=='umbrella' and rig.get('octap_generated_custom_cast'):
        head_shape = _cranium(rig)
        if len(hands)==2:
            # Human hands can share the grip more closely than rigid block wrists.
            offsets = np.array([.044,-.037])
    core = []
    body,vertices = _trunk(rig) if row['kind']=='umbrella' else (None,[])
    offset_ctrl = rig.parent if rig.parent and rig.parent.get(ROLE)=='offset' else None
    # A paired walk already solves the offset against a planted foot. Refit
    # the grip in the original actor units without disturbing that action.
    planted = bool(paired and offset_ctrl and camera.get('octap_walk_rate'))
    unit = offset_ctrl.scale.x if planted else 1.
    if planted:
        allow_move = False
        offset_ctrl = None
    for f in frames:
        scene.frame_set(f)
        if scene.camera != camera:
            raise ValueError('持物段已跨越相机切换')
        cm = camera.matrix_world.copy()
        m = rig.matrix_world.copy()
        if offset_ctrl:
            m.translation -= rig.parent.matrix_world.translation
        xm = cm.inverted() @ m
        if planted:
            xm = xm * (1./unit)
        if vertices:
            ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
            matrix = ev.matrix_world.copy()
            if offset_ctrl:
                matrix.translation -= offset_ctrl.matrix_world.translation
            p = cm.inverted()@matrix
            if planted:
                p = p * (1./unit)
            core.append([(p@ev.data.vertices[index].co)[:] for index in vertices])
        cam = camera.data
        calibration.append(_film(cam,width,height))
        views.append(np.asarray(cm))
        points = [bones[side+'_upper_arm'].head for side in ('left','right')]
        points += [bones[side+'_forearm'].tail for side in ('left','right')]
        points += [head.matrix @ center,bones['chest'].head,bones['hips'].head]
        if measured:
            # Save the unmodified elbow together with its wrist for IK release.
            points.append(bones[hands[0]+'_forearm'].head)
        poses.append([(xm@v)[:] for v in points])
        if shaft:
            faces.append(((xm@head.matrix).to_3x3()@mouth_axis)[:])
        if head_shape is not None:
            transform=np.asarray(xm@head.matrix)
            cranial.append(head_shape@transform[:3,:3].T+transform[:3,3])
        lengths.append([[(xm@bones[s+k].tail-xm@bones[s+k].head).length for k in ('_upper_arm','_forearm')]
                        for s in hands])
        visible.append(not rig.hide_render)
    if not any(visible):
        raise ValueError('持物人物未在这一段出画')
    lens = np.asarray(calibration)
    camera_to_world = np.asarray(views)
    points = np.asarray(poses)
    core = np.asarray(core) if core else None
    movement = None
    if (allow_move and row['kind']=='umbrella' and row.get('face') and np.min(obs[:,4])>4
            and row['first']==shot['first']+1 and row['last']==shot['end'] and not rig.constraints
            and (not rig.parent or rig.parent.get(ROLE)=='offset')):
        face = fit.observe(row['face'],frames)
        diameter = posture.reframe_diameter(row,frames,obs[:,4],rate)
        if paired:
            # A fully observed rim is 1.10 m wide. The generic, cropped
            # canopy prior (0.98 m) makes a receding pair fill the frame.
            border = np.minimum(obs[:,2],width-obs[:,2]) / diameter
            coverage = fit.smooth(np.clip((border-.41)/.13,0.,1.),rate*.15)
            # A complete rim later in the same continuous grip is a better
            # size witness than the cropped width of the folding canopy.
            size_weight = coverage
            if len(hands)==2 and np.percentile(coverage,90)>.7:
                size_weight = np.maximum(coverage,.9)
            diameter *= .98/(.98+.12*size_weight)
        movement = fit.reframe(points[:,4],face,diameter,lens,camera_to_world,height,rate,
                               fit.smooth(np.clip((-obs[:,5]-12.)/12.,0.,1.),rate*.13),
                               improve,_support(scene,rig))
        movement = posture.constrain(movement, points, camera_to_world, lens, row, height, rate, _support(scene,rig))
        moved = np.einsum('nji,nj->ni',camera_to_world[:,:3,:3],movement)[:,None]
        points += moved
        if core is not None:
            core += moved
        residual = fit.project(points[:,4],lens)-face
        # Compensate support-induced shifts, preserving observed face-to-hand spacing.
        correction = np.sign(residual)*np.maximum(0.,np.abs(residual)-.025*obs[:,4:5])
        obs[:,:4] += np.tile(correction,(1,2))
    rod = _pole_length(data,row['id']) if row['kind']=='umbrella' else mesh.HUB_Z
    face_visible = None
    if row['kind']=='umbrella' and row.get('face'):
        inferred = set(row.get('evidence',{}).get('face_inferred',()))
        face_visible = fit.observe([(f,float(f not in inferred)) for f,*_ in row['face']],frames)[:,0]>.5
    if shaft:
        from . import previs_prop_shaft_fit
        grip,axis,poles,tip,offsets = previs_prop_shaft_fit.solve(
            obs,lens,points,indices,np.asarray(lengths),np.asarray(faces),.5*rig['octap_previs_head_width'],rate)
    elif measured:
        grip,axis,poles,tip = pattern.solve(row,frames,points,points[:,-1],indices[0],np.asarray(lengths),core,
                                            rate,rod,height,camera_to_world,lens,obs)
    else:
        grip,axis,poles,tip = fit.solve(obs,lens,points,indices,offsets,np.asarray(lengths),row['kind'],rate,improve,
                                        core=core,rod=rod,face_visible=face_visible)
        if (row['kind']=='umbrella' and row.get('posture') and not rig.get('octap_generated_custom_cast')):
            reach = np.asarray(lengths).sum(axis=2)*.94
            evidence = row['posture']
            if evidence.get('back_yaw') and evidence.get('covered_stance'):
                grip,axis = fit._covered_grip(grip,axis,points,indices,offsets,reach,core,obs,lens,tip,rate)
            else:
                grip,axis = fit.relax_carry(grip,axis,points,indices,offsets,reach,core,obs,lens,face_visible,rate)
                grip,axis = fit._stable_carry(grip,axis,points,indices,offsets,reach,core,obs,lens,rate)
                if evidence.get('back_yaw'):
                    grip = fit._brace_clearance(grip,axis,points,indices,offsets,reach,tip,rate)
    if cranial:
        cloud=np.asarray(cranial)
        if movement is not None:
            cloud+=moved
        reach = np.asarray(lengths).sum(axis=2)*.96
        slope = row.get('posture',{}).get('shaft_slope')
        if slope and np.isfinite(cloud).all() and len(cloud)>=3:
            lift = None
            if paired:
                # Block wrists end at the grip. Compensate for the offset
                # of a human palm and keep the measured hand height.
                dy = (fit.project(grip,lens)[:,1]-obs[:,1])*(-grip[:,2])/lens[:,0]
                lift = fit.smooth(np.clip(dy,-.075,.065),rate*.09)
            grip,axis = fit._measured_shaft(grip,axis,cloud,core,points[:,indices],offsets,
                                             reach,fit.observe(slope,frames)[:,0],rate,block_lift=lift)
            if paired and movement is not None:
                # A receding pair reveals the outside rims. Reconcile their
                # centres with facial framing, moving each entire carrier.
                hub = grip+tip*axis
                residual = (obs[:,2]-fit.project(hub,lens)[:,0])*(-hub[:,2])/lens[:,0]
                shift = np.clip(residual,-.142,.142)*coverage
                # A cropped rim has an unreliable centre. Use the visible
                # grip to recover space for the outer elbow at either edge.
                projected = fit.project(grip,lens)[:,0]
                distance = np.minimum(projected,width-projected)/obs[:,4]
                edge = np.clip((.38-distance)/.16,0.,1.)
                delta = (obs[:,0]-projected)*(-grip[:,2])/lens[:,0]
                span = .105 if len(hands)==2 else .065
                shift += (1.-coverage)*edge*np.clip(delta,-span,span)
                dx = fit.smooth(shift,rate*.13)
                movement += dx[:,None]*camera_to_world[:,:3,0]
                grip[:,0] += dx
                poles[:,:,0] += dx[:,None]
                points[:,:,0] += dx[:,None]
                cloud[:,:,0] += dx[:,None]
                # Preserve the measured line under the change of viewpoint.
                axis[:,0] += dx*axis[:,2]/np.minimum(-.1,grip[:,2])
            if paired and (movement is not None or planted):
                grip,axis = fit.clear_head(grip,fit.unit(axis),cloud,points[:,indices],offsets,reach,rate)
                if len(hands)==2:
                    grip = fit._lower_along_shaft(grip,axis,points[:,indices],offsets,reach,lens,obs[:,1],rate)
            tip = fit._canopy_length(grip,axis,cloud,tip)
            if paired and movement is not None and len(hands)==2:
                # Only a cropped upper-body view can relax ground support.
                # Lower the pair of wrists and canopy together when both
                # sit above their source observations, preserving the IK.
                hub = grip+tip*axis
                top = (fit.project(hub,lens)[:,1]-obs[:,3])*(-hub[:,2])
                hand = (fit.project(grip,lens)[:,1]-obs[:,1])*(-grip[:,2])
                feet = face[:,1]+1.54*lens[:,0]/np.maximum(.1,-points[:,4,2])
                cropped = np.clip((feet/height-1.15)/.2,0.,1.)
                dy = fit.smooth(cropped*np.clip(np.maximum(top,hand)/lens[:,0],-.077,0.),rate*.14)
                movement += dy[:,None]*camera_to_world[:,:3,1]
                grip[:,1] += dy
                poles[:,:,1] += dy[:,None]
                points[:,:,1] += dy[:,None]
        else:
            grip,axis = fit.clear_head(grip,axis,cloud,points[:,indices],offsets,reach,rate)
    origin = camera_to_world[:,:3,3]
    rotation = camera_to_world[:,:3,:3]
    world = origin+np.einsum('nij,nj->ni',rotation,grip)
    normals = np.einsum('nij,nj->ni',rotation,axis)
    poles = origin[:,None]+np.einsum('nij,nkj->nki',rotation,poles)
    if not np.isfinite(world).all() or not np.isfinite(normals).all():
        raise ValueError('无法由观测确定物件位置')
    shoulders = origin[:,None]+np.einsum('nij,nkj->nki',rotation,points[:,indices])
    if planted:
        world = origin+(world-origin)*unit
        shoulders = origin[:,None]+(shoulders-origin[:,None])*unit
        poles = origin[:,None]+(poles-origin[:,None])*unit
        if len(hands)==2:
            # The two original elbow planes jointly constrain the shaft.
            # Limit a second pass to a local correction of this closed chain.
            previous = _controls(scene,rig.parent[KEY])
            for i,f in enumerate(frames):
                scene.frame_set(f)
                grip_frame = previous['root'].matrix_world
                baseline = np.array(grip_frame.translation)
                correction = world[i]-baseline
                weight = min(.18,.009/max(1e-6,np.linalg.norm(correction)))
                world[i] = baseline+weight*correction
                normals[i] = (1.-weight)*np.array(grip_frame.col[2][:3])/unit+weight*normals[i]
                for j,side in enumerate(hands):
                    poles[i,j] = previous['pole0'+side].matrix_world.translation[:]
            normals = fit.unit(normals)
    return dict(rig=rig, row=row, offsets=offsets, world=world, normals=normals, poles=poles,
                lens=lens,obs=obs,
                shoulders=shoulders,reach=np.asarray(lengths).sum(axis=2)*.96,
                movement=movement, visible=visible, tip=tip, camera=camera_to_world,improve=improve)


def _cloth_bearings(part):
    """Estimate each end on a palm ray at an attainable depth."""
    camera=part['camera']
    rotate=camera[:,:3,:3]
    centre=camera[:,:3,3]
    shoulders=part['shoulders']
    coords=fit.smooth(part['obs'],1.4)
    def hit(xy,shoulder):
        rays=fit.unit(np.einsum('nij,nj->ni',rotate,fit.ray(xy,part['lens'])))
        depth=((shoulder-centre)*rays).sum(1)
        return centre+np.maximum(.3,depth-.13)[:,None]*rays
    grip=hit(coords[:,:2],shoulders[:,0])
    toe=hit(coords[:,2:4],shoulders[:,-1])
    axis=fit.unit(fit.smooth(grip-toe,1.55))
    weight=.87 if part['improve'] else .73
    axis=fit.unit(weight*axis+(1.-weight)*part['normals'])
    grip=weight*grip+(1.-weight)*part['world']
    for _ in range(6):
        grip=fit._reach(grip,axis,shoulders,part['offsets'],part['reach'])
    part['normals']=axis
    part['world']=grip


def _towel_exchange(parts):
    """Present different ends of one strip to a second carrier, with gradual rotation."""
    if not parts or parts[0]['row']['kind']!='towel':
        return
    spans = []
    for part in parts:
        depth = -np.sum((part['world']-part['camera'][:,:3,3])*part['camera'][:,:3,2],axis=1)
        span = np.linalg.norm(part['obs'][:,:2]-part['obs'][:,2:4],axis=1)
        spans.extend((span*depth/part['lens'][:,0]).tolist())
    length = float(np.clip(np.percentile(spans,72),.215,.51))
    for part in parts:
        part['tip'] = length
        part['offsets'] *= length/.51
        _cloth_bearings(part)
    for a,b in zip(parts,parts[1:]):
        if b['row']['first']>a['row']['last']+1 or len(a['offsets'])!=1 or len(b['offsets'])!=2:
            continue
        outgoing = a['shoulders'][-1,0]
        incoming = b['shoulders'][0]
        far = int(np.argmax(np.linalg.norm(incoming-outgoing,axis=1)))
        aim = fit.unit(outgoing-incoming[far])
        if far==0:
            b['world'] -= length*b['normals']
            b['normals'] *= -1.
        b['offsets'][far] = -length
        b['offsets'][1-far] = 0.
        for part,direction in ((a,-1),(b,1)):
            n = min(len(part['world']),6)
            axis = part['normals'][::direction][:n]
            blend = np.linspace(1.,.12,n)[:,None]
            axis[:] = fit.unit(axis*(1.-blend)+aim*blend)
            reach = part['reach'][::direction][:n]
            shoulders = part['shoulders'][::direction][:n]
            wrist = part['world'][::direction][:n]
            wrist[:] = fit._reach(wrist,axis,shoulders,part['offsets'],reach)


def _merge(parts):
    """One object per cut, blending overlapping carriers during a hand-off."""
    _towel_exchange(parts)
    start = min(p['row']['first'] for p in parts)
    stop = max(p['row']['last'] for p in parts)
    count = stop-start+1
    grip = np.zeros((count,3))
    axis = np.zeros_like(grip)
    visible = np.zeros(count,bool)
    covered = np.zeros(count,bool)
    pins = set()
    for p in parts:
        a,b = p['row']['first']-start,p['row']['last']-start
        section = slice(a,b+1)
        pins.update((a,b))
        overlap = int(covered[section].sum())
        weight = np.ones((b-a+1,1))
        weight[:overlap,0] = np.arange(1,overlap+1)/(overlap+1.)
        grip[section] += weight*(p['world']-grip[section])
        axis[section] += weight*(p['normals']-axis[section])
        visible[section] |= p['visible']
        covered[section] = True
    if not covered.all():
        index = np.arange(count)
        for values in (grip,axis):
            for series in values.T:
                series[:] = np.interp(index,index[covered],series[covered])
    if len(parts)>1:
        grip = fit.smooth(grip,1.)
        axis = fit.smooth(axis,1.)
    axis = fit.unit(axis)
    if len(parts)>1:
        # On shared exposures first project the two sets of grip boundaries,
        # then recalculate both wrists against the single, continuous object.
        for _ in range(10):
            for p in parts:
                span = slice(p['row']['first']-start,p['row']['last']-start+1)
                grip[span] = fit._reach(grip[span],axis[span],p['shoulders'],p['offsets'],p['reach'])
    quaternions = []
    reference = Vector(parts[0]['camera'][0,:3,0])
    if parts[0]['row']['kind'] in ('fan','towel'):
        reference = Vector(parts[0]['camera'][0,:3,2]).cross(Vector(axis[0])).normalized()
    previous = None
    cloth = parts[0]['row']['kind']=='towel'
    roll = None
    if len(parts)==1 and parts[0]['row']['kind']=='umbrella':
        twist = parts[0]['row'].get('posture',{}).get('canopy_roll')
        if twist:
            # The camera sees the underside. Spin around the shaft after
            # parallel transport, so a roll cannot change either wrist anchor.
            from mathutils import Quaternion
            roll = fit.observe(twist,range(start,stop+1))[:,0]
    for frame_index,normal in enumerate(axis):
        z = Vector(normal)
        if cloth:
            # With two hands the folded plane reads across the image. Avoid
            # accumulating a full turn as the wrist-to-wrist vector swings.
            side = Vector(parts[0]['camera'][0,:3,2]).cross(z)
            if side.length>.25:
                side.normalize()
                if side.dot(reference)<0.:
                    side.negate()
                reference=reference.lerp(side,.42).normalized()
        x = (reference-reference.dot(z)*z).normalized()
        if x.length<.001:
            x = z.orthogonal().normalized()
        rotation = Matrix((x,z.cross(x),z)).transposed().to_quaternion()
        if roll is not None:
            rotation = rotation @ Quaternion((0.,0.,1.),-float(roll[frame_index]))
        if previous and previous.dot(rotation)<0.:
            rotation.negate()
        reference,previous = x,rotation
        quaternions.append(rotation[:])
    return start,np.column_stack([grip,quaternions]),visible,pins


def _keys(obj, first, values, tolerance, pins=()):
    keep = fit.sparse(values,tolerance,pins)
    obj.rotation_mode = 'QUATERNION'
    for i in keep:
        obj.location = values[i,:3]
        obj.keyframe_insert('location',frame=first+i,group='位置')
        if values.shape[1]>3:
            obj.rotation_quaternion = values[i,3:]
            obj.keyframe_insert('rotation_quaternion',frame=first+i,group='朝向')
    _linear(obj)
    return len(keep)


def _linear(obj):
    for curve in action_curves(obj.animation_data.action,obj.animation_data.action_slot):
        for key in curve.keyframe_points:
            key.interpolation = 'LINEAR'


def _show(obj,first,visible):
    previous = None
    for f,flag in enumerate([False,*visible,False],first-1):
        if flag!=previous:
            obj.hide_render = obj.hide_viewport = not flag
            obj.keyframe_insert('hide_render',frame=f,group='可见段')
            obj.keyframe_insert('hide_viewport',frame=f,group='可见段')
            previous = flag


def _tag(obj,key,shot,role):
    obj[KEY] = key
    obj[SHOT] = str(shot['id'])
    obj[ROLE] = role
    return obj


def _contact_driver(con, target):
    # A native property driver works in auto-execution-disabled project files.
    driver = con.driver_add('influence').driver
    driver.type = 'AVERAGE'
    var = driver.variables.new()
    var.type = 'SINGLE_PROP'
    var.targets[0].id = target
    var.targets[0].data_path = '["contact"]'


_SOCKET = '握持 · 肩窝让位'


def _sleeve_probes(rig, upper):
    """Measure the actual sleeve, excluding the cap shared with the shoulder."""
    skin, trunk = _trunk(rig)
    if not skin or not trunk or skin.data.shape_keys or skin.library or skin.data.library:
        return None
    group = skin.vertex_groups.get(upper.name)
    if not group:
        return None
    transform = rig.matrix_world.inverted_safe() @ skin.matrix_world
    points = [transform @ v.co for v in skin.data.vertices
              if any(g.group == group.index and g.weight > .97 for g in v.groups)]
    if len(points) != 8:
        return None
    rest = upper.bone.matrix_local.inverted_safe()
    points = np.array([(rest @ v)[:] for v in points])
    order = np.argsort(points[:, 1])
    start, end = points[order[:4]], points[order[4:]]
    idx = np.linalg.norm(start[:, None] - end, axis=-1).argmin(1)
    if len(set(idx)) != 4:
        return None
    end = end[idx]
    # Sample edges as well as corners. A box can cross the chest at an
    # edge even if both of the adjacent corners are outside it.
    center = start.mean(0)
    radius = np.linalg.norm(start-center, axis=1).max()
    if radius <= 0 or radius >= upper.length * .5:
        return None
    around = np.arctan2(start[:, 2]-center[2], start[:, 0]-center[0]).argsort()
    lines = start + np.linspace(0., 1., 41)[:, None, None] * (end - start)
    ring = lines[:, around]
    edge = np.roll(ring, -1, axis=1) - ring
    samples = (ring[:, :, None] + edge[:, :, None] * np.arange(8)[None, None, :, None] / 8.).reshape(-1, 3)
    core = np.array([(transform @ skin.data.vertices[i].co)[:] for i in trunk])
    return samples[samples[:, 1] > radius], start, core.min(0), core.max(0)


def _socket_owner(rig, constraint):
    if constraint.type != 'LIMIT_LOCATION' or not constraint.name.startswith(_SOCKET):
        return None
    anim = rig.animation_data
    driver = anim.drivers.find(constraint.path_from_id('influence')) if anim else None
    if driver and len(driver.driver.variables) == 1:
        return driver.driver.variables[0].targets[0].id
    return None


def _set_slide(upper, offset, slide=None):
    slide = slide or upper.constraints.new('LIMIT_LOCATION')
    slide.name = _SOCKET
    slide.owner_space = 'LOCAL'
    for axis, value in zip('xyz', offset):
        for end in ('min_', 'max_'):
            setattr(slide, 'use_'+end+axis, True)
            setattr(slide, end+axis, value)
    return slide


def _fit_socket(scene, rig, side, first, last, target, *, free=False):
    """Give a bent, weight-bearing arm room without moving its grip or baking new keys."""
    upper = rig.pose.bones.get(side+'_upper_arm')
    fore = rig.pose.bones.get(side+'_forearm')
    chest = rig.pose.bones.get('upper_chest')
    if not (upper and fore and chest) or upper.bone.length < 1e-5:
        return
    ik = None if free else next((c for c in fore.constraints if c.type == 'IK' and c.target == target), None)
    if (upper.constraints or upper.location.length > 1.e-6 or upper.bone.use_connect or
            (not free and not ik) or (free and fore.constraints)):
        return
    probes = _sleeve_probes(rig, upper)
    if probes is None:
        return
    samples, cap, lo, hi = probes
    length = upper.bone.length
    sign = 1. if side == 'left' else -1.
    basis = upper.bone.matrix_local.to_3x3().inverted_safe()
    angle = ik.pole_angle if ik else 0.
    frames = np.unique(np.linspace(first, last, min(last-first+1, 15)).round().astype(int))
    rest = chest.bone.matrix_local

    def inspect():
        exposure = []
        for frame in frames:
            scene.frame_set(int(frame))
            body = rest @ chest.matrix.inverted_safe()
            mat = np.asarray(body @ upper.matrix)
            def inside(points):
                surface = points @ mat[:3, :3].T + mat[:3, 3]
                return np.minimum(hi-surface, surface-lo).min(1).max()
            wrist = body @ fore.tail
            elbow = body @ fore.head
            flex = (upper.head - fore.head).normalized().dot((fore.tail-fore.head).normalized())
            exposure.append((inside(samples), inside(cap), flex, *elbow, *wrist))
        return np.asarray(exposure)

    baseline = inspect()
    depth = baseline[:, 0].max()
    if depth < .003 * length:
        return
    # Test one fixed placement per continuous grip, so changes of camera
    # and single bad detections never add chatter to the shoulder.
    choices = [(.02, 0., 0.), (.035, 0., 0.)]
    if ik and np.median(baseline[:, 7]) < (lo[1]+hi[1])*.5:
        choices.extend([(.035,.14,4.), (.05,.22,8.), (.07,.30,12.)])
    best, loss = None, depth
    trial = None
    try:
        for outward, forward, swivel in choices:
            offset = basis @ Vector((sign*outward*length, -forward*length, 0.))
            trial = _set_slide(upper, offset, trial)
            if ik:
                ik.pole_angle = (angle + sign*math.radians(swivel) + math.pi) % (2*math.pi) - math.pi
            candidate = inspect()
            # Do not trade sleeve clearance for a disconnected shoulder, an
            # unreachable wrist, a folded elbow or a different performance.
            if (np.any(candidate[:, 1] < np.minimum(baseline[:, 1], 0.) - .001*length)
                    or np.any(candidate[:, 2] > np.maximum(.70, baseline[:, 2]+.01))
                    or np.linalg.norm(candidate[:, 3:6]-baseline[:, 3:6], axis=1).max() > .34*length
                    or (ik and np.linalg.norm(candidate[:, 6:]-baseline[:, 6:], axis=1).max() > .006*length)):
                continue
            worst = candidate[:, 0].max()
            if worst < loss - .002*length:
                best = offset, ik.pole_angle if ik else 0.
                loss = worst
            if loss < -.003*length:
                break
    finally:
        if trial:
            upper.constraints.remove(trial)
        if ik:
            ik.pole_angle = angle
    if best is None or loss > depth * .50:
        return
    offset, swivel = best
    slide = _set_slide(upper, offset)
    try:
        _contact_driver(slide, target)
    except Exception:
        slide.driver_remove('influence')
        upper.constraints.remove(slide)
        raise
    if ik:
        ik.pole_angle = swivel


def _grasp(scene, rig, side, target, pole, first, last):
    """Use a one-way IK target with keyed influence on the target, preserving the FK Action."""
    bone = rig.pose.bones[side+'_forearm']
    con = bone.constraints.new('IK')
    con.target = target
    con.name = '道具握持 · '+side
    con.chain_count = 2
    con.use_tail = True
    con.use_stretch = False
    con.pole_target = pole
    con.iterations = 48
    for f,v in ((first-1,0.),(first,1.),(last,1.),(last+1,0.)):
        target['contact'] = v
        target.keyframe_insert('["contact"]',frame=f,group='握住与释放')
    _linear(target)
    _contact_driver(con, target)
    scene.frame_set((first+last)//2)

    def score(angle):
        con.pole_angle = angle
        bpy.context.view_layer.update()
        shoulder = rig.matrix_world @ rig.pose.bones[side+'_upper_arm'].head
        middle = rig.matrix_world @ bone.head
        return (middle-shoulder).normalized().dot((pole.matrix_world.translation-shoulder).normalized())
    con.pole_angle = float(max(np.linspace(-math.pi,math.pi,17),key=score))


def _write(scene, shot, key, parts, existing, improve, token):
    row = parts[0]['row']
    start,poses,visible,pins = _merge(parts)
    label = LABELS.get(row['kind'],'手持物')+f" · 镜头 {shot['id']} · 人物 {row['actor']}"
    if not existing:
        col = bpy.data.collections.new('道具 · '+label)
        scene.collection.children.link(col)
        col['octap_prop_generation'] = token
        root = mesh.create(col,label,dict(row,length=parts[0]['tip']))
        _tag(root,key,shot,'root')
        root['octap_prop_id'] = str(row['id'])
        root['octap_prop_kind'] = row['kind']
        root[LOCK] = False
        root['octap_prop_carriers'] = json.dumps([p['row']['actor'] for p in parts])
        root['octap_prop_tip'] = parts[0]['tip']
        if row['kind']=='umbrella':
            for child in root.children:
                child.scale.z = root['octap_prop_tip']/mesh.HUB_Z
            root['grip_to_hub_m'] = root['octap_prop_tip']
        if row['kind']=='fan':
            part=parts[0]
            depth=-np.sum((part['world']-part['camera'][:,:3,3])*part['camera'][:,:3,2],axis=1)
            size=np.linalg.norm(part['obs'][:,:2]-part['obs'][:,2:4],axis=1)*depth/part['lens'][:,0]
            scale=float(np.clip(np.percentile(size,75)/root['octap_prop_tip'],1.,1.34))
            for child in root.children:
                child.scale=(scale,scale,scale)
            root['octap_prop_tip']*=scale
        if row['kind'] in ('bottle','cup','phone','generic','round'):
            factor = {'bottle':.07,'cup':.088,'phone':.079}.get(row['kind'],.09)
            part = parts[0]
            depth = -np.sum((part['world']-part['camera'][:,:3,3])*part['camera'][:,:3,2],axis=1)
            ratio = part['obs'][:,4]*depth/(part['lens'][:,0]*factor)
            scale = float(np.clip(np.median(ratio),.82,1.55))
            for child in root.children:
                child.scale = (scale,scale,scale)
            root['octap_prop_tip'] *= scale
        for i,child in enumerate(root.children):
            _tag(child,key,shot,'piece'+str(i))
            if child.type=='MESH':
                _show(child,start,visible)
    else:
        root = existing['root']
        col = root.users_collection[0]
        if (improve and row['kind']=='umbrella' and row.get('posture',{}).get('paired_shaft')
                and parts[0]['tip']>root.get('octap_prop_tip',0.)>0.):
            # A deeper hold needs a longer shaft. A preview reuses existing
            # meshes, so extend the cloth and struts with it, never the wrist
            # targets. Keep the previous dimensions for a cancelled preview.
            root[ORIGINAL_TIP] = root['octap_prop_tip']
            root['octap_prop_tip'] = root['grip_to_hub_m'] = float(parts[0]['tip'])
            for role,child in existing.items():
                if role.startswith('piece') and child.type=='MESH' and child.parent==root:
                    child[ORIGINAL_TIP] = child.scale.z
                    child.scale.z = root['octap_prop_tip']/mesh.HUB_Z
    def controller(role,title):
        if existing:
            return existing[role]
        return _tag(mesh._root(col,title+' · '+label),key,shot,role)

    eps = .004 if improve else .0065
    if row['kind']=='shaft':
        eps = .0007 if improve else .001
    elif row['kind']!='umbrella':
        eps *= 1.4
    n = _keys(root,start,poses,[eps]*3+[eps*1.8]*4,pins)
    for i,p in enumerate(parts):
        rig,r = p['rig'],p['row']
        if p['movement'] is not None:
            ctrl = controller('offset','人物构图')
            delta = .0016 if r.get('posture',{}).get('standing') else eps*1.5
            _keys(ctrl,r['first'],p['movement'],delta)
            if not existing:
                rig.parent = ctrl
        for j,side in enumerate(r['hands']):
            tag = str(i)+side
            pole = controller('pole'+tag,'肘向 · '+side)
            _keys(pole,r['first'],p['poles'][:,j],eps*1.85)
            if not existing:
                target = controller('hand'+tag,'握点 · '+side)
                target.parent = root
                # The wrist target is a controller, not an extra hand silhouette.
                target.empty_display_size = .001
                target.location.z = float(p['offsets'][j])
                if r['kind']=='umbrella' and len(r['hands'])==2:
                    from mathutils import Quaternion
                    mats=np.asarray([Quaternion(tuple(val[3:])).to_matrix() for val in poses])
                    line = p['shoulders'][:,j]-p['shoulders'][:,1-j]
                    average = np.median(np.einsum('nji,nj->ni',mats,line),axis=0)
                    delta = .005*average[:2]/max(.05,float(np.linalg.norm(average[:2])))
                    target.location.x = float(delta[0])
                    target.location.y = float(delta[1])
                target['octap_prop_side'] = side
                target['octap_prop_actor'] = str(r['actor'])
                target['octap_prop_first'] = r['first']
                target['octap_prop_last'] = r['last']
                if r['kind'] in ('umbrella','fan') and rig.get('octap_generated_custom_cast'):
                    from . import previs_custom_grip
                    previs_custom_grip.prepare(scene,rig,side,target,r['first'],r['last'])
                _grasp(scene,rig,side,target,pole,r['first'],r['last'])
    return root,dict(id=str(row['id']),shot=str(shot['id']),kind=row['kind'],object=root.name,
                     first=start,last=start+len(poses)-1,keys=n,visible=int(visible.sum()),
                     contacts=sum(len(p['row']['hands']) for p in parts),refined=bool(improve))


def _carrier_signature(rig,source):
    current = action_signature(rig)
    if not source:
        return current
    from .previs_sparse import EDIT, RAW
    from .previs_keyframe_reduce import GENERATED_ACTION, slot_signature
    # A verified reduced copy is another representation of the original grip.
    # Never trust that relationship if either action has since been edited.
    ad = rig.animation_data
    raw = rig.get(RAW)
    if (not raw or not ad or not ad.action or ad.action != rig.get(EDIT) or
            current != ad.action.get('octap_sparse_signature') or ad.action.get('octap_local_edits')):
        return current
    slot = next((s for s in raw.slots if s.identifier == rig.get('octap_sparse_slot')), None)
    if slot is None:
        return current
    original = slot_signature(raw,slot)
    return original if original == rig.get(GENERATED_ACTION) else current


def _signature(controls,rigs,*,source=False):
    """Never rewrite a changed controller, released grip, actor pose or manually offset group."""
    digest = hashlib.sha256()
    for role,obj in sorted(controls.items()):
        state = [role,obj.parent.get(ROLE,'other') if obj.parent else '',action_signature(obj),
                 tuple(obj.scale),tuple(obj.delta_location),tuple(obj.delta_rotation_euler),
                 tuple(obj.delta_scale),len(obj.constraints)]
        if role.startswith(('hand','piece')):
            # Surface contacts animate local position. The Action signature
            # covers those curves, so hashing a sampled frame would make a
            # simple timeline scrub look like a manual edit.
            state.extend((tuple(obj.get(surface.ORIGIN,obj.location)),tuple(obj.rotation_euler),tuple(obj.rotation_quaternion)))
        digest.update(repr(state).encode())
    for rig in rigs:
        digest.update(_carrier_signature(rig,source).encode())
        ad = rig.animation_data
        keyed = {(c.data_path,c.array_index) for c in action_curves(ad.action,ad.action_slot)} if ad and ad.action else set()
        fixed = [(prop,i,value) for prop in ('scale','location','delta_location','delta_rotation_euler')
                 for i,value in enumerate(getattr(rig,prop)) if (prop,i) not in keyed]
        digest.update(repr((rig.parent.get(ROLE,'other') if rig.parent else '',fixed)).encode())
        for side in ('left','right'):
            upper = rig.pose.bones.get(side+'_upper_arm')
            for slide in upper.constraints if upper else ():
                owner = _socket_owner(rig,slide)
                if owner and owner in controls.values():
                    digest.update(repr((side,owner.get(ROLE),slide.mute,slide.owner_space,
                                        slide.min_x,slide.min_y,slide.min_z,slide.max_x,slide.max_y,slide.max_z)).encode())
                    # Preserve the original digest for an intact setup. The animated
                    # influence itself changes on release and is not an edit.
                    curve = rig.animation_data.drivers.find(slide.path_from_id('influence'))
                    variable = curve.driver.variables[0]
                    if (curve.mute or curve.driver.type != 'AVERAGE' or variable.type != 'SINGLE_PROP'
                            or variable.targets[0].data_path != '["contact"]'
                            or not all(getattr(slide, 'use_'+end+axis)
                                       for end in ('min_', 'max_') for axis in 'xyz')):
                        digest.update(b'edited_socket')
            for c in rig.pose.bones[side+'_forearm'].constraints:
                if c.type=='IK' and c.target in controls.values():
                    digest.update(repr((side,c.target.get(ROLE),c.pole_target.get(ROLE) if c.pole_target else '',
                                        c.mute,c.chain_count,c.use_stretch,round(c.pole_angle,6))).encode())
    return digest.hexdigest()


def _matches(root,controls,rigs):
    saved = root.get(DIGEST)
    return saved == _signature(controls,rigs) or saved == _signature(controls,rigs,source=True)


def _safe(scene,key,controls,rigs,rows,improve,*,details=False):
    root = controls.get('root')
    if any(_locked(obj) for obj in controls.values()):
        raise ValueError('道具已锁定或由多个场景共用')
    if root:
        if not improve:
            raise ValueError('已有道具')
        if len(controls)!=sum(o.get(KEY)==key for o in scene.objects):
            raise ValueError('已有道具副本，请核对场景')
        if not _matches(root,controls,rigs):
            raise ValueError('保留已编辑的道具或人物')
        if not details and json.loads(root[SUMMARY]).get('refined'):
            raise ValueError('已精修，无需叠加')
        if any(o.animation_data and (o.animation_data.nla_tracks or o.animation_data.drivers)
               for o in controls.values()):
            raise ValueError('已有分层或驱动编辑')
    elif controls or key in json.loads(scene.get(CATALOG,'{}')):
        raise ValueError('保留已移除的道具')
    for row,rig in zip(rows,rigs):
        if improve and not root:
            action = rig.animation_data.action if rig.animation_data else None
            stamp = action.get('octap_sparse_signature') if action else None
            if action_signature(rig)!=(stamp or rig.get('octap_previs_initial_action')):
                raise ValueError('保留已编辑人物')
        for side in row['hands']:
            for c in rig.pose.bones[side+'_forearm'].constraints:
                if c.type!='IK':
                    continue
                if c.target is None or not c.target.get(KEY):
                    raise ValueError('已有手臂约束')
                if c.target.get(KEY)!=key and not (row['last'] < c.target.get('octap_prop_first',0)
                                                   or row['first'] > c.target.get('octap_prop_last',0)):
                    raise ValueError('同一只手已有握持物')


def _changed(role):
    return role in ('root','offset') or role.startswith('pole')


def _preserve(controls, *, keep_offset=False):
    for role,obj in controls.items():
        if role.startswith('hand') and surface.ORIGIN in obj:
            ad = obj.animation_data
            obj[ORIGINAL] = ad.action
            ad.action = ad.action.copy()
            for curve in action_curves(ad.action,ad.action_slot,require_slot=True):
                if curve.data_path=='location':
                    curve.mute = True
        elif _changed(role) and not (keep_offset and role=='offset'):
            obj[ORIGINAL] = obj.animation_data.action
            obj.animation_data.action = None


def _restore(controls,keep):
    for obj in controls.values():
        if ORIGINAL_TIP in obj:
            if not keep:
                if obj.type=='MESH':
                    obj.scale.z = obj[ORIGINAL_TIP]
                else:
                    obj['octap_prop_tip'] = obj['grip_to_hub_m'] = obj[ORIGINAL_TIP]
            del obj[ORIGINAL_TIP]
        if ORIGINAL in obj:
            if keep:
                obj[HISTORY] = obj[ORIGINAL]
            else:
                candidate = obj.animation_data.action
                obj.animation_data.action = obj[ORIGINAL]
                if candidate and not candidate.users:
                    bpy.data.actions.remove(candidate)
            del obj[ORIGINAL]


def _erase(scene,objects,collections):
    # Only members created in this transaction. Keep external users and the actor Action.
    for rig in list(scene.objects):
        if rig.type!='ARMATURE' or 'octap_previs_actor' not in rig:
            continue
        if rig.parent in objects:
            rig.parent = None
        if rig.get('octap_generated_custom_cast'):
            for bone in rig.pose.bones:
                for con in list(bone.constraints):
                    if con.type not in {'COPY_ROTATION','LIMIT_ROTATION'} or not con.name.startswith('握持 · '):continue
                    data=rig.animation_data
                    curve=data.drivers.find(con.path_from_id('influence')) if data else None
                    if curve and any(v.targets[0].id in objects for v in curve.driver.variables):
                        con.driver_remove('influence')
                        bone.constraints.remove(con)
        for side in ('left','right'):
            upper = rig.pose.bones.get(side+'_upper_arm')
            for slide in list(upper.constraints) if upper else ():
                if _socket_owner(rig,slide) in objects:
                    slide.driver_remove('influence')
                    upper.constraints.remove(slide)
            bone = rig.pose.bones.get(side+'_forearm')
            for con in list(bone.constraints) if bone else ():
                if con.type=='IK' and con.target in objects:
                    con.driver_remove('influence')
                    bone.constraints.remove(con)
    shapes = {obj.data for obj in objects if obj.type=='MESH'}
    keys = {s.shape_keys for s in shapes if s.shape_keys}
    orphan = {obj.animation_data.action for obj in objects|keys if obj.animation_data and obj.animation_data.action}
    materials = {m for shape in shapes for m in shape.materials if m}
    for obj in objects:
        bpy.data.objects.remove(obj,do_unlink=True)
    for group in collections:
        if not group.objects:
            bpy.data.collections.remove(group)
    for items,pool in ((shapes,bpy.data.meshes),(orphan,bpy.data.actions),(materials,bpy.data.materials)):
        for item in items:
            if not item.users:
                pool.remove(item)


def _commit(scene,entries):
    catalog = json.loads(scene.get(CATALOG,'{}'))
    for entry in entries:
        controls = _controls(scene,entry['key'])
        root = controls['root']
        root[SUMMARY] = json.dumps(entry['summary'],ensure_ascii=False)
        root[DIGEST] = entry['digest']
        catalog[entry['key']] = entry['summary']['object']
    if entries:
        scene[CATALOG] = json.dumps(catalog,ensure_ascii=False)


def _joint_samples(scene,data,shot,improve):
    """Compute relative depth once before modifying either carrier or entering a preview."""
    from . import previs_canopy_pair as pair
    records = list(_groups(dict(shots=[shot])))
    candidates = [(key,rows) for _,key,rows in records if len(rows)==1 and rows[0]['kind']=='umbrella']
    sampled = {}
    if 2 <= len(candidates) <= 6:
        for key,rows in candidates:
            try:
                _validate(shot,rows)
                rig = _carrier(scene,shot,rows[0])
                _safe(scene,key,_controls(scene,key),[rig],rows,improve)
                sampled[key] = _sample(scene,data,shot,rows[0],rig,_camera(scene,shot),improve,True)
            except (ValueError,TypeError,KeyError,IndexError,RuntimeError,ArithmeticError):
                continue
        pair.balance(list(sampled.values()),data['fps'])
    return sampled


def _smooth_elbows(scene,rig,row,controls,rate,*,measured=False):
    """Cancel short IK swivel spikes without replacing or resampling the FK action."""
    if rig.get('octap_generated_custom_cast') or (not measured and len(row['hands'])!=2):
        return
    frames = range(row['first'],row['last']+1)
    if len(frames)<.8*rate:
        return
    for side in row['hands']:
        pole = controls['pole0'+side]
        chain = []
        for frame in frames:
            scene.frame_set(frame)
            arm = rig.pose.bones[side+'_upper_arm']
            fore = rig.pose.bones[side+'_forearm']
            chain.append([(rig.matrix_world @ p)[:] for p in (arm.head,fore.head,fore.tail)]+
                         [pole.matrix_world.translation[:]])
        shoulder,elbow,hand,goal = np.asarray(chain).transpose(1,0,2)
        axis = fit.unit(hand-shoulder)
        def across(x):
            delta = x-shoulder
            return delta-axis*(axis*delta).sum(1,keepdims=True)
        ref = across(goal)
        actual = across(elbow)
        if not measured and min(np.linalg.norm(actual,axis=1))<.02:
            continue
        swivel = np.unwrap(np.arctan2((np.cross(ref,actual)*axis).sum(1),(ref*actual).sum(1)))
        if measured:
            # The pole already follows the shoulder. Remove the Blender IK
            # twist inherited from the FK arm, even when it lasts several keys.
            turn = -np.clip(swivel,-1.,1.)[:,None]
        else:
            if abs(np.diff(swivel)).max()<.10*30./rate:
                continue
            turn = np.clip(fit.smooth(swivel,.115*rate)-swivel,-.28,.28)[:,None]
        stable = goal+np.cross(axis,ref)*np.sin(turn)+ref*(np.cos(turn)-1.)
        for c in action_curves(pole.animation_data.action,pole.animation_data.action_slot):
            if c.data_path=='location':
                c.keyframe_points.clear()
        _keys(pole,row['first'],stable,.0035)


def _assemble(scene, data, shot, key, rows, improve, token, sampled=None):
    _validate(shot,rows)
    controls = _controls(scene,key)
    rigs = [_carrier(scene,shot,r) for r in rows]
    _safe(scene,key,controls,rigs,rows,improve)
    camera = _camera(scene,shot)
    parts = [sampled] if sampled else [_sample(scene,data,shot,r,rig,camera,improve,len(rows)==1)
             for r,rig in zip(rows,rigs)]
    existing = set(scene.objects)
    groups = set(bpy.data.collections)
    try:
        if controls:
            _preserve(controls,keep_offset=bool(camera.get('octap_walk_rate')))
        _,summary = _write(scene,shot,key,parts,controls,improve,token)
        written = _controls(scene,key)
        if len(rows)==1 and rows[0]['kind']=='umbrella':
            measured = pattern.active(shot,rows[0])
            if measured or rows[0].get('posture'):
                _smooth_elbows(scene,rigs[0],rows[0],written,data['fps'],measured=measured)
        if not controls and not improve:
            for index,(rig,row) in enumerate(zip(rigs,rows)):
                if (rig.get('octap_block_preset') != 'REFERENCE' or rig.get('octap_custom_character')
                        or rig.get('octap_publish_stock_rigify') or not rig.get('octap_stable_shoulders')):
                    continue
                for side in row['hands']:
                    _fit_socket(scene,rig,side,row['first'],row['last'],written['hand'+str(index)+side])
                if (len(row['hands']) == 1 and row['first'] == shot['first']+1 and row['last'] == shot['end']
                        and sum(p.get('actor') == row['actor'] for p in shot.get('held_props', ())) == 1):
                    hand = row['hands'][0]
                    other = 'left' if hand == 'right' else 'right'
                    _fit_socket(scene,rig,other,row['first'],row['last'],written['hand'+str(index)+hand],free=True)
        if rows[0]['kind']=='shaft' or (controls and any(surface.ORIGIN in obj for obj in controls.values())):
            if not surface.fit(scene,rigs[0],_skins(rigs[0])[0],rows[0],written):
                raise ValueError('未找到稳定的表面握点，保留原动作')
        if not controls and not improve and len(rows)==1 and scene.get('octap_previs_transaction'):
            from . import previs_canopy_elbow
            correction = previs_canopy_elbow.attempt(scene,data,shot,rows[0],rigs[0],camera,written)
            if correction:
                summary['canopy_elbow'] = correction
                summary['keys'] = correction['keys']
                from . import previs_crop_arm
                free = previs_crop_arm.attempt(scene,data,shot,rows[0],rigs[0],camera,written)
                if free:
                    summary['free_arm'] = free
        signature = _signature(written,rigs)
        return dict(key=key,new=not controls,summary=summary,digest=signature)
    except Exception:
        _restore(controls,False)
        _erase(scene,set(scene.objects)-existing,set(bpy.data.collections)-groups)
        raise


def _generate(scene,data,shot_id=None,prop_id=None,*,improve=False):
    frame,sub = scene.frame_current,scene.frame_subframe
    token = uuid.uuid4().hex
    entries,skipped = [],[]
    visited = {}
    try:
        for shot,key,rows in _groups(data,shot_id,prop_id):
            try:
                sid = str(shot['id'])
                if sid not in visited:
                    if not improve and not _controls(scene,key):
                        _align(scene,data,shot)
                    visited[sid] = _joint_samples(scene,data,shot,improve)
                entries.append(_assemble(scene,data,shot,key,rows,improve,token,visited[sid].pop(key,None)))
            except (ValueError,TypeError,KeyError,IndexError,RuntimeError,ArithmeticError) as exc:
                skipped.append(dict(shot=str(shot['id']),prop=rows[0]['id'],reason=str(exc)[:180]))
    except Exception:
        _revert(scene,entries,token)
        raise
    finally:
        scene.frame_set(frame,subframe=sub)
    return entries,skipped,token


def _revert(scene,entries,token):
    for entry in reversed(entries):
        controls = _controls(scene,entry['key'])
        if entry['new']:
            groups = {c for c in bpy.data.collections if c.get('octap_prop_generation')==token
                      and any(o in controls.values() for o in c.objects)}
            _erase(scene,set(controls.values()),groups)
        else:
            _restore(controls,False)


def install(scene,data,retake=None):
    """Attach only to new generated actors in the selected shot(s)."""
    if data.get('held_prop_mode','AUTO')!='AUTO':
        return dict(installed=[],skipped=[])
    if retake is not None and CATALOG in scene:
        catalog = json.loads(scene[CATALOG])
        scene[CATALOG] = json.dumps({k:v for k,v in catalog.items() if json.loads(k)[0]!=str(retake)})
    entries,skipped,_ = _generate(scene,data,retake)
    for entry in entries:
        root = _controls(scene,entry['key'])['root']
        if root.get('octap_prop_kind') in ('round','cup','bottle','phone','fan'):
            for shot,key,rows in _groups(data,*json.loads(entry['key'])):
                for row in rows:
                    rig = _carrier(scene,shot,row)
                    if rig:
                        mesh.cuff(rig,row['hands'])
        if root.get('octap_prop_kind')=='umbrella':
            for shot,key,rows in _groups(data,*json.loads(entry['key'])):
                if len(rows)==1 and rows[0]['first']==shot['first']+1 and rows[0]['last']==shot['end']:
                    rig = _carrier(scene,shot,rows[0])
                    mesh.cuff(rig,rows[0]['hands'])
                    if entry.get('new') and rig and len(rows[0]['hands'])==2:
                        from . import previs_canopy_turn
                        controls = _controls(scene,key)
                        if previs_canopy_turn.refine(scene,data,shot,rows[0],rig,_camera(scene,shot),controls):
                            entry['digest'] = _signature(controls,[rig])
    if len(entries)>=2 and scene.get('octap_previs_transaction'):
        from . import previs_pair_walk
        before = scene.frame_current,scene.frame_subframe
        try:
            for shot in data['shots']:
                if retake is None or str(retake)==str(shot['id']):
                    previs_pair_walk.install(scene,data,shot,entries)
                    from . import previs_canopy_clearance
                    previs_canopy_clearance.install(scene,data,shot,entries)
        finally:
            scene.frame_set(before[0],subframe=before[1])
    _commit(scene,entries)
    return dict(installed=[e['summary'] for e in entries],skipped=skipped)


def preview(scene,data,shot_id=None,prop_id=None,*,add_hand_details=False):
    """Fit a second pass to current camera, with finer hand and tip reprojection tolerances."""
    if scene.get(PENDING):
        raise ValueError('请先采用或取消当前道具预览')
    if data.get('held_prop_mode','AUTO')!='AUTO':
        return dict(status='unchanged',reason='held_prop_mode')
    if not isinstance(add_hand_details,bool):
        raise ValueError('附加手部细节须使用布尔值')
    if add_hand_details:
        from . import previs_hand_details
        return previs_hand_details.preview(scene,data,shot_id,prop_id)
    entries,skipped,token = _generate(scene,data,shot_id,prop_id,improve=True)
    if not entries:
        return dict(status='unchanged',skipped=skipped)
    scene[PENDING] = json.dumps(dict(id=token,entries=entries),ensure_ascii=False)
    return dict(status='preview',kind='held_props',preview_id=token,skipped=skipped,
                changes=[e['summary'] for e in entries])


def finish(scene,keep,preview_id):
    value = json.loads(scene.get(PENDING,'{}'))
    if not preview_id or preview_id!=value.get('id'):
        raise ValueError('道具预览编号无效')
    if 'hand_details' in value:
        from . import previs_hand_details
        return previs_hand_details.finish(scene,keep,value)
    entries = value['entries']
    if keep:
        if any('root' not in _controls(scene,e['key']) for e in entries):
            raise ValueError('预览中的道具已移除，请核对并取消预览')
        for entry in entries:
            _restore(_controls(scene,entry['key']),True)
        _commit(scene,entries)
    else:
        _revert(scene,entries,preview_id)
    del scene[PENDING]
    scene.frame_set(scene.frame_current,subframe=scene.frame_subframe)
    return dict(status='applied' if keep else 'discarded',kind='held_props',count=len(entries))



def _residuals(scene,data,shot,controls,rows,rigs):
    root = controls['root']
    measured = []
    for i,(row,rig) in enumerate(zip(rows,rigs)):
        frames = np.unique(np.linspace(row['first'],row['last'],min(13,row['last']-row['first']+1)).astype(int))
        obs = fit.observe(row['keys'],frames)
        for f,values in zip(frames,obs):
            scene.frame_set(int(f))
            if rig.hide_render or not scene.camera:
                continue
            camera = scene.camera
            cam = camera.data
            width = data['width']
            lens = np.array([_film(cam,width,data['height'])])
            matrix = camera.matrix_world.inverted() @ root.matrix_world
            if row['kind']=='towel':
                start = controls['hand'+str(i)+row['hands'][0]].location.copy()
                tip = Vector((0,0,-root['octap_prop_tip']-start.z))
            else:
                start = Vector((0,0,0))
                tip = Vector((0,0,root['octap_prop_tip']))
            projected = fit.project(np.array([matrix@start,matrix@tip]),lens)
            grip,hub = np.linalg.norm(projected-values[:4].reshape(2,2),axis=1)
            errors = []
            for side in row['hands']:
                target = controls['hand'+str(i)+side]
                wrist = rig.matrix_world @ rig.pose.bones[side+'_forearm'].tail
                errors.append((target.matrix_world.translation-wrist).length*1000.)
            measured.append((int(f),float(grip),float(hub),max(errors)))
    if not measured:
        return dict(status='no_visible_samples')
    values = np.array(measured)
    return dict(frames=[m[0] for m in measured],grip_median_px=round(float(np.median(values[:,1])),2),
                tip_median_px=round(float(np.median(values[:,2])),2),max_wrist_mm=round(float(values[:,3].max()),3),
                worst_wrist_frame=measured[int(values[:,3].argmax())][0],reference='detector_observations')


def review(scene,data,shot_id=None):
    """Re-evaluate sampled actual wrist and object projections without modifying animation."""
    frame,sub = scene.frame_current,scene.frame_subframe
    items = []
    try:
        for shot,key,rows in _groups(data,shot_id):
            controls = _controls(scene,key)
            root = controls.get('root')
            item = dict(shot=str(shot['id']),id=str(rows[0]['id']),kind=rows[0]['kind'],
                        state='missing' if not root else 'installed',object=root.name if root else None,
                        contacts=[{k:r.get(k) for k in ('actor','hands','first','last','confidence','instance')}
                                  for r in rows])
            if root:
                try:
                    _validate(shot,rows)
                    rigs = [_carrier(scene,shot,row) for row in rows]
                    item['locked'] = any(_locked(o) for o in controls.values())
                    item['edited'] = not _matches(root,controls,rigs)
                    item['generation'] = json.loads(root.get(SUMMARY,'{}'))
                    item['metrics'] = _residuals(scene,data,shot,controls,rows,rigs)
                except (KeyError,ValueError,TypeError,RuntimeError,IndexError) as exc:
                    item.update(state='check_binding',reason=str(exc)[:180])
            items.append(item)
    finally:
        if scene.frame_current!=frame or scene.frame_subframe!=sub:
            scene.frame_set(frame,subframe=sub)
    tracks=[]
    for shot in data.get('shots',()):
        sid=str(shot['id'])
        if shot_id is not None and str(shot_id)!=sid:
            continue
        records=(shot.get('stage_roles') or {}).get('ball_trace',{}).get('detections',())
        if records:
            objects=[o.name for o in scene.objects if o.get('octap_stage_part')=='ball'
                     and str(o.get('octap_previs_shot_id'))==sid]
            tracks.append(dict(kind='ball',shot=sid,first=records[0][0],last=records[-1][0],
                               samples=len(records),objects=objects,ownership='unresolved',
                               state='trajectory' if objects else 'observation',refine_grip=False))
    from . import previs_hand_details
    return dict(status='reviewed',mode=data.get('held_prop_mode','AUTO'),items=items,tracked_objects=tracks,
                hand_details=previs_hand_details.review(scene,shot_id),
                installed=sum(i['state']=='installed' for i in items),
                observations=data.get('prop_review',{}),preview_id=json.loads(scene.get(PENDING,'{}')).get('id'))
