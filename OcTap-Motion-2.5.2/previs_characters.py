"""Canonical FK copies for film previs. Never edit the source control rig."""
from pathlib import Path
import numpy as np
try:
    from . import base_bodies
    from .previs_geometry import PARENTS
except ImportError:
    import base_bodies
    from previs_geometry import PARENTS
NAMES=base_bodies.NAMES

PALETTE=((.05,.35,.85,1),(.88,.13,.06,1),(.05,.65,.28,1),(.55,.16,.85,1),(.95,.6,.05,1),
         (.86,.21,.49,1),(.04,.66,.71,1),(.62,.39,.16,1),(.52,.73,.10,1),(.36,.40,.62,1))
_bot_cache={}


def simplified_block(rig):
    return (rig.get('octap_previs_character_family') == 'BLOCK'
            and rig.get('octap_block_preset') in {'CLASSIC', 'REFERENCE'}
            and not rig.get('octap_custom_character'))


def stable_shoulders(rig):
    return bool(rig.get('octap_stable_shoulders')) and simplified_block(rig)


def stabilize_rotations(rig, rotations):
    """Keep the rigid torso sockets fixed while retaining the distal world rotations."""
    if not stable_shoulders(rig):
        return rotations
    shoulders = [NAMES.index(name) for name in ('left_shoulder', 'right_shoulder')]
    stable = rotations.copy()
    stable[:, shoulders] = rotations[:, PARENTS[shoulders]]
    return stable


def lock_block_shoulders(rig):
    for side in ('left', 'right'):
        shoulder = rig.pose.bones[side + '_shoulder']
        shoulder.custom_shape = None
        shoulder.lock_rotation = (True, True, True)
        shoulder.lock_rotation_w = True
        shoulder.lock_rotations_4d = True
        shoulder.bone.hide = True
        shoulder.bone.hide_select = True
    rig['octap_stable_shoulders'] = True


def _ankle_joints(values):
    """Small internal joint caps keep the Bot's separate shells connected.

    Added to the derived FK mesh only. Source assets, block and base bodies
    are untouched; neither the pose nor the bone pivots are displaced.
    """
    result=dict(values);vertices=values['vertices'].tolist();faces=values['faces'].tolist();weights=values['weights'].tolist()
    for foot,shin in ((7,4),(8,5),(10,7),(11,8)):
        centre=values['joints'][foot];radius=float(np.linalg.norm(centre-values['joints'][shin]))*(.10 if foot<10 else .16)
        start=len(vertices);segments=16;rings=10
        for row in range(rings+1):
            phi=np.pi*row/rings
            for col in range(segments):
                theta=2*np.pi*col/segments
                vertices.append((centre+radius*np.array([np.sin(phi)*np.cos(theta),np.sin(phi)*np.sin(theta),np.cos(phi)])).tolist())
                weight=np.zeros(24);weight[foot]=1.;weights.append(weight.tolist())
        for row in range(rings):
            for col in range(segments):
                a=start+row*segments+col;b=start+row*segments+(col+1)%segments;c=b+segments;d=a+segments
                faces.extend([[a,c,b],[a,d,c]])
    result.update(vertices=np.array(vertices,dtype='f4'),faces=np.array(faces,dtype='i4'),weights=np.array(weights,dtype='f4'),
                  smooth=np.r_[values['smooth'],np.ones(len(faces)-len(values['faces']),bool)],
                  accents=np.r_[values['accents'],np.zeros(len(faces)-len(values['faces']),int)])
    return result

def extract(rig,meshes,kind, *, evaluated_graph=None):
    """Flatten a copy of rest meshes, folding twist/facial weights into FK."""
    if kind=='BLOCK':
        names=['DEF-spine','DEF-thigh.L','DEF-thigh.R','DEF-spine.001','DEF-shin.L','DEF-shin.R','DEF-spine.002','DEF-foot.L','DEF-foot.R','DEF-spine.003','DEF-toe.L','DEF-toe.R','DEF-spine.004','DEF-shoulder.L','DEF-shoulder.R','DEF-spine.006','DEF-upper_arm.L','DEF-upper_arm.R','DEF-forearm.L','DEF-forearm.R','DEF-hand.L','DEF-hand.R','DEF-f_middle.01.L','DEF-f_middle.01.R']
    else:
        suffix=['Hips','LeftUpLeg','RightUpLeg','Spine','LeftLeg','RightLeg','Spine1','LeftFoot','RightFoot','Spine2','LeftToeBase','RightToeBase','Neck','LeftShoulder','RightShoulder','Head','LeftArm','RightArm','LeftForeArm','RightForeArm','LeftHand','RightHand','LeftHandMiddle1','RightHandMiddle1']
        names=[next((b.name for b in rig.data.bones if b.name.split(':')[-1]==s),'') for s in suffix]
    anchors={}
    for j,name in enumerate(names):
        bone=rig.data.bones.get(name)
        if bone is None:
            if j>=22:bone=rig.data.bones[names[20+j-22]]
            else:raise ValueError('角色缺少骨骼: '+name)
        if evaluated_graph is None:
            anchors[j]=np.array(rig.matrix_world@bone.head_local)
        else:
            posed=rig.evaluated_get(evaluated_graph)
            anchors[j]=np.array(posed.matrix_world @ posed.pose.bones[bone.name].head)
    byname={name:j for j,name in enumerate(names)}
    def joint(name):
        bone=rig.data.bones.get(name)
        while bone:
            if bone.name in byname:return byname[bone.name]
            # Rigify second segments belong to the same limb, even when an
            # intermediate MCH controller interrupts the deform hierarchy.
            for key,j in byname.items():
                if key and bone.name.startswith(key+'.'):return j
            bone=bone.parent
        return 15 if any(s in name.lower() for s in ('eye','lip','brow','jaw','face')) else 0
    vertices=[];faces=[];weights=[];accents=[];smooth=[]
    for obj in meshes:
        offset=len(vertices)
        geometry=obj.evaluated_get(evaluated_graph) if evaluated_graph is not None else obj
        if len(geometry.data.vertices)!=len(obj.data.vertices):
            raise ValueError('参考姿态修改了拓扑，无法对应源权重')
        vertices.extend([tuple(geometry.matrix_world@v.co) for v in geometry.data.vertices])
        obj.data.calc_loop_triangles();faces.extend([tuple(offset+i for i in tri.vertices) for tri in obj.data.loop_triangles])
        for tri in obj.data.loop_triangles:
            poly=obj.data.polygons[tri.polygon_index]
            accents.append(int(poly.material_index==1) if kind=='BLOCK' else 0)
            smooth.append(bool(poly.use_smooth) if kind=='BLOCK' else True)
        for v in obj.data.vertices:
            w=np.zeros(24)
            for group in v.groups:w[joint(obj.vertex_groups[group.group].name)]+=group.weight
            if w.sum()<1e-8:w[0]=1
            weights.append(w/w.sum())
    v=np.asarray(vertices);rest=np.array([anchors[j] for j in range(24)])
    # Retarget in metres; use the inferred body's height to preserve framing.
    height=float(np.ptp(v[:,2]));v/=height;rest/=height
    result=dict(vertices=v.astype('f4'),faces=np.array(faces,dtype='i4'),weights=np.array(weights,dtype='f4'),joints=rest.astype('f4'),accents=np.array(accents,dtype='i1'),smooth=np.array(smooth,dtype=bool))
    if kind!='BLOCK':
        from . import previs_fingers
        result['fingers']=previs_fingers.capture(rig,meshes,height,joint,result['weights'])
    return result


def block_path(preset):
    names={'CLASSIC':'previs-block.npz','REFERENCE':'previs-reference.npz','RIGIFY':'previs-reference.npz'}
    return Path(__file__).with_name(names[preset])


def _block_torso_skin(vertices,joints,weights):
    # In both shipped meshes the single torso shell, including its chest stripe,
    # is exactly the set of vertices originally rigid-weighted to the pelvis.
    indices=np.flatnonzero(weights[:,0]>.99999)
    chain=[NAMES.index(name) for name in ('hips','spine','chest','upper_chest')]
    # A ring at a joint pivot shares its bend with the parent. Full influence
    # is reached towards the middle of each bone, before the shoulder seam.
    levels=joints[chain,2].copy()
    levels[1:]=(levels[1:]+joints[[chain[2],chain[3],NAMES.index('neck')],2])*.5
    corrected=weights.copy()
    for bone,profile in zip(chain,np.eye(len(chain))):
        corrected[indices,bone]=np.interp(vertices[indices,2],levels,profile)
    return indices,corrected


def preview_legacy_block_skin(rig):
    """Stage a mesh copy only for the exact unmodified factory binding."""
    preset=rig.get('octap_block_preset')
    if (preset not in ('REFERENCE','CLASSIC') or rig.library or rig.get('octap_custom_character')
            or rig.get('octap_previs_character_family')!='BLOCK'):
        return None
    meshes=[o for o in rig.children if o.type=='MESH' and o.find_armature()==rig]
    if len(meshes)!=1:return None
    obj=meshes[0];old=obj.data
    if old.get('octap_torso_skin') or obj.library or old.library or old.shape_keys:return None
    with np.load(block_path(preset),allow_pickle=False) as asset:
        weights=asset['weights']
        if len(old.vertices)!=len(weights) or tuple(g.name for g in obj.vertex_groups)!=NAMES:return None
        positions=np.empty(len(old.vertices)*3,dtype='f4')
        old.vertices.foreach_get('co',positions)
        from .previs_height import rig_scale
        if not np.allclose(positions.reshape(-1,3),asset['vertices']*base_bodies.starter_height()*rig_scale(rig),atol=1.e-5):
            return None
        existing=np.zeros_like(weights)
        for vertex in old.vertices:
            for group in vertex.groups:existing[vertex.index,group.group]=group.weight
        if not np.allclose(existing,weights,atol=1.e-6):return None
        indices,corrected=_block_torso_skin(asset['vertices'],asset['joints'],weights)
    mesh=old.copy()
    obj.data=mesh
    try:
        for i in indices:
            obj.vertex_groups['hips'].remove([int(i)])
            for j in np.flatnonzero(corrected[i]>1.e-7):
                obj.vertex_groups[NAMES[j]].add([int(i)],float(corrected[i,j]),'REPLACE')
        mesh['octap_torso_skin']=1
    except Exception:
        import bpy
        obj.data=old
        bpy.data.meshes.remove(mesh)
        raise
    return obj,old,mesh


def create(context,family,base_kind,identity, *, preset=None, display_color_id=None, height_scale=1.):
    import bpy
    from .compat import solid_material
    from mathutils import Vector
    from . import base_bodies,default_characters
    from . import previs_cast,previs_height
    settings=context.scene.octap_motion_shots
    source=previs_cast.choice(settings,identity,display_color_id) if preset is None else None
    if source is not None:
        created=previs_cast.make(context,source,settings.original_scene or context.scene,pose_chain=True)
        previs_cast.normalize_for_previs(created,height_scale=height_scale)
        created['armature']['octap_generated_custom_cast']=True
        if display_color_id is not None:created['armature']['octap_display_color_id']=display_color_id
        return created
    if preset is None and settings.cast_source=='SCENE' and not settings.cast_target and not any(row.target for row in settings.cast_overrides):
        raise ValueError('请先选择场景角色或资产库角色')
    height_scale=previs_height.clamp(height_scale) if family=='BLOCK' else 1.
    color_identity=display_color_id if display_color_id is not None else identity
    color=PALETTE[(int(color_identity)-1)%len(PALETTE)] if str(color_identity)!='0' else (.45,.48,.52,1)
    if family=='BLOCK' and str(display_color_id)=='0' and str(identity)!='0':
        # Overflow cast members need contrast against unpainted grey walls.
        color=(.96,.94,.87,1)
    if family=='BASE':
        created=base_bodies.create(context,base_kind)
    else:
        if family=='BLOCK':
            import hashlib,json
            preset=preset or settings.block_model
            native_ik=preset=='RIGIFY'
            if native_ik:
                # The two white characters share a surface. Run contact and
                # camera fits on its calibrated skeleton before IK publication.
                preset='REFERENCE'
            path=block_path(preset);record=json.loads(path.with_suffix('.json').read_text('utf8'))
            if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('方块人资源校验失败')
            with np.load(path,allow_pickle=False) as archive:values={k:archive[k] for k in archive.files}
            _,values['weights']=_block_torso_skin(values['vertices'],values['joints'],values['weights'])
        else:
            kind='Y_BOT' if base_kind=='BASE_1' else 'X_BOT'
            record=default_characters.resolve(kind);key=(kind,record['sha256'])
            if key not in _bot_cache:
                pools=('meshes','armatures','materials','actions','images');before={n:set(getattr(bpy.data,n)) for n in pools}
                imported=default_characters.import_record(context,record);rig=imported['armature']
                _bot_cache[key]=extract(rig,[o for o in imported['objects'] if o.type=='MESH'],kind)
                for obj in imported['objects']:bpy.data.objects.remove(obj,do_unlink=True)
                for name in pools:
                    pool=getattr(bpy.data,name)
                    for block in set(pool)-before[name]:
                        if not block.users:pool.remove(block)
            values=_ankle_joints(_bot_cache[key])
        index=0 if base_kind=='BASE_1' else 1
        # Scale the complete bind object together, in the metre coordinates
        # used by the root animation, ground and exchange skeleton.
        height=base_bodies.starter_height()*height_scale
        rest=values['joints']*height;vertices=values['vertices']*height
        rig=bpy.data.objects.new('方块人' if family=='BLOCK' else 'X/Y Bot',bpy.data.armatures.new('OcTap · 预演 FK'));context.scene.collection.objects.link(rig)
        for obj in context.selected_objects:obj.select_set(False)
        rig.select_set(True);context.view_layer.objects.active=rig;bpy.ops.object.mode_set(mode='EDIT')
        for j,name in enumerate(NAMES):
            bone=rig.data.edit_bones.new(name);bone.head=rest[j]
            child=next((i for i in range(j+1,24) if PARENTS[i]==j),None)
            bone.tail=rest[child] if child is not None else bone.head+Vector((0,0,.07*height_scale))
            if bone.length<.003*height_scale:bone.tail=bone.head+Vector((0,0,.04*height_scale))
            if j:bone.parent=rig.data.edit_bones[NAMES[PARENTS[j]]]
            bone.align_roll(Vector((0,-1,0)))
        if family=='BLOCK':
            root=rig.data.edit_bones.new('motion_root')
            root.head=(0,0,float(vertices[:,2].min()))
            root.tail=root.head+Vector((0,height*.45,0))
            root.use_deform=False
            rig.data.edit_bones['hips'].parent=root
        for finger in values.get('fingers',[]):
            bone=rig.data.edit_bones.new(finger['name'])
            bone.head=Vector(finger['head'])*height
            bone.tail=Vector(finger['tail'])*height
            bone.align_roll(Vector((0,-1,0)))
        for finger in values.get('fingers',[]):
            rig.data.edit_bones[finger['name']].parent=rig.data.edit_bones.get(finger['parent'])
        bpy.ops.object.mode_set(mode='OBJECT')
        data=bpy.data.meshes.new('OcTap · FK 身体');data.from_pydata(vertices.tolist(),[],values['faces'].tolist());data.update()
        mesh=bpy.data.objects.new(data.name,data);context.scene.collection.objects.link(mesh);mesh.parent=rig
        for j,name in enumerate(NAMES):
            group=mesh.vertex_groups.new(name=name)
            for i in np.flatnonzero(values['weights'][:,j]>1e-7):group.add([int(i)],float(values['weights'][i,j]),'REPLACE')
        for finger in values.get('fingers',[]):
            group=mesh.vertex_groups.new(name=finger['name'])
            for i,w in zip(finger['indices'],finger['weights']):group.add([i],w,'REPLACE')
        modifier=mesh.modifiers.new('FK','ARMATURE');modifier.object=rig
        for i,poly in enumerate(data.polygons):poly.use_smooth=bool(values.get('smooth',np.ones(len(data.polygons)))[i]);poly.material_index=int(values.get('accents',np.zeros(len(data.polygons)))[i])
        created=dict(armature=rig,objects=[rig,mesh],actions=[])
        rig['octap_previs_character_family']=family
        if family=='BLOCK':
            from . import previs_widgets
            rig['octap_block_preset']=preset
            rig[previs_height.HEIGHT_SCALE]=height_scale
            if native_ik:
                rig['octap_publish_stock_rigify']=True
            if simplified_block(rig):
                lock_block_shoulders(rig)
            mesh.data['octap_torso_skin']=1
            previs_widgets.attach(rig)
        selected=values['weights'][:,15]>.5
        rig['octap_previs_head_center']=(np.mean(vertices[selected],axis=0) if selected.any() else rest[15]).tolist()
        rig['octap_previs_head_width']=float(np.ptp(vertices[selected,0])) if selected.any() else .2
    if family in {'BASE','BOTS'}:
        from .previs_widgets import attach
        attach(created['armature'])
    if display_color_id is not None:created['armature']['octap_display_color_id']=display_color_id
    for obj in created['objects']:
        if obj.type!='MESH':continue
        material = solid_material('人物 '+str(color_identity), color)
        obj.data.materials.clear()
        obj.data.materials.append(material)
        obj.color=color
        if family=='BLOCK':
            accent = solid_material('方块人 · 原模型浅色细节', (.8,.8,.8,1))
            obj.data.materials.append(accent)
            for i,poly in enumerate(obj.data.polygons):poly.material_index=int(values['accents'][i])
    return created


def adapt_motion(rig,base_kind,rotations):
    import json
    from . import base_bodies,previs_block_motion
    family = rig.get('octap_previs_character_family')
    if family == 'CUSTOM':
        bones = [rig.data.bones[name] for name in base_bodies.NAMES]
        rest = np.array([bone.head_local[:] for bone in bones])
        source_rest = base_bodies.data()['joints'][0 if base_kind == 'BASE_1' else 1]
        torso_name = rig.get('octap_cast_rigid_torso')
        if torso_name:
            # Use the actual copied geometry, including the character's scale.
            rigid_points = {torso_name: [], 'head': []}
            for mesh in rig.children:
                if mesh.type != 'MESH':
                    continue
                groups = {g.index:g.name for g in mesh.vertex_groups if g.name in rigid_points}
                for vertex in mesh.data.vertices:
                    for link in vertex.groups:
                        if link.group in groups and link.weight > .9:
                            point = mesh.matrix_local @ vertex.co
                            rigid_points[groups[link.group]].append(tuple(point))
            torso, head = (rigid_points[key] for key in (torso_name, 'head'))
            if torso and head:
                result, report = previs_block_motion.retarget_rigid(rotations, rest, np.array(torso),
                                                                    np.array(head), source_rest)
                rig['octap_block_motion_report'] = json.dumps(report)
                return result
        return previs_block_motion.match_rest_directions(rotations, rest, source_rest,
                                                         available=[b.use_deform for b in bones])
    if family != 'BLOCK':
        return rotations
    with np.load(block_path(rig.get('octap_block_preset','CLASSIC')),allow_pickle=False) as archive:values={k:archive[k] for k in archive.files}
    from .previs_height import rig_scale
    factor=rig_scale(rig)
    index=0 if base_kind=='BASE_1' else 1;source=base_bodies.data();height=base_bodies.starter_height()*factor
    result,report=previs_block_motion.retarget(rotations,values['joints']*height,values['vertices']*height,values['weights'],source['joints'][index]*factor)
    rig['octap_block_motion_report']=json.dumps(report)
    return result


def fit_leg_lengths(rotations,source_rest,target_rest):
    """Retarget ankle positions to a differently proportioned FK skeleton.

    A two-bone solve preserves each target bone's length and original bend
    plane. It does not force airborne feet to the floor or move the pelvis.
    """
    def positions(R,rest):
        p=np.zeros((len(R),24,3))
        for j in range(1,24):p[:,j]=p[:,PARENTS[j]]+np.einsum('tij,j->ti',R[:,PARENTS[j]],rest[j]-rest[PARENTS[j]])
        return p
    def align(a,b):
        a=a/max(np.linalg.norm(a),1e-8);b=b/max(np.linalg.norm(b),1e-8)
        v=np.cross(a,b);c=float(np.clip(a@b,-1,1));s=np.linalg.norm(v)
        if s<1e-8:return np.eye(3)
        skew=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
        return np.eye(3)+skew+skew@skew*((1-c)/(s*s))
    source=positions(rotations,source_rest);current=positions(rotations,target_rest);result=rotations.copy();solved=0
    before=[];after=[]
    for hip,knee,ankle in ((1,4,7),(2,5,8)):
        l1=np.linalg.norm(target_rest[knee]-target_rest[hip]);l2=np.linalg.norm(target_rest[ankle]-target_rest[knee])
        for f in range(len(rotations)):
            h=current[f,hip];goal=source[f,ankle];axis=goal-h;distance=np.linalg.norm(axis)
            error=np.linalg.norm(current[f,ankle]-goal);before.append(float(error))
            if error<.003 or error>.25 or distance<.05:continue
            axis/=distance;distance=np.clip(distance,abs(l1-l2)+.001,l1+l2-.001)
            bend=current[f,knee]-h;bend-=axis*(bend@axis)
            if np.linalg.norm(bend)<.005:
                bend=rotations[f,hip]@np.array([0.,0.,1.]);bend-=axis*(bend@axis)
            if np.linalg.norm(bend)<1e-7:continue
            bend/=np.linalg.norm(bend);along=(l1*l1-l2*l2+distance*distance)/(2*distance)
            k=h+axis*along+bend*np.sqrt(max(0,l1*l1-along*along));a=h+axis*distance
            H=align(current[f,knee]-h,k-h);S=align(current[f,ankle]-current[f,knee],a-k)
            # A proportion correction must not replace a distinct gesture.
            if min(np.trace(H),np.trace(S))<1+2*np.cos(np.radians(32)):continue
            result[f,hip]=H@rotations[f,hip];result[f,knee]=S@rotations[f,knee];solved+=1
    final=positions(result,target_rest)
    for j in (7,8):after.extend(np.linalg.norm(final[:,j]-source[:,j],axis=1).tolist())
    return result,dict(samples=solved,ankle_error_before=float(np.mean(before)),ankle_error_after=float(np.mean(after)),pelvis_modified=False)


def adapt_bot_feet(rig,base_kind,rotations):
    if rig.get('octap_previs_character_family')!='BOTS':return rotations
    from . import base_bodies
    import json
    M=base_bodies.MODEL_TO_BODY;kind=0 if base_kind=='BASE_1' else 1
    source=base_bodies.data()['joints'][kind]@M
    target=np.array([rig.data.bones[name].head_local[:] for name in NAMES])@M
    result,report=fit_leg_lengths(rotations,source,target)
    rig['octap_standard_foot_fit']=json.dumps(report)
    return result


def align_block_feet(rig,base_kind,source_rotations,target_rotations,roots,*,trusted=None):
    """Keep the block's rigid leg ends at the source feet's estimated height."""
    if rig.get('octap_generated_custom_cast'):
        from . import previs_cast
        return previs_cast.align_custom_feet(rig,base_kind,source_rotations,target_rotations,roots,trusted=trusted)
    if rig.get('octap_previs_character_family')!='BLOCK':return roots
    from .previs_height import rig_scale
    factor=rig_scale(rig)
    M=base_bodies.MODEL_TO_BODY;source=base_bodies.data();index=0 if base_kind=='BASE_1' else 1;height=base_bodies.starter_height()*factor
    with np.load(block_path(rig.get('octap_block_preset','CLASSIC')),allow_pickle=False) as archive:target={k:archive[k] for k in archive.files}
    def floor(rotations,joints,vertices,weights,selected):
        rest=joints@M;verts=vertices[selected]@M;weights=weights[selected];positions=np.zeros((len(rotations),24,3))
        for j in range(1,24):positions[:,j]=positions[:,PARENTS[j]]+np.einsum('tij,j->ti',rotations[:,PARENTS[j]],rest[j]-rest[PARENTS[j]])
        z=np.zeros((len(rotations),len(verts)))
        for j in np.flatnonzero(weights.sum(0)>1e-7):
            z+=(positions[:,j,2,None]+np.einsum('tj,vj->tv',rotations[:,j,2],verts-rest[j]))*weights[:,j]
        return z.min(1)
    src_selected=source['weights'][:,[7,8,10,11]].sum(1)>.5;dst_selected=target['weights'][:,[4,5]].sum(1)>.9
    a=floor(source_rotations,source['joints'][index]*factor,source['vertices'][index]*factor,source['weights'],src_selected)
    b=floor(target_rotations,target['joints']*height,target['vertices']*height,target['weights'],dst_selected)
    correction=np.clip(a-b,-.25,.25)
    if trusted is not None:
        correction = np.where(trusted, correction, 0.)
    if len(correction)>4:correction=np.convolve(np.pad(correction,(2,2),mode='edge'),[1/9,2/9,3/9,2/9,1/9],mode='valid')
    if trusted is not None:
        correction[~trusted] = 0.
    result=roots.copy();result[:,2]+=correction
    rig['octap_block_sole_offset_max']=float(np.max(abs(correction)))
    return result


def framing_roots(rig,base_kind,rotations,roots,cameras,K,width,height):
    """Keep a stylized head in the source close-up without changing the raw pose."""
    if rig.get('octap_previs_character_family')!='BLOCK':return roots
    from . import base_bodies
    M=base_bodies.MODEL_TO_BODY
    values=base_bodies.data();kind=0 if base_kind=='BASE_1' else 1
    from .previs_height import rig_scale
    factor=rig_scale(rig)
    source_rest=(values['joints'][kind]@M)*factor;target_rest=np.array([rig.data.bones[n].head_local[:] for n in NAMES])@M
    selected=values['weights'][:,15]>.5
    source_center=(np.mean(values['vertices'][kind,selected],axis=0)@M)*factor
    target_center=np.array(rig['octap_previs_head_center'])@M
    ratio=np.clip(rig['octap_previs_head_width']/(np.ptp(values['vertices'][kind,selected,0])*factor),1.,3.)
    def head(rest,center):
        positions=np.zeros((len(roots),24,3))
        for j in range(1,24):positions[:,j]=positions[:,PARENTS[j]]+np.einsum('tij,j->ti',rotations[:,PARENTS[j]],rest[j]-rest[PARENTS[j]])
        return positions[:,15]+np.einsum('tij,j->ti',rotations[:,15],center-rest[15])
    source=head(source_rest,source_center);target=head(target_rest,target_center)
    E=np.linalg.inv(cameras);cv=np.diag([1.,-1.,-1.])
    root_cv=np.einsum('tij,tj->ti',E,np.c_[roots,np.ones(len(roots))])[:,:3]@cv
    head_cv=np.einsum('tij,tj->ti',E,np.c_[roots+source,np.ones(len(roots))])[:,:3]@cv
    hip_v=K[1,1]*root_cv[:,1]/np.maximum(root_cv[:,2],.1)+K[1,2]
    focus=np.clip((hip_v/height-.7)/.3,0,1)
    # Apply one consistent scale to head bearings, preserving its image centre.
    desired=head_cv*ratio;desired_blender=desired@cv
    desired_world=np.einsum('tij,tj->ti',cameras,np.c_[desired_blender,np.ones(len(roots))])[:,:3]
    delta=(desired_world-target-roots)*focus[:,None]
    if len(delta)>4:
        delta=np.stack([np.convolve(np.pad(delta[:,j],(2,2),mode='edge'),[1/9,2/9,3/9,2/9,1/9],mode='valid') for j in range(3)],1)
    return roots+delta
