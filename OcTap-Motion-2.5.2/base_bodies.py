"""Fixed starter bodies with editable bones, skin weights and pose correctives."""
from pathlib import Path
import hashlib
import json
import numpy as np

KINDS={'BASE_1':'基础 1','BASE_2':'基础 2'}
MARKER='octap_base_body'
NAMES=('hips','left_thigh','right_thigh','spine','left_shin','right_shin','chest',
       'left_foot','right_foot','upper_chest','left_toe','right_toe','neck',
       'left_shoulder','right_shoulder','head','left_upper_arm','right_upper_arm',
       'left_forearm','right_forearm','left_hand','right_hand','left_palm','right_palm')
MODEL_TO_BODY=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
_verified=None
_cached=None

def resource_record(kind):
    global _verified
    if kind not in KINDS:raise ValueError('未知基础角色')
    folder=Path(__file__).parent;manifest_path=folder/'base-bodies.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    names=('base-bodies.npz','base-pose-0.npz','base-pose-1.npz','base-pose-2.npz')
    if manifest.get('schema_version')!=1 or set(manifest.get('files',{}))!=set(names):
        raise ValueError('基础角色资源记录无效')
    signature=tuple((name,(folder/name).stat().st_size,(folder/name).stat().st_mtime_ns,manifest['files'][name]) for name in names)
    if _verified!=signature:
        for name in names:
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=manifest['files'][name]:
                raise ValueError('基础角色资源已改变，请重新安装插件')
        _verified=signature
    return dict(id=kind,title=KINDS[kind],path=str(folder/'base-bodies.npz'),sha256=manifest['files']['base-bodies.npz'],format='NATIVE_BODY')

def data():
    global _cached
    resource_record('BASE_1')
    if _cached is None or _cached[0]!=_verified:
        folder=Path(__file__).parent
        with np.load(folder/'base-bodies.npz',allow_pickle=False) as archive:values={k:archive[k] for k in archive.files}
        parts=[]
        for i in range(3):
            with np.load(folder/f'base-pose-{i}.npz',allow_pickle=False) as archive:parts.append(archive['offsets'])
        values['offsets']=np.concatenate(parts)
        assert values['vertices'].shape==(2,6890,3) and values['joints'].shape==(2,24,3)
        assert values['weights'].shape==(6890,24) and values['offsets'].shape==(207,6890,3)
        assert np.max(np.abs(values['weights'].sum(1)-1))<1e-5
        for value in values.values():value.setflags(write=False)
        _cached=(_verified,values)
    return _cached[1]

def starter_height():
    return float(np.ptp(data()['vertices'][0, :, 2]))


def _correctives(mesh,rig,vertices,offsets):
    mesh.shape_key_add(name='Basis')
    for joint in range(1,24):
        bone=rig.data.bones[NAMES[joint]]
        C=MODEL_TO_BODY.T@np.array(bone.matrix_local.to_3x3())
        u=['('+ '+'.join(f'{float(coef):.9g}*{name}' for coef,name in zip(row,'xyz'))+')' for row in C]
        norm='max(1e-12,w*w+x*x+y*y+z*z)'
        for a in range(3):
            for b in range(3):
                index=(joint-1)*9+a*3+b
                key=mesh.shape_key_add(name=f'Pose_{joint:02}_{a}{b}')
                key.data.foreach_set('co',(vertices+offsets[index]).ravel())
                key.slider_min=-2;key.slider_max=2
                driver=key.driver_add('value').driver;driver.type='SCRIPTED'
                for name,component in zip('wxyz',('ROT_W','ROT_X','ROT_Y','ROT_Z')):
                    var=driver.variables.new();var.name=name;var.type='TRANSFORMS'
                    target=var.targets[0];target.id=rig;target.bone_target=bone.name
                    target.transform_type=component;target.rotation_mode='QUATERNION';target.transform_space='LOCAL_SPACE'
                if a==b:
                    other=[j for j in range(3) if j!=a]
                    expression=f'-2*({u[other[0]]}**2+{u[other[1]]}**2)/{norm}'
                else:
                    c=3-a-b;sign='-' if (a,b) in {(0,1),(1,2),(2,0)} else '+'
                    expression=f'2*({u[a]}*{u[b]}{sign}w*{u[c]})/{norm}'
                driver.expression=expression

def create(context,kind):
    import bpy
    from .characters import _select
    if context.object and context.object.mode!='OBJECT':
        raise ValueError('请先切换到物体模式')
    pools={name:set(getattr(bpy.data,name)) for name in ('objects','meshes','armatures','materials')}
    selected=list(context.selected_objects);active=context.view_layer.objects.active
    try:
        return _create(context,kind)
    except Exception:
        if context.object and context.object.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
        for obj in set(bpy.data.objects)-pools['objects']:bpy.data.objects.remove(obj,do_unlink=True)
        for name in ('meshes','armatures','materials'):
            pool=getattr(bpy.data,name)
            for block in set(pool)-pools[name]:
                if block.users==0:pool.remove(block)
        _select(context,selected,active)
        raise


def _create(context,kind):
    import bpy
    from mathutils import Vector
    record=resource_record(kind);values=data();index=0 if kind=='BASE_1' else 1
    factor=starter_height()/float(np.ptp(values['vertices'][index,:,2]))
    vertices=values['vertices'][index]*factor;joints=values['joints'][index]*factor
    armature=bpy.data.armatures.new(record['title']);rig=bpy.data.objects.new(record['title'],armature)
    context.scene.collection.objects.link(rig);rig[MARKER]=kind;rig['octap_smpl_joint_names']=json.dumps(NAMES)
    for obj in context.selected_objects:obj.select_set(False)
    rig.select_set(True);context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode='EDIT')
    preferred={0:3,3:6,6:9,9:12,12:15}
    for j,name in enumerate(NAMES):
        bone=armature.edit_bones.new(name);bone.head=joints[j]
        children=np.flatnonzero(values['parents']==j)
        child=preferred.get(j,int(children[0]) if len(children) else None)
        if child is not None:bone.tail=joints[child]
        else:bone.tail=bone.head+Vector((.06 if j==22 else -.06 if j==23 else 0.,-.06 if j in (10,11) else 0.,.12 if j==15 else 0.))
        if bone.length<.005:bone.tail=bone.head+Vector((0,0,.05))
        if j:bone.parent=armature.edit_bones[NAMES[int(values['parents'][j])]]
        direction=(bone.tail-bone.head).normalized();roll=Vector((0,-1,0)) if abs(direction.y)<.95 else Vector((0,0,1))
        bone.align_roll(roll)
    bpy.ops.object.mode_set(mode='OBJECT')
    for bone in rig.pose.bones:bone.rotation_mode='QUATERNION'
    rig.show_in_front=True;armature.display_type='STICK'
    mesh_data=bpy.data.meshes.new(record['title']+' · 身体');mesh_data.from_pydata(vertices.tolist(),[],values['faces'].tolist());mesh_data.update()
    mesh=bpy.data.objects.new(mesh_data.name,mesh_data);context.scene.collection.objects.link(mesh);mesh.parent=rig
    for polygon in mesh_data.polygons:polygon.use_smooth=True
    for j,name in enumerate(NAMES):
        group=mesh.vertex_groups.new(name=name)
        for vertex in np.flatnonzero(values['weights'][:,j]>1e-8):group.add([int(vertex)],float(values['weights'][vertex,j]),'REPLACE')
    _correctives(mesh,rig,vertices,values['offsets']*factor if index else values['offsets'])
    modifier=mesh.modifiers.new('骨架','ARMATURE');modifier.object=rig;modifier.use_deform_preserve_volume=False
    color=((.85,.06,.04,1),(.05,.32,.8,1))[index];mesh.color=color
    material=bpy.data.materials.new(record['title']+' · 材质');material.diffuse_color=color;material.use_nodes=True
    shader=next(node for node in material.node_tree.nodes if node.type=='BSDF_PRINCIPLED')
    shader.inputs['Base Color'].default_value=color;shader.inputs['Roughness'].default_value=.55
    mesh_data.materials.append(material)
    mapping={name:name for name in NAMES[:22]}
    mapping.update(left_middle_1='left_palm',right_middle_1='right_palm')
    rig['octap_mapping']=json.dumps(mapping)
    context.view_layer.update()
    return dict(armature=rig,objects=[rig,mesh],actions=[])
