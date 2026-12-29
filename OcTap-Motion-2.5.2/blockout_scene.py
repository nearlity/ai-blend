"""Additive, reversible blockout transactions in the accepted previs scene."""
import json
import math
import uuid
from pathlib import Path
import bpy
from bpy.props import StringProperty, BoolProperty, EnumProperty, PointerProperty
from .blockout_spec import validate, mesh_parts, primitive, vector, SCHEMA
from .compat import solid_material
from .storage import data_root, atomic_json, read_json, file_hash

OWNER='octap_blockout_owner'
TRANSACTION='octap_blockout_transaction'


def _material_key(material):
    """Only coalesce equivalent simple generated surfaces, including Blender 5 nodes."""
    if material is None:return ()
    if not material.get(OWNER) or material.animation_data:return None
    node_values=()
    tree=material.node_tree
    if tree and material.use_nodes:
        if len(tree.nodes)!=2 or len(tree.links)!=1 or tree.animation_data:return None
        bsdf=next((n for n in tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
        output=next((n for n in tree.nodes if n.type=='OUTPUT_MATERIAL'),None)
        link=tree.links[0]
        if bsdf is None or output is None or link.from_node!=bsdf or link.to_node!=output or link.to_socket.name!='Surface':return None
        values=[]
        for socket in bsdf.inputs:
            if socket.is_linked:return None
            value=getattr(socket,'default_value',None)
            if value is not None:values.append((socket.identifier,tuple(value) if hasattr(value,'__len__') and not isinstance(value,str) else value))
        node_values=(tuple(values),bsdf.distribution,bsdf.subsurface_method,output.target)
    return (tuple(material.diffuse_color),float(material.metallic),float(material.roughness),node_values,
            tuple((n,getattr(material,n,None)) for n in ('use_backface_culling','surface_render_method','use_transparent_shadow','use_screen_refraction')))


def organize(scene,only_owner=None):
    """Share exact normalized primitive geometry/materials, preserving world shapes."""
    import hashlib
    import numpy as np
    from mathutils import Vector
    from .compat import action_curves
    meshes={};materials={};groups={};shared=0
    for obj in list(scene.objects):
        if obj.type!='MESH' or not obj.get(OWNER) or not obj.get('octap_blockout_id'):continue
        if only_owner is not None and obj.get(OWNER)!=only_owner:continue
        if obj.data.shape_keys or obj.modifiers or obj.constraints or obj.data.uv_layers or obj.data.color_attributes or obj.vertex_groups or obj.data.has_custom_normals:continue
        if any(e.use_seam or e.use_edge_sharp or getattr(e,'use_freestyle_mark',False) for e in obj.data.edges):continue
        if any(getattr(p,'use_freestyle_mark',False) for p in obj.data.polygons):continue
        if any(abs(v)>1e-8 for v in (*obj.delta_location,*obj.delta_rotation_euler)) or any(abs(v-1)>1e-8 for v in obj.delta_scale):continue
        owner=obj[OWNER];root=next((c for c in obj.users_collection if c.get(OWNER)==owner),None)
        if root is None:continue
        shot=str(obj.get('octap_blockout_shot',''))
        if obj.get('octap_set_asset') or obj.get('octap_scene_part_kind'):
            # Editing the mesh in one place must not change unrelated places
            # that happen to use a unit cube with the same material.
            continue
        if shot and not root.get('octap_blockout_group'):
            key=(root.name,shot)
            if key not in groups:
                group=next((c for c in root.children if c.get('octap_blockout_group')==shot),None)
                if group is None:group=bpy.data.collections.new('镜头 '+shot+' · 场景');group[OWNER]=owner;group['octap_blockout_group']=shot;root.children.link(group)
                groups[key]=group
            group=groups[key]
            if obj.name not in group.objects:group.objects.link(obj)
            root.objects.unlink(obj)
        # Public seat edits rely on its metre-scale mesh and fixed back/cushion hinge.
        if obj.get('octap_previs_stationary_seat'):
            continue
        signatures=[_material_key(m) for m in obj.data.materials]
        if None in signatures:continue
        # Keep an animated door in its shot collection. Its origin is the
        # hinge, so normalization must not recenter its mesh.
        ad=obj.animation_data
        if ad and (ad.drivers or ad.nla_tracks or (ad.action and any(c.data_path not in {'hide_render','hide_viewport'} for c in action_curves(ad.action)))):continue
        mats=[]
        for m,signature in zip(obj.data.materials,signatures):
            if m is None:mats.append(None);continue
            key=(owner,signature)
            materials.setdefault(key,m);mats.append(materials[key])
        coords=np.array([v.co[:] for v in obj.data.vertices]);lo=coords.min(0);hi=coords.max(0)
        center=(lo+hi)/2;size=np.maximum(hi-lo,1e-8);normal=(coords-center)/size
        faces=[tuple(p.vertices) for p in obj.data.polygons]
        # Exact same topology and normalized float32 vertices only.
        key=(owner,hashlib.sha256(normal.astype('f4').tobytes()+repr(faces).encode()).hexdigest(),tuple(m.name if m else '' for m in mats),tuple((p.material_index,p.use_smooth) for p in obj.data.polygons))
        old=obj.data
        if key not in meshes:
            mesh=bpy.data.meshes.new(old.name+' · 共用');mesh[OWNER]=owner;mesh.from_pydata(normal.tolist(),[],faces);mesh.update()
            for m in mats:mesh.materials.append(m)
            for a,b in zip(old.polygons,mesh.polygons):b.material_index=a.material_index;b.use_smooth=a.use_smooth
            meshes[key]=mesh
        else:shared+=1
        # Hidden shots may have unevaluated matrix_world; local transforms are authoritative.
        matrix=obj.matrix_basis.copy();obj.data=meshes[key]
        from mathutils import Matrix
        obj.matrix_basis=matrix@Matrix.Translation(Vector(center))@Matrix.Diagonal((*size,1.))
        if old.users==0:bpy.data.meshes.remove(old)
    return shared


def source(scene):
    path=scene.get('octap_previs_result') or scene.octap_motion_shots.previs_result
    return bpy.path.abspath(path,library=scene.library) if path and path.startswith('//') else path


def _erase(owner):
    from .previs_lighting import _receivers
    receivers=_receivers(bpy.context.scene,'SET')
    collections=[c for c in bpy.data.collections if c.get(OWNER)==owner]
    for col in collections:
        if col.name in bpy.context.scene.collection.children:bpy.context.scene.collection.children.unlink(col)
    # Release nested shot groups only when their parent has no external users.
    for _ in range(len(collections)):
        changed=False
        for parent in collections:
            if parent.users:continue
            for child in list(parent.children):
                if child in collections:parent.children.unlink(child);changed=True
        if not changed:break
    for obj in list(bpy.data.objects):
        if obj.get(OWNER)!=owner:continue
        if all(c in receivers or (c in collections and not c.users) for c in obj.users_collection):
            # Generated light-link collections do not own the asset. A separate
            # user collection still protects an object when a preview goes away.
            if not obj.users_scene or all(s==bpy.context.scene for s in obj.users_scene):
                bpy.data.objects.remove(obj,do_unlink=True)
    for pool in (bpy.data.collections,bpy.data.meshes,bpy.data.materials,bpy.data.lights,bpy.data.actions):
        for block in list(pool):
            if block.get(OWNER)==owner and block.users==0:pool.remove(block)


def _seat_description(row):
    if row['kind'] != 'HULL' or 'seat_model' not in row:
        return None
    keys = ('width', 'height', 'reach', 'thickness', 'recline', 'base')
    model = row['seat_model']
    if not isinstance(model, dict) or set(model) != set(keys):
        raise ValueError('座椅形状参数不完整')
    shape = dict(zip(keys, vector([model[key] for key in keys], len(keys), '座椅形状')))
    if min(shape[key] for key in keys[:4]) <= .001 or shape['base'] < 0 or abs(shape['recline']) > math.pi/3:
        raise ValueError('座椅形状超出有效范围')
    origin = vector(row.get('seat_origin'), 3, '座椅接缝')
    facing = vector(row.get('seat_facing'), 2, '座椅朝向')
    floor = vector([row.get('seat_floor_z')], 1, '座椅地面')[0]
    if math.hypot(*facing) < 1.e-6:
        raise ValueError('座椅朝向无效')
    return shape, origin, facing, floor


def preview(context, spec, replace=True, *, only_new=False):
    scene=context.scene
    if scene.get(TRANSACTION):raise ValueError('请先应用或取消当前白模')
    spec=validate(spec);owner=uuid.uuid4().hex
    from . import blockout_seat
    spec=blockout_seat.without_installed_seats(spec,scene)
    if not isinstance(replace,bool):raise ValueError('replace 必须是布尔值')
    if not replace:
        old=json.loads(scene.get('octap_blockout_spec','{}'))
        if {r['id'] for r in old.get('objects',[])}&{r['id'] for r in spec['objects']}:raise ValueError('追加白模不能复用已有编号')
    previous=[]
    if replace:
        for col in scene.collection.children:
            if col.get(OWNER):previous.append([col.name,col.hide_viewport,col.hide_render])
    transaction=dict(id=owner,previous=previous,spec=spec,replace=replace)
    scene[TRANSACTION]=json.dumps(transaction,ensure_ascii=False)
    try:
        for name,_,_ in previous:
            col=bpy.data.collections.get(name);col.hide_viewport=True;col.hide_render=True
        collection=bpy.data.collections.new('OcTap · 场景白模');collection[OWNER]=owner;scene.collection.children.link(collection)
        from mathutils import Euler
        from .previs_scene import _visibility
        from . import previs_set_objects
        skipped,placements=previs_set_objects.layout(spec['objects'])
        places={}
        for row in spec['objects']:
            if row['id'] in skipped:continue
            target=collection
            place_id=row.get('set_place')
            if place_id:
                if place_id not in places:
                    group=bpy.data.collections.new('场地 '+place_id)
                    group[OWNER]=owner
                    group['octap_scene_place']=place_id
                    collection.children.link(group)
                    places[place_id]=group
                target=places[place_id]
            pieces=[]
            if row.get('indoor_light_eye') and getattr(getattr(scene,'octap_motion',None),'render_template',None)=='TENNIS_STUDIO':
                from .previs_lighting import interior_fill
                interior_fill(row,target,OWNER,owner,_visibility)
            seat = _seat_description(row)
            material = solid_material('白模 · '+row['name'], (*row['color'],1))
            material[OWNER] = owner
            if row.get('color_keys'):
                shader = next(n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
                base_color = shader.inputs['Base Color']
                for frame,rgb in row['color_keys']:
                    material.diffuse_color=(*rgb,1)
                    material.keyframe_insert('diffuse_color',frame=frame)
                    base_color.default_value = (*rgb,1)
                    base_color.keyframe_insert('default_value',frame=frame)
                material.animation_data.action[OWNER]=owner
                material.node_tree.animation_data.action[OWNER]=owner
            part_status = {}
            for suffix,verts,faces in mesh_parts(row, part_status=part_status):
                hinge=None
                if suffix=='门扇' and 'swing' in row:
                    from mathutils import Vector
                    hinge=(1 if row['swing']['side']=='RIGHT' else -1)*row['size'][0]*row['opening'][0]/2
                    verts=[(v[0]-hinge,v[1],v[2]) for v in verts]
                mesh=bpy.data.meshes.new(row['name']+suffix);mesh[OWNER]=owner
                if seat:
                    blockout_seat.build_seat_mesh(mesh, **seat[0])
                else:
                    mesh.from_pydata(verts,[],faces);mesh.update()
                obj=bpy.data.objects.new(row['name']+suffix,mesh);obj[OWNER]=owner;obj['octap_blockout_id']=row['id'];obj['octap_blockout_kind']=row['kind'];obj['octap_blockout_shot']=row.get('shot_id','')
                target.objects.link(obj);obj.location=row['location'];obj.rotation_euler=Euler(row['rotation']);obj.data.materials.append(material)
                pieces.append(obj)
                if row.get('source')=='observed_foreground_support':
                    obj['octap_foreground_support']=True
                if place_id:obj['octap_scene_place']=place_id
                if row.get('set_asset'):obj['octap_set_asset']=row['set_asset']
                if row.get('edit_regions') and row['id'] not in placements:
                    from .observed_mesh_regions import measured
                    measured(obj,row)
                if part_status.get('resolved'):
                    from .blockout_library_fit import shade_vehicle
                    shade_vehicle(mesh,row['set_part']['id'],owner)
                    if row['set_part']['id']=='vehicle.pickup' and row.get('vehicle_livery')=='police':
                        from .previs_pickup_surface import apply
                        apply(mesh,row['size'],row['set_part']['quarter_turn'])
                    from .agent_scene_mesh import _geometry_revision
                    obj['octap_scene_part_kind'] = row['set_part']['id']
                    obj['octap_scene_part_original_size'] = row['size']
                    mesh['octap_scene_part_geometry'] = _geometry_revision(mesh)
                elif row.get('set_part'):
                    obj['octap_scene_part_fallback'] = row['set_part']['id']
                if seat:
                    from mathutils import Matrix
                    shape, origin, facing, floor = seat
                    obj.rotation_euler = Matrix(blockout_seat.basis([*facing,0.]).tolist()).to_euler()
                    obj.location = origin
                    for _ in range(3):
                        mesh.materials.append(material)
                    obj['octap_previs_stationary_seat'] = True
                    obj['octap_previs_seat_id'] = row['id']
                    obj['octap_previs_shot_id'] = str(row.get('shot_id',''))
                    obj['octap_previs_seat_floor_z'] = floor
                    if row.get('seat_occupant'):
                        obj['octap_previs_seat_actor'] = str(row['seat_occupant'])
                    for key, value in shape.items():
                        obj['octap_seat_' + key] = value
                if hinge is not None:
                    import math
                    from mathutils import Matrix
                    from .compat import action_curves
                    base=Euler(row['rotation']).to_matrix()
                    obj.location+=base@Vector((hinge,0,0))
                    for frame,degrees in row['swing']['keys']:
                        angle=math.radians(degrees)*(-1 if hinge>0 else 1)
                        if row['swing'].get('toward'):
                            angle=-angle
                        obj.rotation_euler=(base@Matrix.Rotation(angle,3,'Z')).to_euler('XYZ',obj.rotation_euler)
                        obj.keyframe_insert('rotation_euler',frame=frame)
                    for curve in action_curves(obj.animation_data.action):
                        for key in curve.keyframe_points:key.interpolation='LINEAR'
                    obj.animation_data.action[OWNER]=owner
                if row.get('vehicle_door_angles') or row.get('vehicle_headings'):
                    from .compat import action_curves
                    keys=row.get('vehicle_headings') or row['vehicle_door_angles']
                    for frame,angle in keys:
                        obj.rotation_euler.z=angle
                        obj.keyframe_insert('rotation_euler',index=2,frame=frame,
                                            group='车辆转向' if 'vehicle_headings' in row else '车门开合')
                    for curve in action_curves(obj.animation_data.action):
                        for point in curve.keyframe_points:point.interpolation='LINEAR'
                    obj.animation_data.action[OWNER]=owner
                if row.get('vehicle_locations'):
                    from .compat import action_curves
                    for frame,pos in row['vehicle_locations']:
                        obj.location=pos
                        obj.keyframe_insert('location',frame=frame,group='车辆配准')
                    for curve in action_curves(obj.animation_data.action):
                        for point in curve.keyframe_points:point.interpolation='LINEAR'
                    obj.animation_data.action[OWNER]=owner
                if row['kind']=='MIRROR' and suffix=='镜面':
                    surface = solid_material('镜面占位',(.40,.54,.60,1),metallic=.95,roughness=.08)
                    surface[OWNER] = owner
                    obj.data.materials.clear();obj.data.materials.append(surface)
                if row.get('frames') and row['id'] not in placements:
                    _visibility([obj],*row['frames'])
                    if obj.animation_data and obj.animation_data.action:obj.animation_data.action[OWNER]=owner
            if row['id'] in placements:
                key,views=placements[row['id']]
                previs_set_objects.place(target,pieces,key,views,owner)
                for obj in pieces:del obj['octap_blockout_shot']
        # Appending a proxy must preserve the existing meshes, including their shading.
        organize(scene,only_owner=owner if only_new or not replace else None)
        from .previs_lighting import include_set
        reports=spec.get('reports',json.loads(scene.get('octap_blockout_spec','{}')).get('reports',[]))
        include_set(scene,(obj for obj in scene.objects if obj.get(OWNER)==owner and obj.type=='MESH'),reports)
        scene.frame_set(scene.frame_current)
        scene.octap_motion_blockout.message='白模已就绪'
        return dict(preview_id=owner,objects=len(spec['objects']))
    except Exception:
        finish(context,False);raise


def finish(context, keep=False, preview_id=None):
    scene=context.scene;raw=scene.get(TRANSACTION)
    if not raw:raise ValueError('没有白模预览')
    saved=json.loads(raw)
    if preview_id and saved['id']!=preview_id:raise ValueError('预览已变化，请重新读取场景')
    if keep:
        # Preserve older applied objects as hidden collections, including manual edits.
        if not saved.get('replace',True):
            old=json.loads(scene.get('octap_blockout_spec','{}'))
            saved['spec']={**old,**saved['spec'],'objects':old.get('objects',[])+saved['spec']['objects']}
            validate(saved['spec'])
        scene['octap_blockout_spec']=json.dumps(saved['spec'],ensure_ascii=False)
    else:
        _erase(saved['id'])
        for name,viewport,render in saved['previous']:
            col=bpy.data.collections.get(name)
            if col:col.hide_viewport=viewport;col.hide_render=render
    del scene[TRANSACTION]
    scene.octap_motion_blockout.message='白模已应用' if keep else '白模已取消'
    for area in context.screen.areas if context.screen else []:area.tag_redraw()
    return dict(applied=keep)


def submit(context, mode=None):
    from . import jobs,runtime,operators
    scene=context.scene;value=scene.octap_motion_blockout;path=source(scene)
    if scene.get(TRANSACTION):raise ValueError('请先应用或取消当前白模')
    if not path or not Path(path).is_file():raise ValueError('请先生成并预览镜头与人物')
    if not scene.get('octap_previs_result'):raise ValueError('请先打开相机与人物预览')
    operators._require_task_slot(context)
    mode=mode or value.mode
    if mode not in {'AUTO','DOOR','MIRROR','SLOPE','BOX'}:raise ValueError('白模模式无效')
    folder=jobs.new_job('video',dict(previs=path,previs_sha256=file_hash(path),blockout_mode=mode))
    def done(result,folder):
        if result.get('ok') and any(s==scene for s in bpy.data.scenes):
            value.result=str(Path(folder)/'blockout.json');value.message='白模已生成'
            if bpy.context.scene==scene and not scene.get(TRANSACTION):preview(bpy.context,read_json(value.result))
    command=[str(runtime.runtime_python()),'-X','utf8','-E','-s','-B',str(Path(__file__).with_name('blockout_worker.py')),'--job',str(folder/'job.json')]
    operators._launch(context,folder,command,done)
    value.job_id=folder.name
    return dict(job_id=folder.name)


def restore(scene):
    value=scene.octap_motion_blockout
    if value.job_id and Path(value.job_id).name==value.job_id and '/' not in value.job_id and '\\' not in value.job_id:
        folder=data_root()/'jobs'/value.job_id;job=read_json(folder/'job.json',{});result=read_json(folder/'result.json',{})
        if result.get('ok') and job.get('previs')==source(scene) and (folder/'blockout.json').is_file():value.result=str(folder/'blockout.json')


class OM_Blockout(bpy.types.PropertyGroup):
    expanded:BoolProperty(name='场景白模',default=True)
    mode:EnumProperty(name='形状',items=[('AUTO','自动简化',''),('DOOR','门框',''),('MIRROR','镜面',''),('SLOPE','山坡 / 室外',''),('BOX','大块体','')],default='AUTO')
    advanced:BoolProperty(name='高级编辑',default=False)
    result:StringProperty(options={'HIDDEN'})
    job_id:StringProperty(options={'HIDDEN'})
    message:StringProperty(options={'HIDDEN'})


class OM_OT_Blockout(bpy.types.Operator):
    bl_idname='octap_motion.blockout';bl_label='场景白模';bl_description='生成可编辑占位几何，保留动画与相机'
    action:StringProperty(default='GENERATE')
    def execute(self,context):
        from .compat import scene_undo
        try:
            if self.action=='GENERATE':submit(context)
            elif self.action=='PREVIEW':preview(context,read_json(context.scene.octap_motion_blockout.result))
            elif self.action in {'APPLY','CANCEL'}:finish(context,self.action=='APPLY')
            elif self.action=='ORGANIZE':organize(context.scene)
            elif self.action in {'CAR','DOOR','WEDGE','BOX'}:
                from . import licensing
                licensing.require_authorized()
                scene=context.scene
                row=primitive(self.action,{'CAR':'汽车占位','DOOR':'门框占位','WEDGE':'山坡占位','BOX':'块体占位'}[self.action],location=list(scene.cursor.location),size=[1.8,4.,1.5] if self.action=='CAR' else [3.,.3,3.] if self.action=='DOOR' else [3.,3.,2.])
                spec=dict(schema=SCHEMA,objects=[row]);preview(context,spec,replace=False)
            else:raise ValueError('未知白模操作')
            if self.action!='GENERATE':
                scene_undo(context,'OcTap 场景白模')
            return {'FINISHED'}
        except Exception as exc:self.report({'ERROR'},str(exc));return {'CANCELLED'}


def draw(layout,context):
    scene=context.scene
    # Scenery is an automatic generation option. Keep transaction controls for
    # assistant edits and pending previews saved by older releases only.
    if scene.get(TRANSACTION):
        box=layout.box()
        row=box.row(align=True);row.operator('octap_motion.blockout',text='应用白模').action='APPLY';row.operator('octap_motion.blockout',text='取消').action='CANCEL'


def register():
    bpy.utils.register_class(OM_Blockout);bpy.utils.register_class(OM_OT_Blockout)
    bpy.types.Scene.octap_motion_blockout=PointerProperty(type=OM_Blockout)


def unregister():
    del bpy.types.Scene.octap_motion_blockout
    bpy.utils.unregister_class(OM_OT_Blockout);bpy.utils.unregister_class(OM_Blockout)
