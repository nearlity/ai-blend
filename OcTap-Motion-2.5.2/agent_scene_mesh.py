"""Editable environment meshes from an actual shot camera and local object edits."""
import json
import hashlib
import uuid

import numpy as np

from .blockout_spec import SCHEMA, validate, vector


def _coords(vertices, projection):
    rays=np.asarray(projection['corner_rays'])
    origin=np.asarray(projection['origin'])
    image=np.array([vector(p,3,'原片顶点') for p in vertices])
    if np.any(abs(image[:,:2])>8) or np.any(image[:,2]<=0):
        raise ValueError('顶点需提供左上归一化画面坐标与正的相机深度')
    directions=rays[0]+image[:,0,None]*(rays[1]-rays[0])+image[:,1,None]*(rays[3]-rays[0])
    return origin+directions*image[:,2,None]


def _landmark_basis(sample):
    if 'corners' in sample:
        a,b,_,d=np.asarray(sample['corners'])
        u,v=b-a,d-a
        if sample.get('region')=='target':
            u=u/.34
            v=v/.395
            a=a-.33*u-.49*v
    else:
        x,y,X,Y=sample['box']
        a=np.array([x,y])
        u,v=np.array([X-x,0]),np.array([0,Y-y])
    return a,np.column_stack((u,v))


def _return_views(context,shot,rows,data,spec):
    from . import agent_camera
    plan=data.get('scene_continuity') or {}
    registrations=plan.get('registered_returns',{})
    graph={}
    for report in spec.get('reports',[]):
        target=str(report['shot_id'])
        registered=registrations.get(target)
        if not registered or report.get('registered_from')!=registered['owner']:
            continue
        owner=registered['owner']
        transform=np.asarray(registered['homography'])*report['depth_scale']
        graph.setdefault(owner,[]).append((target,transform))
        graph.setdefault(target,[]).append((owner,np.linalg.inv(transform)))
    current=str(shot['id'])
    if current not in graph:return
    cuts={str(c['id']):c for c in data['shots']}
    place=next(v['place'] for v in plan['views'] if str(v['shot'])==current)
    start=context.scene.frame_start
    def axes(sid):
        cut=cuts[sid]
        frame=start+cut['first']+round(.27*(cut['end']-cut['first']-1))
        camera=agent_camera.projection(context,frame)
        a,b,_,d=np.asarray(camera['corner_rays'])
        return np.column_stack((b-a,d-a,a)), np.asarray(camera['origin'])
    src,eye=axes(current)
    originals=rows.copy()
    for obj in originals:
        obj.update(set_place=place,set_asset=place+'/agent/'+obj['id'])
    queue=[(current,np.eye(3))]
    seen={current}
    for sid,path in queue:
        for target,step in graph.get(sid,[]):
            if target in seen:continue
            seen.add(target)
            matrix=step@path
            queue.append((target,matrix))
            dst,origin=axes(target)
            cut=cuts[target]
            for obj in originals:
                world=np.asarray(obj['vertices'])+obj['location']
                rays=(matrix@np.linalg.solve(src,(world-eye).T)).T
                if np.min(rays[:,2])<=.02:continue
                uv=rays[:,:2]/rays[:,2,None]
                if np.any(uv.min(0)>1.) or np.any(uv.max(0)<0.):continue
                points=origin+rays@dst.T
                center=points.mean(0)
                ident=hashlib.sha256((obj['set_asset']+'|'+target).encode()).hexdigest()[:28]
                rows.append(dict(obj,id=ident,location=center.tolist(),vertices=(points-center).tolist(),
                                 shot_id=target,frames=[start+cut['first'],start+cut['end']]))


def model(context, shot, frame, objects, *, landmark_id=None, data=None, instance_id=None):
    from . import agent_camera, blockout_scene
    first=context.scene.frame_start+shot['first']
    end=context.scene.frame_start+shot['end']
    if type(frame)!=int or not first<=frame<end:
        raise ValueError('基准帧必须在所选镜头内')
    if not isinstance(objects,list) or not 1<=len(objects)<=300:
        raise ValueError('请提供本镜要建模的物体')
    plan=(data or {}).get('scene_continuity') or {}
    place=next((v.get('place') for v in plan.get('views',()) if str(v['shot'])==str(shot['id'])),None)
    existing=json.loads(context.scene.get('octap_blockout_spec','{}'))
    instance=None
    if instance_id is not None:
        if not isinstance(instance_id,str) or not 1<=len(instance_id)<=64 or not all(c.isalnum() or c in '-_' for c in instance_id):
            raise ValueError('请为同一地点的实物使用稳定编号，可含字母、数字、下划线或连字符')
        if not place:
            raise ValueError('当前镜头尚无已识别场地，请先核对原片场地或省略实例编号在本镜进行建模')
        if any(row.get('set_place') == place and row.get('set_part_instance_id') == instance_id
               for row in existing.get('objects',())):
            raise ValueError('此实物编号已登记为库件。可复用现有对象，新增细节请使用单独的部件编号')
        instance=place+'/model/'+instance_id+'/'
        matched=[o for o in context.scene.objects if o.type=='MESH' and str(o.get('octap_set_asset','')).startswith(instance)]
        if matched:
            return dict(status='existing',instance_id=instance_id,place_id=place,
                        objects=[o.name for o in matched],reuse_tool='motion_register_scene_views')
    camera=agent_camera.projection(context,frame)
    bound=next((m.camera for m in context.scene.timeline_markers if m.frame==first and m.camera),None)
    if not bound or camera['camera']!=bound.name:
        raise ValueError('该帧的活动相机与所选镜头不一致')
    rows=[]
    for obj in objects:
        if not isinstance(obj,dict) or set(obj)-{'id','name','vertices','faces','color'}:
            raise ValueError('请为每件物体提供名称、顶点和面')
        verts=obj.get('vertices')
        if not isinstance(verts,list) or not 4<=len(verts)<=128:
            raise ValueError('每个实体需要 4 至 128 个顶点')
        world=_coords(verts,camera)
        centre=world.mean(0)
        ident=obj['id']
        if instance:
            if not isinstance(ident,str) or not ident or len(ident)>64:
                raise ValueError('请给新建资产的每个组成部分指定稳定编号')
            ident=hashlib.sha256((instance+ident).encode()).hexdigest()[:28]
        row=dict(id=ident,name=obj['name'],kind='HULL',location=centre.tolist(),vertices=(world-centre).tolist(),
                 faces=obj['faces'],frames=[first,end],shot_id=shot['id'])
        if 'color' in obj:
            row['color']=obj['color']
        rows.append(row)
    if landmark_id is not None:
        plan=(data or {}).get('scene_continuity',{})
        views=[(str(v['shot']),o['samples']) for v in plan.get('views',[]) for o in v.get('visible',())
               if o['asset']==landmark_id and o.get('samples') and (not place or v.get('place')==place)]
        current=next((samples for sid,samples in views if sid==str(shot['id'])),None)
        if not current:raise ValueError('本镜没有此物体的原片观测')
        offset=context.scene.frame_start-1
        ref=min(current,key=lambda r:abs(r['frame']+offset-frame))
        origin,axes=_landmark_basis(ref)
        if abs(np.linalg.det(axes))<1e-8:raise ValueError('本镜物体投影退化')
        cuts={str(s['id']):s for s in data['shots']}
        for row in rows:
            row['set_asset']=landmark_id+'/'+row['id']
            row['set_place']=place
        for sid,samples in views:
            if sid==str(shot['id']):continue
            target=max(samples,key=lambda r:r['confidence'])
            cut=cuts[sid]
            projection=agent_camera.projection(context,target['frame']+offset)
            dst,basis=_landmark_basis(target)
            # Match angular extent as well as the two cameras' focal lengths.
            span=lambda p:np.linalg.norm(np.subtract(p['corner_rays'][1],p['corner_rays'][0]))
            ratio=np.linalg.norm(axes[:,0])*span(camera)/max(1e-8,np.linalg.norm(basis[:,0])*span(projection))
            for obj,original in zip(objects,rows[:len(objects)]):
                points=np.asarray(obj['vertices'],float).copy()
                local=np.linalg.solve(axes,(points[:,:2]-origin).T)
                points[:,:2]=dst+(basis@local).T
                points[:,2]*=ratio
                world=_coords(points.tolist(),projection)
                center=world.mean(0)
                ident=hashlib.sha256(((instance or '')+landmark_id+'|'+obj['id']+'|'+sid).encode()).hexdigest()[:28]
                rows.append(dict(original,id=ident,shot_id=sid,location=center.tolist(),vertices=(world-center).tolist(),
                                 frames=[cut['first']+1+offset,cut['end']+1+offset]))
    if landmark_id is None and data:
        _return_views(context,shot,rows,data,existing)
        if place:
            for row in rows:
                row.setdefault('set_place',place)
                row.setdefault('set_asset',place+'/agent/'+row['id'])
    if instance:
        # Keep the same part identity across a registered return or a landmark projection.
        identities={row['set_asset']:instance+obj['id'] for row,obj in zip(rows,objects)}
        for row in rows:
            row['set_asset']=identities[row['set_asset']]
    spec=validate(dict(schema=SCHEMA,objects=rows))
    for row in spec['objects']:
        verts=np.asarray(row['vertices'])
        for face in row['faces']:
            poly=verts[face]
            normal=np.cross(poly[1:-1]-poly[0],poly[2:]-poly[0]).sum(0)
            if len(set(face))!=len(face) or np.linalg.norm(normal)<1e-10:
                raise ValueError('多边形存在重复顶点或面积为零的面')
    if len(existing.get('objects',[]))+len(rows)>300:
        raise ValueError('此工程布景已达到白模对象上限')
    result=blockout_scene.preview(context,spec,replace=False)
    physical={o.get('octap_blockout_id') for o in context.scene.objects if o.get(blockout_scene.OWNER)==result['preview_id']}
    result.update(kind='blockout',reference_frame=frame,object_ids=[r['id'] for r in rows if r['id'] in physical],
                  visible_shots=list(dict.fromkeys(r['shot_id'] for r in rows)))
    if instance:
        result.update(instance_id=instance_id,place_id=place,
                      shared_assets=list(dict.fromkeys(r['set_asset'] for r in rows)))
    if landmark_id is not None:
        result.update(landmark_id=landmark_id,visible_shots=list(dict.fromkeys(r['shot_id'] for r in rows)))
    return result


def object_key(obj):
    # Library IDs are unique within the open file, even when basenames coincide.
    return '@octap:'+json.dumps([obj.library.name if obj.library else None,obj.name],ensure_ascii=False)


def _object(scene,name):
    matches=[obj for obj in scene.objects if obj.name==name]
    if isinstance(name,str) and name.startswith('@octap:'):
        qualified=[obj for obj in scene.objects if object_key(obj)==name]
        if qualified:
            matches=qualified
    if not matches:
        raise ValueError('请从当前场景选择布景或道具物体')
    if len(matches)>1:
        raise ValueError('场景有同名物体，请使用 object_key：'+'、'.join(object_key(obj) for obj in matches))
    obj=matches[0]
    if obj.type=='ARMATURE' and 'octap_previs_actor' in obj:
        raise ValueError('请通过角色动画入口编辑该骨架')
    if any(m.type=='ARMATURE' and m.object and 'octap_previs_actor' in m.object for m in obj.modifiers):
        raise ValueError('请通过角色动画入口编辑蒙皮物体')
    return obj


def _geometry_revision(data):
    digest=hashlib.sha256()
    for rows,field,size,kind in ((data.vertices,'co',3,'f4'),(data.loops,'vertex_index',1,'i4'),
                                (data.polygons,'loop_total',1,'i4')):
        values=np.empty(len(rows)*size,kind)
        rows.foreach_get(field,values)
        digest.update(values)
    return digest.hexdigest()[:24]


def _proxy_size(obj):
    # Procedural set pieces also carry a kind but have no original box.
    raw = obj.get('octap_scene_part_original_size')
    try:
        size = list(raw)
    except TypeError:
        return None
    if len(size) == 3 and all(type(v) in (int, float) and 0 < v < float('inf') for v in size):
        return size


def inspect(scene,name,start=0,count=64):
    obj=_object(scene,name)
    if type(start)!=int or start<0 or type(count)!=int or not 1<=count<=512:
        raise ValueError('顶点读取区间无效')
    result=dict(name=obj.name,object_key=object_key(obj),type=obj.type,location=list(obj.location),scale=list(obj.scale),
                matrix_world=[list(row) for row in obj.matrix_world],mesh=obj.type=='MESH')
    if obj.type=='MESH':
        data=obj.data
        result.update(vertex_count=len(data.vertices),face_count=len(data.polygons),start=start,
                      geometry_revision=_geometry_revision(data),
                      vertices=[list(v.co) for v in data.vertices[start:start+count]],
                      faces=[list(p.vertices) for p in data.polygons[start:start+count]])
        if obj.get('octap_scene_part_kind') and not data.get('octap_restored_box'):
            size = _proxy_size(obj)
            if size is None:
                result['generated_part'] = obj['octap_scene_part_kind']
            else:
                result['set_part'] = dict(id=obj['octap_scene_part_kind'], original_size=size)
        if obj.get('octap_scene_part_fallback'):
            from .set_parts import catalog
            key = obj['octap_scene_part_fallback']
            result['set_part_fallback'] = dict(requested=key, geometry='BOX',
                reason='incompatible_proportions' if key in catalog() else 'unknown_part')
        if obj.get('octap_mesh_regions'):
            from .observed_mesh_regions import describe
            detail = describe(obj, result['geometry_revision'])
            if detail:
                result['observed_set'] = detail
    return result


def _edit(obj,spec):
    from mathutils import Euler,Quaternion,Vector
    if spec.get('restore_proxy') is True:
        import bpy
        from .blockout_spec import mesh_parts
        _, vertices, faces = mesh_parts(dict(kind='BOX', size=list(obj['octap_scene_part_original_size'])))[0]
        materials = [(slot.link,slot.material) for slot in obj.material_slots]
        raw_materials = list(obj.data.materials)
        mesh = bpy.data.meshes.new(obj.name + ' · 原方块')
        mesh.from_pydata(vertices,[],faces)
        mesh.update()
        mesh['octap_restored_box'] = True
        for material in raw_materials:
            mesh.materials.append(material)
        obj.data = mesh
        for slot, (link, material) in zip(obj.material_slots, materials):
            slot.link = link
            if link == 'OBJECT':
                slot.material = material
    if 'rename' in spec:
        name=spec['rename']
        if not isinstance(name,str) or not name.strip() or len(name.encode('utf8'))>63:
            raise ValueError('物体名称为空或过长')
        obj.name=name.strip()
    if 'move' in spec:
        obj.delta_location+=Vector(vector(spec['move'],3,'父级空间位移'))
    if 'rotate' in spec:
        rotation=Euler(vector(spec['rotate'],3,'局部旋转'),'XYZ').to_quaternion()
        if obj.rotation_mode=='AXIS_ANGLE':
            angle,*axis=obj.rotation_axis_angle
            final=Quaternion(axis,angle)@rotation
            axis,angle=final.to_axis_angle()
            obj.rotation_axis_angle=[angle,*axis]
        elif obj.rotation_mode=='QUATERNION':
            obj.delta_rotation_quaternion=obj.delta_rotation_quaternion@rotation
        else:
            obj.delta_rotation_euler=(obj.delta_rotation_euler.to_quaternion()@rotation).to_euler(obj.rotation_mode)
    if 'scale' in spec:
        scale=vector(spec['scale'],3,'局部缩放')
        if min(scale)<=0:
            raise ValueError('缩放因子必须为正')
        obj.delta_scale=[a*b for a,b in zip(obj.delta_scale,scale)]
    updates=spec.get('vertices',[])
    if updates:
        if obj.type!='MESH' or len(updates)>4096:
            raise ValueError('请为网格指定有效的顶点修改')
        data=obj.data.copy()
        obj.data=data
        changed=set()
        for point in updates:
            i=point['index']
            if type(i)!=int or not 0<=i<len(data.vertices) or i in changed:
                raise ValueError('顶点编号无效或重复')
            changed.add(i)
            target=Vector(vector(point['co'],3,'网格局部坐标'))
            delta=target-data.vertices[i].co
            if data.shape_keys:
                for key in data.shape_keys.key_blocks:
                    key.data[i].co+=delta
            data.vertices[i].co=target
        data.update()
    if 'color' in spec:
        from .compat import solid_material
        rgb=vector(spec['color'],3,'物体颜色',1)
        if min(rgb)<0 or not hasattr(obj.data,'materials'):
            raise ValueError('所选物体不支持此材质颜色')
        material=solid_material(obj.name+' · 布景色',(*rgb,1))
        if not obj.material_slots:
            obj.data=obj.data.copy()
            obj.data.materials.append(material)
        else:
            for slot in obj.material_slots:
                slot.link='OBJECT'
                slot.material=material
    if 'surface' in spec:
        _apply_surface(obj, spec['surface'])


def _relink(collection, original, local, existing):
    if any(obj==original for obj in collection.objects):
        collection.objects.unlink(original)
        collection.objects.link(local)
    for child in list(collection.children):
        if not any(obj==original for obj in child.all_objects):
            continue
        if child in existing or child.library:
            private=child.copy()
            collection.children.unlink(child)
            collection.children.link(private)
            child=private
        _relink(child,original,local,existing)


def _continue_edit(context,targets):
    import bpy
    stash=[]
    before=set(bpy.data.user_map())
    channels=('delta_location','delta_rotation_euler','delta_rotation_quaternion','rotation_axis_angle','delta_scale')
    mapping={}
    try:
        for obj,spec in targets.items():
            original=obj.name
            stash.append((obj,original,obj.data,[(s.link,s.material) for s in obj.material_slots],
                          [tuple(getattr(obj,prop)) for prop in channels]))
            _edit(obj,spec)
            mapping[spec['name']]=_result_name(context.scene,obj)
        context.view_layer.update()
        return dict(scene=context.scene.name, original_scene=context.scene['octap_scene_edit_origin'],objects=mapping)
    except Exception:
        for obj,name,data,slots,values in reversed(stash):
            obj.name=name
            if obj.data!=data:
                obj.data=data
            for slot,(link,material) in zip(obj.material_slots,slots):
                slot.link=link
                if link=='OBJECT':
                    slot.material=material
            for prop,value in zip(channels,values):
                setattr(obj,prop,value)
        bpy.data.batch_remove([item for item in set(bpy.data.user_map())-before if item.users==0])
        context.view_layer.update()
        raise


def _result_name(scene,obj):
    return obj.name if sum(other.name==obj.name for other in scene.objects)==1 else object_key(obj)


def edit(context,edits,*,candidate=None):
    """Let Blender copy the dependency graph so constraints, parents and actions still resolve."""
    import bpy
    if not isinstance(edits,list) or not 1<=len(edits)<=64:
        raise ValueError('请选择要修改的场景物体')
    base=context.scene
    targets={}
    for spec in edits:
        if not isinstance(spec,dict) or set(spec)-{'name','rename','color','move','rotate','scale','vertices','geometry_revision','restore_proxy','surface'} or (candidate is None and not (set(spec)-{'name','geometry_revision'})):
            raise ValueError('请提供物体名称和修改内容')
        obj=_object(base,spec.get('name'))
        if ('vertices' in spec or spec.get('restore_proxy')) and (obj.type!='MESH' or spec.get('geometry_revision')!=_geometry_revision(obj.data)):
            raise ValueError('请重新读取该网格的 geometry_revision 和顶点编号')
        if 'restore_proxy' in spec and (spec['restore_proxy'] is not True or not obj.get('octap_scene_part_kind')
                or _proxy_size(obj) is None
                or obj.data.get('octap_restored_box') or 'vertices' in spec or obj.modifiers or obj.data.shape_keys
                or obj.vertex_groups or obj.data.uv_layers):
            raise ValueError('请选择可恢复原方块的布景零件')
        if 'restore_proxy' in spec and obj.data.get('octap_scene_part_geometry') not in (None, spec['geometry_revision']):
            raise ValueError('网格已手工修改，已保留当前形状')
        if obj in targets:
            raise ValueError('同一物体的修改请合并提交')
        targets[obj]=spec
    if candidate is None and not any('surface' in spec for spec in edits) and base.get('octap_scene_edit_origin') and all(not o.library and len(o.users_scene)==1 for o in targets):
        return _continue_edit(context,targets)
    key='octap_copy_'+uuid.uuid4().hex
    before=set(bpy.data.user_map())
    # A temporary marker follows Blender's exact object remapping, including .001 names.
    # Linked IDs keep their library identity until localized in the new scene.
    marked=[]
    try:
        for obj in targets:
            if not obj.library:
                obj[key]=len(marked)+1
                marked.append(obj)
        if bpy.ops.scene.new(type='FULL_COPY')!={'FINISHED'} or context.scene==base:
            raise ValueError('无法创建独立布景副本')
        variant=context.scene
        variant.name=base.name.split(' · 布景编辑')[0]+' · 布景编辑'
        variant['octap_scene_edit_origin']=base.name
        mapping={}
        for src,spec in targets.items():
            copies=[o for o in variant.objects if o.get(key) and o.get(key)==src.get(key)] if src in marked else []
            if not copies and src.library:
                copies=[o for o in variant.objects if o==src or (o.name==src.name and o.library==src.library)]
            if len(copies)!=1:
                raise ValueError('无法唯一定位副本中的物体')
            obj=copies[0]
            if obj==src:
                local=obj.copy()
                _relink(variant.collection,obj,local,before)
                obj=local
            if key in obj:
                del obj[key]
            _edit(obj,spec)
            if candidate is not None:
                candidate(obj, src)
            mapping[spec['name']]=_result_name(variant,obj)
        context.view_layer.update()
        return dict(scene=variant.name,original_scene=base.name,objects=mapping)
    except Exception:
        context.window.scene=base
        created=set(bpy.data.user_map())-before
        if created:
            bpy.data.batch_remove(created)
        raise
    finally:
        for obj in marked:
            if key in obj:
                del obj[key]


def _apply_surface(obj, spec):
    from .compat import solid_material
    if obj.type != 'MESH' or not isinstance(spec, dict):
        raise ValueError('材质需要可编辑网格')
    allowed = {'label','base_color','roughness','metallic','transmission','ior','slot','evidence_frames'}
    if set(spec) - allowed or not {'label','base_color','evidence_frames'} <= set(spec):
        raise ValueError('材质需提供名称、基础色和原片证据帧')
    name = spec['label']
    frames = spec['evidence_frames']
    if (not isinstance(name,str) or not name.strip() or len(name) > 60 or
            not isinstance(frames,list) or not 2 <= len(frames) <= 12 or
            any(type(f) is not int or f < 1 for f in frames) or len(set(frames)) != len(frames)):
        raise ValueError('材质需提供至少两个不同的原片帧')
    color = vector(spec['base_color'], 3, '基础色', 1)
    if min(color) < 0:
        raise ValueError('基础色须在 0 至 1 之间')
    def value(key, default, lo=0, hi=1):
        x = spec.get(key, default)
        if type(x) not in (int, float) or not lo <= x <= hi:
            raise ValueError('材质参数超出范围：' + key)
        return x
    slot = spec.get('slot', 0)
    if type(slot) is not int or not 0 <= slot < max(1, len(obj.material_slots)):
        raise ValueError('请选择有效的材质槽位')
    roughness, metallic = value('roughness', .5), value('metallic', 0)
    transmission, ior = value('transmission', 0), value('ior', 1.5, 1., 3.)
    mat = solid_material(name.strip(), (*color, 1), roughness=roughness, metallic=metallic)
    shader = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    shader.inputs['Transmission Weight'].default_value = transmission
    shader.inputs['IOR'].default_value = ior
    mat['octap_source_material_frames'] = frames
    if not obj.material_slots:
        obj.data = obj.data.copy()
        obj.data.materials.append(mat)
    else:
        target = obj.material_slots[slot]
        target.link = 'OBJECT'
        target.material = mat


RESTORE_PREVIEW = 'octap_agent_scene_restore'


def restore_finish(context, keep, ident):
    import bpy
    scene = context.scene
    pending = json.loads(scene.get(RESTORE_PREVIEW, '{}'))
    if pending.get('id') != ident or not ident:
        raise ValueError('场景预览已变化，请重新读取场景')
    original = bpy.data.scenes.get(pending['original'])
    if original is None or original == scene:
        raise ValueError('场景预览的底稿已不可用')
    if keep:
        del scene[RESTORE_PREVIEW]
        return dict(status='applied', scene=scene.name, original_scene=original.name)
    context.window.scene = original
    bpy.data.scenes.remove(scene)
    return dict(status='discarded', scene=original.name)


def restore_preview(context, edits, change, checks):
    """Use the existing scene-editor copy path for a single reversible operation."""
    base = context.scene
    if base.octap_motion.busy or any(base.get(k) for k in
            (RESTORE_PREVIEW, 'octap_blockout_transaction', 'octap_previs_transaction',
             'octap_agent_camera_preview', 'octap_agent_animation_preview')):
        raise ValueError('请先完成当前任务或编辑预览')
    result = edit(context, edits, candidate=change)
    token = uuid.uuid4().hex
    context.scene[RESTORE_PREVIEW] = json.dumps(dict(id=token, original=base.name), ensure_ascii=False)
    return dict(result, kind='scene_restore', preview_id=token, checks=checks)


def replace_set_part(context, args):
    import bpy
    from mathutils import Euler, Matrix, Vector
    from . import set_parts
    scene = context.scene
    obj = _object(scene, args['name'])
    ident = obj.get('octap_blockout_id')
    rows = json.loads(scene.get('octap_blockout_spec', '{}')).get('objects', [])
    row = next((r for r in rows if r['id'] == ident), None)
    if (not row or row['kind'] != 'BOX' or obj.type != 'MESH' or obj.find_armature()
            or obj.modifiers or obj.data.shape_keys or obj.vertex_groups):
        raise ValueError('请从已生成的布景中选择单件方块占位或库零件')
    asset_id = args['part_id']
    part = set_parts.catalog().get(asset_id) if isinstance(asset_id, str) else None
    if not part:
        raise ValueError('未找到库零件，请用 motion_find_set_parts 查询')
    turn = args.get('quarter_turn', 0)
    scale = args.get('scale', 1.)
    if type(turn) != int or not 0 <= turn <= 3 or type(scale) not in (int,float) or not 0 < scale <= 100:
        raise ValueError('请选择 0 至 3 个四分之一圈和有效等比缩放')
    dims = np.array(part['dimensions'])
    size = (dims[[1,0,2]] if turn % 2 else dims) * scale
    verts, faces = set_parts.geometry(asset_id, size, turn)
    checks = dict(part_id=asset_id, quarter_turn=turn, size=size.tolist(), faces=len(faces))

    def change(local, original):
        # Only the selected object's mesh changes. Parent placement, visibility,
        # materials and neighbouring meshes keep their Blender relationships.
        old_mesh = local.data
        coords = np.asarray([v.co[:] for v in old_mesh.vertices])
        spans = np.ptp(coords, axis=0)
        if np.min(spans) < 1e-7:
            raise ValueError('占位网格缺少有效的三维尺寸')
        # organize() can represent a metre-sized proxy as a unit cube with
        # the dimensions in its transform. Remove only that normalization.
        to_local = spans / row['size']
        base = local.matrix_basis.copy()
        centre = (coords.min(axis=0) + coords.max(axis=0)) / 2
        centre[2] = coords[:, 2].min() + size[2]*to_local[2]/2
        local.matrix_basis = base @ Matrix.Translation(Vector(centre)) @ Matrix.Diagonal((*to_local,1.))
        mesh = bpy.data.meshes.new(part['title'])
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        materials = [(slot.link, slot.material) for slot in local.material_slots]
        for material in old_mesh.materials:
            mesh.materials.append(material)
        local.data = mesh
        for slot, (link, material) in zip(local.material_slots, materials):
            slot.link = link
            if link == 'OBJECT':
                slot.material = material
        from .blockout_library_fit import shade_vehicle
        shade_vehicle(mesh, asset_id, owner=local.get('octap_blockout_owner'))
        local['octap_scene_part_kind'] = asset_id
        if 'octap_scene_part_original_size' not in local:
            local['octap_scene_part_original_size'] = list(row['size'])
        if 'octap_scene_part_fallback' in local:
            del local['octap_scene_part_fallback']
        mesh['octap_scene_part_geometry'] = _geometry_revision(mesh)
        # Keep subsequent blockout edits and reconstruction consistent with
        # the actual mesh, including other shot placements of a shared asset.
        spec = json.loads(context.scene['octap_blockout_spec'])
        views = set(json.loads(original.get('octap_set_views','[]')))
        for entry in spec['objects']:
            shared = (views and str(entry.get('shot_id')) in views and entry.get('set_asset')
                      and entry['set_asset'] == row.get('set_asset'))
            if entry['id'] != ident and not shared:
                continue
            factor = np.asarray(entry['size']) / row['size']
            placed_size = size * factor
            local_offset = Vector((0.,0.,(placed_size[2]-entry['size'][2])/2))
            entry['location'] = list(Vector(entry['location']) + Euler(entry['rotation']).to_matrix() @ local_offset)
            entry.update(kind='BOX', size=placed_size.tolist(), set_part=dict(id=asset_id, quarter_turn=turn))
        context.scene['octap_blockout_spec'] = json.dumps(spec, ensure_ascii=False)

    return restore_preview(context, [dict(name=args['name'])], change, checks)


def _fixed_scene_object(scene, name, shot, *, stepped_parents=False):
    from .compat import action_curves
    obj = _object(scene, name)
    if obj.type != 'MESH' or obj.library or obj.find_armature() or obj.constraints:
        raise ValueError('请选择本地静态布景网格')
    while obj:
        scope = obj.get('octap_previs_shot_id', obj.get('octap_blockout_shot'))
        if scope and str(scope) != str(shot['id']):
            raise ValueError('网格不属于本镜头')
        ad = obj.animation_data
        if obj.constraints or (ad and (ad.drivers or ad.nla_tracks)):
            raise ValueError('请保留已经带有变换动画的网格')
        curves = action_curves(ad.action, ad.action_slot, require_slot=True) if ad and ad.action else ()
        for curve in curves:
            if curve.data_path in ('hide_viewport', 'hide_render'):
                continue
            if (not stepped_parents or obj.type != 'EMPTY' or curve.modifiers or
                    any(p.interpolation != 'CONSTANT' or shot['first']+1 < p.co.x <= shot['end']
                        for p in curve.keyframe_points)):
                raise ValueError('请保留已经带有变换动画的网格')
        obj = obj.parent
    return _object(scene, name)


def _observations(context, shot, data, args):
    from .agent_restore_geometry import _matrix, _xy
    from .agent_animation import capture_placements, restore_placements
    scene = context.scene
    objects = {name: _fixed_scene_object(scene, name, shot, stepped_parents=True) for name in args['objects']}
    if not objects or len(objects) != len(args['objects']) or len(objects) > 32:
        raise ValueError('请选择不重复的可编辑布景网格')
    if any(obj.parent in objects.values() for obj in objects.values()):
        raise ValueError('请选择一组同级网格')
    size = [int(data['width']), int(data['height'])]
    previous, sub, cam = scene.frame_current, scene.frame_subframe, scene.camera
    saved = capture_placements(scene)
    reference = {}
    bases = {}
    try:
        for split in ('fit', 'holdout'):
            rows = args[split]
            if not isinstance(rows,list) or not (2 if split == 'fit' else 1) <= len(rows) <= 12:
                raise ValueError('拟合至少两帧，留出至少一帧')
            values = {}
            for row in rows:
                f = row['frame']
                if type(f) is not int or not shot['first'] < f <= shot['end'] or f in reference or f in values:
                    raise ValueError('请选择本镜唯一曝光，拟合和留出须分开')
                if not 1 <= len(row['points']) <= 64:
                    raise ValueError('需提供每帧 1 至 64 个可辨认顶点')
                scene.frame_set(f)
                graph = context.evaluated_depsgraph_get()
                if scene.camera is None:
                    raise ValueError('观测帧缺少相机')
                for name, obj in objects.items():
                    parent = obj.parent
                    parent_space = (parent.matrix_world @ obj.matrix_parent_inverse).copy() if parent else None
                    pair = (obj.matrix_world.copy(), parent_space)
                    if name in bases and np.max(np.abs(np.asarray(pair[0]) - np.asarray(bases[name][0]))) > 1e-5:
                        raise ValueError('同镜物件已经运动，无法作为静态配准锚')
                    bases.setdefault(name, pair)
                pv, origin, gate = _matrix(context, graph, scene.camera.evaluated_get(graph), size)
                points = []
                for p in row['points']:
                    obj = objects[p['object']]
                    index = p['vertex']
                    if type(index) is not int or not 0 <= index < len(obj.data.vertices) or obj.hide_render:
                        raise ValueError('标记的静态顶点不存在或物体在本帧隐藏')
                    if obj.modifiers or obj.data.shape_keys:
                        raise ValueError('顶点配准需要原网格与可见网格对应')
                    x = obj.matrix_world @ obj.data.vertices[index].co
                    points.append((tuple(x), _xy(p['xy'], size), pv, origin, gate, f))
                values[f] = points
            if split == 'fit':
                reference = values
            else:
                return objects, bases, [p for rows in reference.values() for p in rows], [p for rows in values.values() for p in rows]
    finally:
        scene.frame_set(previous, subframe=sub)
        scene.camera = cam
        restore_placements(saved)
        context.view_layer.update()


def align(context, shot, data, args):
    from mathutils import Euler, Matrix, Vector
    objects, bases, fit, hold = _observations(context, shot, data, args)
    points = np.asarray([p[0] for p in fit])
    center = points.mean(0)
    extent = max(float(np.linalg.norm(points-center, axis=1).max()), .05)
    if len(np.unique(points, axis=0)) < 3 or np.linalg.matrix_rank(points-center) < 2:
        raise ValueError('多帧配准需要至少三个不共线的同名顶点')
    def unpack(rows):
        xyz, xy, pvs, origins, gates, frames = zip(*rows)
        return np.asarray(xyz), np.asarray(xy), np.asarray(pvs), np.asarray(origins), np.asarray(gates), frames
    def transform(p):
        r = np.asarray(Euler(tuple(p[3:6])).to_matrix(), dtype=float)*np.exp(p[6])
        return r, center + p[:3]*extent - r@center
    def residual(p, packed):
        xyz, xy, pv, origin, gate, _ = packed
        r, t = transform(p)
        world = xyz@r.T+t
        clip = np.einsum('nij,nj->ni', pv[:,:,:3], world) + pv[:,:,3]
        uv = clip[:, :2] / np.maximum(clip[:, 3, None], 1e-6)
        return origin + gate*(uv*[.5,-.5]+.5) - xy
    packed = unpack(fit)
    p = np.zeros(7)
    epsilon = np.eye(7)*1e-4
    bound = np.array([1.5,1.5,1.5,.35,.35,.35,.30])
    for _ in range(20):
        base = residual(p, packed).ravel()
        jacobian = np.stack([(residual(p+d,packed).ravel()-base)/1e-4 for d in epsilon], axis=1)
        weights = 1/np.sqrt(np.maximum(1., np.abs(base)/10))
        jacobian *= weights[:,None]
        step = np.linalg.lstsq(np.vstack((jacobian, np.eye(7)*3.)),
                              np.r_[-base*weights, -p*3.], rcond=None)[0]
        choices = [p] + [np.clip(p+a*step,-bound,bound) for a in (1.,.5,.25,.125)]
        def loss(c):
            e = np.abs(residual(c, packed))
            return float(np.where(e < 10,e**2,20*e-100).sum() + 9*(c@c))
        chosen = min(choices, key=loss)
        if np.linalg.norm(chosen-p) < 1e-5:
            break
        p = chosen
    def score(rows):
        values = unpack(rows)
        before, after = [np.linalg.norm(residual(v, values),axis=1) for v in (np.zeros(7),p)]
        return dict(before_median_px=float(np.median(before)), after_median_px=float(np.median(after)),
                    points=[dict(frame=f, before_px=float(a), after_px=float(b))
                            for f,a,b in zip(values[-1],before,after)])
    checks = dict(fit=score(fit), holdout=score(hold))
    held = checks['holdout']
    if (held['after_median_px'] > 8 or held['after_median_px'] >= held['before_median_px']
            or any(v['after_px'] > v['before_px'] + 1. for v in held['points'])):
        return dict(status='rejected', checks=checks, reason='留出偏差未通过')
    rotation, translation = transform(p)
    matrix = Matrix(rotation.tolist()).to_4x4()
    matrix.translation = Vector(translation)
    def change(local, original):
        world, parent_space = bases[original.name]
        target = matrix @ world
        if (original.parent is None and
                str(original.get('octap_previs_shot_id', original.get('octap_blockout_shot'))) == str(shot['id'])):
            local.matrix_world = target
            return
        # Keep existing parent actions. A per-shot shape key represents the
        # exact rigid world change even under a nonuniformly scaled parent.
        if not len(local.data.vertices) or local.data.shape_keys or local.modifiers:
            raise ValueError('共享部件已有形态键或修改器')
        local_delta = world.inverted() @ target
        local.data = local.data.copy()
        basis = local.shape_key_add(name='Basis', from_mix=False)
        key = local.shape_key_add(name='OcTap · 镜头配准', from_mix=False)
        for base_vertex, aligned in zip(basis.data,key.data):
            aligned.co = local_delta @ base_vertex.co
        first, end = shot['first']+1, shot['end']+1
        for frame, value in ((first-1,0.),(first,1.),(end,0.)):
            key.value = value
            key.keyframe_insert(data_path='value', frame=frame)
        from .compat import action_curves
        animation = local.data.shape_keys.animation_data
        for curve in action_curves(animation.action, animation.action_slot):
            for point in curve.keyframe_points:
                point.interpolation = 'CONSTANT'
        key.value = float(first <= context.scene.frame_current < end)
    return restore_preview(context, [dict(name=k) for k in objects], change, checks)


def register_asset(context, shot, data, args):
    import bpy
    from mathutils import Vector
    scene = context.scene
    obj = _fixed_scene_object(scene, args['object'], shot)
    evidence = args['frames']
    if (not isinstance(evidence,list) or not 2 <= len(evidence) <= 12
            or any(type(f) is not int or not shot['first'] < f <= shot['end'] for f in evidence)
            or len(set(evidence)) != len(evidence)):
        raise ValueError('登记需要本镜至少两个不同的原片证据帧')
    ident = args['asset_id']
    if (not isinstance(ident,str) or not 1 <= len(ident) <= 64
            or not all(c.isalnum() or c in '-_' for c in ident)):
        raise ValueError('物件编号使用字母、数字、连字符或下划线')
    place = next((view['place'] for view in (data.get('scene_continuity') or {}).get('views',())
                  if str(view['shot']) == str(shot['id'])), None)
    if (not place or scene.unit_settings.scale_length != 1. or obj.parent or obj.modifiers or
            obj.data.shape_keys or not 3 <= len(obj.data.vertices) <= 50000 or not 1 <= len(obj.data.polygons) <= 30000):
        raise ValueError('登记需要已识别场地、米制且可独立编辑的场景网格')
    key = place + '/agent/' + ident
    if any(o != obj and o.get('octap_set_asset') == key for o in scene.objects):
        raise ValueError('本场地物件编号已被使用')
    spec = dict(name=obj.name)
    if 'surface' in args:
        spec['surface'] = dict(args['surface'], evidence_frames=evidence)
    def register(local, original):
        # Move origin to the local bottom center while retaining all world vertices.
        vertices = np.array([tuple(v.co) for v in local.data.vertices])
        lo, hi = vertices.min(0), vertices.max(0)
        pivot = Vector((*((lo+hi)*.5)[:2], lo[2]))
        local.data = local.data.copy()
        for v in local.data.vertices:
            v.co -= pivot
        world = original.matrix_world.copy()
        world.translation = world @ pivot
        local.matrix_world = world
        if not local.get('octap_blockout_owner'):
            col = bpy.data.collections.new('OcTap · '+ident)
            context.scene.collection.children.link(col)
            col.objects.link(local)
            for previous in list(local.users_collection):
                if previous != col:
                    previous.objects.unlink(local)
        local['octap_scene_place'] = place
        local['octap_set_asset'] = key
        local['octap_previs_shot_id'] = str(shot['id'])
        local['octap_scene_asset_source_frames'] = evidence
    return restore_preview(context, [spec], register, dict(place=place, asset=key, source_frames=evidence))


def _upright_rays(rays, targets):
    """Estimate a level camera's yaw and origin from measured bearings and world landmarks."""
    rays = rays / np.linalg.norm(rays,axis=1)[:,None]
    projectors = np.eye(3)[None,:,:] - rays[:,:,None]*rays[:,None,:]
    means = projectors.sum(0)
    if np.linalg.cond(means) > 1500:
        raise ValueError('地标视线过于接近')
    def trial(angle):
        c,s=np.cos(angle),np.sin(angle)
        rot=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        local=targets@rot
        origin=np.linalg.solve(means,np.einsum('nij,nj->i',projectors,local))
        relative=local-origin
        error=np.einsum('nij,nj->ni',projectors,relative)
        loss=np.mean(error*error) if ((relative*rays).sum(1)>.02).all() else np.inf
        return loss,angle,origin@rot.T
    step=np.pi/30
    best=min((trial(angle) for angle in np.arange(-np.pi,np.pi,step)),key=lambda row:row[0])
    for _ in range(5):
        best=min((trial(best[1]+i*step/4) for i in range(-4,5)),key=lambda row:row[0])
        step/=4
    if not np.isfinite(best[0]):
        raise ValueError('地标不能同时位于相机前方')
    return best[1],best[2]


def register_views(context, shot, data, args):
    """Fit a rigid, upright change of shot coordinates and expose a single static set."""
    import bpy
    from mathutils import Matrix
    from . import agent_camera, compat
    from .agent_frame_review import _source_gate
    render=context.scene.render
    if render.use_border or abs(render.pixel_aspect_x/render.pixel_aspect_y-1)>.0001:
        raise ValueError('请用完整的方形像素画幅复核地标')
    gx,gy,gw,gh=_source_gate(data['width'],data['height'],render)
    anchor = str(shot['id'])
    shots = {str(s['id']):s for s in data['shots']}
    frames = {}
    for item in data['shots']:
        for f in (v['frame'] for v in args['views'] if item['first'] < v['frame'] <= item['end']):
            frames[f] = str(item['id'])
    matrices, residuals, replacements = {}, {}, {}
    place = {str(v['shot']):v.get('place') for v in (data.get('scene_continuity') or {}).get('views',[])}
    names = list(args['fixtures'])
    if not names or len(set(names)) != len(names):
        raise ValueError('请逐一指定锚镜中可见的固定物件')
    for view in args['views']:
        sid = frames.get(view['frame'])
        if sid is None or sid == anchor or sid in matrices or not shot['first'] < view['anchor_frame'] <= shot['end']:
            raise ValueError('请为每个不同的接收镜头和锚镜各选一帧')
        if place.get(sid) and place.get(anchor) and place[sid] != place[anchor]:
            raise ValueError('两个镜头的场地归属不同')
        p = agent_camera.projection(context,view['frame'])
        q = agent_camera.projection(context,view['anchor_frame'])
        with_depth = len(view['fit'][0]['source'])==3
        held_frame=view.get('holdout_frame',view['frame'])
        held_anchor=view.get('holdout_anchor_frame',view['anchor_frame'])
        if not shots[sid]['first']<held_frame<=shots[sid]['end'] or not shot['first']<held_anchor<=shot['end']:
            raise ValueError('请在相应镜头内指定留出曝光')
        hp=agent_camera.projection(context,held_frame)
        hq=agent_camera.projection(context,held_anchor)
        def paired(rows,src,ref):
            sides = [np.asarray([r[k] for r in rows],float) for k in ('source','anchor')]
            if any(x.ndim != 2 or x.shape[1] != expected or not np.isfinite(x).all() or
                   (x[:,:2] < 0).any() or (x[:,:2] > 1).any() or (x[:,2:] <= 0).any()
                   for x,expected in zip(sides,(3 if with_depth else 2,3))):
                raise ValueError('地标应位于画幅内且有正的实测深度')
            if not with_depth:
                sides[0]=np.column_stack((sides[0],np.ones(len(rows))))
            for side in sides:
                side[:,:2]=(side[:,:2]-[gx,gy])/[gw,gh]
                if (side[:,:2]<0).any() or (side[:,:2]>1).any():
                    raise ValueError('地标位于当前机位的画幅以外')
            return _coords(sides[0].tolist(),src), _coords(sides[1].tolist(),ref)
        a,b = paired(view['fit'],p,q)
        u,v = paired(view['holdout'],hp,hq)
        if (len(a)<3 or len(u)<2 or np.linalg.norm(v[:,None]-b,axis=2).min() < .025
                or np.linalg.norm(v-v[0],axis=1).max() < .08):
            raise ValueError('拟合和留出应使用独立地标')
        left,right = a-a.mean(0), b-b.mean(0)
        if np.linalg.svd(right[:,:2],compute_uv=False)[0] < .25:
            raise ValueError('地标的水平跨度不足')
        if with_depth:
            yaw = np.arctan2(np.sum(left[:,0]*right[:,1]-left[:,1]*right[:,0]), np.sum(left[:,:2]*right[:,:2]))
        else:
            yaw,eye = _upright_rays(a-p['origin'],b)
        rot = np.asarray(Matrix.Rotation(float(yaw),3,'Z'))
        delta = b.mean(0)-rot@a.mean(0) if with_depth else eye-rot@p['origin']
        def measure(x,y,camera):
            if with_depth:return np.linalg.norm(x@rot.T+delta-y,axis=1)
            center=rot@camera['origin']+delta
            rays=(x-camera['origin'])@rot.T
            rays/=np.linalg.norm(rays,axis=1)[:,None]
            depth=((y-center)*rays).sum(1)
            if (depth<=.02).any():raise ValueError('留出地标在镜头后方')
            return np.linalg.norm(y-center-rays*depth[:,None],axis=1)
        fit_error,held = measure(a,b,p),measure(u,v,hp)
        corners=np.asarray(hp['corner_rays'])
        basis=np.stack((corners[1]-corners[0],corners[3]-corners[0],corners[0]))
        uvz=((v-delta)@rot-hp['origin'])@np.linalg.inv(basis)
        if (uvz[:,2]<.02).any():raise ValueError('留出地标在镜头后方')
        size=np.array([data['width'],data['height']])
        source_xy=np.array([mark['source'][:2] for mark in view['holdout']])
        projected=uvz[:,:2]/uvz[:,2,None]*[gw,gh]+[gx,gy]
        pixels=np.linalg.norm((projected-source_xy)*size,axis=1)
        limit = max(.045,min(.20,.035*float(np.median([r['anchor'][2] for r in view['fit']]))))
        if max(np.percentile(fit_error,90),held.max()) > limit or pixels.max()>max(5.,.014*max(size)):
            raise ValueError('地标在独立曝光上的空间残差过大')
        matrix=Matrix.Translation(delta)@Matrix.Rotation(float(yaw),4,'Z')
        matrices[sid]=matrix
        residuals[sid]=dict(fit_p90_m=float(np.percentile(fit_error,90)),holdout_max_m=float(held.max()),
                            holdout_max_px=float(pixels.max()),holdout_frame=held_frame,limit_m=limit)
        replacements[sid]=list(view.get('replaced_proxies',[]))
        for name in replacements[sid]:
            obj=_fixed_scene_object(context.scene,name,shots[sid])
            if name in names or str(obj.get('octap_blockout_shot',obj.get('octap_previs_shot_id',''))) != sid:
                raise ValueError('替换物件必须是本镜头独有的静态占位')
    def scope(obj):
        return str(obj.get('octap_previs_shot_id') or obj.get('octap_blockout_shot') or '')
    original=context.scene
    for name in names:
        obj=_fixed_scene_object(original,name,shot,stepped_parents=True)
        if obj.parent or scope(obj)!=anchor:
            raise ValueError('请选择锚镜独有、无父级的固定布景')
    objects=names+[n for group in replacements.values() for n in group]
    if len(set(objects))!=len(objects):
        raise ValueError('物件名称重复')
    copies={}
    def switch(obj,start,end,hidden):
        ad=obj.animation_data
        if ad and ad.action and ad.action.users>1:
            ad.action=ad.action.copy()
        sc=context.scene
        old=sc.frame_current
        try:
            sc.frame_set(start-1);before=obj.hide_render,obj.hide_viewport
            sc.frame_set(end+1);after=obj.hide_render,obj.hide_viewport
            for channel,v0,v1 in zip(('hide_render','hide_viewport'),before,after):
                for f,value in ((start-1,v0),(start,hidden),(end,hidden),(end+1,v1)):
                    setattr(obj,channel,value)
                    obj.keyframe_insert(channel,frame=f)
                action=obj.animation_data.action
                for curve in compat.action_curves(action,obj.animation_data.action_slot):
                    if curve.data_path==channel:
                        for key in curve.keyframe_points:
                            if start-1<=key.co.x<=end+1:key.interpolation='CONSTANT'
                            if start<=key.co.x<=end:key.co.y=float(hidden)
        finally:sc.frame_set(old)
    def apply(obj,src):
        copies[src]=obj
        if len(copies)!=len(objects):return
        sc=context.scene
        fixtures={copies[_object(original,n)] for n in names}
        by_shot={}
        # Each linked hierarchy is moved at its root, preserving its animated children.
        for root in list(sc.objects):
            if root.parent or root in fixtures:continue
            scopes={s for ob in [root,*root.children_recursive] if (s:=scope(ob))}
            scopes.update(str(s) for ob in [root,*root.children_recursive] for s in json.loads(ob.get('octap_set_views','[]')))
            relevant=scopes & matrices.keys()
            if not relevant:continue
            if root.library or len(root.users_scene)!=1 or root.constraints:
                raise ValueError('物件有跨场景依赖或约束，保留当前配准')
            key=tuple(sorted(scopes))
            if key not in by_shot:
                group=bpy.data.objects.new('场地 · 机位 '+','.join(key),None)
                sc.collection.objects.link(group)
                group.empty_display_size=.08
                if len(scopes)==1:
                    group.matrix_world=matrices[next(iter(relevant))]
                else:
                    for k,item in sorted(shots.items(),key=lambda row:row[1]['first']):
                        group.matrix_world=matrices.get(k,Matrix.Identity(4))
                        for channel in ('location','rotation_euler'):
                            group.keyframe_insert(channel,frame=item['first']+1)
                    for curve in compat.action_curves(group.animation_data.action):
                        for pt in curve.keyframe_points:pt.interpolation='CONSTANT'
                by_shot[key]=group
            root.parent=by_shot[key]
        for sid in sorted(matrices,key=lambda x:shots[x]['first']):
            lo,hi=shots[sid]['first']+1,shots[sid]['end']
            for fixed in fixtures:
                switch(fixed,lo,hi,False)
                assigned=json.loads(fixed.get('octap_set_views','[]'))
                fixed['octap_set_views']=json.dumps(list(dict.fromkeys([anchor,*assigned,sid])))
            for name in replacements[sid]:
                switch(copies[_object(original,name)],lo,hi,True)
        sc.frame_set(sc.frame_current)
    return restore_preview(context,[dict(name=n) for n in objects],apply,
                           dict(anchor_shot=anchor,views=residuals,fixtures=names))


def shift_depth(context, shot, data, args):
    from mathutils import Vector
    from .agent_restore_geometry import _matrix, _project, _world_vertices
    from .agent_animation import capture_placements, restore_placements
    scene = context.scene
    obj = _fixed_scene_object(scene, args['object'], shot)
    frames, anchor = args['frames'], args['anchor_frame']
    distance, limit = args['distance_m'], args['max_size_change']
    if (not isinstance(frames,list) or not 2 <= len(frames) <= 12 or not anchor in frames or
            any(type(f) is not int or not shot['first'] < f <= shot['end'] for f in frames) or
            len(set(frames)) != len(frames) or type(distance) not in (int,float) or not 0 < abs(distance) <= 2 or
            type(limit) not in (int,float) or not 0 <= limit <= .2):
        raise ValueError('需提供有效锚帧、复核曝光、移动距离和占幅上限')
    if str(obj.get('octap_previs_shot_id', obj.get('octap_blockout_shot'))) != str(shot['id']):
        raise ValueError('沿视线移动需要限定在本镜的独立物件')
    if obj.get('octap_set_asset'):
        raise ValueError('共享场地实体应整组跨镜验证')
    previous, sub, cam = scene.frame_current, scene.frame_subframe, scene.camera
    placements = capture_placements(scene)
    measures = []
    try:
        scene.frame_set(anchor)
        if scene.camera is None or scene.camera.data.type != 'PERSP':
            raise ValueError('此操作需要透视机位')
        axis = obj.matrix_world.translation - scene.camera.matrix_world.translation
        if axis.length < .01:
            raise ValueError('锚帧视线无效')
        delta = axis.normalized() * distance
        for f in frames:
            scene.frame_set(f)
            graph = context.evaluated_depsgraph_get()
            proxy = obj.evaluated_get(graph)
            if proxy.hide_render or scene.camera is None:
                return dict(status='rejected', reason='至少一个曝光无目标可见几何')
            pv, origin, gate = _matrix(context, graph, scene.camera.evaluated_get(graph), [data['width'],data['height']])
            world = _world_vertices(proxy, proxy.matrix_world)
            original = _project({'set':[world]},pv,origin,gate)['set'][0]
            future = _project({'set':[world+np.asarray(delta)]},pv,origin,gate)['set'][0]
            if not (len(original) and np.isfinite(original).all() and np.isfinite(future).all()):
                return dict(status='rejected', reason='移动将触及机位裁切面')
            a, b = np.ptp(original, axis=0), np.ptp(future,axis=0)
            change = float(np.max(np.abs(b-a)/np.maximum(a,1.)))
            measures.append(dict(frame=f, before_size_px=a.tolist(), after_size_px=b.tolist(), fraction=change))
    finally:
        scene.frame_set(previous, subframe=sub)
        scene.camera = cam
        restore_placements(placements)
        context.view_layer.update()
    if max(m['fraction'] for m in measures) > limit:
        return dict(status='rejected', checks=measures, reason='留出占幅变化超过上限')
    def move(local, original):
        world = original.matrix_world.copy()
        world.translation += Vector(delta)
        local.matrix_world = world
    return restore_preview(context, [dict(name=obj.name)], move, measures)
