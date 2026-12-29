"""Native mesh processing inside the plugin's isolated Blender child."""
import json
import math
from pathlib import Path
import sys
import time
import uuid

import bpy
import bmesh
import numpy as np

try:
    from . import mesh_asset, mesh_rna, native_progress
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mesh_asset, mesh_rna, native_progress


def make_working_copy(source, *, face_budget=mesh_asset.DEFAULT_WORK_FACES, uv_method='SMART'):
    if source.type != 'MESH' or bpy.context.mode != 'OBJECT':
        raise ValueError('工作副本需要物体模式网格')
    if type(face_budget) is not int or not 4 <= face_budget <= mesh_asset.WORK_FACES:
        raise ValueError('工作网格面数预算无效')
    if uv_method not in {'SMART', 'UNWRAP'}:
        raise ValueError('UV 方法无效')
    if len(source.data.uv_layers) >= mesh_asset.MAX_UV:
        raise ValueError('UV 层已满，无法新增工作 UV')
    context = bpy.context
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    started = time.perf_counter()
    work = data = None
    try:
        context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
        data = bpy.data.meshes.new_from_object(source.evaluated_get(depsgraph),
            preserve_all_data_layers=True, depsgraph=depsgraph)
        data['isb_owned_mesh'] = True
        work = bpy.data.objects.new('ISB Working Copy', data)
        context.collection.objects.link(work)
        work.matrix_world = source.matrix_world.copy()
        work['isb_owned_object'] = True
        for obj in selected: obj.select_set(False)
        work.select_set(True); context.view_layer.objects.active = work
        triangulate = work.modifiers.new('ISB Triangulate', 'TRIANGULATE')
        triangulate.quad_method = 'FIXED'; triangulate.ngon_method = 'BEAUTY'
        if hasattr(triangulate, 'keep_custom_normals'): triangulate.keep_custom_normals = True
        bpy.ops.object.modifier_apply(modifier=triangulate.name)
        original_faces = len(work.data.polygons)
        native_progress.report('减面')
        for attempt in range(3):
            count = len(work.data.polygons)
            if count <= face_budget: break
            modifier = work.modifiers.new('ISB Decimate', 'DECIMATE')
            modifier.decimate_type = 'COLLAPSE'; modifier.use_collapse_triangulate = True
            modifier.ratio = max(.00001, (face_budget - 1) / count)
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        if len(work.data.polygons) > face_budget or len(work.data.vertices) > mesh_asset.WORK_VERTICES:
            raise ValueError('减面结果超过工作网格预算')
        # Marching cubes can leave nearly coincident edges which collapse in
        # float32 UV packing. Clean only the owned work mesh at relative scale.
        before_cleanup = len(work.data.polygons)
        bounds = np.empty(len(work.data.vertices)*3, np.float32)
        work.data.vertices.foreach_get('co', bounds); bounds = bounds.reshape(-1,3)
        tolerance = max(float(np.linalg.norm(np.ptp(bounds, axis=0))) * 1e-6, 1e-9)
        bm = bmesh.new()
        try:
            bm.from_mesh(work.data)
            bmesh.ops.dissolve_degenerate(bm, dist=tolerance, edges=list(bm.edges))
            bmesh.ops.triangulate(bm, faces=[face for face in bm.faces if len(face.verts) != 3],
                                  quad_method='FIXED', ngon_method='BEAUTY')
            bm.normal_update(); bm.to_mesh(work.data)
        finally:
            bm.free()
        # Decimate can leave duplicate triangles. Remove them on this owned
        # copy before UV/baking, so glTF validation cannot change it on export.
        work.data.validate(clean_customdata=False)
        work.data.update()
        layer = work.data.uv_layers.new(name='ISBWorkUV', do_init=False)
        work.data.uv_layers.active = layer; layer.active_render = True
        uv_name = str(layer.name)
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        native_progress.report('展开 UV')
        if uv_method == 'SMART':
            bpy.ops.uv.smart_project(angle_limit=math.radians(45), island_margin=0.,
                                    area_weight=0, correct_aspect=True, scale_to_bounds=False)
        else:
            bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=0.)
        native_progress.report('排列 UV')
        # Fractional spacing stays about two texels at 2K. Scaled margins
        # accumulated across thousands of tiny islands can consume the atlas.
        bpy.ops.uv.pack_islands(rotate=True, margin_method='FRACTION', margin=.001)
        bpy.ops.object.mode_set(mode='OBJECT')
        if not all(len(p.vertices) == 3 for p in work.data.polygons):
            raise ValueError('工作网格没有完成三角化')
        uv = np.empty(len(work.data.loops)*2, np.float32)
        work.data.uv_layers[uv_name].data.foreach_get('uv', uv)
        uv = uv.reshape(-1,3,2)
        a, b = uv[:,1]-uv[:,0], uv[:,2]-uv[:,0]
        small = np.flatnonzero(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]) < 1e-11)
        # Float32 atlas slivers grow with mesh size. Keep a bounded fraction,
        # rather than rejecting a valid million-face mesh at a fixed 128 faces.
        sliver_limit=max(128,min(2048,len(uv)//1000))
        if len(small) > sliver_limit:
            raise ValueError('工作 UV 退化面过多，请检查输入网格')
        if len(small):
            # Float32 packing can erase subpixel slivers. Give only those faces
            # distinct charts in a reserved strip; all other layers stay intact.
            uv[:,:,1] *= .94
            a,b=uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]
            small=np.flatnonzero(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])<1e-11)
            if len(small)>sliver_limit:raise ValueError('预留 UV 区后退化面过多')
            columns = min(32, len(small)); rows = math.ceil(len(small)/columns)
            for offset, face in enumerate(small):
                x, y = offset % columns, offset // columns
                left, right = (x+.2)/columns, (x+.8)/columns
                bottom, top = .94+(y+.2)*.06/rows, .94+(y+.8)*.06/rows
                uv[face] = [(left,bottom),(right,bottom),(left,top)]
            work.data.uv_layers[uv_name].data.foreach_set('uv',uv.ravel())
            a,b=uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]
            if np.any(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])<1e-11):
                raise ValueError('工作 UV 微面修复失败')
        try:
            from . import view_projection
        except ImportError:
            import view_projection
        counts=np.zeros(1024*1024,np.uint16)
        for pixels,_,_ in view_projection.raster_batches(uv,None,(1024,1024)):
            np.add.at(counts,pixels,1)
        overlap=dict(resolution=1024,overlap_pixels=int(np.count_nonzero(counts>1)),
                     occupied_pixels=int(np.count_nonzero(counts)))
        return work, dict(source_evaluated_faces=original_faces, working_faces=len(work.data.polygons),
            working_vertices=len(work.data.vertices), face_budget=face_budget,
            topology_changed=original_faces != len(work.data.polygons),
            degenerate_faces_removed=before_cleanup-len(work.data.polygons), cleanup_distance=tolerance,
            subpixel_uv_charts=len(small),subpixel_uv_limit=sliver_limit, reserved_uv_strip=.06 if len(small) else 0.,
            transferred_uv_layers=[uv.name for uv in source.data.uv_layers],
            transferred_layers_interpolated=original_faces != len(work.data.polygons),
            uv_area_fraction=float(np.abs((uv[:,1,0]-uv[:,0,0])*(uv[:,2,1]-uv[:,0,1])
                -(uv[:,1,1]-uv[:,0,1])*(uv[:,2,0]-uv[:,0,0])).sum()/2),
            uv_margin_fraction=.001,
            uv_angle_degrees=45 if uv_method=='SMART' else None,uv_overlap=overlap,
            uv_set=uv_name, uv_method=uv_method, seconds=time.perf_counter() - started,
            blender=bpy.app.version_string, source_mutated=False)
    except BaseException:
        if work is not None and work.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
        if work is not None:
            bpy.data.objects.remove(work, do_unlink=True)
            work = None
        if data is not None and data.users == 0: bpy.data.meshes.remove(data)
        raise
    finally:
        if work is not None and work.name in bpy.data.objects:
            work.select_set(False)
        for obj in selected: obj.select_set(True)
        context.view_layer.objects.active = active


def object_from_mesh(value, material_count):
    data = bpy.data.meshes.new('ISB Stage Source')
    mesh_rna.fill_triangles(data, value['vertices'], value['faces'])
    for name, uv in value['uv_sets'].items():
        data.uv_layers.new(name=name).data.foreach_set('uv', uv.ravel())
    for index in range(material_count):
        data.materials.append(bpy.data.materials.new('ISB Stage Material ' + str(index)))
    data.polygons.foreach_set('material_index', value['material_indices'])
    if 'colors' in value:
        colors = value['colors']
        if colors.shape[1] == 3: colors = np.column_stack((colors, np.ones(len(colors), np.float32)))
        data.color_attributes.new(name='ISB Stage Color', type='FLOAT_COLOR', domain='POINT').data.foreach_set('color', colors.ravel())
    data.polygons.foreach_set('use_smooth', np.ones(len(data.polygons), bool))
    data.update()
    if 'normals' in value:
        data.normals_split_custom_set(value['normals'].reshape(-1, 3))
    obj = bpy.data.objects.new('ISB Stage Source', data); bpy.context.collection.objects.link(obj)
    return obj


def mesh_from_object(obj):
    data = obj.data
    vertices = np.empty(len(data.vertices) * 3, np.float32); data.vertices.foreach_get('co', vertices)
    faces = np.empty(len(data.loops), np.int32); data.loops.foreach_get('vertex_index', faces)
    indices = np.empty(len(data.polygons), np.int32); data.polygons.foreach_get('material_index', indices)
    if not all(len(p.vertices) == 3 for p in data.polygons): raise ValueError('资产要求三角工作网格')
    uv_sets = {}
    for layer in data.uv_layers:
        uv = np.empty(len(data.loops) * 2, np.float32); layer.data.foreach_get('uv', uv)
        uv_sets[layer.name] = uv.reshape(-1, 3, 2)
    result = dict(vertices=vertices.reshape(-1, 3), faces=faces.reshape(-1, 3),
                  material_indices=indices, uv_sets=uv_sets)
    normals = np.empty(len(data.corner_normals)*3, np.float32)
    data.corner_normals.foreach_get('vector', normals)
    normals = normals.reshape(-1,3,3)
    lengths = np.linalg.norm(normals,axis=2)
    missing = lengths < 1e-6
    if np.any(missing):
        triangles = result['vertices'][result['faces']]
        flat = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        flat_lengths = np.linalg.norm(flat,axis=1)
        if np.any(flat_lengths[np.any(missing,axis=1)] < 1e-15):
            raise ValueError('工作网格存在零面积面')
        flat /= np.maximum(flat_lengths[:,None],1e-15)
        normals[missing] = np.repeat(flat[:,None,:],3,axis=1)[missing]
    result['normals'] = normals
    color = data.color_attributes.get('ISB Stage Color')
    if color is not None:
        if color.domain != 'POINT': raise ValueError('工作顶点色域改变')
        values = np.empty(len(data.vertices) * 4, np.float32); color.data.foreach_get('color', values)
        result['colors'] = np.clip(values.reshape(-1, 4), 0, 1)
    return result


def process_mesh(manifest, destination, *, face_budget=mesh_asset.DEFAULT_WORK_FACES, uv_method='SMART', refinement=None, detail_parent=None):
    manifest = mesh_asset.no_links(manifest)
    if detail_parent is not None:
        try:
            from . import native_shape
        except ImportError:
            import native_shape
        manifest = native_shape.transfer_detail(detail_parent, manifest, Path(destination).parent/'intact-detail', face_budget=face_budget)
    if refinement is not None:
        try:
            from . import native_shape
        except ImportError:
            import native_shape
        manifest=native_shape.correct(manifest,Path(destination).parent/'structure',refinement)
    info = mesh_asset.read_stage(manifest)
    source_materials = info.get('source_materials', info['materials'])
    source = object_from_mesh(info['source'], len(source_materials))
    if detail_parent is not None and len(source.data.polygons) <= face_budget and 'ISBWorkUV' in source.data.uv_layers:
        # Midpoint subdivision preserves the parent charts exactly. Re-unwrapping
        # hundreds of thousands of detail triangles is unnecessary for bounded
        # displacement and would discard the verified parent atlas.
        work = source
        report = dict(working_faces=len(work.data.polygons), working_vertices=len(work.data.vertices),
                      face_budget=face_budget, uv_set='ISBWorkUV', uv_method='INHERITED_SUBDIVISION',
                      source_mutated=False)
        # Native PBR atlases can contain a few zero-area slivers. Preserve the
        # chart layout and reserve a narrow strip for just those triangles so
        # the normal/base preparation stage remains valid for later Repaint.
        layer = work.data.uv_layers['ISBWorkUV']
        uv = np.empty(len(work.data.loops)*2, np.float32)
        layer.data.foreach_get('uv',uv);uv = uv.reshape(-1,3,2)
        a,b = uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]
        small = np.flatnonzero(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]) < 1e-11)
        limit = max(128,min(2048,len(uv)//1000))
        if len(small)>limit:raise ValueError('原模型 UV 退化面过多，不能可靠转移细节')
        if len(small):
            uv[:,:,1] *= .94
            columns=min(32,len(small));rows=math.ceil(len(small)/columns)
            for offset,face in enumerate(small):
                x,y=offset%columns,offset//columns
                uv[face]=[((x+.2)/columns,.94+(y+.2)*.06/rows),
                          ((x+.8)/columns,.94+(y+.2)*.06/rows),
                          ((x+.2)/columns,.94+(y+.8)*.06/rows)]
            layer.data.foreach_set('uv',uv.ravel())
        report.update(subpixel_uv_charts=len(small),reserved_uv_strip=.06 if len(small) else 0.)
    else:
        work, report = make_working_copy(source, face_budget=face_budget, uv_method=uv_method)
    working = mesh_from_object(work)
    old_normals = np.empty(len(work.data.corner_normals)*3, np.float32)
    work.data.corner_normals.foreach_get('vector', old_normals)
    report['zero_corner_normals_repaired'] = int(np.sum(np.linalg.norm(old_normals.reshape(-1,3),axis=1) < 1e-6))
    work.data.normals_split_custom_set(working['normals'].reshape(-1,3))
    native_progress.report('保存工作网格')
    provenance = dict(info['provenance'], work_mesh=report)
    bake_source = info['source']
    if info['provenance'].get('detail_transfer',{}).get('method') == 'bounded_geometry_transfer':
        # Detail is already real geometry on the intact surface. Baking against
        # the pre-cleanup surface can hit coincident/reversed triangles and
        # reintroduce Hi3D artifacts as tangent normals. Use the final surface.
        bake_source = working
        provenance['detail_transfer'] = dict(provenance['detail_transfer'], bake_source='final_working_surface')
    path = mesh_asset.write_asset(destination, source=bake_source, working=working,
        materials=source_materials, source_materials=source_materials,
        resources={key: manifest.parent / entry['file'] for key, entry in info['resources'].items()},
        provenance=provenance, coordinates=info['coordinates'], asset_id=info['asset_id'],
        parent_revision_id=info['revision_id'])
    # The temporary project is owned by this stage and never reads a user's blend.
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(destination).parent / 'stage.blend'))
    return path


def main():
    args = sys.argv[sys.argv.index('--') + 1:]
    if len(args) != 1 or not bpy.app.background or bpy.app.online_access:
        raise ValueError('阶段必须在独立离线后台 Blender 中运行')
    request_path = mesh_asset.no_links(args[0])
    request = mesh_asset.json_file(request_path)
    if request.get('operation') not in {'mesh_uv', 'appearance', 'structure'}: raise ValueError('未知原生阶段')
    destination = mesh_asset.no_links(request['destination'])
    if not destination.is_relative_to(request_path.parent): raise ValueError('输出越出阶段目录')
    for obj in list(bpy.data.objects): bpy.data.objects.remove(obj, do_unlink=True)
    if request['operation'] == 'structure':
        import native_shape
        output = native_shape.process(request['input'], destination, **request.get('settings', {}))
    elif request['operation'] == 'appearance':
        import native_bake
        output = native_bake.bake_asset(request['input'], destination, **request.get('settings', {}))
    else:
        output = process_mesh(request['input'], destination, **request.get('settings', {}))
    result = dict(manifest=str(output), sha256=mesh_asset.sha256(output), blender=bpy.app.version_string)
    temporary = request_path.parent / ('response.' + uuid.uuid4().hex + '.part')
    temporary.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    temporary.replace(request_path.parent / 'response.json')


if __name__ == '__main__': main()
