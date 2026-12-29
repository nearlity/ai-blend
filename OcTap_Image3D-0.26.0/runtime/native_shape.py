"""Structural revision creation inside the owned headless Blender."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
try:
    from . import mesh_asset, shape_refinement, native_progress
except ImportError:
    import mesh_asset, shape_refinement, native_progress


def detail_surface(base, refined, *, face_budget=1500000):
    """Bounded displacement with the input connectivity, including its holes.

    Only geometrically close, similarly oriented Hi3D samples contribute.
    Smoothing affects the displacement, never the undisplaced input surface.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    positions = np.asarray(base['vertices'], dtype=np.float32).copy()
    faces = np.asarray(base['faces'], dtype=np.int32).copy()
    uv_sets = {name: uv.copy() for name, uv in base.get('uv_sets', {}).items()}
    subdivisions = 0
    while len(faces)*4 <= min(face_budget, 1500000) and subdivisions < 2:
        edges, inverse = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
                                   axis=0, return_inverse=True)
        mid = inverse.reshape(-1, 3)+len(positions)
        positions = np.concatenate([positions, positions[edges].mean(axis=1)])
        for name, uv in uv_sets.items():
            mids = uv[:, [[0, 1], [1, 2], [2, 0]]].mean(axis=2)
            uv_sets[name] = np.concatenate([np.stack([uv[:, 0], mids[:, 0], mids[:, 2]], 1),
                np.stack([mids[:, 0], uv[:, 1], mids[:, 1]], 1),
                np.stack([mids[:, 2], mids[:, 1], uv[:, 2]], 1), mids])
        faces = np.concatenate([np.stack([faces[:, 0], mid[:, 0], mid[:, 2]], 1),
                                np.stack([mid[:, 0], faces[:, 1], mid[:, 1]], 1),
                                np.stack([mid[:, 2], mid[:, 1], faces[:, 2]], 1), mid])
        subdivisions += 1
    count = len(positions)
    normals = np.zeros_like(positions)
    triangles = positions[faces]
    flat = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    for column in range(3):
        np.add.at(normals, faces[:, column], flat)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    diagonal = float(np.linalg.norm(np.ptp(positions, axis=0)))
    radius = max(diagonal*.012, 1e-10)
    bvh = BVHTree.FromPolygons(refined['vertices'].tolist(), refined['faces'].tolist(), all_triangles=True)
    delta = np.zeros(count, np.float32)
    confidence = np.zeros(count, np.float32)
    for index, point in enumerate(positions):
        co, direction = Vector(point), Vector(normals[index])
        hit, normal, _, distance = bvh.find_nearest(co, radius)
        if hit is None:
            continue
        agreement = max(0., min(1., (normal.dot(direction)-.5)/.35))
        confidence[index] = max(0., 1.-(distance/radius)**2)*agreement
        delta[index] = max(-radius*.6, min(radius*.6, (hit-co).dot(direction)))*confidence[index]
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    degree = np.bincount(edges.ravel(), minlength=count)
    for _ in range(2):
        total = (np.bincount(edges[:, 0], weights=delta[edges[:, 1]], minlength=count)
                 + np.bincount(edges[:, 1], weights=delta[edges[:, 0]], minlength=count))
        delta = .65*delta+.35*total/np.maximum(degree, 1)
    # Unobserved or reversed samples remain exactly on the input surface.
    delta[confidence == 0] = 0
    # Even a small world-space displacement can fold tiny triangles. Reduce
    # offending vertices against the unchanged parent triangles before baking;
    # otherwise outward-visible folds get rejected by every texture camera.
    base_cross = flat
    base_area = np.linalg.norm(base_cross, axis=1)
    limited = np.zeros(count, bool)
    for attempt in range(14):
        candidate = positions+normals*delta[:, None]
        tri = candidate[faces]
        cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        area = np.linalg.norm(cross, axis=1)
        dot = np.einsum('ij,ij->i', cross, base_cross)
        bad = (dot < .35*area*base_area) | (area < .2*base_area)
        if not bad.any():break
        affected = np.unique(faces[bad])
        limited[affected] = True
        if attempt < 10:delta[affected] *= .5
        else:delta[affected] = 0
    if bad.any():
        # This is a protection failure, never an excuse to export folded detail.
        raise ValueError('细节转移后仍有翻折面，已保留原模型')
    surface = dict(vertices=(positions+normals*delta[:, None]).astype('<f4'), faces=faces.astype('<i4'),
                   material_indices=np.zeros(len(faces), np.int32))
    surface['uv_sets'] = uv_sets or {'UVMap': np.clip(surface['vertices'][:, :2]+.5, 0, 1)[faces]}
    return surface, dict(method='bounded_geometry_transfer', subdivisions=subdivisions,
        original_faces=len(base['faces']), output_faces=len(faces), vertices=count,
        accepted_vertices=int(np.count_nonzero(confidence > .1)),
        max_displacement=float(np.max(np.abs(delta))), distance_limit=radius,
        fold_limited_vertices=int(limited.sum()), folded_faces_after=int(bad.sum()),
        body_connectivity_preserved=True, note='Hi3D surface loss; intact input used for unobserved regions')


def transfer_detail(parent, manifest, destination, *, face_budget=1500000):
    parent, manifest = mesh_asset.no_links(parent), mesh_asset.no_links(manifest)
    base, refined = mesh_asset.read_asset(parent), mesh_asset.read_stage(manifest)
    native_progress.report('保留完整表面并转移细节')
    surface, report = detail_surface(base['working'], refined['source'], face_budget=face_budget)
    report['parent_revision_id'] = base['revision_id']
    return mesh_asset.write_asset(destination, source=surface, working=None,
        materials=[dict(base_color=[.7, .7, .7, 1.], roughness=.5)],
        resources={k: manifest.parent/e['file'] for k, e in refined['resources'].items()},
        provenance=dict(refined['provenance'], detail_transfer=report), coordinates=base['coordinates'],
        asset_id=base['asset_id'], parent_revision_id=base['revision_id'])


def inner_core(info, manifest):
    entry=info['resources'].get('input_front')
    if not entry:return None
    try:
        from .native_view_texture import image_pixels
        from ..geometry.body_parts import attached_ball_core
    except ImportError:
        from native_view_texture import image_pixels
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from geometry.body_parts import attached_ball_core
    mask=image_pixels(manifest.parent/entry['file'])[:,:,3]>.5
    core=attached_ball_core(mask)
    if core is None:return None
    y,x=np.nonzero(mask);cy,cx=np.nonzero(core)
    v=info['source']['vertices'];low,high=np.quantile(v,(.001,.999),axis=0)
    scale=min((high[0]-low[0])/np.ptp(x),(high[1]-low[1])/np.ptp(y))
    center_x=low[0]+(cx.mean()-x.min())*scale
    center_y=low[1]+(cy.mean()-y.min())*scale
    radius=(np.ptp(cx)+np.ptp(cy))*.25*scale
    if not .13<radius/max(high[0]-low[0],high[1]-low[1])<.4:return None
    return center_x,center_y,radius


def correct(manifest,destination,options):
    manifest=mesh_asset.no_links(manifest);info=mesh_asset.read_stage(manifest)
    value=shape_refinement.settings(options)
    base=dict(path=str(manifest),sha256=mesh_asset.sha256(manifest),revision_id=info['revision_id'])
    source=info['source']
    native_progress.report('修正主体形状')
    try:
        from . import shape_evidence, native_cavity
        from .native_view_texture import image_pixels
    except ImportError:
        import shape_evidence, native_cavity
        from native_view_texture import image_pixels
    requested=value['kind'];evidence=None
    entry=info['resources'].get('input_front')
    if requested=='AUTO' and entry:
        evidence=shape_evidence.classify(source['vertices'],image_pixels(manifest.parent/entry['file']))
        value=dict(value,kind=evidence['kind'])
    core=inner_core(info,manifest) if value['kind']=='SPHERE' else None
    parts=None
    resources={k:manifest.parent/e['file'] for k,e in info['resources'].items()}
    if value['kind']=='SPHERE' and core and value['strength']>0:
        try:
            from . import native_sphere,spherical_parts
        except ImportError:
            import native_sphere,spherical_parts
        native_progress.report('分别修圆球壳与内球')
        parts=native_sphere.deform(source,len(info.get('source_materials',info['materials'])),core,value['strength'])
    if parts is not None:
        source,report=parts;vertices=source['vertices']
        original=resources.get('original_front')
        fill=None
        if original and 'input_front' in resources:
            rgba=image_pixels(resources['input_front']);original_rgba=image_pixels(original)
            fill=spherical_parts.interior_mask(rgba,original_rgba)
        if fill is not None and value['strength']>=.99:
            native_progress.report('恢复球壳后侧与内壁')
            try:
                from . import native_surface
            except ImportError:
                import native_surface
            tile=native_surface.make_tile(source['vertices'],report,rgba)
            source,rear=native_sphere.rear_shell(source,len(info.get('source_materials',info['materials'])),report,tile)
            report['rear_shell']=rear;vertices=source['vertices']
            if rear['applied']:
                import bpy,uuid
                scratch=Path(destination).parent/('cavity-'+uuid.uuid4().hex+'.png');scratch.parent.mkdir(parents=True,exist_ok=True)
                rgba[fill]=original_rgba[fill]
                image=bpy.data.images.new('ISB Cavity Foreground',width=rgba.shape[1],height=rgba.shape[0],alpha=True)
                try:
                    image.colorspace_settings.name='Non-Color';image.pixels.foreach_set(rgba.astype(np.float32).ravel());image.update()
                    image.file_format='PNG';image.filepath_raw=str(scratch);image.save()
                finally:bpy.data.images.remove(image)
                resources['input_front']=scratch
                if tile is not None:
                    tile_path=scratch.with_name('surface-'+uuid.uuid4().hex+'.png')
                    image=bpy.data.images.new('ISB Shell Surface',width=tile.shape[1],height=tile.shape[0],alpha=True)
                    try:
                        image.colorspace_settings.name='Non-Color';image.alpha_mode='CHANNEL_PACKED'
                        image.pixels.foreach_set(tile.astype(np.float32).ravel());image.update()
                        image.file_format='PNG';image.filepath_raw=str(tile_path);image.save()
                    finally:bpy.data.images.remove(image)
                    resources['shell_surface_tile']=tile_path
                report.update(topology_preserved=False,recovered_cavity_pixels=int(fill.sum()))
    else:
        vertices,report=shape_refinement.refine(source['vertices'],source['faces'],value,core=None)
    if value['kind']=='SPHERE' and core and value['strength']>0:
        try:
            from . import native_sphere
        except ImportError:
            import native_sphere
        native_progress.report('独立校正内球正面曲率')
        source,core_report=native_sphere.correct_core(dict(source,vertices=vertices.astype('<f4')),core,value['strength'])
        vertices=source['vertices'];report['core_front_correction']=core_report
        if core_report.get('applied') and value['strength']>=.99 and all(k in resources for k in ('input_front','original_front')):
            try:
                from . import spherical_parts
            except ImportError:
                import spherical_parts
            # Earlier rear-wall recovery may already have filled this output
            # mask. Use the immutable original preparation as evidence.
            cavity=spherical_parts.interior_mask(image_pixels(manifest.parent/info['resources']['input_front']['file']),image_pixels(resources['original_front']))
            if cavity is not None:
                native_progress.report('分离内球与球壳的窄连接')
                source,clearance=native_sphere.core_clearance(source,len(info.get('source_materials',info['materials'])),core,core_report)
                vertices=source['vertices'];report.update(core_clearance=clearance,topology_preserved=False)
    report.update(requested=requested,evidence=evidence)
    report['dimensions_after']=np.ptp(vertices,axis=0).tolist()
    report.update(base=base,inner_core_candidate=list(core) if core else None)
    source=dict(source,vertices=vertices.astype('<f4'));source.pop('normals',None)
    materials=deepcopy(info.get('source_materials',info['materials']))
    for material in materials:material.get('textures',{}).pop('normal',None)
    if value['kind']=='ROUND' and value['strength']>0 and (evidence is None or evidence.get('mouth_supported')):
        cavity=shape_evidence.vessel_cavity(vertices)
        if cavity:
            native_progress.report('构建罐口与内壁')
            source,cavity_report=native_cavity.open_vessel(source,len(materials),cavity)
            report['cavity']=cavity_report
            if cavity_report['applied']:
                # No unknown interior detail is implied: a simple editable wall.
                material=deepcopy(materials[0]);material.pop('textures',None)
                material.update(name='Vessel Interior',vertex_color=False,roughness=.65)
                materials.append(material)
                report.update(applied=True,topology_preserved=False)
    return mesh_asset.write_asset(destination,source=source,working=None,materials=materials,
        resources=resources,
        provenance=dict(info['provenance'],structure=report),coordinates=info['coordinates'],
        asset_id=info['asset_id'],parent_revision_id=info['revision_id'])


def original(manifest):
    info=mesh_asset.read_stage(manifest)
    base=info['provenance'].get('structure',{}).get('base')
    if not base:return Path(manifest)
    try:
        from .data_paths import resolve_saved
    except ImportError:
        from data_paths import resolve_saved
    path=resolve_saved(base['path'])
    if mesh_asset.sha256(path)!=base['sha256']:raise ValueError('原始结果已改变，无法恢复')
    original_info=mesh_asset.read_stage(path)
    if original_info['asset_id']!=info['asset_id'] or original_info['revision_id']!=base['revision_id']:
        raise ValueError('原始结果身份不匹配')
    return path


def process(manifest,destination,*,kind='AUTO',strength=1.,face_budget=100000,resolution=2048,texture=True):
    try:
        from . import native_mesh,native_bake
    except ImportError:
        import native_mesh,native_bake
    incoming=mesh_asset.read_asset(manifest)
    base=original(manifest)
    if kind=='OFF':
        raw=mesh_asset.read_stage(base)
        if raw.get('working') is not None:
            return mesh_asset.write_asset(destination,source=raw['source'],working=raw['working'],
                materials=raw['materials'],source_materials=raw.get('source_materials'),
                resources={k:base.parent/e['file'] for k,e in raw['resources'].items()},
                provenance=dict(raw['provenance'],structure=dict(requested='OFF',resolved='OFF',applied=False,
                    base=dict(path=str(base),sha256=mesh_asset.sha256(base),revision_id=raw['revision_id']))),
                coordinates=raw['coordinates'],asset_id=incoming['asset_id'],parent_revision_id=incoming['revision_id'])
    directory=Path(destination).parent
    refined=correct(base,directory/'corrected',dict(kind=kind,strength=strength))
    work=native_mesh.process_mesh(refined,directory/'working',face_budget=face_budget)
    info=mesh_asset.read_asset(work)
    if texture:
        final=native_bake.bake_asset(work,directory/'textured',resolution=resolution,uv_set='ISBWorkUV',
            channels=['base_color','normal'],multiview=bool(info['provenance'].get('views')))
        info=mesh_asset.read_asset(final);path=Path(final)
    else:path=Path(work)
    return mesh_asset.write_asset(destination,source=info['source'],working=info['working'],
        materials=info['materials'],source_materials=info.get('source_materials'),
        resources={k:path.parent/e['file'] for k,e in info['resources'].items()},
        provenance=dict(info['provenance'],structure_parent_revision=incoming['revision_id']),
        coordinates=info['coordinates'],asset_id=incoming['asset_id'],parent_revision_id=incoming['revision_id'])
