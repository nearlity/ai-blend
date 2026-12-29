"""Body preparation and atomic rebuilds; operator state lives in body_ops.

The host namespace is passed at each call so public monkeypatch hooks and
transaction guards keep their original binding and lifecycle.
"""
def _mesh(host, result, materials, params):
    bpy = host['bpy']
    np = host['np']
    vertices = np.asarray(result['vertices'], dtype=np.float64)
    uv = np.asarray(result['uv'], dtype=np.float64)
    faces, surface = result['faces'], np.asarray(result['surface'], dtype=np.int32)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not 4 <= len(vertices) <= 32768
            or uv.shape != (len(vertices), 2) or not np.isfinite(vertices).all()
            or not np.isfinite(uv).all() or np.any((uv < 0) | (uv > 1))
            or len(surface) != len(faces) or not len(faces) or np.any((surface < 0) | (surface > 2))):
        raise ValueError('体块网格数据无效')
    if any(len(face) < 3 or any(not 0 <= index < len(vertices) for index in face) for face in faces):
        raise ValueError('体块面索引无效')
    mesh = bpy.data.meshes.new('ISB Body')
    try:
        mesh['isb_owned_mesh'] = True
        mesh.from_pydata(vertices.tolist(), [], faces)
        for material in materials:
            mesh.materials.append(material)
        layer = mesh.uv_layers.new(name='UVMap')
        indices = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get('vertex_index', indices)
        layer.data.foreach_set('uv', uv[indices].ravel())
        if 'color_loop_uv' in result:
            color = np.asarray(result['color_loop_uv'], dtype=float)
            if color.shape != (len(mesh.loops), 2) or not np.isfinite(color).all() or np.any((color < 0) | (color > 1)):
                raise ValueError('颜色贴图坐标无效')
            layer = mesh.uv_layers.new(name='ISBColorUV')
            layer.data.foreach_set('uv', color.ravel())
            mesh.uv_layers.active = mesh.uv_layers['UVMap']
        if 'normal_valid' in result:
            valid = np.asarray(result['normal_valid'], dtype=float)
            if valid.shape != (len(faces),) or not np.isfinite(valid).all() or np.any((valid < 0) | (valid > 1)):
                raise ValueError('法线有效区域无效')
            tags = mesh.attributes.new('isb_normal_valid', 'FLOAT', 'FACE')
            tags.data.foreach_set('value', valid)
        if 'part_tags' in result:
            part_tags = np.asarray(result['part_tags'], np.int32)
            if part_tags.shape != (len(faces),) or np.any(part_tags < 0):
                raise ValueError('分件标记无效')
            tags = mesh.attributes.new('isb_body_part', 'INT', 'FACE')
            tags.data.foreach_set('value', part_tags)
        if 'face_regions' in result:
            tags = mesh.attributes.new('isb_color_region', 'INT', 'FACE')
            tags.data.foreach_set('value', np.asarray(result['face_regions'], dtype=np.int32))
        tags = mesh.attributes.new('isb_surface', 'INT', 'FACE')
        tags.data.foreach_set('value', surface)
        pure = params['back_mode'] == 'PURE' and len(materials) >= 2
        indices=(surface == 1) if pure else np.zeros(len(faces),bool)
        plain=np.asarray(result.get('plain_surface',np.zeros(len(faces),bool)),bool)
        if plain.shape!=(len(faces),):raise ValueError('内壁材质范围无效')
        if len(materials)>=2:indices|=plain
        mesh.polygons.foreach_set('material_index',indices.astype(np.int32))
        mesh.polygons.foreach_set('use_smooth', np.asarray(result.get('face_smooth',
            np.full(len(faces), result.get('stats', {}).get('kind', params['kind']) in {'ROUND', 'CYLINDER', 'CONE', 'SPHERE'}, dtype=bool)), dtype=bool))
        mesh.update()
        return mesh
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise


def _prepare_steps(host, image, path, values, width, height, threshold, payload):
    _analysis = host['_analysis']
    _build_geometry = host['_build_geometry']
    """Prepare arrays in bounded stages; original Blender IDs stay untouched."""
    yield dict(percent=0, stage='读取轮廓')
    analysis = _analysis(image, path, values['kind'], threshold)
    rgb = None
    if values['model_correction']:
        from .shape_ops import image_pixels
        rgb = image_pixels(image)
    yield dict(percent=5, stage='构建形状')
    result, fit, analysis = _build_geometry(analysis, values, width, height, payload, rgb=rgb)
    prepared = dict(result=result, fit=fit, analysis=analysis, payload=payload, values=values, atlas=None)
    if result is not None:
        from .body_textures import prepare_body_atlas_steps
        steps = prepare_body_atlas_steps(image, analysis, result, width=width, height=height,
            fit=fit, payload=payload, parameters=values)
        while True:
            try:
                step = next(steps)
            except StopIteration as done:
                prepared['atlas'] = done.value
                break
            yield dict(percent=10 + 85 * step['completed'] / max(1, step['total']), stage='展开贴图')
    yield dict(percent=98, stage='准备提交')
    return prepared


def prepare_create_steps(host, context, reference, path_uv, kind='AUTO', params=None, depth=None,
                         alpha_threshold=None, fine_outline=None, thickness=.06):
    DEFAULTS = host['DEFAULTS']
    _body_payload = host['_body_payload']
    _prepare_steps = host['_prepare_steps']
    decode_path = host['decode_path']
    encode_path = host['encode_path']
    validate_parameters = host['validate_parameters']
    from .ai_jobs import preferences
    from .shape_ops import reference_frame
    prefs = preferences()
    threshold = prefs.alpha_threshold if alpha_threshold is None else alpha_threshold
    fine_outline = prefs.fine_outline if fine_outline is None else fine_outline
    values = dict(DEFAULTS, kind=kind, edge_length=prefs.edge_length,
                  depth_assist=getattr(prefs, 'body_depth_assist', 'AUTO'))
    if kind == 'SQUARE':
        values['segments'] = 4
    values.update(params or {})
    values = validate_parameters(values)
    width, height, matrix = reference_frame(reference)
    path = decode_path(encode_path(path_uv))
    payload = _body_payload(depth, values['kind'])
    prepared = yield from _prepare_steps(reference.data, path, values, width, height, threshold, payload)
    prepared.update(alpha_threshold=threshold, fine_outline=fine_outline,
                    width=width, height=height, matrix=matrix, thickness=thickness)
    return prepared


def prepare_rebuild_steps(host, obj, values, depth=None):
    _applied_parameters_match = host['_applied_parameters_match']
    _body_payload = host['_body_payload']
    _editable = host['_editable']
    _prepare_steps = host['_prepare_steps']
    _same_inputs = host['_same_inputs']
    decode_path = host['decode_path']
    json = host['json']
    mesh_signature = host['mesh_signature']
    parameters = host['parameters']
    validate_parameters = host['validate_parameters']
    _editable(obj)
    values = validate_parameters(values)
    current = parameters(obj)
    if values == current and depth is None and _same_inputs(obj) and _applied_parameters_match(obj, values):
        return dict(cached=True)
    if values['model_correction'] != current['model_correction']:
        from .body_modes import saved, input_stamp
        target = saved(obj, values['model_correction'])
        changed = {key: value for key, value in values.items() if key != 'model_correction' and current[key] != value}
        if target is not None:
            if (not changed and depth is None and target['stamp'] == input_stamp(obj)
                    and target['signature'] == mesh_signature(target['mesh'])):
                return dict(cached=True)
            values = validate_parameters(dict(target['parameters'],
                model_correction=values['model_correction'], **changed))
    recipe = json.loads(obj['isb_body_recipe'])
    payload = _body_payload(depth, values['kind'])
    if payload is None and obj.get('isb_depth_asset'):
        from .body_depth_assets import load_payload
        payload = load_payload(obj)
    if payload is None and obj.get('isb_has_depth') and values['depth_assist'] == 'AUTO':
        raise ValueError('深度数据已丢失，请重新取深度')
    return (yield from _prepare_steps(obj.isb.source_image, decode_path(obj['isb_path_uv']), values,
        recipe['width'], recipe['height'], recipe['alpha_threshold'], payload))


def create_body(host, context, reference, path_uv, kind='AUTO', params=None, depth=None,
                alpha_threshold=None,fine_outline=None,prepared=None,thickness=.06,closure=False):
    BODY_ITEMS = host['BODY_ITEMS']
    DEFAULTS = host['DEFAULTS']
    _analysis = host['_analysis']
    _atlas = host['_atlas']
    _body_payload = host['_body_payload']
    _build_geometry = host['_build_geometry']
    _mesh = host['_mesh']
    _warnings = host['_warnings']
    _write_auto = host['_write_auto']
    _write_depth = host['_write_depth']
    _write_parameters = host['_write_parameters']
    bpy = host['bpy']
    decode_path = host['decode_path']
    encode_path = host['encode_path']
    json = host['json']
    mesh_signature = host['mesh_signature']
    time = host['time']
    uuid = host['uuid']
    validate_parameters = host['validate_parameters']
    """Create a body, a depth surface, or local volume through one AUTO entry."""
    from . import ai_jobs
    from .adapters.materials import create_body_material, create_side_material, copy_surface_controls
    from .shape_ops import reference_frame, shared_reference_image, image_pixels, side_color, create_shape, SHAPE_INFLATE
    from .image_ops import _remove_unused
    if context.mode != 'OBJECT':
        raise ValueError('请先回到物体模式')
    started = time.perf_counter()
    prefs = ai_jobs.preferences()
    alpha_threshold=prefs.alpha_threshold if alpha_threshold is None else alpha_threshold
    fine_outline=prefs.fine_outline if fine_outline is None else fine_outline
    values = dict(DEFAULTS, kind=kind, edge_length=prefs.edge_length,
                  depth_assist=getattr(prefs,'body_depth_assist','AUTO'))
    if kind == 'SQUARE':
        values['segments'] = 4
    values.update(params or {})
    values = validate_parameters(values)
    width, height, matrix = reference_frame(reference)
    path = decode_path(encode_path(path_uv))
    if values['kind'] == 'GENERATE':
        raise ValueError('请使用生成后端')
    if prepared is None:
        analysis = _analysis(reference.data, path, values['kind'], alpha_threshold)
        payload=_body_payload(depth, values['kind'])
        rgb=image_pixels(reference.data) if values['model_correction'] else None
        result,fit,analysis=_build_geometry(analysis,values,width,height,payload,rgb=rgb)
    else:
        result, fit, analysis, payload = (prepared[key] for key in ('result','fit','analysis','payload'))
        values = prepared['values']
        alpha_threshold, fine_outline = prepared['alpha_threshold'], prepared['fine_outline']
        width, height, matrix = prepared['width'], prepared['height'], prepared['matrix']
        thickness = prepared.get('thickness', thickness)
    if result is None:
        effective_thickness = min(100., thickness * values['depth_ratio'])
        strength = min(100., effective_thickness / .06)
        surface = analysis.get('auto_form', {}).get('strategy') == 'SURFACE'
        shape = ('FLAT' if depth is not None else 'SOLID') if surface else 'BALLOON'
        options = dict(terrain=True, terrain_preserve_alpha=True) if surface and depth is not None else {}
        obj = create_shape(context, reference, path, shape=shape, edge_length=values['edge_length'],
                           alpha_threshold=alpha_threshold, fine_outline=fine_outline,depth=depth,
                           thickness=effective_thickness,
                           inflate=0. if surface else min(100., SHAPE_INFLATE['BALLOON'] * strength),
                           depth_strength=strength, adaptive=True, closure=closure, **options)
        _write_auto(obj, analysis)
        obj['isb_body_requested_kind'] = values['kind']
        if 'auto_form' not in analysis:
            obj['isb_body_fallback'] = analysis.get('reason') or '自动：未识别，按鼓起'
        return obj
    source_regions = [str(value) for value in result.get('face_regions', [])]
    image = texture = mesh = obj = normal = None
    materials = []
    existing_images = {item.as_pointer() for item in bpy.data.images}
    existing_texts = {item.as_pointer() for item in bpy.data.texts}
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    try:
        image, source = shared_reference_image(reference.data)
        texture, layout = _atlas(image, analysis, result, width, height, fit, payload, values,
            prepared['atlas'] if prepared is not None else None)
        rect = (0., 0., 1., 1.)
        normal=depth.normal_image() if depth is not None else None
        materials.append(create_body_material(texture, rect, preserve=1. if prefs.preserve_image_colors else 0.,
            normal_image=normal,normal_rect=depth.uv_rect() if depth is not None else None,
            color_uv='ISBColorUV', normal_transform=layout['normal_transform'],
            normal_valid_attribute='isb_normal_valid'))
        materials.append(create_side_material(side_color(image_pixels(image), analysis['crop_pixels'], image)))
        copy_surface_controls(materials[0], materials[1])
        mesh = _mesh(result, materials, values)
        obj = bpy.data.objects.new('ISB ' + dict((item[0], item[1]) for item in BODY_ITEMS)[analysis['resolved_kind']], mesh)
        obj.matrix_world = matrix
        state = obj.isb
        state.managed = True
        state.geometry_type = 'BODY'
        state.schema_version = 2
        state.object_uuid = str(uuid.uuid4())
        state.source_image = image
        state.source_revision = 1
        state.source_hash, state.source_path = source['source_hash'], source['source_path']
        state.image_width, state.image_height = image.size
        state.height = state.applied_height = height
        state.mesh_signature = mesh_signature(mesh)
        obj['isb_body_version'] = 1
        obj['isb_source_reference'] = reference.name
        obj['isb_source_reference_object'] = reference
        obj['isb_path_uv'] = encode_path(path)
        obj['isb_body_recipe'] = json.dumps(dict(width=width, height=height, alpha_threshold=alpha_threshold))
        obj['isb_body_resolved_kind'] = analysis['resolved_kind']
        obj['isb_body_scores'] = json.dumps(analysis['scores'])
        obj['isb_body_warnings'] = _warnings(analysis, result, fit)
        obj['isb_body_texture_rect'] = list(rect)
        obj['isb_body_layout_version'] = layout['layout_version']
        obj['isb_body_face_regions'] = json.dumps(source_regions)
        _write_auto(obj, analysis)
        _write_parameters(obj, values)
        _write_depth(obj,payload,depth,fit)
        from .body_modes import input_stamp
        obj['isb_body_input_stamp'] = input_stamp(obj)
        context.collection.objects.link(obj)
        for other in selected:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        if closure:
            from .closure_ops import apply_generated
            apply_generated(context, obj, True)
        obj['isb_creation_seconds'] = time.perf_counter() - started
        return obj
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        _remove_unused([mesh], materials, [item for item in (texture, image,normal)
            if item is not None and item.as_pointer() not in existing_images])
        for text in list(bpy.data.texts):
            if text.as_pointer() not in existing_texts and not text.users and text.get('isb_owned_depth'):
                bpy.data.texts.remove(text)
        for other in selected:
            other.select_set(True)
        context.view_layer.objects.active = active
        raise


def _rebuild_body(host, obj, values, depth=None, prepared=None):
    _analysis = host['_analysis']
    _atlas = host['_atlas']
    _body_payload = host['_body_payload']
    _build_geometry = host['_build_geometry']
    _editable = host['_editable']
    _mesh = host['_mesh']
    _warnings = host['_warnings']
    _write_auto = host['_write_auto']
    _write_depth = host['_write_depth']
    _write_parameters = host['_write_parameters']
    bpy = host['bpy']
    decode_path = host['decode_path']
    json = host['json']
    mesh_signature = host['mesh_signature']
    parameters = host['parameters']
    validate_parameters = host['validate_parameters']
    """Build first, then atomically replace mesh and applied parameters."""
    _editable(obj)
    values = validate_parameters(values)
    if prepared is not None and prepared.get('cached'):
        raise ValueError('体块缓存已改变，请重新调整')
    if values['kind'] in {'FREE', 'GENERATE'}:
        raise ValueError('请重新圈选以使用自由或生成体块')
    recipe = json.loads(obj['isb_body_recipe'])
    if prepared is None:
        analysis = _analysis(obj.isb.source_image, decode_path(obj['isb_path_uv']), values['kind'], recipe['alpha_threshold'])
        payload=_body_payload(depth, values['kind'])
        if payload is None and obj.get('isb_depth_asset'):
            from .body_depth_assets import load_payload
            payload=load_payload(obj)
        if payload is None and obj.get('isb_has_depth') and values['depth_assist']=='AUTO':
            raise ValueError('深度数据已丢失，请重新取深度')
        rgb=None
        if values['model_correction']:
            from .shape_ops import image_pixels
            rgb=image_pixels(obj.isb.source_image)
        result,fit,analysis=_build_geometry(analysis,values,recipe['width'],recipe['height'],payload,rgb=rgb)
    else:
        result, fit, analysis, payload = (prepared[key] for key in ('result','fit','analysis','payload'))
    if result is None:
        raise ValueError('未识别出形状；保留当前结果')
    source_regions = [str(value) for value in result.get('face_regions', [])]
    previous, old_values = obj.data, parameters(obj)
    old_signature = obj.isb.mesh_signature
    old_meta = {key: obj.get(key) for key in ('isb_body_applied_parameters', 'isb_body_resolved_kind',
        'isb_body_scores','isb_body_warnings','isb_depth_asset','isb_has_depth','isb_depth_model','isb_body_depth_fit',
        'isb_body_layout_version','isb_body_texture_rect','isb_body_input_stamp','isb_body_face_regions','isb_body_parts',
        'isb_auto_strategy','isb_auto_reason','isb_auto_features','isb_auto_selector_version')}
    old_manifest=obj.isb.depth_manifest
    existing_images={item.as_pointer() for item in bpy.data.images}
    existing_texts={item.as_pointer() for item in bpy.data.texts}
    old_material=obj.material_slots[0].material if obj.material_slots else None
    object_material=bool(obj.material_slots and obj.material_slots[0].link=='OBJECT')
    mesh=material=normal=texture=None
    try:
        materials=list(previous.materials)
        from .adapters.materials import update_body_atlas_material, shape_material_controls
        if shape_material_controls(old_material)[0] is not None:
            texture, layout = _atlas(obj.isb.source_image, analysis, result,
                recipe['width'], recipe['height'], fit, payload, values,
                prepared['atlas'] if prepared is not None else None)
            material = old_material.copy()
            normal = depth.normal_image() if depth is not None else None
            update_body_atlas_material(material, texture, color_uv='ISBColorUV',
                normal_transform=layout['normal_transform'], normal_valid_attribute='isb_normal_valid',
                normal_image=normal, normal_rect=depth.uv_rect() if depth is not None else None)
            if materials: materials[0] = material
        mesh=_mesh(result,materials,values)
        signature = mesh_signature(mesh)
        obj.data = mesh
        if material is not None and object_material:obj.material_slots[0].material=material
        _write_parameters(obj, values)
        obj.isb.mesh_signature = signature
        obj['isb_body_resolved_kind'] = analysis['resolved_kind']
        obj['isb_body_scores'] = json.dumps(analysis['scores'])
        obj['isb_body_warnings'] = _warnings(analysis, result, fit)
        obj['isb_body_face_regions'] = json.dumps(source_regions)
        _write_auto(obj, analysis)
        if texture is not None:
            obj['isb_body_layout_version'] = layout['layout_version']
            obj['isb_body_texture_rect'] = [0., 0., 1., 1.]
        _write_depth(obj,payload,depth,fit)
        from .body_modes import input_stamp
        obj['isb_body_input_stamp'] = input_stamp(obj)
    except Exception:
        obj.data = previous
        if object_material and obj.material_slots:obj.material_slots[0].material=old_material
        _write_parameters(obj, old_values)
        obj.isb.mesh_signature = old_signature
        obj.isb.depth_manifest=old_manifest
        for key, value in old_meta.items():
            if value is not None:
                obj[key] = value
            elif key in obj:del obj[key]
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        from .image_ops import _remove_unused
        _remove_unused([], [material], [item for item in (normal,texture)
            if item is not None and item.as_pointer() not in existing_images])
        for text in list(bpy.data.texts):
            if text.as_pointer() not in existing_texts and not text.users and text.get('isb_owned_depth'):
                bpy.data.texts.remove(text)
        raise
    if previous.users == 0 and previous.get('isb_owned_mesh'):
        from .body_modes import retire
        retire([previous])
    return obj


