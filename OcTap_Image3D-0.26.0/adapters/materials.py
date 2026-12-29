"""Ordinary Blender materials preserve color, alpha and EXIF direction."""

import math

import bpy


def _oriented_uv(nodes, links, orientation):
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    uv.label = "图片坐标"
    uv.location = (-800, 120)
    output = uv.outputs["UV"]
    if orientation >= 5:
        separate = nodes.new("ShaderNodeSeparateXYZ")
        combine = nodes.new("ShaderNodeCombineXYZ")
        separate.location = (-640, 120)
        combine.location = (-480, 120)
        links.new(output, separate.inputs["Vector"])
        links.new(separate.outputs["Y"], combine.inputs["X"])
        links.new(separate.outputs["X"], combine.inputs["Y"])
        output = combine.outputs["Vector"]
    scales = {1: (1, 1), 2: (-1, 1), 3: (-1, -1), 4: (1, -1),
              5: (-1, -1), 6: (-1, 1), 7: (1, 1), 8: (1, -1)}
    sx, sy = scales[orientation]
    if sx != 1 or sy != 1:
        multiply = nodes.new("ShaderNodeVectorMath")
        multiply.operation = "MULTIPLY"
        multiply.inputs[1].default_value = (sx, sy, 1)
        multiply.location = (-320, 120)
        links.new(output, multiply.inputs[0])
        add = nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        add.inputs[1].default_value = (int(sx < 0), int(sy < 0), 0)
        add.location = (-160, 120)
        links.new(multiply.outputs["Vector"], add.inputs[0])
        output = add.outputs["Vector"]
    return output


def create_material(image, shader_mode, orientation=1):
    if shader_mode not in {"UNLIT", "LIT"} or orientation not in range(1, 9):
        raise ValueError("材质模式或图片方向无效")
    material = bpy.data.materials.new(f"ISB {image.name}")
    try:
        material["isb_owned_material"] = True
        material.use_nodes = True
        material.surface_render_method = "DITHERED"
        material.use_backface_culling = False
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        nodes.clear()
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = image
        texture.interpolation = "Linear"
        texture.extension = "CLIP"
        texture.label = "源图片（保留连续 Alpha）"
        texture.location = (40, 160)
        links.new(_oriented_uv(nodes, links, orientation), texture.inputs["Vector"])
        output = nodes.new("ShaderNodeOutputMaterial")
        output.location = (680, 160)
        if shader_mode == "UNLIT":
            emission = nodes.new("ShaderNodeEmission")
            emission.inputs["Strength"].default_value = 1.0
            emission.location = (300, 240)
            transparent = nodes.new("ShaderNodeBsdfTransparent")
            transparent.location = (300, 0)
            mix = nodes.new("ShaderNodeMixShader")
            mix.location = (500, 160)
            links.new(texture.outputs["Color"], emission.inputs["Color"])
            links.new(texture.outputs["Alpha"], mix.inputs[0])
            links.new(transparent.outputs[0], mix.inputs[1])
            links.new(emission.outputs[0], mix.inputs[2])
            links.new(mix.outputs[0], output.inputs["Surface"])
        else:
            bsdf = nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.location = (320, 160)
            bsdf.inputs["Roughness"].default_value = 0.5
            links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
            links.new(texture.outputs["Alpha"], bsdf.inputs["Alpha"])
            links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
        return material
    except Exception:
        if material.users == 0:
            bpy.data.materials.remove(material)
        raise


PRESERVE_NODE = "ISB Preserve Color"
NORMAL_NODE = "ISB Normal Map"
BSDF_NODE = "ISB BSDF"
UV_NODE = "ISB UV"
NORMAL_TEXTURE_NODE = "ISB Normal Texture"
NORMAL_MAPPING_NODE = "ISB Normal Crop"
COLOR_TEXTURE_NODE = "ISB Color Texture"
COLOR_UV_NODE = "ISB Color UV"
NORMAL_UV_NODE = "ISB Normal UV"
TINT_NODE = "ISB Color Tint"


def create_shape_material(image, *, name=None, normal_image=None, normal_rect=None,
                          preserve=0.0, normal_strength=1.0, roughness=0.6,
                          base_color=(1., 1., 1.), normal_transform=None):
    """Cutout surface with image-color preservation and optional lit shading.

    ``preserve`` blends toward the original unlit image colors (0 lit, 1 unlit).
    ``normal_rect`` is (u0, v0, width, height) of the normal map's crop in the
    source image UV; back faces (isb_surface == 1) mirror the normal's Z.
    """
    material = bpy.data.materials.new(name or f"ISB {image.name if image else 'Side'}")
    try:
        material["isb_owned_material"] = True
        material["isb_shape_material"] = 2
        material.use_nodes = True
        material.surface_render_method = "DITHERED"
        material.use_backface_culling = False
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        nodes.clear()
        uv = nodes.new("ShaderNodeUVMap")
        uv.name = UV_NODE
        uv.uv_map = "UVMap"
        uv.label = "图片坐标"
        uv.location = (-900, 200)
        texture = nodes.new("ShaderNodeTexImage" if image is not None else "ShaderNodeRGB")
        texture.name = COLOR_TEXTURE_NODE
        if image is not None:
            texture.image = image
            texture.interpolation = "Linear"
            texture.extension = "CLIP"
            texture.label = "源图片（保留连续 Alpha）"
            links.new(uv.outputs["UV"], texture.inputs["Vector"])
        else:
            texture.outputs["Color"].default_value = (*bounded_tint(base_color), 1.)
            texture.label = "侧面原色"
        texture.location = (-600, 300)
        tint = _new_tint_node(nodes, links, texture.outputs["Color"])
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.name = bsdf.label = BSDF_NODE
        bsdf.location = (0, 300)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Specular IOR Level"].default_value = 0.3
        links.new(tint.outputs["Color"], bsdf.inputs["Base Color"])
        if image is not None:
            links.new(texture.outputs["Alpha"], bsdf.inputs["Alpha"])
        emission = nodes.new("ShaderNodeEmission")
        emission.location = (0, -120)
        links.new(tint.outputs["Color"], emission.inputs["Color"])
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        transparent.location = (0, -260)
        unlit = nodes.new("ShaderNodeMixShader")
        unlit.label = "原色（不受光）"
        unlit.location = (260, -160)
        if image is not None:
            links.new(texture.outputs["Alpha"], unlit.inputs[0])
        else:
            unlit.inputs[0].default_value = 1.
        links.new(transparent.outputs[0], unlit.inputs[1])
        links.new(emission.outputs[0], unlit.inputs[2])
        preserve_node = nodes.new("ShaderNodeValue")
        preserve_node.name = preserve_node.label = PRESERVE_NODE
        preserve_node.outputs[0].default_value = bounded_material_value(preserve)
        preserve_node.location = (260, 420)
        mix = nodes.new("ShaderNodeMixShader")
        mix.label = "受光 / 原色"
        mix.location = (480, 200)
        links.new(preserve_node.outputs[0], mix.inputs[0])
        links.new(bsdf.outputs["BSDF"], mix.inputs[1])
        links.new(unlit.outputs[0], mix.inputs[2])
        output = nodes.new("ShaderNodeOutputMaterial")
        output.location = (700, 200)
        links.new(mix.outputs[0], output.inputs["Surface"])
        if normal_image is not None:
            attach_normal_map(material, normal_image, normal_rect, normal_strength,
                              normal_transform=normal_transform)
        # Solid shading's Texture color shows the material's active image node.
        nodes.active = texture
        return material
    except Exception:
        if material.users == 0:
            bpy.data.materials.remove(material)
        raise


def create_body_material(image,uv_rect,*,preserve=0.,normal_image=None,normal_rect=None,
                         color_uv=None,normal_transform=None,normal_valid_attribute=None):
    """Opaque body surface; the base-color crop and AI normal crop stay separate."""
    material=create_shape_material(image,name='ISB 体块',preserve=preserve,
        normal_image=normal_image,normal_rect=normal_rect)
    try:
        nodes,links=material.node_tree.nodes,material.node_tree.links
        texture=next(n for n in nodes if n.type=='TEX_IMAGE' and n.image==image)
        # All prepared pixels have alpha one, and no alpha link may make a body hollow.
        for link in list(texture.outputs['Alpha'].links):
            socket=link.to_socket
            links.remove(link)
            socket.default_value=1.
        texture.extension='EXTEND'
        texture.label='体块原色'
        mapping=nodes.new('ShaderNodeMapping')
        mapping.name='ISB Body Crop'
        mapping.vector_type='POINT'
        u0,v0,width,height=uv_rect
        if min(width,height)<=0:raise ValueError('体块贴图范围无效')
        mapping.inputs['Scale'].default_value=(1/width,1/height,1)
        mapping.inputs['Location'].default_value=(-u0/width,-v0/height,0)
        links.new(nodes[UV_NODE].outputs['UV'],mapping.inputs['Vector'])
        links.new(mapping.outputs['Vector'],texture.inputs['Vector'])
        material['isb_body_material']=1
        if color_uv is not None:
            update_body_atlas_material(material, image, color_uv=color_uv,
                normal_transform=normal_transform, normal_valid_attribute=normal_valid_attribute)
        return material
    except Exception:
        if material.users==0:bpy.data.materials.remove(material)
        raise


def _transformed_normal_color(material, matrix):
    """Rotate encoded source-object normals into a rectified object's basis."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    color = nodes[NORMAL_TEXTURE_NODE].outputs['Color']
    if matrix is None:
        return color
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError('法线方向变换无效')
    matrix = tuple(tuple(float(value) for value in row) for row in matrix)
    if not all(math.isfinite(value) for row in matrix for value in row):
        raise ValueError('法线方向变换无效')

    def node(suffix, kind):
        name = 'ISB Normal Transform ' + suffix
        item = nodes.get(name)
        if item is not None:
            if not item.get('isb_normal_transform') or item.bl_idname != kind:
                raise ValueError('法线节点已修改；保留原接线')
        else:
            item = nodes.new(kind)
            item.name = name
            item['isb_normal_transform'] = True
        return item

    decode = node('Decode', 'ShaderNodeVectorMath')
    decode.operation = 'SUBTRACT'
    decode.inputs[1].default_value = (.5, .5, .5)
    links.new(color, decode.inputs[0])
    axes = node('Axes', 'ShaderNodeCombineXYZ')
    for index, row in enumerate(matrix):
        dot = node('Axis ' + str(index), 'ShaderNodeVectorMath')
        dot.operation = 'DOT_PRODUCT'
        dot.inputs[1].default_value = row
        links.new(decode.outputs['Vector'], dot.inputs[0])
        links.new(dot.outputs['Value'], axes.inputs[index])
    unit = node('Unit', 'ShaderNodeVectorMath')
    unit.operation = 'NORMALIZE'
    links.new(axes.outputs['Vector'], unit.inputs[0])
    scale = node('Scale', 'ShaderNodeVectorMath')
    scale.operation = 'SCALE'
    scale.inputs['Scale'].default_value = .5
    links.new(unit.outputs['Vector'], scale.inputs[0])
    encode = node('Encode', 'ShaderNodeVectorMath')
    encode.operation = 'ADD'
    encode.inputs[1].default_value = (.5, .5, .5)
    links.new(scale.outputs['Vector'], encode.inputs[0])
    return encode.outputs['Vector']


def attach_normal_map(material, normal_image, normal_rect=None, strength=1.0,
                      *, normal_transform=None):
    """Add or update the AI object-space normal map inside an owned shape material.

    Re-running depth keeps the same material datablock (user edits, name and
    color survive); only the normal texture, its crop and the links change.
    """
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes.get(BSDF_NODE)
    if bsdf is None:
        raise ValueError("材质不是本插件的形状材质")
    u0, v0, width, height = normal_rect or (0.0, 0.0, 1.0, 1.0)
    if not width > 0 or not height > 0:
        raise ValueError("法线贴图范围无效")
    texture = nodes.get(NORMAL_TEXTURE_NODE)
    mapping = nodes.get(NORMAL_MAPPING_NODE)
    if texture is not None and mapping is not None and nodes.get(NORMAL_NODE) is not None:
        if normal_transform is not None:
            separate = nodes.get('ISB Normal Components')
            if separate is None or separate.type != 'SEPXYZ':
                raise ValueError('法线接线已修改；保留原材质')
            links.new(_transformed_normal_color(material, normal_transform), separate.inputs[0])
        texture.image = normal_image
        mapping.inputs["Scale"].default_value = (1.0 / width, 1.0 / height, 1.0)
        mapping.inputs["Location"].default_value = (-u0 / width, -v0 / height, 0.0)
        return
    uv = nodes.get(NORMAL_UV_NODE)
    if uv is None:
        uv = nodes.new("ShaderNodeUVMap")
        uv.name, uv.uv_map = NORMAL_UV_NODE, "UVMap"
    mapping = nodes.new("ShaderNodeMapping")
    mapping.name = NORMAL_MAPPING_NODE
    mapping.vector_type = "POINT"
    mapping.label = "法线裁切范围"
    mapping.inputs["Scale"].default_value = (1.0 / width, 1.0 / height, 1.0)
    mapping.inputs["Location"].default_value = (-u0 / width, -v0 / height, 0.0)
    mapping.location = (-900, -300)
    links.new(uv.outputs["UV"], mapping.inputs["Vector"])
    texture = nodes.new("ShaderNodeTexImage")
    texture.name = NORMAL_TEXTURE_NODE
    texture.image = normal_image
    texture.interpolation = "Linear"
    texture.extension = "EXTEND"
    texture.label = "AI 法线（物体空间）"
    texture.location = (-700, -300)
    links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
    surface = nodes.new("ShaderNodeAttribute")
    surface.attribute_type = "GEOMETRY"
    surface.attribute_name = "isb_surface"
    surface.label = "正反面"
    surface.location = (-700, -560)
    back = nodes.new("ShaderNodeMath")
    back.operation = "COMPARE"
    back.inputs[1].default_value = 1.0
    back.inputs[2].default_value = 0.5
    back.label = "背面"
    back.location = (-500, -560)
    links.new(surface.outputs["Fac"], back.inputs[0])
    separate = nodes.new("ShaderNodeSeparateXYZ")
    separate.name = 'ISB Normal Components'
    separate.location = (-460, -300)
    links.new(_transformed_normal_color(material, normal_transform), separate.inputs[0])
    # z' = z + back * (1 - 2z): mirrors the encoded normal for back faces.
    twice = nodes.new("ShaderNodeMath")
    twice.operation = "MULTIPLY_ADD"
    twice.inputs[1].default_value = -2.0
    twice.inputs[2].default_value = 1.0
    twice.location = (-300, -420)
    links.new(separate.outputs["Z"], twice.inputs[0])
    flip = nodes.new("ShaderNodeMath")
    flip.operation = "MULTIPLY_ADD"
    flip.location = (-140, -420)
    links.new(twice.outputs[0], flip.inputs[0])
    links.new(back.outputs[0], flip.inputs[1])
    links.new(separate.outputs["Z"], flip.inputs[2])
    combine = nodes.new("ShaderNodeCombineXYZ")
    combine.location = (20, -320)
    links.new(separate.outputs["X"], combine.inputs["X"])
    links.new(separate.outputs["Y"], combine.inputs["Y"])
    links.new(flip.outputs[0], combine.inputs["Z"])
    normal_map = nodes.new("ShaderNodeNormalMap")
    normal_map.name = normal_map.label = NORMAL_NODE
    normal_map.space = "OBJECT"
    normal_map.inputs["Strength"].default_value = bounded_material_value(strength)
    normal_map.location = (-200, 0)
    links.new(combine.outputs["Vector"], normal_map.inputs["Color"])
    links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
    base = nodes.get(COLOR_TEXTURE_NODE)
    if base is None:
        base = bsdf.inputs["Base Color"].links[0].from_node if bsdf.inputs["Base Color"].is_linked else None
    if base is not None:
        nodes.active = base


def _body_node(nodes, name, kind):
    node = nodes.get(name)
    if node is not None:
        if not node.get('isb_body_color_node') or node.bl_idname != kind:
            raise ValueError('体块材质节点名称冲突；保留原材质')
        return node
    node = nodes.new(kind)
    node.name = name
    node['isb_body_color_node'] = True
    return node


def update_body_atlas_material(material, image, *, color_uv='ISBColorUV',
                               normal_transform=None, normal_valid_attribute='isb_normal_valid',
                               normal_image=None, normal_rect=None):
    """Update a caller-owned material copy, retaining custom nodes and controls.

    None normal image/range retains the previous image and range. Color uses
    ISBColorUV; normals always sample UVMap. A user's custom BSDF normal link is
    retained instead of being replaced by our visibility mix.
    """
    if not material.get('isb_owned_material') or material.get('isb_shape_material') != 2:
        raise ValueError('请保留用户材质；该材质不是插件拥有的体块材质')
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes.get(BSDF_NODE)
    preserved_normal = [link.from_socket for link in bsdf.inputs['Normal'].links
        if link.from_node.name not in {NORMAL_NODE, 'ISB Body Normal Visibility Mix'}] if bsdf else []
    texture = nodes.get(COLOR_TEXTURE_NODE)
    if texture is None:
        crop = nodes.get('ISB Body Crop')
        if crop is not None:
            texture = next((link.to_node for link in crop.outputs['Vector'].links
                            if link.to_node.type == 'TEX_IMAGE' and link.to_socket.name == 'Vector'), None)
        if texture is None:
            bsdf = nodes.get(BSDF_NODE)
            texture = next((link.from_node for link in bsdf.inputs['Base Color'].links
                            if link.from_node.type == 'TEX_IMAGE'), None) if bsdf else None
        if texture is None:
            raise ValueError('找不到原体块颜色节点；保留用户材质')
        texture.name = COLOR_TEXTURE_NODE
    texture.image = image
    texture.extension = 'EXTEND'
    texture.label = '体块分面原色'
    color = _body_node(nodes, COLOR_UV_NODE, 'ShaderNodeUVMap')
    color.uv_map = color_uv
    color.label = '体块颜色坐标'
    links.new(color.outputs['UV'], texture.inputs['Vector'])
    for link in list(texture.outputs['Alpha'].links):
        if link.to_node != bsdf and link.to_node.label != '原色（不受光）':
            continue
        destination = link.to_socket
        links.remove(link)
        destination.default_value = 1.
    material['isb_body_material'] = 2
    material['isb_body_color_uv'] = color_uv
    if normal_image is not None:
        if normal_rect is None and nodes.get(NORMAL_MAPPING_NODE) is not None:
            mapping = nodes[NORMAL_MAPPING_NODE]
            sx, sy = mapping.inputs['Scale'].default_value[:2]
            lx, ly = mapping.inputs['Location'].default_value[:2]
            normal_rect = (-lx/sx, -ly/sy, 1/sx, 1/sy)
        attach_normal_map(material, normal_image, normal_rect)
        if preserved_normal:
            links.new(preserved_normal[0], bsdf.inputs['Normal'])
    normal_map = nodes.get(NORMAL_NODE)
    normal_texture = nodes.get(NORMAL_TEXTURE_NODE)
    normal_crop = nodes.get(NORMAL_MAPPING_NODE)
    if normal_map is None or normal_texture is None or normal_crop is None:
        nodes.active = texture
        return material
    normal_uv = nodes.get(NORMAL_UV_NODE)
    if normal_uv is None:
        normal_uv = nodes.new('ShaderNodeUVMap')
        normal_uv.name = NORMAL_UV_NODE
    normal_uv.uv_map = 'UVMap'
    links.new(normal_uv.outputs['UV'], normal_crop.inputs['Vector'])
    matrix = normal_transform if normal_transform is not None else ((1,0,0),(0,1,0),(0,0,1))
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix) or not all(math.isfinite(float(v)) for row in matrix for v in row):
        raise ValueError('体块法线坐标变换无效')
    decode = _body_node(nodes, 'ISB Body Normal Decode', 'ShaderNodeVectorMath')
    decode.operation = 'SUBTRACT'; decode.inputs[1].default_value = (.5,.5,.5)
    links.new(normal_texture.outputs['Color'], decode.inputs[0])
    combined = _body_node(nodes, 'ISB Body Normal Axes', 'ShaderNodeCombineXYZ')
    for index, row in enumerate(matrix):
        dot = _body_node(nodes, 'ISB Body Normal Axis ' + str(index), 'ShaderNodeVectorMath')
        dot.operation = 'DOT_PRODUCT'; dot.inputs[1].default_value = tuple(float(v) for v in row)
        links.new(decode.outputs['Vector'], dot.inputs[0])
        links.new(dot.outputs['Value'], combined.inputs[index])
    normalized = _body_node(nodes, 'ISB Body Normal Unit', 'ShaderNodeVectorMath')
    normalized.operation = 'NORMALIZE'; links.new(combined.outputs['Vector'], normalized.inputs[0])
    scale = _body_node(nodes, 'ISB Body Normal Encode Scale', 'ShaderNodeVectorMath')
    scale.operation = 'SCALE'; scale.inputs['Scale'].default_value = .5
    links.new(normalized.outputs['Vector'], scale.inputs[0])
    encode = _body_node(nodes, 'ISB Body Normal Encode', 'ShaderNodeVectorMath')
    encode.operation = 'ADD'; encode.inputs[1].default_value = (.5,.5,.5)
    links.new(scale.outputs['Vector'], encode.inputs[0]); links.new(encode.outputs['Vector'], normal_map.inputs['Color'])
    normal_map.space = 'OBJECT'
    if normal_valid_attribute:
        valid = _body_node(nodes, 'ISB Body Normal Visible', 'ShaderNodeAttribute')
        valid.attribute_type = 'GEOMETRY'; valid.attribute_name = normal_valid_attribute
        geometry = _body_node(nodes, 'ISB Body Geometric Normal', 'ShaderNodeNewGeometry')
        observed = _body_node(nodes, 'ISB Body Observed Normal', 'ShaderNodeVectorMath')
        observed.operation = 'SCALE'; links.new(normal_map.outputs['Normal'], observed.inputs[0])
        links.new(valid.outputs['Fac'], observed.inputs['Scale'])
        inverse = _body_node(nodes, 'ISB Body Hidden Normal Weight', 'ShaderNodeMath')
        inverse.operation = 'SUBTRACT'; inverse.inputs[0].default_value = 1
        links.new(valid.outputs['Fac'], inverse.inputs[1])
        hidden = _body_node(nodes, 'ISB Body Hidden Normal', 'ShaderNodeVectorMath')
        hidden.operation = 'SCALE'; links.new(geometry.outputs['Normal'], hidden.inputs[0])
        links.new(inverse.outputs[0], hidden.inputs['Scale'])
        mixture = _body_node(nodes, 'ISB Body Normal Visibility Mix', 'ShaderNodeVectorMath')
        mixture.operation = 'ADD'; links.new(observed.outputs['Vector'], mixture.inputs[0])
        links.new(hidden.outputs['Vector'], mixture.inputs[1])
        target = nodes[BSDF_NODE].inputs['Normal']
        if not target.is_linked or all(link.from_node in (normal_map, mixture) for link in target.links):
            links.new(mixture.outputs['Vector'], target)
    nodes.active = texture
    return material


def create_side_material(color):
    material = create_shape_material(None, name='ISB Side', base_color=color)
    material['isb_side_material'] = 1
    material.diffuse_color = (*bounded_tint(color), 1.)
    return material


def create_vertex_material(layer_name, *, name='ISB 生成背面'):
    """A normally lit vertex-color surface with the same object controls."""
    material = create_shape_material(None, name=name)
    try:
        nodes, links = material.node_tree.nodes, material.node_tree.links
        source = nodes[COLOR_TEXTURE_NODE]
        destinations = [link.to_socket for link in source.outputs['Color'].links]
        nodes.remove(source)
        source = nodes.new('ShaderNodeVertexColor')
        source.name = COLOR_TEXTURE_NODE
        source.layer_name = layer_name
        for socket in destinations:
            links.new(source.outputs['Color'], socket)
        material['isb_vertex_material'] = 1
        return material
    except Exception:
        if material.users == 0:
            bpy.data.materials.remove(material)
        raise


def bounded_tint(value):
    values = tuple(value)
    if len(values) != 3:
        raise ValueError('颜色必须包含三个分量')
    return tuple(bounded_material_value(component) for component in values)


def _new_tint_node(nodes, links, source):
    node = nodes.new('ShaderNodeMixRGB')
    node.name = TINT_NODE
    node.label = '颜色（白色保留原图）'
    node['isb_surface_control'] = True
    node.blend_type = 'MULTIPLY'
    node.inputs[0].default_value = 1.
    node.inputs[2].default_value = (1., 1., 1., 1.)
    node.location = (-300, 300)
    links.new(source, node.inputs[1])
    return node


def _linked_source(socket):
    return socket.links[0].from_socket if len(socket.links) == 1 else None


def _known_color_source(material, source):
    if source is None or source.name != 'Color':
        return False
    nodes = material.node_tree.nodes
    original = nodes.get(COLOR_TEXTURE_NODE)
    if source.node == original:
        return original.type in {'TEX_IMAGE', 'RGB', 'VERTEX_COLOR'}
    # L's own side-texture mixture is inserted before the tint control.
    sample = nodes.get('ISB Side Sample')
    mixture = source.node
    return bool(material.get('isb_side_texture') == 'TILE' and original and sample
                and mixture.type == 'MIX_RGB' and mixture.blend_type == 'MIX'
                and _linked_source(mixture.inputs[1]) == original.outputs.get('Color')
                and _linked_source(mixture.inputs[2]) == sample.outputs.get('Color'))


def scalar_map_control(material, channel):
    if not material or material.get('isb_asset_material') != 2 or not material.use_nodes:
        return None
    bsdf = material.node_tree.nodes.get(BSDF_NODE)
    output = _linked_source(bsdf.inputs[channel.title()]) if bsdf else None
    node = output.node if output else None
    if (node is None or node.type != 'MATH' or node.operation != 'MULTIPLY'
            or node.get('isb_asset_channel') != channel or node.inputs[1].is_linked):
        return None
    source = _linked_source(node.inputs[0])
    if (source is None or source.node.type != 'TEX_IMAGE' or source.name != 'Color'
            or source.node.get('isb_asset_channel') != channel):
        return None
    return node.inputs[1]


def _surface_graph(material):
    """Recognize our untouched signal path; never take over user rewiring."""
    if material is None or not material.use_nodes or not material.get('isb_owned_material'):
        return None
    if material.get('isb_basic_asset_surface'):
        from . import compact_material
        return compact_material.graph(material)
    preserve, normal, bsdf = shape_material_controls(material)
    if preserve is None or bsdf is None or bsdf.type != 'BSDF_PRINCIPLED':
        return None
    nodes = material.node_tree.nodes
    output = next((node for node in nodes if node.type == 'OUTPUT_MATERIAL'
                   and node.is_active_output), None)
    rendered = _linked_source(output.inputs['Surface']) if output else None
    mix = rendered.node if rendered else None
    if (mix is None or mix.type != 'MIX_SHADER'
            or _linked_source(mix.inputs[0]) != preserve
            or _linked_source(mix.inputs[1]) != bsdf.outputs['BSDF']):
        return None
    original = _linked_source(mix.inputs[2])
    unlit = original.node if original else None
    if unlit is None or unlit.type != 'MIX_SHADER':
        return None
    emission_source = _linked_source(unlit.inputs[2])
    transparent = _linked_source(unlit.inputs[1])
    emission = emission_source.node if emission_source else None
    if (emission is None or emission.type != 'EMISSION' or transparent is None
            or transparent.node.type != 'BSDF_TRANSPARENT'):
        return None
    if any(bsdf.inputs[key].is_linked and scalar_map_control(material, key.lower()) is None
           for key in ('Roughness', 'Metallic')):
        return None
    linked_normal = _linked_source(bsdf.inputs['Normal'])
    if linked_normal is not None and linked_normal.node.name not in {
            NORMAL_NODE, 'ISB Body Normal Visibility Mix'}:
        return None
    source = _linked_source(bsdf.inputs['Base Color'])
    if source is None or _linked_source(emission.inputs['Color']) != source:
        return None
    tint = nodes.get(TINT_NODE)
    if tint is not None:
        if (tint.type != 'MIX_RGB' or not tint.get('isb_surface_control')
                or tint.blend_type != 'MULTIPLY' or source != tint.outputs['Color']
                or tint.inputs[0].is_linked or tint.inputs[2].is_linked
                or abs(tint.inputs[0].default_value - 1.) > 1e-6):
            return None
        source = _linked_source(tint.inputs[1])
    if not _known_color_source(material, source):
        return None
    return dict(preserve=preserve, normal=normal, bsdf=bsdf, emission=emission,
                source=source, tint=tint)


def _legacy_side_shader(material):
    """Only the original two-node owned side material is safe to upgrade."""
    if (material is None or not material.use_nodes or not material.get('isb_owned_material')
            or material.get('isb_shape_material') is not None):
        return None
    nodes = material.node_tree.nodes
    if len(nodes) != 2:
        return None
    shader = next((node for node in nodes if node.type == 'BSDF_PRINCIPLED'), None)
    output = next((node for node in nodes if node.type == 'OUTPUT_MATERIAL'), None)
    if (shader is None or output is None or any(socket.is_linked for socket in shader.inputs)
            or _linked_source(output.inputs['Surface']) != shader.outputs['BSDF']):
        return None
    return shader


def _upgraded_side(material):
    shader = _legacy_side_shader(material)
    if shader is None:
        raise ValueError('侧面材质已修改，保留原材质')
    upgraded = create_side_material(tuple(shader.inputs['Base Color'].default_value)[:3])
    upgraded.name = material.name
    target = upgraded.node_tree.nodes[BSDF_NODE]
    for socket in shader.inputs:
        other = target.inputs.get(socket.name)
        if other is not None and hasattr(socket, 'default_value'):
            other.default_value = socket.default_value
    return upgraded


def shape_material_controls(material):
    """Return (preserve socket, normal strength socket, bsdf) when present."""
    if material is None or not material.use_nodes or material.get("isb_shape_material") != 2:
        return None, None, None
    nodes = material.node_tree.nodes
    preserve = nodes.get(PRESERVE_NODE)
    normal = nodes.get(NORMAL_NODE)
    bsdf = nodes.get(BSDF_NODE)
    if material.get('isb_basic_asset_surface'):
        from .compact_material import PreserveControl
        return PreserveControl(material),normal.inputs['Strength'] if normal else None,bsdf
    return (preserve.outputs[0] if preserve else None,
            normal.inputs["Strength"] if normal else None, bsdf)


def bounded_material_value(value, default=1.):
    value = float(value)
    return min(1., max(0., value)) if math.isfinite(value) else default


def shape_material(obj):
    return obj.material_slots[0].material if obj and obj.type == 'MESH' and obj.material_slots else None


def shape_material_value(obj, key):
    return surface_material_value(shape_material(obj), key)


def surface_material_value(material, key):
    """Read controls without creating nodes or upgrading existing materials."""
    preserve, normal, bsdf = shape_material_controls(material)
    if key == 'tint':
        tint = material.node_tree.nodes.get(TINT_NODE) if material and material.use_nodes else None
        return bounded_tint(tint.inputs[2].default_value[:3]) if (
            tint is not None and tint.type == 'MIX_RGB' and tint.get('isb_surface_control')) else (1., 1., 1.)
    mapped = scalar_map_control(material, key) if key in {'roughness', 'metallic'} else None
    if mapped is not None:
        return bounded_material_value(mapped.default_value)
    if key == 'roughness':
        return bounded_material_value(bsdf.inputs['Roughness'].default_value, .6) if bsdf else .6
    if key == 'metallic':
        return bounded_material_value(bsdf.inputs['Metallic'].default_value, 0.) if bsdf else 0.
    if key not in {'preserve', 'normal'}:
        raise ValueError('材质参数无效')
    socket = preserve if key == 'preserve' else normal
    return bounded_material_value(socket.default_value) if socket is not None else (0. if key == 'preserve' else 1.)


def shape_material_out_of_range(material):
    preserve, normal, _ = shape_material_controls(material)
    return any(socket is not None and (not math.isfinite(socket.default_value)
               or not 0. <= socket.default_value <= 1.) for socket in (preserve, normal))


def editable_shape_material(obj):
    """Detach only the edited object's shared mesh/material, preserving nodes."""
    material = shape_material(obj)
    if shape_material_controls(material)[0] is None:
        raise ValueError('请选择剪出形状')
    if obj.library or obj.override_library:
        raise ValueError('请先将对象转为本地')
    original_mesh = obj.data
    mesh = copied = None
    try:
        if original_mesh.users > 1 or original_mesh.library:
            mesh = original_mesh.copy()
        if mesh is not None or material.users > 1 or material.library:
            copied = material.copy()
        if mesh is not None:
            obj.data = mesh
        if copied is not None:
            obj.material_slots[0].material = copied
        return copied or material
    except Exception:
        obj.data = original_mesh
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        if copied is not None and copied.users == 0:
            bpy.data.materials.remove(copied)
        raise


def _set_surface_values(material, values):
    graph = _surface_graph(material)
    if graph is None:
        raise ValueError('材质接线已修改，保留用户材质')
    if material.get('isb_basic_asset_surface') and values.get('preserve',0)>0:
        from .compact_material import expand
        expand(material,values['preserve']);graph=_surface_graph(material)
    if 'tint' in values and graph['tint'] is None and any(abs(v-1)>1e-8 for v in values['tint']):
        tint = _new_tint_node(material.node_tree.nodes, material.node_tree.links, graph['source'])
        material.node_tree.links.new(tint.outputs['Color'], graph['bsdf'].inputs['Base Color'])
        if graph['emission'] is not None:
            material.node_tree.links.new(tint.outputs['Color'], graph['emission'].inputs['Color'])
        graph['tint'] = tint
    # Explicit edits may normalize the two legacy controls; reads never do.
    for key in ('preserve', 'normal'):
        if graph[key] is not None:
            graph[key].default_value = bounded_material_value(graph[key].default_value)
    for key, value in values.items():
        if key == 'tint':
            if graph['tint'] is not None:
                graph['tint'].inputs[2].default_value = (*bounded_tint(value), 1.)
        elif key in {'roughness', 'metallic'}:
            socket = scalar_map_control(material, key)
            if socket is None:
                socket = graph['bsdf'].inputs[key.title()]
            socket.default_value = bounded_material_value(value)
        elif key in {'preserve', 'normal'}:
            if graph[key] is not None:
                graph[key].default_value = bounded_material_value(value)
        else:
            raise ValueError('材质参数无效')
    if material.get('isb_asset_material')==2:
        from .compact_material import compact
        compact(material)


def copy_surface_controls(source_mat, target_mat):
    """Copy only shared surface values into a newly prepared owned material."""
    if _surface_graph(source_mat) is None or _surface_graph(target_mat) is None:
        return target_mat
    values = {key: surface_material_value(source_mat, key)
              for key in ('preserve', 'tint', 'roughness', 'metallic')}
    _set_surface_values(target_mat, values)
    return target_mat


def _closure_edit_state(obj):
    """Keep L's safety signature valid only when it matched before our edit."""
    if not obj.get('isb_closure_state') or obj.get('isb_closure_material') is None:
        return None
    import json
    from .. import closure_ops
    try:
        state = json.loads(obj[closure_ops.STATE])
        material = obj[closure_ops.NEW_MATERIAL]
        valid = state.get('side', {}).get('signature') == closure_ops._material_signature(material)
        return closure_ops, state, material, valid
    except (TypeError, ValueError, AttributeError):
        return None


def _set_object_surface_values(obj, values):
    """Atomically edit this object's owned slots, leaving custom graphs alone."""
    if obj is None or obj.type != 'MESH' or obj.library or obj.override_library:
        raise ValueError('请选择本地生成物体')
    candidates = {}
    slots = [(slot.link, slot.material) for slot in obj.material_slots]
    closure = _closure_edit_state(obj)
    hidden_side = None
    for _, material in slots:
        if material is None or material in candidates:
            continue
        graph = _surface_graph(material)
        if graph is not None or _legacy_side_shader(material) is not None:
            if set(values) == {'normal'} and (graph is None or graph['normal'] is None):
                continue
            candidates[material] = None
    if closure is not None and closure[3] and set(values) != {'normal'}:
        api, state, visible, _ = closure
        side = state.get('side', {})
        index = side.get('index')
        if (type(index) is int and 0 <= index < len(slots) and side.get('link') == 'DATA'
                and slots[index] == ('OBJECT', visible)):
            previous = obj.get(api.OLD_MATERIAL)
            if (previous is not None and obj.data.materials[index] == previous
                    and (_surface_graph(previous) is not None or _legacy_side_shader(previous) is not None)):
                # L temporarily hides the DATA side material. Edit its private
                # copy too, so disabling L restores this object's latest values.
                # An unrelated hidden OBJECT override belongs to the user.
                hidden_side = (index, previous)
                candidates[previous] = None
    if not candidates:
        raise ValueError('没有可调整的插件材质；已保留自定义材质和接线')
    original_mesh = obj.data
    mesh = None
    original_closure = obj.get('isb_closure_state')
    try:
        # Prepare complete copies before touching object slots. This also makes
        # a late migration/allocation failure leave every original intact.
        for material in candidates:
            target = material.copy() if _surface_graph(material) is not None else _upgraded_side(material)
            candidates[material] = target
            _set_surface_values(target, values)
        if original_mesh.users > 1 or original_mesh.library:
            mesh = original_mesh.copy()
            obj.data = mesh
        if hidden_side is not None:
            index, previous = hidden_side
            obj.data.materials[index] = candidates[previous]
            obj[closure[0].OLD_MATERIAL] = candidates[previous]
        for index, (link, material) in enumerate(slots):
            obj.material_slots[index].link = link
            obj.material_slots[index].material = candidates.get(material) or material
        if closure is not None:
            api, state, previous, valid = closure
            replacement = candidates.get(previous)
            if replacement is not None:
                obj[api.NEW_MATERIAL] = replacement
                if valid:
                    import json
                    state['side']['signature'] = api._material_signature(replacement)
                    obj[api.STATE] = json.dumps(state, ensure_ascii=False)
        primary = obj.material_slots[0].material if obj.material_slots else None
    except Exception:
        obj.data = original_mesh
        if hidden_side is not None:
            index, previous = hidden_side
            obj.data.materials[index] = previous
            obj[closure[0].OLD_MATERIAL] = previous
        for index, (link, material) in enumerate(slots):
            obj.material_slots[index].link = link
            obj.material_slots[index].material = material
        if closure is not None:
            api, _, previous, _ = closure
            obj[api.NEW_MATERIAL] = previous
            obj[api.STATE] = original_closure
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        for target in candidates.values():
            if target is not None and target.users == 0:
                bpy.data.materials.remove(target)
        raise
    for material, target in candidates.items():
        name = material.name
        if material.users == 0 and material.get('isb_owned_material'):
            bpy.data.materials.remove(material)
            target.name = name
    return primary


def set_shape_material_value(obj, key, value):
    if key not in {'preserve', 'normal', 'tint', 'roughness', 'metallic'}:
        raise ValueError('材质参数无效')
    value = bounded_tint(value) if key == 'tint' else bounded_material_value(value)
    return _set_object_surface_values(obj, {key: value})


def set_shape_material_mode(obj, mode):
    if mode not in {'ORIGINAL', 'LIT', 'RESET'}:
        raise ValueError('材质模式无效')
    values = dict(preserve=1. if mode == 'ORIGINAL' else 0.)
    if mode == 'RESET':
        values.update(tint=(1., 1., 1.), roughness=.6, metallic=0., normal=1.)
    return _set_object_surface_values(obj, values)
