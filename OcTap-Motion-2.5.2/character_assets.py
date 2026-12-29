"""Portable, real Collection assets for the explicit character library.

Lookup is filesystem-only. Blender imports and rendering happen only when an
isolated worker explicitly calls ``build_character_asset``. No proxy geometry
or modified weights/materials are used for native character assets.
"""
import os
from pathlib import Path
import tempfile

from . import library_portability as portable
from .storage import atomic_json, file_hash

CHARACTER_ID_PROPERTY = 'octap_library_character_id'
LIBRARY_ID_PROPERTY = 'octap_library_manifest_id'
CHARACTER_SHA_PROPERTY = 'octap_library_character_sha256'
CATALOG_KEY = 'Characters'
CHARACTER_TAG = 'OcTap Character'
_lookup_cache = {}


def _key(path):
    # AssetRepresentation paths use both Windows and forward slashes. Do not
    # resolve/stat here: this function is also used by every shelf asset poll.
    return str(path).replace('\\', '/').casefold().rstrip('/')


def clear_cache(root=None):
    if root is None:
        _lookup_cache.clear()
    else:
        _lookup_cache.pop(_key(Path(root).absolute()), None)


def id_property(datablock, name):
    """RNA exposes ``get`` even on representations without ID properties."""
    try:
        getter = getattr(datablock, 'get', None)
        return getter(name) if getter is not None else None
    except (TypeError, ReferenceError):
        # An external AssetRepresentation is not an appended ID; deleted local
        # IDs can also become invalid while a browser redraw is pending.
        return None


def cached_native_lookup(root, *, refresh=True):
    """Return O(1) ID/path maps; ``refresh=False`` does no per-asset I/O.

    Refresh once when opening/switching/explicitly refreshing a library. The
    first call also builds a map, so callers need not initialize globals first.
    Registry rows and paths stay relative on disk and survive a whole-root move.
    """
    base = Path(root).expanduser().absolute()
    key = _key(base)
    cached = _lookup_cache.get(key)
    if cached is not None and not refresh:
        return cached
    path = portable.inside(base, portable.CHARACTERS)
    manifest_path = portable.inside(base, portable.MANIFEST)

    def stamp(value):
        try:
            info = value.stat()
            return info.st_mtime_ns, info.st_size
        except FileNotFoundError:
            return None

    signature = stamp(path), stamp(manifest_path)
    if cached is not None and cached['stamp'] == signature:
        return cached
    registry = portable._characters(base)
    manifest = portable._read(manifest_path, {})
    by_id, by_native, by_collection = {}, {}, {}
    native_prefix = _key((manifest.get('layout') or {}).get('native_assets', ''))
    for identity, entry in registry['characters'].items():
        if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
            continue
        try:
            raw = portable.inside(base, entry['path'])
            native = portable.inside(base, entry['native_asset_path']) if entry.get('native_asset_path') else None
        except ValueError:
            continue
        row = dict(entry, id=identity, relative_path=entry['path'], path=str(raw))
        by_id[identity] = row
        if native is not None:
            by_native[_key(native)] = identity
            relative = _key(entry['native_asset_path'])
            by_native[relative] = identity
            if native_prefix and relative.startswith(native_prefix + '/'):
                by_native[relative[len(native_prefix) + 1:]] = identity
            if entry.get('native_collection_name'):
                by_collection[entry['native_collection_name']] = identity
    cached = {'stamp': signature, 'library_id': manifest.get('id', ''),
              'by_id': by_id, 'by_native': by_native, 'by_collection': by_collection}
    _lookup_cache[key] = cached
    return cached


def character_id_from_asset(asset, root, *, refresh=False):
    """Resolve a native Collection without scanning character files or JSON."""
    if asset is None:
        return None
    lookup = cached_native_lookup(root, refresh=refresh)
    local = getattr(asset, 'local_id', None)
    local = local if local is not None else asset
    identity = id_property(local, CHARACTER_ID_PROPERTY)
    record = lookup['by_id'].get(identity)
    if record and id_property(local, LIBRARY_ID_PROPERTY) in {
            lookup['library_id'], record.get('native_library_id', lookup['library_id'])}:
        return identity
    for name in ('full_library_path', 'full_path', 'relative_path'):
        path = getattr(asset, name, '')
        if not isinstance(path, str) or not path:
            continue
        normalized = _key(path)
        # Blender also exposes paths ending with /Collection/<name>.
        if '.blend/' in normalized:
            normalized = normalized.split('.blend/', 1)[0] + '.blend'
        identity = lookup['by_native'].get(normalized)
        if identity:
            return identity
    return None


def verify_native(root, record):
    """Verify only the explicitly selected cached Collection, never all models."""
    from .native_blend import is_blend
    path = portable.inside(root, record['native_asset_path'])
    if record.get('native_source_sha256', record.get('sha256')) != record.get('sha256'):
        raise ValueError('角色缓存与原件登记不一致，请重建角色资产')
    expected = record.get('native_asset_sha256')
    if not path.is_file() or not expected or file_hash(path) != expected or not is_blend(path):
        raise ValueError('角色资产缓存校验失败，请重建角色资产')
    return path


def append_character(context, path, *, collection_name=None):
    """Append a real Collection; return only IDs added by this explicit load."""
    import bpy
    before_objects, before_collections = set(bpy.data.objects), set(bpy.data.collections)
    before_actions = set(bpy.data.actions)
    result = None
    try:
        with bpy.data.libraries.load(str(path), link=False) as (source, destination):
            names = list(source.collections)
            selected = collection_name if collection_name in names else None
            if not selected:
                if collection_name or len(names) != 1:
                    raise ValueError('角色资产中的 Collection 不完整')
                selected = names[0]
            destination.collections = [selected]
        collection = destination.collections[0]
        if collection is None:
            raise ValueError('角色 Collection 无法读取')
        context.scene.collection.children.link(collection)
        # A newly appended ID initially exposes a stale identity matrix_world
        # until its collection enters the evaluated view layer. Callers may
        # immediately adapt an Action or save a reference fingerprint, so finish
        # that evaluation before publishing/selecting this target.
        context.view_layer.update()
        objects = [obj for obj in collection.all_objects if obj not in before_objects]
        rigs = [obj for obj in objects if obj.type == 'ARMATURE']
        rig = max(rigs, key=lambda obj: len(obj.data.bones), default=None)
        result = {'armature': rig, 'objects': objects,
                  'collections': list(set(bpy.data.collections) - before_collections),
                  'actions': list(set(bpy.data.actions) - before_actions)}
        if rig is None or not any(obj.type == 'MESH' for obj in objects):
            raise ValueError('角色资产未包含完整骨架与模型')
        return result
    except Exception:
        cleanup_imported(result or {
            'objects': list(set(bpy.data.objects) - before_objects),
            'collections': list(set(bpy.data.collections) - before_collections),
            'actions': list(set(bpy.data.actions) - before_actions)})
        raise


def cleanup_imported(result):
    """Delete only IDs explicitly returned by an owned import/append."""
    import bpy
    for obj in result.get('objects', []):
        if bpy.data.objects.get(obj.name) is obj:
            bpy.data.objects.remove(obj, do_unlink=True)
    for collection in result.get('collections', []):
        if bpy.data.collections.get(collection.name) is collection:
            bpy.data.collections.remove(collection)
    for action in result.get('actions', []):
        if bpy.data.actions.get(action.name) is action and action.users <= int(action.use_fake_user):
            bpy.data.actions.remove(action)


def _snapshot_ids(bpy):
    return {name: set(getattr(bpy.data, name)) for name in
            ('objects', 'collections', 'actions', 'meshes', 'armatures', 'materials',
             'images', 'textures', 'node_groups', 'cameras', 'lights', 'worlds', 'scenes')}


def _cleanup_ids(bpy, before):
    # Objects/collections/scenes first release material/image dependencies. Never
    # purge global orphans: a user's pre-existing unused IDs must remain intact.
    for name in ('objects', 'scenes', 'collections', 'actions', 'meshes', 'armatures',
                 'materials', 'textures', 'node_groups', 'images', 'cameras', 'lights', 'worlds'):
        table = getattr(bpy.data, name)
        for block in list(table):
            if block not in before[name]:
                table.remove(block, do_unlink=True)


def _pack_material_images(objects, before):
    """Pack images on owned material/node copies, preserving user-shared IDs."""
    copied_materials, copied_images, copied_groups = {}, {}, {}
    seen_trees = set()

    def tree_images(tree):
        if tree is None or tree in seen_trees:
            return
        seen_trees.add(tree)
        for node in tree.nodes:
            image = getattr(node, 'image', None)
            if image is not None:
                if image in before['images']:
                    if image not in copied_images:
                        copied_images[image] = image.copy()
                    image = node.image = copied_images[image]
                if not image.packed_file and not image.packed_files:
                    try:
                        image.pack()
                    except RuntimeError as exc:
                        raise ValueError('角色贴图无法打包：' + image.name) from exc
                if not image.packed_file and not image.packed_files:
                    raise ValueError('角色贴图缺失：' + image.name)
                # Packed bytes are authoritative after move; do not persist a
                # download/computer-specific absolute texture path.
                image.filepath = '//textures/' + Path(image.filepath or image.name).name
            group = getattr(node, 'node_tree', None)
            if group is not None:
                if group in before['node_groups']:
                    if group not in copied_groups:
                        copied_groups[group] = group.copy()
                    group = node.node_tree = copied_groups[group]
                tree_images(group)

    for obj in objects:
        if obj.type != 'MESH':
            continue
        # Imported mesh data should be new. Copying protects a reused material
        # slot from altering a pre-existing scene material or active node.
        for slot in obj.material_slots:
            material = slot.material
            if material is None:
                continue
            if material in before['materials']:
                if material not in copied_materials:
                    copied_materials[material] = material.copy()
                material = slot.material = copied_materials[material]
            tree_images(material.node_tree if material.use_nodes else None)
            # Workbench TEXTURE uses the active image node. Prefer the actual
            # Base Color image over normals/roughness when one is linked.
            tree = material.node_tree if material.use_nodes else None
            if tree is not None:
                for node in tree.nodes:
                    if node.type != 'BSDF_PRINCIPLED':
                        continue
                    color = node.inputs.get('Base Color')
                    if color and color.is_linked:
                        image_node = color.links[0].from_node
                        if image_node.type == 'TEX_IMAGE':
                            tree.nodes.active = image_node
                            break


def _render_character(collection, destination, size):
    """Render real bound surfaces in a separate worker-only scene."""
    import bpy
    import numpy as np
    from mathutils import Vector
    from .character_thumbnail import framing
    scene = bpy.data.scenes.new('OcTap Character Thumbnail')
    scene.world = bpy.data.worlds.new('OcTap Character Thumbnail World')
    scene.collection.children.link(collection)
    # These are only the newly imported objects. Retain and restore their
    # visibility too, so rendering cannot change the asset's actual contents.
    visibility = [(obj, obj.hide_render, obj.hide_viewport) for obj in collection.all_objects]
    try:
        for obj, _render, _viewport in visibility:
            obj.hide_render = obj.type not in {'MESH', 'ARMATURE'}
            obj.hide_viewport = False
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            graph = bpy.context.evaluated_depsgraph_get()
            vertices = []
            for obj in collection.all_objects:
                if obj.type != 'MESH':
                    continue
                evaluated = obj.evaluated_get(graph)
                vertices.extend([list(evaluated.matrix_world @ Vector(point)) for point in evaluated.bound_box])
            if not vertices:
                raise ValueError('角色没有可显示的模型表面')
            fit = framing(np.asarray(vertices, dtype=float))
            center = Vector(fit['center'])
            camera_data = bpy.data.cameras.new('OcTap Character Thumbnail Camera')
            camera = bpy.data.objects.new('OcTap Character Thumbnail Camera', camera_data)
            scene.collection.objects.link(camera)
            camera.location = center + Vector(fit['direction']) * fit['distance']
            camera.rotation_euler = (center - camera.location).to_track_quat('-Z', 'Y').to_euler()
            camera_data.type = 'ORTHO'
            camera_data.ortho_scale = fit['ortho_scale']
            camera_data.clip_start = max(fit['distance'] / 10000, 1e-5)
            camera_data.clip_end = max(fit['distance'] * 10, 100.)
            scene.camera = camera
            scene.render.engine = 'BLENDER_WORKBENCH'
            scene.render.resolution_x = scene.render.resolution_y = int(size)
            scene.render.resolution_percentage = 100
            scene.render.image_settings.file_format = 'PNG'
            scene.render.film_transparent = False
            scene.render.filepath = str(destination)
            scene.display.shading.light = 'STUDIO'
            scene.display.shading.color_type = 'TEXTURE'
            scene.display.shading.background_type = 'WORLD'
            scene.display.shading.show_shadows = True
            scene.display.shading.show_cavity = True
            scene.world.color = (.055, .055, .055)
            scene.view_settings.view_transform = 'Standard'
            bpy.ops.render.render(write_still=True, scene=scene.name)
        if not Path(destination).is_file():
            raise ValueError('角色缩略图没有输出')
        return {'renderer': 'BLENDER_WORKBENCH', 'material_mode': 'texture', 'size': [size, size]}
    finally:
        for obj, render, viewport in visibility:
            obj.hide_render, obj.hide_viewport = render, viewport
        # The caller owns all newly created IDs and cleans them in its finally.


def _embed_preview(collection, path):
    import bpy
    with bpy.context.temp_override(id=collection):
        result = bpy.ops.ed.lib_id_load_custom_preview(filepath=str(path))
    if result != {'FINISHED'} or not collection.preview or not collection.preview.image_size[0]:
        raise ValueError('角色原生资产未写入缩略图')


def model_summary(objects):
    """Small roundtrip evidence about real bound meshes and packed textures."""
    import hashlib
    meshes = [obj for obj in objects if obj.type == 'MESH']
    rigs = [obj for obj in objects if obj.type == 'ARMATURE']
    materials = {slot.material for obj in meshes for slot in obj.material_slots if slot.material}
    images, trees = set(), set()

    def visit(tree):
        if tree is None or tree in trees:
            return
        trees.add(tree)
        for node in tree.nodes:
            image = getattr(node, 'image', None)
            if image is not None:
                images.add(image)
            visit(getattr(node, 'node_tree', None))

    for material in materials:
        visit(material.node_tree if material.use_nodes else None)
    packed = []
    missing = []
    for image in images:
        files = list(image.packed_files)
        if files:
            packed.extend(hashlib.sha256(item.packed_file.data).hexdigest() for item in files)
        elif image.packed_file:
            packed.append(hashlib.sha256(image.packed_file.data).hexdigest())
        else:
            missing.append(image.name)
    return {'objects': len(objects), 'meshes': len(meshes), 'armatures': len(rigs),
            'vertices': sum(len(obj.data.vertices) for obj in meshes),
            'bones': sum(len(obj.data.bones) for obj in rigs), 'materials': len(materials),
            'skinned_meshes': sum(any(mod.type == 'ARMATURE' and mod.object in rigs
                                       for mod in obj.modifiers) for obj in meshes),
            'images': len(images), 'packed_image_sha256': sorted(packed),
            'unpacked_images': sorted(missing)}


def _publish_cache(base, character_id, entry, updates, staged_blend, staged_png):
    from .asset_library import _lock
    payloads = [(Path(staged_png), portable.inside(base, updates['thumbnail']), 'thumbnail', 'thumbnail_sha256'),
                (Path(staged_blend), portable.inside(base, updates['native_asset_path']),
                 'native_asset_path', 'native_asset_sha256')]
    with _lock(base, name='characters'):
        current = portable._characters(base)
        if current['characters'].get(character_id) != entry:
            raise ValueError('角色登记在构建期间已改变，请重新构建')
        for _source, target, field, hash_field in payloads:
            if target.exists() and (not target.is_file() or entry.get(field) != updates[field]
                                    or not entry.get(hash_field) or file_hash(target) != entry[hash_field]):
                raise FileExistsError('目标已有未登记或已改动文件，未覆盖：' + str(target))
        published, backups = [], []
        try:
            for source, target, _field, hash_field in payloads:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    backup = source.with_name(source.name + '.previous')
                    os.replace(target, backup)
                    backups.append((backup, target))
                os.replace(source, target)
                published.append((target, updates[hash_field]))
            current['characters'][character_id] = dict(entry, **updates)
            atomic_json(portable.inside(base, portable.CHARACTERS), current)
        except Exception:
            for target, digest in reversed(published):
                if target.is_file() and file_hash(target) == digest:
                    target.unlink()
            for backup, target in reversed(backups):
                if backup.is_file() and not target.exists():
                    os.replace(backup, target)
            raise


def build_character_asset(root, character_id, output_dir=None, *, thumbnail_size=256, force=False):
    """Build one verified FBX as a packed, compressed, real Collection asset.

    Intended for an explicitly launched isolated Blender worker. Existing valid
    caches are reusable. A failed build publishes no registry update; only this
    call's imported/created IDs are cleaned. Rendering is never started at import.
    """
    import bpy
    from . import asset_library, motion, native_blend
    base = portable._root(root)
    registry = portable._characters(base)
    entry = registry['characters'].get(character_id)
    if not isinstance(entry, dict):
        raise ValueError('当前资源库尚未登记此角色')
    if not isinstance(character_id, str) or not character_id or any(c in character_id for c in '/\\:\x00'):
        raise ValueError('无效角色标识')
    if not force and entry.get('native_asset_path') and entry.get('thumbnail'):
        try:
            verify_native(base, entry)
            png = portable.inside(base, entry['thumbnail'])
            if png.is_file() and file_hash(png) == entry.get('thumbnail_sha256'):
                return dict(entry, id=character_id, reused=True)
        except ValueError:
            pass
    verified = portable.resolve_character(base, character_id, verify=True)
    if Path(verified['path']).suffix.lower() != '.fbx':
        raise ValueError('原生角色构建当前支持 FBX；其他角色仍可手动导入')
    if not 64 <= int(thumbnail_size) <= 1024:
        raise ValueError('角色缩略图尺寸超出范围')
    manifest = portable._read(portable.inside(base, portable.MANIFEST), {})
    identity = manifest.get('id')
    if not identity:
        raise ValueError('当前目录尚未配置可移动资源库')
    directory = Path(output_dir) if output_dir is not None else asset_library.native_root(base) / CATALOG_KEY
    if not directory.is_absolute():
        directory = portable.inside(base, str(directory))
    directory = portable.inside(base, portable.relative_path(base, directory))
    destination = directory / (character_id + '.blend')
    thumbnail = portable.inside(base, '.octap/character-thumbnails/' + character_id + '.png')
    directory.mkdir(parents=True, exist_ok=True)
    thumbnail.parent.mkdir(parents=True, exist_ok=True)
    catalog_id = asset_library.ensure_resource_catalog(CATALOG_KEY, base)
    before = _snapshot_ids(bpy)
    selected = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    scene = bpy.context.scene
    frame, subframe = scene.frame_current, scene.frame_subframe
    try:
        # Staging lives outside the Blender-scanned Assets tree. Even a worker
        # crash cannot expose a half-built .blend as another visible asset.
        with tempfile.TemporaryDirectory(prefix='.character-', dir=thumbnail.parent) as staging:
            staging = Path(staging)
            result = motion.import_character(bpy.context, verified['path'], image_search=False)
            objects = list(result.get('objects', []))
            rig = result.get('armature')
            if (not objects or any(obj in before['objects'] for obj in objects) or rig not in objects
                    or rig is None or rig.type != 'ARMATURE' or not any(obj.type == 'MESH' for obj in objects)):
                raise ValueError('角色原件未包含完整的新骨架与模型')
            # Blender displays the Collection name under its asset thumbnail;
            # stable IDs belong in tags/properties, while users see model names.
            collection = bpy.data.collections.new(str(verified.get('title') or character_id))
            scene.collection.children.link(collection)
            for obj in objects:
                for old_collection in list(obj.users_collection):
                    old_collection.objects.unlink(obj)
                collection.objects.link(obj)
            _pack_material_images(objects, before)
            for block in (collection, rig):
                block[CHARACTER_ID_PROPERTY] = character_id
                block[LIBRARY_ID_PROPERTY] = identity
                block[CHARACTER_SHA_PROPERTY] = verified['sha256']
            rig['octap_source_path'] = verified['relative_path']
            for action in result.get('actions', []):
                action['octap_source_path'] = verified['relative_path']
            if character_id in {'X_BOT', 'Y_BOT'}:
                rig['octap_default_character_id'] = character_id
                rig['octap_default_character_sha256'] = verified['sha256']
            collection.asset_mark()
            collection.asset_data.catalog_id = catalog_id
            collection.asset_data.description = verified.get('title', character_id)
            for tag in (CHARACTER_TAG, character_id, identity):
                collection.asset_data.tags.new(tag)
            staged_png, staged_blend = staging / 'character.png', staging / 'character.blend'
            render = _render_character(collection, staged_png, int(thumbnail_size))
            _embed_preview(collection, staged_png)
            native_blend.write_library(staged_blend, {collection})
            updates = {'native_asset_path': portable.relative_path(base, destination),
                       'native_asset_sha256': file_hash(staged_blend),
                       'native_source_sha256': verified['sha256'], 'native_library_id': identity,
                       'native_collection_name': collection.name,
                       'thumbnail': portable.relative_path(base, thumbnail),
                       'thumbnail_sha256': file_hash(staged_png),
                       'catalog_key': CATALOG_KEY, 'thumbnail_render': render,
                       'native_model': model_summary(objects)}
            _publish_cache(base, character_id, entry, updates, staged_blend, staged_png)
            clear_cache(base)
            return dict(entry, **updates, id=character_id, reused=False)
    finally:
        scene.frame_set(frame, subframe=subframe)
        _cleanup_ids(bpy, before)
        for obj in list(bpy.context.selected_objects):
            obj.select_set(False)
        for obj in selected:
            if bpy.data.objects.get(obj.name) is obj:
                obj.select_set(True)
        if active is None or bpy.data.objects.get(active.name) is active:
            bpy.context.view_layer.objects.active = active
