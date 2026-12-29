"""Portable native dependencies for the clean path only."""
from pathlib import Path

import bpy

from .previs_clean_data import ids


def _path(owner, field, value):
    # Blender's fixed-size DNA path buffers aren't always zero-initialised
    # when shortened. Set through RNA only; never edit the .blend bytes.
    old = getattr(owner, field)
    if old == value:
        return
    if old:
        setattr(owner, field, '_' * 1023)
    setattr(owner, field, value)
    if getattr(owner, field).replace('\\', '/') != value.replace('\\', '/'):
        raise ValueError(f'资源路径无法完整保存，请缩短导出目录或素材名：{value}')


def _neutral_outputs():
    # Blender serializes the last file browser directory with the workspace.
    # It is a UI preference, not a media link.
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == 'FILE_BROWSER' and space.params and space.browse_mode == 'FILES':
                    space.params.directory = b'_' * 767
                    space.params.directory = b'//'
    for scene in bpy.data.scenes:
        path = scene.render.filepath
        if path and (not path.startswith('//') or '..' in Path(path[2:]).parts):
            tail = '' if path.endswith(('/', '\\')) else Path(path).name
            _path(scene.render, 'filepath', '//renders/' + tail)
    for block in ids():
        if block.library:
            continue
        weak = block.library_weak_reference
        if weak and weak.filepath:
            # Appended (local) data, not linked libraries. This is an import
            # hint used for future re-appends, never a live media dependency.
            _path(weak, 'filepath', '')
            if weak.id_name and 'OcTap' in weak.id_name and weak.id_name[2:] != block.name:
                weak.id_name = weak.id_name[:2] + block.name
        if isinstance(block, bpy.types.NodeTree):
            for node in block.nodes:
                if node.type != 'OUTPUT_FILE':
                    continue
                for field in ('base_path', 'directory'):
                    if not hasattr(node, field):
                        continue
                    path = getattr(node, field)
                    if path and (not path.startswith('//') or '..' in Path(path[2:]).parts):
                        _path(node, field, f'//renders/{node.name.replace("/", "_")}/')
    for text in bpy.data.texts:
        if text.filepath:
            _path(text, 'filepath', '')


def _relink_strip(strip, collect):
    if strip.type == 'MOVIE':
        old = strip.filepath
        new = collect(old, strip.name)
        # Movie strips keep a directory and element filename in separate
        # buffers. Overwrite the local directory before assigning the link.
        strip.filepath = '//' + '_' * 990 + '/' + Path(old).name
        strip.filepath = new
        if strip.filepath.replace('\\', '/') != new:
            raise ValueError(f'剪辑路径写入失败：{strip.name}')
    elif strip.type == 'IMAGE':
        directory = Path(bpy.path.abspath(strip.directory))
        files = [collect(str(directory / element.filename), strip.name) for element in strip.elements]
        if not files or len({s.rsplit('/', 1)[0] for s in files}) != 1:
            raise ValueError(f'剪辑序列无法安全迁移：{strip.name}')
        _path(strip, 'directory', files[0].rsplit('/', 1)[0] + '/')


def _legacy_sound(scene, strip):
    # 4.5 has no file_path_foreach and SoundStrip exposes no directory
    # setter. Only a simple, unlinked strip may be reconstructed losslessly.
    editor = scene.sequence_editor
    sound = strip.sound
    if (strip.name not in editor.strips or strip.modifiers or getattr(strip, 'connections', ()) or
            len(strip.retiming_keys) or strip.keys() or not sound or not sound.packed_file or
            (scene.animation_data and (scene.animation_data.action or scene.animation_data.drivers or
                                       scene.animation_data.nla_tracks))):
        raise ValueError(f'此版本无法安全迁移复杂声音条，请在新版 Blender 导出：{strip.name}')
    # Construct the strip from a transient relative source. Keep the original
    # Sound ID, settings and packed bytes, and discard the temporary Sound.
    path = Path(bpy.path.abspath(sound.filepath))
    root = Path(bpy.data.filepath).parent / 'packed'
    if path.parent != root:
        raise ValueError(f'无法安全迁移声音条：{strip.name}')
    root.mkdir(exist_ok=True)
    fields = ['name', 'channel', 'frame_start', 'animation_offset_start', 'animation_offset_end',
              'frame_offset_start', 'frame_offset_end', 'mute', 'lock', 'volume', 'pan', 'sound_offset',
              'color_tag', 'show_waveform', 'blend_alpha', 'blend_type', 'use_default_fade', 'effect_fader',
              'use_linear_modifiers', 'select', 'select_left_handle', 'select_right_handle']
    props = {k: getattr(strip, k) for k in fields if hasattr(strip, k)}
    active = editor.active_strip == strip
    with path.open('xb') as f:
        f.write(sound.packed_file.data)
    try:
        # 4.5 also stores Editing.last_sound_dir in a fixed buffer. Resolve
        # the same file through a longer relative spelling before shortening.
        padding = '//' + './' * 370 + sound.filepath[2:]
        scratch = editor.strips.new_sound('缓存目录', padding, strip.channel, int(strip.frame_start))
        tmp = scratch.sound
        editor.strips.remove(scratch)
        if tmp != sound and not tmp.users:
            bpy.data.sounds.remove(tmp)
        new = editor.strips.new_sound('迁移声音', sound.filepath, strip.channel, int(strip.frame_start))
        tmp = new.sound
        new.sound = sound
        editor.strips.remove(strip)
        if tmp != sound and not tmp.users:
            bpy.data.sounds.remove(tmp)
        for k, value in props.items():
            if getattr(new, k) != value:
                setattr(new, k, value)
        if active:
            editor.active_strip = new
    finally:
        path.unlink()


def _audio_paths(scene, raw_paths):
    sounds = [s for s in scene.sequence_editor.strips_all if s.type == 'SOUND']
    if not sounds:
        return
    if not hasattr(bpy.data, 'file_path_foreach'):
        for strip in sounds:
            _legacy_sound(scene, strip)
        return
    # The VSE retains a second path in StripData even when the Sound ID is
    # packed. Match only paths of the exact sound files used in this scene.
    changes = {raw_paths[s.sound]: s.sound.filepath for s in sounds if s.sound in raw_paths}
    pads = {}

    def hide(owner, path, meta):
        if path and not meta.is_readonly:
            original = Path(bpy.path.abspath(path)).resolve()
            if original in changes:
                placeholder = f'//tmp{len(pads):08d}' + '_' * 736 + '/' + original.name
                pads[placeholder[:32]] = changes[original]
                return placeholder

    bpy.data.file_path_foreach(hide, subset={scene})
    bpy.data.file_path_foreach(lambda owner, path, meta: pads.get(path[:32]), subset={scene})


def gather(media, source_paths, allow_source):
    if bpy.data.libraries:
        names = '、'.join(lib.name for lib in bpy.data.libraries)
        raise ValueError(f'外链库无法安全清理，请在工作副本中先将链接数据本地化：{names}')

    def collect(path, label):
        if not path:
            raise ValueError(f'素材路径为空：{label}')
        original = Path(bpy.path.abspath(path)).resolve()
        if original in source_paths and not allow_source:
            raise ValueError('原片参与成片，请确认随附原片后再导出')
        if original.name.lower() in {'job.json', 'snapshot.blend', 'previs.json', 'result.json'}:
            raise ValueError(f'工作记录仍被引用，请先解除引用：{label}')
        if not original.is_file():
            raise ValueError(f'缺少必要素材：{label}（{original.name}）')
        value = media.collect(path, label)
        if media.warnings:
            raise ValueError(f'无法复制素材：{label}')
        return value

    # This worker does not call Media.plugin_paths. Drop unused, unsaved
    # source datablocks before pack_all could embed a reference-only movie.
    for collection in (bpy.data.movieclips, bpy.data.images, bpy.data.sounds):
        for obj in tuple(collection):
            if not obj.filepath or Path(bpy.path.abspath(obj.filepath)).resolve() not in source_paths:
                continue
            if not (obj.users or obj.use_fake_user or obj.asset_data):
                collection.remove(obj, do_unlink=False)
            elif not allow_source:
                raise ValueError(f'原片参与成片，请确认随附原片：{obj.name}')
    raw_paths = {s: Path(bpy.path.abspath(s.filepath)).resolve() for s in bpy.data.sounds if s.filepath}
    _neutral_outputs()
    if 'FINISHED' not in bpy.ops.file.pack_all():
        raise RuntimeError('素材打包失败，请检查必要素材是否存在')
    for collection in (bpy.data.images, bpy.data.movieclips, bpy.data.sounds,
                       bpy.data.fonts, bpy.data.cache_files, bpy.data.volumes):
        for item in collection:
            raw = item.filepath
            if not raw or raw == '<builtin>':
                continue
            packed = getattr(item, 'packed_file', None)
            packed_files = list(getattr(item, 'packed_files', ()))
            if getattr(item, 'source', '') == 'SEQUENCE' or getattr(item, 'is_sequence', False):
                raise ValueError(f'无法安全迁移外部序列，请先转为单个素材：{item.name}')
            if getattr(item, 'source', '') == 'TILED' and len(packed_files) != len(item.tiles):
                raise ValueError(f'缺少贴图分块：{item.name}')
            if packed or packed_files:
                new = '//packed/' + Path(raw).name
                for f in packed_files:
                    _path(f, 'filepath', '//packed/' + Path(f.filepath).name)
            else:
                new = collect(raw, item.name)
            _path(item, 'filepath_raw' if isinstance(item, bpy.types.Image) else 'filepath', new)
    for scene in bpy.data.scenes:
        if scene.sequence_editor:
            for strip in scene.sequence_editor.strips_all:
                _relink_strip(strip, collect)
            _audio_paths(scene, raw_paths)

