"""Export an editable project copy and collect its media in an isolated Blender."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ExportHelper


class OCTAP_OT_export_previs_blend(bpy.types.Operator, ExportHelper):
    bl_idname = 'octap_motion.export_previs_blend'
    bl_label = '导出 Blender 工程'
    bl_description = '另存完整工程，或导出可在原生 Blender 中继续编辑的纯净工程'
    filename_ext = '.blend'
    filter_glob: StringProperty(default='*.blend', options={'HIDDEN'})
    project_type: EnumProperty(name='工程类型', items=(
        ('FULL', '完整工程', '保留预演记录并收集参考素材，方便继续使用插件'),
        ('CLEAN', '纯净工程', '仅在副本中清理插件记录，保留当前生效的动画和所需素材')),
        default='FULL', options={'SKIP_SAVE'})
    include_source: BoolProperty(name='确认随附原片', default=False, options={'SKIP_SAVE'})
    convert_ik: BoolProperty(name='导出时将内置角色转为 IK', default=False, options={'SKIP_SAVE'},
                             description='只在副本中转换内置 FK 角色，保留可编辑的 IK 控制器')

    def invoke(self, context, event):
        if not self.properties.is_property_set('convert_ik'):
            self.convert_ik = context.scene.octap_motion.export_convert_ik
        self._last_type = 'FULL'
        self._uses = None
        if not self.filepath:
            self.filepath = context.blend_data.filepath or 'Untitled.blend'
        # Never offer the file browser's overwrite confirmation for a copy-only operation.
        self.check_existing = False
        self.check(context)
        return ExportHelper.invoke(self, context, event)

    def check(self, context):
        changed = ExportHelper.check(self, context)
        if getattr(self, '_last_type', 'FULL') != self.project_type:
            self._last_type = self.project_type
            self.include_source = False
            self._uses = None
            path = Path(self.filepath)
            if path.name:
                if self.project_type == 'CLEAN':
                    self._full_name = path.name
                    self.filepath = str(path.with_name(path.stem + '_交付.blend'))
                elif getattr(self, '_full_name', '') and path.name == Path(self._full_name).stem + '_交付.blend':
                    self.filepath = str(path.with_name(self._full_name))
            return True
        return changed

    def draw(self, context):
        layout = self.layout
        layout.label(text='工程类型')
        layout.row(align=True).prop(self, 'project_type', expand=True)
        layout.prop(self, 'convert_ik')
        if self.project_type == 'CLEAN':
            from .previs_clean_check import source_uses
            layout.label(text='仅处理副本。', icon='INFO')
            layout.label(text='继续修整请保留原工程。')
            if getattr(self, '_uses', None) is None:
                self._uses = source_uses()
            if self._uses:
                box = layout.box()
                box.label(text='原片参与成片。', icon='ERROR')
                box.label(text='随工程交付将包含原片。')
                for use in self._uses:
                    box.label(text=use)
                box.prop(self, 'include_source')
        else:
            layout.label(text='保留预演记录并收集参考素材。', icon='INFO')

    @classmethod
    def poll(cls, context):
        return context.scene is not None and not context.scene.octap_motion.busy

    def execute(self, context):
        from . import jobs
        from .operators import _launch, _require_task_slot
        try:
            _require_task_slot(context)
            if not self.filepath or not os.path.basename(self.filepath).strip():
                raise ValueError('请指定导出文件名')
            output = Path(bpy.path.ensure_ext(bpy.path.abspath(self.filepath), self.filename_ext))
            if os.path.lexists(output) or os.path.lexists(_resource_dir(output)):
                raise ValueError('工程或同名资源目录已存在，请换一个名称')
            output = output.resolve()
            include_source = False
            if self.project_type == 'CLEAN':
                from .previs_clean_check import check_preview, source_uses
                check_preview()
                uses = source_uses()
                if uses and not self.include_source:
                    raise ValueError('原片用于' + '、'.join(uses) + '，请确认随附原片或取消导出')
                include_source = bool(uses)
            output.parent.mkdir(parents=True, exist_ok=True)
            base = Path(bpy.data.filepath).parent if bpy.data.filepath else Path.cwd()
            convert = (self.convert_ik if self.properties.is_property_set('convert_ik')
                       else context.scene.octap_motion.export_convert_ik)
            job = jobs.new_job('export_previs_blend', dict(output=str(output), original_dir=str(base),
                               project_type=self.project_type, include_source=include_source, convert_ik=convert))
            snapshot = job / 'snapshot.blend'
            status = bpy.ops.wm.save_as_mainfile(filepath=str(snapshot), copy=True, relative_remap=True,
                                                  check_existing=False)
            if 'FINISHED' not in status:
                raise RuntimeError('当前工程快照保存失败')
            _launch(context, job, [bpy.app.binary_path, '--background', '--factory-startup', '--disable-autoexec',
                                   '--offline-mode', str(snapshot), '--python-exit-code', '7', '--python',
                                   str(Path(__file__).resolve()), '--', str(job / 'job.json')])
        except (OSError, RuntimeError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def _resource_dir(output):
    return output.with_name(output.stem + '_资源')


class Media:
    def __init__(self, folder):
        self.folder = folder
        self.sources = {}
        self.delivery_source = None
        self.warnings = set()

    def collect(self, filename, label, original_dir=None):
        if not filename:
            return filename
        if original_dir is not None and filename.startswith('//'):
            source = original_dir / filename[2:]
        else:
            source = Path(bpy.path.abspath(filename))
        source = source.resolve()
        if not source.is_file():
            self.warnings.add(f'{label} — {filename}')
            return filename
        if (self.delivery_source and source not in self.sources
                and source.suffix.lower() in {'.mp4','.mov','.avi','.webm','.mkv','.m4v','.mxf','.mpg','.mpeg'}):
            # Never silently attach other shots' footage to a single-take delivery.
            from .storage import file_hash
            if source.stat().st_size != self.delivery_source.stat().st_size or file_hash(source)!=file_hash(self.delivery_source):
                raise ValueError('工程引用了其他视频，已停止自动交付。请核对其他场景或单独导出该镜头')
            self.sources[source] = self.sources[self.delivery_source]
        if source not in self.sources:
            # Keep sequence members in one directory and separate homonymous
            # files from different source folders.
            key = hashlib.sha256(os.fsencode(str(source.parent))).hexdigest()[:16]
            target = self.folder / key / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            self.sources[source] = '//' + (Path(self.folder.name) / key / source.name).as_posix()
        return self.sources[source]

    def strip(self, strip):
        if strip.type == 'MOVIE':
            strip.filepath = self.collect(strip.filepath, strip.name)
        elif strip.type == 'IMAGE':
            directory = bpy.path.abspath(strip.directory)
            paths = [self.collect(str(Path(directory) / e.filename), strip.name) for e in strip.elements]
            if paths and all(p.startswith('//') for p in paths):
                strip.directory = paths[0].rsplit('/', 1)[0] + '/'

    def plugin_paths(self, scene, original_dir):
        def relink(group, key):
            if group and isinstance(group.get(key), str):
                group[key] = self.collect(group[key], scene.name, original_dir)

        settings = scene.octap_motion
        # Assign the original binding last: the override has an RNA update callback.
        paths = {k: getattr(settings, k, '') for k in
                 ('video_path', 'reference_video_path', 'render_reference_override', 'render_reference_original')}
        for key, value in paths.items():
            if value:
                setattr(settings, key, self.collect(value, scene.name, original_dir))
            elif key == 'render_reference_original' and paths['render_reference_override']:
                settings.render_reference_original = ''
        for group, key, field in ((scene, 'octap_previs_project', 'source'),
                                  (settings, 'last_video_reference_json', 'reference_video_path'),
                                  (settings, 'generated_metadata_json', 'reference_video_path'),
                                  (settings, 'preview_reference_json', 'reference_video_path')):
            value = getattr(settings, key) if group is settings else group.get(key)
            if not isinstance(value, str) or not value:
                continue
            try:
                record = json.loads(value)
            except ValueError:
                continue
            if isinstance(record, dict) and isinstance(record.get(field), str):
                relink(record, field)
                encoded = json.dumps(record, ensure_ascii=False, separators=(',', ':'))
                if group is settings:
                    setattr(settings, key, encoded)
                else:
                    group[key] = encoded

    def gather(self, original_dir):
        # Blender embeds still textures (including supported tiled images),
        # fonts and sounds. Video clips and VSE media use local relative files.
        bpy.ops.file.pack_all()
        if bpy.data.libraries:
            try:
                bpy.ops.file.pack_libraries()
            except RuntimeError as exc:
                self.warnings.add(str(exc))
        packed = set()
        for collection in (bpy.data.images, bpy.data.movieclips, bpy.data.sounds,
                           bpy.data.fonts, bpy.data.cache_files, bpy.data.volumes):
            for item in collection:
                if item.filepath and getattr(item, 'packed_file', None):
                    packed.add(Path(bpy.path.abspath(item.filepath, library=item.library)).resolve())
                if item.library or getattr(item, 'packed_file', None) or not item.filepath:
                    continue
                if item.filepath == '<builtin>':
                    continue
                if getattr(item, 'source', '') in {'TILED', 'SEQUENCE'} or getattr(item, 'is_sequence', False):
                    self.warnings.add(f'{item.name}（外部序列） — {item.filepath}')
                    continue
                item.filepath = self.collect(item.filepath, item.name)
        for scene in bpy.data.scenes:
            if scene.library:
                continue
            self.plugin_paths(scene, original_dir)
            if scene.sequence_editor:
                for strip in scene.sequence_editor.strips_all:
                    self.strip(strip)
        # List remaining file dependencies exposed by Blender, including paths
        # inside linked data. Blender can also list output directories here.
        brushes = Path(bpy.utils.resource_path('LOCAL')) / 'datafiles/assets/brushes'
        # Appended local IDs retain their originating .blend as a weak reference.
        # They remain usable without it. Preserve warnings for actual linked libraries.
        from collections import Counter
        origins = Counter(Path(bpy.path.abspath(ref.filepath)).resolve() for item in bpy.data.user_map()
                          if not item.library and (ref := getattr(item,'library_weak_reference',None))
                          and ref.filepath)
        linked = {Path(bpy.path.abspath(lib.filepath)).resolve() for lib in bpy.data.libraries}
        for name in bpy.utils.blend_paths(absolute=True, packed=False, local=False):
            path = Path(name)
            if path.suffix.lower()=='.blend' and path.resolve() not in linked and origins[path.resolve()]:
                origins[path.resolve()] -= 1
                continue
            if (name and path.is_file() and path.resolve() not in packed and
                    not path.resolve().is_relative_to(brushes) and not path.resolve().is_relative_to(self.folder)):
                self.warnings.add(str(path))


def export_project(output, original_dir, *, adjacent_media=None):
    output = Path(output)
    assets = _resource_dir(output)
    if output.exists() or assets.exists():
        raise FileExistsError('工程或同名资源目录已存在，请换一个名称')
    bpy.context.preferences.filepaths.save_version = 0
    with tempfile.TemporaryDirectory(prefix='.octap-project-', dir=output.parent) as folder:
        stage = Path(folder)
        project = stage / output.name
        # Move the worker snapshot to the final relative directory structure
        # first. Only built-in relative paths are remapped by Blender itself.
        if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(project), relative_remap=True):
            raise RuntimeError('工程快照写入失败')
        media = Media(stage / assets.name)
        if adjacent_media:
            source, adjacent = adjacent_media
            if adjacent.parent != output.parent or not adjacent.is_file():
                raise ValueError('原片副本与工程须在同一交付目录')
            media.delivery_source = source.resolve()
            media.sources[media.delivery_source] = '//' + adjacent.name
        scene_count = len(bpy.data.scenes)
        try:
            media.gather(Path(original_dir))
            if media.warnings:
                media.folder.mkdir(exist_ok=True)
                (media.folder / '外部依赖.txt').write_text('\n'.join(sorted(media.warnings)), encoding='utf8')
            if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(project), compress=True):
                raise RuntimeError('完整工程保存失败')
        finally:
            # VSE and movie clips keep open OS handles to the media they read.
            # Release the background worker's file before committing its directory.
            bpy.ops.wm.read_factory_settings(use_empty=True)
        moved_assets = False
        try:
            if media.folder.exists():
                os.rename(media.folder, assets)
                moved_assets = True
            if os.name == 'nt':
                os.rename(project, output)
            else:
                os.link(project, output)
        except Exception:
            if moved_assets:
                os.rename(assets, media.folder)
            raise
    return dict(output=str(output), assets=str(assets) if assets.is_dir() else '', external_files=len(media.sources),
                warnings=sorted(media.warnings), scene_count=scene_count)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from storage import atomic_json
    from version_guard import validate
    path = Path(sys.argv[sys.argv.index('--') + 1])
    try:
        job = json.loads(path.read_text('utf8'))
        validate(job)
        # Blender 5 stores PropertyGroup values in typed RNA storage. Register
        # only their definitions in this worker, without UI, agents or timers.
        from importlib import import_module
        addon_dir = Path(__file__).resolve().parent
        sys.path.insert(0, str(addon_dir.parent))
        import_module(addon_dir.name + '.properties').register()
        mode = job.get('project_type', 'FULL')
        if mode not in {'CLEAN', 'FULL'}:
            raise ValueError('不支持的工程类型')
        if mode == 'CLEAN':
            delivery = import_module(addon_dir.name + '.previs_clean_export')
            checked = delivery.preflight(job)
        ik_result=None
        if job.get('convert_ik'):
            api=import_module(addon_dir.name+'.export')
            context=bpy.context
            previous=context.scene
            seen=set()
            ik_result=dict(converted=[],existing=[],preserved=[])
            try:
                for scene in (previous,*(s for s in bpy.data.scenes if s!=previous and not s.library)):
                    context.window.scene=scene
                    rigs=[r for r in scene.objects if r.type=='ARMATURE' and r not in seen]
                    items=api.prepare_export_ik(context,rigs)
                    for key,names in items.items():ik_result[key].extend(names)
                    seen.update(rigs)
            finally:context.window.scene=previous
        if mode == 'CLEAN':
            info = delivery.export(job, path, checked, _resource_dir(Path(job['output'])), Media)
            message = '交付副本已保存'
            if info['assets']:
                message += '，请连同同名资源目录一起交付'
        else:
            info = export_project(job['output'], job['original_dir'])
            message = '完整工程已导出' if not info['warnings'] else '工程已导出，资源目录中有外部依赖说明'
        if ik_result:
            info['ik']=ik_result
            message+=f"，IK 转换 {len(ik_result['converted'])}，已有 {len(ik_result['existing'])}，保留 {len(ik_result['preserved'])}"
        atomic_json(path.with_name('result.json'), dict(ok=True, state='complete', message=message, **info))
    except Exception as exc:
        traceback.print_exc()
        atomic_json(path.with_name('result.json'), dict(ok=False, state='failed', message=str(exc)))
        raise


if __name__ == '__main__':
    main()
