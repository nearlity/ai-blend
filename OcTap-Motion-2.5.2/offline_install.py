"""Resumable local package installation. No network and no Blender dependency."""
from pathlib import Path
from contextlib import nullcontext
import argparse
import os
import shutil
import subprocess
import sys
import time
import traceback

if not __package__:
    # The UI launches Python with -I; only admit this installed script directory.
    sys.path.insert(0,str(Path(__file__).resolve().parent))

try:
    from . import offline_packages as packages, offline_staging, offline_library, runtime, hand_runtime, text_runtime, prerequisites
    from .storage import data_root, read_json, atomic_json, file_hash
except ImportError:
    import offline_packages as packages, offline_staging, offline_library, runtime, hand_runtime, text_runtime, prerequisites
    from storage import data_root, read_json, atomic_json, file_hash


def current_paths():
    """Installed files and locally verified inference are deliberately separate states."""
    paths = {}
    try:from . import ort_compat
    except ImportError:import ort_compat
    compat_root=ort_compat.locate()
    if compat_root:paths['ort_compat']=str(compat_root)
    root = runtime.runtime_root()
    try:
        if __package__:
            from . import previs_semantics, motionbricks_client
        else:
            import previs_semantics, motionbricks_client
        semantics = previs_semantics.component_path(root)
        if (semantics / 'model/config.json').is_file():
            paths['semantics'] = str(semantics)
        motionbricks = motionbricks_client.model_path(root)
        if motionbricks.is_file() and motionbricks.stat().st_size == motionbricks_client.SIZE:
            paths['motionbricks'] = str(motionbricks.parent)
    except (OSError, ValueError, IndexError):
        pass
    if runtime.runtime_python().is_file() and runtime.discover_models()['weights']['ready']:
        paths['video'] = str(root)
    try:
        if __package__:
            from .interaction_runtime import locate
        else:
            from interaction_runtime import locate
        paths['interaction']=str(locate())
    except (OSError,ValueError,IndexError):
        pass
    try:
        if __package__:
            from .interaction_runtime import pose_model
        else:
            from interaction_runtime import pose_model
        pose=pose_model(root)
        if pose:paths['interaction_pose']=str(pose.parent)
    except (OSError,ValueError,IndexError):
        pass
    if hand_runtime.python_path().is_file() and hand_runtime.model_path().is_file():
        paths['hands'] = str(hand_runtime.root())
    try:
        if __package__:from .previs_model import locate as camera_root
        else:from previs_model import locate as camera_root
        camera=camera_root()
        if camera:paths['camera']=str(camera)
    except (OSError,ValueError,IndexError):pass
    try:
        if __package__:
            from .person_identity import locate as identity_root
        else:
            from person_identity import locate as identity_root
        identity=identity_root()
        if identity:paths['identity']=str(identity)
    except (OSError,ValueError,IndexError):
        pass
    try:
        text_runtime.inspect(text_runtime.root())
        paths['text'] = str(text_runtime.root())
    except (OSError, ValueError, TypeError):
        pass
    from_resource = runtime.discover_models()['smplx']['path']
    if from_resource:
        paths['smplx'] = from_resource
    library = (read_json(data_root() / 'settings.json', {}) or {}).get('library_path') or str(data_root() / 'assets')
    if offline_library.has_actions(Path(library),mixamo=True):
        paths['library'] = library
    return paths


def destination(root, package):
    # Environment compatibility identity and content identity survive plugin upgrades.
    return packages.no_links(Path(root) / 'components' / package['feature'] /
                             (package['version'] + '-' + package['manifest_sha256'][:12]))


def valid_compat(path):
    try:
        validate_layout('ort_compat',Path(path))
        return True
    except (OSError,ValueError):
        return False


def reusable(package,path,cancelled,progress):
    feature=package['feature']
    try:
        if feature=='ort_compat':
            return valid_compat(path)
        if feature=='library':
            return offline_library.matches(path,package,cancelled=cancelled,progress=progress)
        try:from .offline_reuse import valid_payload
        except ImportError:from offline_reuse import valid_payload
        return valid_payload(feature,path,package,cancelled=cancelled,progress=progress)
    except InterruptedError:
        raise
    except (OSError, KeyError, TypeError, ValueError):
        return False


def install_destination(root,package,matches):
    target=destination(root,package)
    # An incomplete installation may contain user edits or have open files.
    # Select an intact previous repair or a fresh sibling, never overwrite it.
    base=target;number=0
    while target.exists() and not matches(package,target):
        number+=1
        target=packages.no_links(base.with_name(base.name+'-repair-'+str(number)))
    return target


def validate_layout(feature, root):
    if feature == 'motionbricks':
        try:from .motionbricks_client import verify_model, MODEL
        except ImportError:from motionbricks_client import verify_model, MODEL
        verify_model(root / MODEL)
        return
    if feature == 'semantics':
        config = read_json(root / 'model/config.json', {}) or {}
        index = read_json(root / 'model/model.safetensors.index.json', {}) or {}
        shards = set((index.get('weight_map') or {}).values())
        if config.get('model_type') != 'qwen2_5_vl' or config.get('hidden_size') != 3584 or not shards:
            raise packages.PackageError('素材理解模型配置不完整')
        for name in shards:
            if not isinstance(name, str) or Path(name).name != name or not name.endswith('.safetensors'):
                raise packages.PackageError('素材理解模型分片路径无效')
            if not (root / 'model' / name).is_file() or (root / 'model' / name).stat().st_size == 0:
                raise packages.PackageError('素材理解模型分片不完整')
        needed = ['model/tokenizer.json', 'model/preprocessor_config.json']
        if any(not (root / name).is_file() for name in needed) or any(
                not (root / 'lib' / name).is_dir() for name in
                ('transformers', 'accelerate', 'bitsandbytes', 'huggingface_hub', 'tokenizers', 'regex')):
            raise packages.PackageError('素材理解的处理器或独立依赖不完整')
        return
    if feature == 'ort_compat':
        try:from .ort_compat import validate
        except ImportError:from ort_compat import validate
        validate(root)
        return
    if feature == 'video':
        needed = ['runtime/Scripts/python.exe', 'runtime/Scripts/python311.dll',
                  *('models/checkpoints/' + name for name, _, _ in runtime.PUBLIC_MODELS[:4])]
    elif feature == 'interaction':
        if __package__:
            from .interaction_runtime import REQUIRED,validate_manifest
        else:
            from interaction_runtime import REQUIRED,validate_manifest
        validate_manifest(root)
        needed=list(REQUIRED)
    elif feature == 'interaction_pose':
        if __package__:
            from .interaction_runtime import POSE_SHA256
        else:
            from interaction_runtime import POSE_SHA256
        if file_hash(root/'vitpose-h-multi-coco.pth')!=POSE_SHA256:
            raise packages.PackageError('互动姿态资源损坏')
        return
    elif feature == 'camera':
        if __package__:from .previs_model import validate
        else:from previs_model import validate
        validate(root)
        return
    elif feature == 'identity':
        if __package__:
            from .person_identity import validate
        else:
            from person_identity import validate
        validate(root)
        return
    elif feature == 'hands':
        needed = ['hands-runtime/Scripts/python.exe', 'hands-runtime/Scripts/python311.dll',
                  'models/checkpoints/' + hand_runtime.HAND_MODEL_RELATIVE]
    elif feature == 'text':
        _config, files = text_runtime.inspect(root)
        if any(not path.is_relative_to(root.resolve()) for path in files.values()):
            raise packages.PackageError('文字环境引用了包外文件')
        text_runtime.authoring_executable(root, _config)
        return
    elif feature == 'smplx':
        try:
            from .resource_setup import valid_smplx
        except ImportError:
            from resource_setup import valid_smplx
        if not valid_smplx(root / 'SMPLX_NEUTRAL.npz'):
            raise packages.PackageError('人体模型不完整')
        return
    else:
        if not offline_library.has_actions(root):
            raise packages.PackageError('动作库没有可读取的动作，请选择完整的 04_Mixamo_Library.zip')
        return
    if any(not (root / name).is_file() for name in needed):
        raise packages.PackageError('环境文件不完整')
    if any((root / name).is_file() for name in ('runtime/pyvenv.cfg', 'hands-runtime/pyvenv.cfg')):
        raise packages.PackageError('需要完整便携环境，不能使用依赖原电脑的虚拟环境副本')


def activate(feature, path, *, preserve_video_paths=False):
    """Commit the destination selected under the installer lock after validation."""
    config_path = data_root() / ('settings.json' if feature in ('text', 'library') else 'runtime-config.json')
    value = read_json(config_path, {}) or {}
    backup = data_root() / 'backups/offline-settings' / str(time.time_ns())
    if config_path.is_file():
        backup.mkdir(parents=True)
        shutil.copy2(config_path, backup / config_path.name)
    path = str(path / 'SMPLX_NEUTRAL.npz') if feature == 'smplx' else str(path)
    if feature == 'smplx':
        value.setdefault('model_paths', {})['smplx'] = path
    else:
        key = {'video': 'root', 'hands': 'hands_root', 'text': 'text_root', 'library': 'library_path', 'interaction':'interaction_root', 'interaction_pose':'interaction_pose_root', 'identity':'identity_root','camera':'camera_root','ort_compat':'ort_compat_root', 'semantics':'semantics_root', 'motionbricks':'motionbricks_root'}[feature]
        if feature=='library':
            try:from .storage import record_library_relocation
            except ImportError:from storage import record_library_relocation
            record_library_relocation(value,value.get('library_path') or str(data_root()/'assets'),path)
        if feature == 'video' and preserve_video_paths:
            if hand_runtime.python_path().is_file() or hand_runtime.model_path().is_file():
                value.setdefault('hands_root', str(hand_runtime.root()))
            for model in ('smplx', 'mano'):
                located = runtime.discover_models()[model]['path']
                if located:
                    value.setdefault('model_paths', {}).setdefault(model, located)
        value[key] = path
    atomic_json(config_path, value)
    return path


def connect_starters(root):
    """Make packaged X/Y Bot usable on first install; keep existing registrations."""
    registry=data_root()/'default-characters.json'
    value=read_json(registry,{}) or {}
    if value and value.get('schema_version')!=1:return
    value.setdefault('schema_version',1)
    records=value.setdefault('characters',{})
    changed=False
    for identity,name in (('X_BOT','X Bot'),('Y_BOT','Y Bot')):
        path=Path(root)/'characters'/(name+'.fbx')
        if identity not in records and path.is_file():
            records[identity]=dict(title=name,path=str(path),sha256=file_hash(path));changed=True
    if changed:
        if registry.is_file():
            backup=data_root()/'backups/offline-settings'/str(time.time_ns())
            backup.mkdir(parents=True);shutil.copy2(registry,backup/registry.name)
        atomic_json(registry,value)


def probe(feature, target, folder, cancelled):
    """Run the installed Python at its final location; never fetch dependencies."""
    if feature not in ('video','hands'):return {'state':'not_run'}
    record=target/('runtime-status.json' if feature=='video' else 'hands-status.json')
    atomic_json(record,dict(runtime_ready=False,ready=False,message='正在检查本机环境'))
    try:
        return _probe(feature,target,folder,cancelled)
    except Exception as exc:
        try:from . import compute_devices
        except ImportError:import compute_devices
        executable=target/('runtime' if feature=='video' else 'hands-runtime')/'Scripts/python.exe'
        failure=dict(runtime_ready=False,ready=False,message=str(exc),checked_at=time.time())
        hint=compute_devices.driver_hint(exc) if feature=='video' else ''
        if hint:
            failure.update(driver_hint=hint,validation=runtime.validation_context(executable))
        atomic_json(record,failure)
        raise


def _probe(feature, target, folder, cancelled):
    # Worker modules are standalone siblings on sys.path, just like setup_runtime.
    try:
        from . import setup_runtime, compute_devices
    except ImportError:
        import setup_runtime, compute_devices
    video=feature=='video'
    executable=target/('runtime' if video else 'hands-runtime')/'Scripts/python.exe'
    report_path=folder/(feature+'-probe.json')
    report_path.unlink(missing_ok=True)
    code=setup_runtime.BODY_PROBE_CODE if video else setup_runtime.HANDS_PROBE_CODE
    env=dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    for name in ('PYTHONHOME','PYTHONPATH','VIRTUAL_ENV'):env.pop(name,None)
    if video:env.update(compute_devices.environment())
    log_path=folder/(feature+'-probe.log')
    with log_path.open('wb') as log:
        args=[str(executable),'-I','-B','-c',code,'-']
        if video:args.append(str(Path(__file__).resolve().parent))
        process=subprocess.Popen(args,
            cwd=target,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        started=time.monotonic()
        try:
            while process.poll() is None:
                if cancelled():raise InterruptedError('已取消检查；已安装组件保留')
                if time.monotonic()-started>180:raise RuntimeError('运行检查超时，请查看 '+str(log_path))
                time.sleep(.15)
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
    report=setup_runtime.save_probe_result(log_path,report_path,process.returncode)
    if process.returncode or report.get('runtime_ready' if video else 'ready') is not True:
        raise RuntimeError(report.get('error') or f'运行检查未通过（退出码 {process.returncode}），请查看 {log_path}')
    report.update(validation=runtime.validation_context(executable),checked_at=time.time())
    if video:
        report['upstream_commit'] = runtime.UPSTREAM_COMMIT
        device = compute_devices.selected()
        if device != 'AUTO':
            report['validation']['gpu_uuid'] = device
    atomic_json(target/('runtime-status.json' if video else 'hands-status.json'),report)
    return {'state':'passed','device':report.get('device','')}


def run(job_path, *, trusted=None, validate=validate_layout, connect=activate, check=probe):
    job_path = Path(job_path)
    job = read_json(job_path, {}) or {}
    folder = job_path.parent
    root = packages.no_links(job['install_root'])
    if root == Path(root.anchor):
        raise packages.PackageError('请选择安装文件夹，不要选择整个磁盘')
    session_path = Path(job['session'])
    state = read_json(session_path, {}) or {}
    state.update(source=job['source'], root=str(root), job_id=folder.name, state='running', error='')
    components = state.setdefault('components', {})
    cancelled = lambda: (folder / 'cancel').exists() or (folder / 'cancel.request').exists()

    def save(**kw):
        state.update(kw, updated=time.time())
        atomic_json(session_path, state)

    try:
        # Serializes installers even after Blender exits; no historical PID ownership.
        with runtime.exclusive_runtime('offline-install', root=data_root() / 'offline-lock'):
            with runtime.exclusive_runtime('offline-connect'):
                save()
                found = packages.scan(job['source'], job['plugin_version'], trusted, features=job.get('features'))
                features=job.get('features') or list(packages.FEATURES)
                if set(features)-set(packages.FEATURES):raise packages.PackageError('未知资源组件')
                found['packages']={f:p for f,p in found['packages'].items() if f in features}
                if found['errors']:
                    raise packages.PackageError('；'.join(row['file'] + '：' + row['reason'] for row in found['errors']))
                existing = current_paths()
                prior_library=(read_json(data_root()/'settings.json',{}) or {}).get('library_path') or str(data_root()/'assets')
                if 'library' in found['packages'] and Path(prior_library).is_dir():
                    existing.setdefault('library',prior_library)
                verified={}
                def matches(package,target):
                    key=(package['manifest_sha256'],str(target.resolve()))
                    if key not in verified:
                        last_update=0.
                        def progress(name):
                            nonlocal last_update
                            now=time.monotonic()
                            if now-last_update>.3:
                                atomic_json(folder/'progress.json',dict(message='检查已有资源 · '+name,progress=None,progress_known=False))
                                last_update=now
                        verified[key]=reusable(package,target,cancelled,progress)
                    return verified[key]
                for feature,package in {**found['expanded'], **found['packages']}.items():
                    if feature in existing:
                        target=Path(existing[feature])
                        if not matches(package,target.parent if feature=='smplx' else target):
                            del existing[feature]
                connected={}
                for feature, package in found['expanded'].items():
                    if feature in existing:
                        continue
                    target = Path(package['path'])
                    try:
                        from .offline_reuse import valid_payload
                    except ImportError:
                        from offline_reuse import valid_payload
                    if not valid_payload(feature,target,package,cancelled=cancelled):
                        if feature in found['packages']:
                            continue
                        raise packages.PackageError(packages.FEATURES[feature][0]+'的已解压文件不完整或校验失败，请重新选择 ZIP')
                    validate(feature,target)
                    connected[feature] = connect(feature,target)
                if Path(job['source']).is_dir():
                    try:
                        from . import resource_setup
                    except ImportError:import resource_setup
                    discovered=resource_setup.discover(job['source'],resource_setup.current_paths())
                    for key,path in discovered['selected'].items():
                        feature='video' if key=='runtime' else key
                        if feature not in features or feature in existing or feature in connected:continue
                        target=Path(path).parent if feature=='smplx' else Path(path)
                        package=found['packages'].get(feature)
                        if package and not matches(package,target):continue
                        validate(feature,target);connected[feature]=connect(feature,target)
                    for key in discovered['ambiguous']:
                        feature='video' if key=='runtime' else key
                        if feature in features and feature not in existing and feature not in found['packages']:
                            raise packages.PackageError(packages.FEATURES[feature][0]+'有多份，请选择对应子文件夹')
                    existing.update(connected)
                setup_source=found.get('setup')
                if not setup_source and Path(job['source']).is_dir() and not job.get('features'):
                    source=Path(job['source'])
                    if any((source/name).is_file() for name in ('Prerequisites/VC_redist.x64.exe','VC_redist.x64.exe')):
                        setup_source=str(source)
                setup_selected=bool(setup_source and not job.get('features'))
                if not setup_selected and not found['packages'] and not found['expanded'] and not connected and not (Path(job['source']).is_dir() and any(
                        ('video' if key=='runtime' else key) in features for key in discovered['selected'])):
                    reasons = '；'.join(row['reason'] for row in found['unsupported'])
                    raise packages.PackageError(reasons or '未找到配套资源，请选择基础包、增量 ZIP 或资源所在文件夹')
                selected = [p for f, p in found['packages'].items() if f not in existing]
                # The first video probe must see a supplied compatibility component.
                selected.sort(key=lambda package: package['feature']!='ort_compat')
                for feature, path in existing.items():
                    components[feature] = dict(state='installed', path=path, message='已安装 · 保留原位置')
                    package=found['packages'].get(feature)
                    expanded=found['expanded'].get(feature)
                    in_place=expanded and Path(path).resolve()==Path(expanded['path']).resolve()
                    if in_place:
                        package=expanded
                    if package:
                        components[feature]['manifest_sha256']=package['manifest_sha256']
                    if (feature=='library' and feature in connected and Path(path).resolve()!=Path(prior_library).resolve()
                            and offline_library.has_library_records(Path(prior_library))):
                        components[feature]['previous_library']=prior_library
                    root_path=Path(path).parent if feature=='smplx' else Path(path)
                    if package and (in_place or root_path.name==destination(root,package).name):
                        try:
                            from .resource_manager import remember
                        except ImportError:from resource_manager import remember
                        remember(package,path)
                targets={p['feature']:install_destination(root,p,matches) for p in selected}
                legacy = job.get('previous_install')
                pending = [p for p in selected if not targets[p['feature']].is_dir()
                           and offline_staging.candidate(root,p,legacy) is None]
                if pending and packages.free_bytes(root) < packages.required_bytes(pending, root):
                    need = packages.required_bytes(pending, root) / 1024**3
                    raise packages.PackageError(f'安装目录空间不足，需要约 {need:.1f} GB；请选择其他目录')
                total = sum(p['bytes'] for p in selected) or 1
                completed = 0; warnings=[]
                if setup_selected or any(feature in found['packages'] or feature in connected for feature in ('video', 'hands', 'text')):
                    def prepare_progress(message):
                        atomic_json(folder / 'progress.json', dict(message=message, progress=None, progress_known=False))
                    save(prerequisites=prerequisites.ensure(setup_source or job['source'], folder, cancelled, prepare_progress))
                for package in selected:
                    feature = package['feature']; name = packages.FEATURES[feature][0]
                    target = targets[feature]
                    components[feature] = dict(state='installing', path=str(target), message='正在校验并安装')
                    save()
                    def progress(message, count):
                        if cancelled():
                            raise InterruptedError('已取消；已安装组件保留，可继续安装')
                        atomic_json(folder / 'progress.json', dict(message=name + ' · ' + message,
                            progress=min(1, (completed + count) / total), progress_known=True))
                    try:
                        progress('准备', 0)
                        if target.exists():
                            if not matches(package,target):
                                raise packages.PackageError('目标目录已改变，请重新安装：'+str(target))
                        else:
                            stage=offline_staging.recover(root,package,cancelled,progress,legacy)
                            if stage is None and package not in pending:
                                still_needed=[p for p in pending if not targets[p['feature']].is_dir()]
                                if packages.free_bytes(root)<packages.required_bytes([package,*still_needed],root):
                                    raise packages.PackageError('暂存文件不完整，重新解压所需空间不足')
                            offline_staging.install(root,package,target,stage,validate,cancelled,progress)
                        validate(feature, target)
                        progress('连接', package['bytes'])
                        lease=(runtime.exclusive_runtime('offline-check',root=target)
                               if feature in ('video','hands') and target.resolve()!=runtime.runtime_root().resolve()
                               else nullcontext())
                        # Hold the newly connected environment too: another Blender may
                        # see the committed settings before this probe has finished.
                        with lease:
                            path = connect(feature, target)
                            try:
                                from .resource_manager import remember
                            except ImportError:from resource_manager import remember
                            remember(package,path)
                            components[feature] = dict(state='installed', path=path, message='已安装',
                                manifest_sha256=package['manifest_sha256'])
                            if (feature=='library' and Path(path).resolve()!=Path(prior_library).resolve()
                                    and offline_library.has_library_records(Path(prior_library))):
                                components[feature]['previous_library']=prior_library
                            completed += package['bytes']; save()
                            try:
                                atomic_json(folder/'progress.json',dict(message=name+' · 检查本机运行',progress=None,progress_known=False))
                                components[feature]['check']=check(feature,target,folder,cancelled)
                            except InterruptedError:raise
                            except (OSError,ValueError,RuntimeError) as exc:
                                components[feature]['check']=dict(state='failed',error=str(exc))
                                warnings.append(name+'：'+str(exc))
                        save()
                    except Exception as exc:
                        if components[feature].get('state')!='installed':
                            components[feature].update(state='cancelled' if isinstance(exc, InterruptedError) else 'failed', message=str(exc))
                        save()
                        raise
                # Reusing installed files still requires a check on this computer.
                # In particular, a copied/moved environment has no valid local probe.
                for feature in ('video','hands'):
                    requested = feature in found['packages'] or feature in connected
                    compat_installed = feature == 'video' and 'ort_compat' in found['packages']
                    if feature not in existing or not (requested or compat_installed):continue
                    target=Path(existing[feature]);name=packages.FEATURES[feature][0]
                    atomic_json(folder/'progress.json',dict(message=name+' · 检查本机运行',progress=None,progress_known=False))
                    lease=(runtime.exclusive_runtime('offline-check',root=target)
                           if target.resolve()!=runtime.runtime_root().resolve() else nullcontext())
                    with lease:
                        try:
                            components[feature]['check']=check(feature,target,folder,cancelled)
                        except InterruptedError:raise
                        except (OSError,ValueError,RuntimeError) as exc:
                            components[feature]['check']=dict(state='failed',error=str(exc))
                            warnings.append(name+'：'+str(exc))
                    save()
                if ('video' in found['packages'] or 'video' in connected) and components.get('video',{}).get('state')=='installed':
                    connect_starters(components['video']['path'])
                message='安装完成；部分运行检查未通过' if warnings else '安装完成'
                if setup_selected and not found['packages'] and not connected:
                    message='05 系统运行库已就绪'
                if found['unsupported']:
                    warnings.extend(row['file']+'：'+row['reason'] for row in found['unsupported'])
                    message+='。部分资源包与当前插件不兼容，请查看安装记录'
                base_folder=(not job.get('features') and Path(job['source']).is_dir()
                             and bool({'video','smplx'} & found['packages'].keys()))
                if (setup_selected or base_folder) and 'library' not in components:
                    message+='。需要动作库请补选 04_Mixamo_Library.zip'
                save(state='complete', warnings=warnings, message=message)
    except Exception as exc:
        save(state='cancelled' if isinstance(exc, InterruptedError) else 'failed', error=str(exc), message=str(exc))
        atomic_json(folder / 'result.json', dict(ok=False, state=state['state'], message=str(exc)))
        if not isinstance(exc, InterruptedError):
            print(str(exc),file=sys.stderr,flush=True)
        return 2 if isinstance(exc, InterruptedError) else 1
    atomic_json(folder / 'result.json', dict(ok=True, state='complete', message=state['message']))
    return 0


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job', required=True)
    args = parser.parse_args()
    try:
        return run(args.job)
    except Exception as exc:
        traceback.print_exc()
        atomic_json(Path(args.job).parent / 'result.json', dict(ok=False, state='failed', message=str(exc)))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
