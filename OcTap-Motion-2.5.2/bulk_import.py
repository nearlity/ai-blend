"""Durable motion batches with source provenance and explicit conversion states."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import uuid

SUPPORTED_BATCH_EXTENSIONS = frozenset({'.fbx', '.bvh', '.glb', '.gltf'})
CONVERSION_EXTENSIONS = frozenset({'.imotion', '.imotionplus', '.rlmotion', '.rlmotionplus'})
_SOURCE_FIELDS = {'title', 'description', 'provider', 'source_category', 'source_pack',
                  'mixamo_genres', 'tags', 'source_tags', 'source_id', 'source_url', 'supported_companion', 'asset_kind'}


def _category_path(value):
    """Catalog-safe source hierarchy; numeric download pages are not categories."""
    import re
    parts = str(value or '').replace('\\', '/').split('/')
    result = []
    for part in parts:
        part = re.sub(r'[:\r\n\x00-\x1f]', ' ', part).strip()[:96]
        if not part or part in {'.', '..'} or part.isdecimal():
            continue
        result.append(part)
    return '/'.join(result[:6])


def _source_manifest(folder, manifest):
    from .storage import read_json
    if manifest is None:
        candidate = folder/'octap-library-source.json'
        manifest = candidate if candidate.is_file() else {}
    if not isinstance(manifest, dict):
        manifest = read_json(Path(manifest), None)
    if not isinstance(manifest, dict) or not isinstance(manifest.get('defaults', {}), dict) or not isinstance(manifest.get('files', {}), dict):
        raise ValueError('素材分类清单无效')
    return manifest


def _item_source(path, folder, source, category, manifest):
    from .storage import read_json
    relative = path.relative_to(folder).as_posix()
    raw = dict(manifest.get('defaults', {}))
    item = manifest.get('files', {}).get(relative, {})
    if not isinstance(item, dict):raise ValueError('素材分类条目无效：'+relative)
    raw.update(item)
    sidecar = path.with_name(path.name+'.asset.json')
    if sidecar.is_file():
        extra = read_json(sidecar, None)
        if not isinstance(extra, dict):
            raise ValueError('素材旁文件无效：'+sidecar.name)
        raw.update(extra)
    meta = {key: value for key, value in raw.items() if key in _SOURCE_FIELDS}
    provider = str(meta.get('provider') or '').strip().casefold()
    if source == 'mixamo':
        provider = 'mixamo'
    elif not provider and source == 'auto':
        # A source folder is provenance evidence; rig names alone are not.
        words = str(path.parent).casefold()
        provider = 'mixamo' if any(word in words for word in ('mixamo', 'mixmao', 'maxion')) else 'file'
    provider = provider or ('custom' if source == 'custom' else 'file')
    meta['provider'] = provider
    meta['source'] = 'mixamo' if provider == 'mixamo' else 'custom' if source == 'custom' else 'file'
    # Provenance is independent of the rig namespace. Auto/generic sources may
    # be valid FK exports of Mixamo motions through another application.
    meta['require_mixamo'] = source == 'mixamo'
    meta['source_relative_path'] = relative
    selected_category = meta.get('source_category') or category
    if not selected_category and provider != 'mixamo':
        selected_category = path.parent.relative_to(folder).as_posix()
    meta['source_category'] = _category_path(selected_category)
    if not meta.get('source_pack'):
        parts = _category_path(path.parent.relative_to(folder).as_posix()).split('/')
        if parts and parts[-1]:meta['source_pack'] = parts[-1]
    return meta


def _conversion_reason(path):
    if path.suffix.lower() in CONVERSION_EXTENSIONS:
        return '需在 iClone/CC 中导出 FBX 或 BVH 后导入'
    if path.suffix.lower() == '.fbx' and path.is_file():
        import struct
        with path.open('rb') as stream:head = stream.read(65536)
        if head.startswith(b'Kaydara FBX Binary  \x00\x1a\x00') and len(head) >= 27:
            version = struct.unpack('<I', head[23:27])[0]
            if version < 7100:return f'FBX {version} 需转换为二进制 FBX 7.1 或更高版本'
        elif b'FBXHeaderExtension' in head:
            return 'ASCII FBX 需转换为二进制 FBX 7.1 或更高版本'
    return ''


def _classified_source(title, legacy, source_metadata, config):
    """Official taxonomy names are verified; per-motion guesses remain marked."""
    import re
    meta = source_metadata or {}
    provider = str(meta.get('provider') or meta.get('source') or 'file').casefold()
    types = list(legacy['matched_rules'])
    tags = list(legacy['tags'])
    if provider != 'mixamo':
        category = _category_path(meta.get('source_category')) or 'Unclassified'
        prefix = 'Custom' if meta.get('source') == 'custom' else 'File'
        return {'category': prefix+'/'+category, 'tags': tags,
                'matched_rules': types, 'motion_types': types, 'provider': provider,
                'category_source': 'source_directory' if category != 'Unclassified' else 'unclassified',
                'genre_heuristic': False, 'official_genres': [], 'inferred_genres': []}
    official = config.get('official_genres', [])
    names = {row['name'].casefold(): row['name'] for row in official}
    supplied = meta.get('mixamo_genres') or []
    if isinstance(supplied, str):supplied = [supplied]
    genres = list(dict.fromkeys(names[str(value).casefold()] for value in supplied if str(value).casefold() in names))
    provenance = 'source_metadata' if genres else ''
    directory = str(meta.get('source_category') or '').replace('\\', '/').split('/')[-1].casefold()
    if not genres and directory in names:
        genres, provenance = [names[directory]], 'source_directory'
    if not genres:
        text = re.sub(r'[_\-]+', ' ', ' '.join([str(title), str(meta.get('description') or ''), str(meta.get('source_pack') or '')])).casefold()
        genres = [rule['category'] for rule in config.get('genre_rules', []) if any(
            re.search(r'(?<![a-z])'+re.escape(word)+r'(?![a-z])', text) for word in rule['keywords'])]
        provenance = 'name_rule' if genres else 'unclassified'
    labels = {row['name']: row.get('label', row['name']) for row in official}
    tags += [value for genre in genres for value in (genre, labels.get(genre, genre))]
    return {'category': 'Mixamo/'+(genres[0] if genres else 'Unclassified'),
            'tags': list(dict.fromkeys(tags)), 'matched_rules': types,
            'motion_types': types, 'provider': provider,
            'official_genres': genres if provenance != 'name_rule' else [],
            'inferred_genres': genres if provenance == 'name_rule' else [],
            'category_source': provenance, 'genre_heuristic': provenance == 'name_rule'}


def classify_name(title, rule_path=None):
    from .library_index import rules
    import re
    words = re.sub(r'[_\-]+', ' ', str(title)).casefold()
    hits = [r for r in rules(rule_path)['rules'] if any(
        re.search(r'(?<![a-z])'+re.escape(k)+r'(?![a-z])', words) for k in r['keywords'])]
    primary = hits[0] if hits else {'category': 'Unclassified', 'label':'未分类'}
    return {'category': 'Mixamo/'+primary['category'],
            'tags': list(dict.fromkeys([x for r in hits for x in (r['category'],r['label'])])) or ['未分类'],
            'matched_rules': [r['category'] for r in hits]}


def classify_motion(title, metadata, arrays, rule_path=None, *, source_metadata=None):
    import numpy as np
    from .library_index import rules
    result = classify_name(title, rule_path); config = rules(rule_path)
    if source_metadata is not None:
        result = _classified_source(title, result, source_metadata, config)
        tags = source_metadata.get('tags', [])
        if isinstance(tags, str):tags = [tags]
        pack = str(source_metadata.get('source_pack') or '').strip()
        result['tags'] = list(dict.fromkeys(result['tags']+list(tags)+([pack] if pack else [])))
    positions = np.asarray(arrays['root_position_m']); valid = np.asarray(arrays['root_valid'])
    known = positions[valid]
    travel = float(np.max(np.linalg.norm(known[:, :2]-known[0,:2], axis=1))) if len(known) else None
    in_place = travel < config.get('in_place_threshold_m', .1) if travel is not None else None
    q = np.asarray(arrays['delta_world_quat']); rv = np.asarray(arrays['rotation_valid'])
    mask = rv[0] & rv[-1]
    if len(q) > 1 and mask.any():
        dots = np.clip(np.abs(np.sum(q[0,mask]*q[-1,mask],axis=-1)),0,1)
        pose_error = float(np.percentile(np.degrees(2*np.arccos(dots)),90))
        loop = pose_error < config.get('loop_angle_deg',15)
    else:pose_error=None;loop=None
    tags=result['tags']+[('原地' if in_place else '位移')] if in_place is not None else result['tags']
    if loop is not None:tags += ['循环' if loop else '非循环']
    info={**result, 'in_place':in_place,'loop':loop,'root_horizontal_range_m':travel,
          'loop_pose_p90_deg':pose_error,'rule_version':config.get('version',1),
          'frame_count':len(q),'duration_seconds':float(arrays['timestamps_s'][-1]-arrays['timestamps_s'][0]),
          'heuristic':True}
    return {'category':result['category'],'tags':tags,'metadata':{'classification':info}}


def create_job(folder, library_root, state_path, *, thumbnail_character='X_BOT', registry_path=None, character_snapshot=None,
               source='mixamo', category='', metadata_manifest=None):
    from .storage import atomic_json, file_hash
    from .library import _validate
    folder=Path(folder).resolve(); state_path=Path(state_path).resolve()
    if not folder.is_dir():raise ValueError('批量导入目录不存在')
    if state_path.exists():raise ValueError('批次记录已存在，请恢复已有批次')
    source = str(source).casefold()
    if source not in {'mixamo', 'auto', 'file', 'custom'}:raise ValueError('未知素材来源')
    manifest = _source_manifest(folder, metadata_manifest)
    rows=[]; seen=set()
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_BATCH_EXTENSIONS | CONVERSION_EXTENSIONS:continue
        row={'path':str(path),'status':'queued','error':'','assets':[]}
        try:
            row['metadata'] = _item_source(path, folder, source, category, manifest)
            if row['metadata'].get('asset_kind')=='character':
                row.update(status='character',error='角色素材由角色库加载，不重复作为动作入库')
                rows.append(row);continue
            reason = _conversion_reason(path)
            if reason:
                companion = None
                relative_companion = row['metadata'].get('supported_companion')
                if relative_companion:
                    candidate = (folder/relative_companion).resolve()
                    if folder not in candidate.parents:raise ValueError('伴随格式路径越界')
                    if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_BATCH_EXTENSIONS and not _conversion_reason(candidate):
                        _validate(candidate);companion=candidate
                if companion is None and path.suffix.lower() in CONVERSION_EXTENSIONS:
                    companion = next((path.with_suffix(extension) for extension in sorted(SUPPORTED_BATCH_EXTENSIONS)
                        if path.with_suffix(extension).is_file() and not _conversion_reason(path.with_suffix(extension))), None)
                if companion:
                    row.update(status='alternate_source', error='已存在同名交换格式；原生文件保留，不重复入库',
                               supported_companion=str(companion))
                else:row.update(status='conversion_required', error=reason)
                rows.append(row);continue
            _validate(path); digest=file_hash(path); row['sha256']=digest
            if digest in seen:row.update(status='duplicate',error='批次内内容重复')
            seen.add(digest)
        except (OSError,ValueError) as exc:row.update(status='failed',error=str(exc))
        rows.append(row)
    doc={'schema':1,'id':uuid.uuid4().hex,'folder':str(folder),'library_root':str(Path(library_root).resolve()),
         'control':'run','status':'queued','items':rows,'created_at':time.time(),'batch_size':20,
         'thumbnail_character':thumbnail_character,'registry_path':str(registry_path) if registry_path else '',
         'source':source,
         'character_snapshot':character_snapshot,
         'processed_seconds':0.,'output_bytes':0,'worker_runs':[]}
    atomic_json(state_path,doc);return doc


def set_control(state_path, command):
    from .storage import atomic_json, read_json
    if command not in {'pause','resume','cancel'}:raise ValueError('未知批次控制')
    # Control has its own atomic file, so a running item cannot lose a pause.
    atomic_json(Path(state_path).with_suffix('.control.json'), {'command':command,'at':time.time()})


def summary(state_path):
    from .storage import read_json
    d=read_json(state_path,{}) or {}; rows=d.get('items',[])
    done=sum(r['status']!='queued' for r in rows); success=sum(r['status']=='complete' for r in rows)
    seconds=d.get('processed_seconds',0); measured=sum(r.get('elapsed_s',0)>0 for r in rows)
    avg=seconds/measured if measured else None
    byte_avg=d.get('output_bytes',0)/success if success else None
    return {'total':len(rows),'done':done,'complete':success,'remaining':len(rows)-done,
        'fallback_reasons':list(dict.fromkeys(reason for row in rows for reason in row.get('thumbnail_fallbacks',[]))),
            'status':d.get('status',''), 'failures':[r for r in rows if r['status']=='failed'],
            'conversion_required':[r for r in rows if r['status']=='conversion_required'],
            'alternate_sources':[r for r in rows if r['status']=='alternate_source'],
        'seconds_per_item':avg,'eta_seconds':avg*(len(rows)-done) if avg else None,
        'estimated_2500_seconds':avg*2500 if avg else None,
        'estimated_2500_bytes':byte_avg*2500 if byte_avg else None,'sample_count':measured}


def _run_unlocked(state_path, max_items=20):
    import bpy
    from . import asset_library, asset_worker
    from .storage import atomic_json, read_json, file_hash
    state_path=Path(state_path).resolve(); doc=read_json(state_path,{})
    if not doc:raise ValueError('批次记录不存在')
    control=state_path.with_suffix('.control.json')
    command=read_json(control,{}).get('command','resume')
    if command in {'pause','cancel'}:
        doc['status']='paused' if command=='pause' else 'cancelled';atomic_json(state_path,doc);return summary(state_path)
    doc['status']='running';doc['worker_runs'].append({'pid':os.getpid(),'started_at':time.time(),'items':0})
    atomic_json(state_path,doc); processed=0
    for row in doc['items']:
        if row['status']!='queued':continue
        command=read_json(control,{}).get('command','resume')
        if command in {'pause','cancel'}:
            doc['status']='paused' if command=='pause' else 'cancelled';break
        if processed>=max_items:break
        start=time.monotonic();added_bytes=0;request=None
        try:
            if file_hash(row['path'])!=row['sha256']:raise ValueError('输入文件已变化')
            meta=dict(row.get('metadata') or {'source':'mixamo','require_mixamo':True})
            meta['thumbnail_character']=doc['thumbnail_character']
            if doc.get('character_snapshot'):meta['character_thumbnail']=doc['character_snapshot']
            if doc.get('registry_path'):meta['thumbnail_registry_path']=doc['registry_path']
            request=asset_library.enqueue(row['path'],meta,root=doc['library_root'])
            if request.get('duplicate') and request['status'] in {'complete','skipped'}:
                row.update(status='duplicate',assets=request.get('assets',[]),error='内容已处理')
            else:
                owner=request.get('owner_pid',0)
                if request.get('status')=='running' and owner!=os.getpid() and asset_library._alive(owner):
                    raise ValueError('该文件正由其他入库任务处理，请稍后重试')
                asset_library.update_request(request['id'],{'status':'running','owner_pid':os.getpid()},doc['library_root'])
                folder=state_path.parent/'items'/uuid.uuid4().hex[:10];folder.mkdir(parents=True)
                job={'library_root':doc['library_root'],'request':request}
                atomic_json(folder/'job.json',job)
                # One Blender process; clear only this isolated worker's data.
                bpy.ops.wm.read_factory_settings(use_empty=True)
                if bpy.context.scene.world is None:
                    bpy.context.scene.world=bpy.data.worlds.new('OcTap Batch World')
                result=asset_worker.run(folder/'job.json');atomic_json(folder/'result.json',result)
                status='complete' if result.get('ok') else 'skipped' if result.get('state')=='skipped' else 'failed'
                identities=[a['id'] for a in result.get('assets',[])]
                row['thumbnail_fallbacks']=[a.get('thumbnail_info',{}).get('fallback_reason')
                    for a in result.get('assets',[]) if a.get('thumbnail_info',{}).get('fallback_reason')]
                for entry in result.get('assets',[]):
                    added_bytes+=Path(entry['cache_path']).stat().st_size
                    if entry.get('thumbnail'):added_bytes+=Path(entry['thumbnail']).stat().st_size
                    directory=entry.get('metadata',{}).get('motion_asset')
                    if directory:added_bytes+=sum(p.stat().st_size for p in Path(directory).iterdir() if p.is_file())
                if result.get('assets'):added_bytes+=Path(row['path']).stat().st_size
                row.update(status=status,assets=identities,error='' if result.get('ok') else result.get('message','未知失败'))
                asset_library.update_request(request['id'],{'status':status,'assets':identities,'owner_pid':0,'error':row['error']},doc['library_root'])
        except Exception as exc:
            row.update(status='failed',error=str(exc))
            if request:
                current=next((r for r in asset_library.pending(doc['library_root']) if r['id']==request['id']),{})
                if current.get('owner_pid')==os.getpid():
                    asset_library.update_request(request['id'],{'status':'failed','owner_pid':0,'error':str(exc)},doc['library_root'])
        row['elapsed_s']=round(time.monotonic()-start,4);doc['processed_seconds']+=row['elapsed_s']
        doc['output_bytes']+=added_bytes;doc['worker_runs'][-1]['items']+=1
        processed+=1;atomic_json(state_path,doc)
    if doc['status']=='running':doc['status']='queued' if any(r['status']=='queued' for r in doc['items']) else 'complete'
    atomic_json(state_path,doc);return summary(state_path)


def run(state_path, max_items=20):
    from .asset_library import _lock
    with _lock(Path(state_path).resolve().parent,'bulk-worker',timeout=.1):
        return _run_unlocked(state_path,max_items)


def reclassify(root, rule_path=None):
    from . import asset_library
    from .storage import atomic_json
    changed=[]
    for entry in asset_library.list_assets(root=root):
        if entry.get('source')!='mixamo':continue
        metadata,arrays=asset_library.read_motion(entry)
        source_meta=dict(entry.get('metadata') or {}, source=entry.get('source', 'file'))
        result=classify_motion(entry['title'],metadata,arrays,rule_path,source_metadata=source_meta)
        with asset_library._lock(Path(root)):
            doc=asset_library._index(Path(root)); record=doc['assets'][entry['id']]
            old_tags=set((record.get('metadata',{}).get('classification') or {}).get('tags',[]))
            record['tags']=list(dict.fromkeys([t for t in record.get('tags',[]) if t not in old_tags]+result['tags']))
            result['metadata']['classification']['tags']=result['tags']
            record.setdefault('metadata',{}).update(result['metadata']);record['category']=result['category']
            atomic_json(Path(root)/'.octap/records'/(entry['id']+'.json'),record)
            atomic_json(Path(root)/'.octap/index.json',doc)
        changed.append(entry['id'])
    return changed


def main():
    from .storage import atomic_json
    p=argparse.ArgumentParser();p.add_argument('--state',required=True);p.add_argument('--max-items',type=int,default=20);p.add_argument('--result')
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
    result=run(args.state,args.max_items)
    message=f"批量导入 {result['done']}/{result['total']}"
    if result['fallback_reasons']:message+=' · 缩略图回退：'+result['fallback_reasons'][0]
    atomic_json(Path(args.result) if args.result else Path(args.state).parent/'result.json',dict(result,ok=True,state='completed',message=message))


if __name__=='__main__':
    sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parent.parent));__package__=Path(__file__).resolve().parent.name
    main()
