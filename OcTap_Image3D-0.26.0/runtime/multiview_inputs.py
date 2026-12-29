"""Frozen one-to-four-view inputs, independent of Blender objects."""
import hashlib
import json
from pathlib import Path
import shutil
import uuid

try:
    from . import mesh_asset
except ImportError:
    import mesh_asset

VIEWS = ('front', 'left', 'back', 'right')
VIEW_INDEX = dict(zip(VIEWS, range(4)))
MAX_FILE = 128 * 1024**2
MAX_PIXELS = 32 * 1024**2
MAX_TOTAL_PIXELS = 64 * 1024**2
QUALITY = {'FAST': (20,256), 'HIGH': (30,384), 'ULTRA': (40,512)}


def foreground_margins(images, occupancy=.85):
    """Per-view upstream margins keep one object height across all camera views."""
    import numpy as np
    aspects={}
    for view,image in ordered_views(images).items():
        rgba=np.asarray(image.convert('RGBA'))
        y,x=np.nonzero(rgba[:,:,3]>0)
        if len(y)<16 or np.ptp(y)<2 or np.ptp(x)<2:raise ValueError('前景过小：'+view)
        aspects[view]=float(np.ptp(x)/np.ptp(y))
    height_fraction=occupancy/max(1.,max(aspects.values()))
    return {view:1-height_fraction*max(1.,aspect) for view,aspect in aspects.items()}


def ordered_views(views):
    if not isinstance(views, dict) or set(views)-set(VIEWS) or 'front' not in views:
        raise ValueError('请添加主图')
    if not 1 <= len(views) <= 4: raise ValueError('需要 1–4 张图片')
    return {name:views[name] for name in VIEWS if name in views}


def selected_shape_views(views, policy='ALL'):
    ordered=ordered_views(views)
    if policy not in ('ALL','FRONT'):raise ValueError('未知建模输入方式')
    return ordered if policy=='ALL' else {'front':ordered['front']}


def engine_for(views, engine='AUTO', hunyuan_ready=False):
    views=ordered_views(views)
    if engine not in ('AUTO','TRIPOSR','HUNYUAN','PIXAL','TRELLIS2'): raise ValueError('未知生成引擎')
    # Pixal3D takes the main image, or all four views as one calibrated set;
    # with two or three images it uses the main image only.
    if engine=='TRELLIS2':
        if len(views)>1: raise ValueError('TRELLIS.2 仅支持主图，多图请选择 Hunyuan / Pixal3D')
        return 'trellis2'
    if engine=='PIXAL': return 'pixal'
    if len(views)>1:
        if engine=='TRIPOSR': raise ValueError('多图请使用 Hunyuan')
        return 'hunyuan'
    return 'hunyuan' if engine=='HUNYUAN' or engine=='AUTO' and hunyuan_ready else 'triposr'


def freeze(directory, views, *, draft_id, revision, settings, inspect):
    """Copy only validated images. Caller owns this new task directory."""
    if str(uuid.UUID(draft_id)) != draft_id or type(revision) is not int or revision<1:
        raise ValueError('生成草稿身份无效')
    views=ordered_views(views)
    root=mesh_asset.no_links(directory)
    root.mkdir(parents=True,exist_ok=True)
    entries={};total=0;seen=set();warnings=[]
    for view,value in views.items():
        source=mesh_asset.no_links(Path(value).absolute())
        if not source.is_file() or not 0<source.stat().st_size<=MAX_FILE: raise ValueError('图片文件过大或不存在')
        metadata=inspect(source)
        if isinstance(metadata,tuple):metadata=dict(zip(('width','height','orientation'),metadata))
        width,height=metadata['width'],metadata['height']
        if not 1<width<=16384 or not 1<height<=16384 or width*height>MAX_PIXELS: raise ValueError('图片尺寸超出预算')
        total+=width*height
        if total>MAX_TOTAL_PIXELS:raise ValueError('多图总像素超过预算')
        digest=mesh_asset.sha256(source)
        if digest in seen:warnings.append('存在重复图片')
        seen.add(digest)
        name=view+source.suffix.lower()
        destination=root/name
        if destination.exists():raise FileExistsError(str(destination))
        with source.open('rb') as src,destination.open('xb') as dst:
            copied=0
            while chunk:=src.read(1024**2):
                copied+=len(chunk)
                if copied>MAX_FILE:raise ValueError('复制期间图片超过预算')
                dst.write(chunk)
        if mesh_asset.sha256(destination)!=digest or mesh_asset.sha256(source)!=digest:raise ValueError('准备期间图片改变')
        entries[view]=dict(file=name,sha256=digest,source_sha256=digest,view_index=VIEW_INDEX[view],
                           width=width,height=height,orientation=metadata.get('orientation',1))
    result=dict(schema=1,draft_id=draft_id,revision=revision,views=entries,settings=settings,
                warnings=list(dict.fromkeys(warnings)))
    result['input_digest']=mesh_asset.canonical_digest(dict(views=entries,settings=settings))
    path=root/'input.json'
    with path.open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,allow_nan=False,indent=2)
    return path,result


def read(path):
    path=mesh_asset.no_links(path)
    data=mesh_asset.json_file(path,limit=65536)
    if data.get('schema')!=1:raise ValueError('未知多图输入版本')
    ordered=ordered_views(data.get('views'))
    total=0
    for view,entry in ordered.items():
        if not isinstance(entry,dict) or entry.get('view_index')!=VIEW_INDEX[view]:raise ValueError('输入视角记录无效')
        width,height=entry.get('width'),entry.get('height')
        if (type(width) is not int or type(height) is not int or not 1<width<=16384 or not 1<height<=16384
                or width*height>MAX_PIXELS):raise ValueError('输入像素预算无效')
        total+=width*height
        file=mesh_asset.relative_file(path.parent,entry.get('file'))
        if not file.is_file() or not 0<file.stat().st_size<=MAX_FILE:raise ValueError('输入文件无效')
        if mesh_asset.sha256(file)!=entry.get('sha256'):raise ValueError('输入 hash 不匹配')
        if entry.get('prepared_file'):
            prepared=mesh_asset.relative_file(path.parent,entry['prepared_file'])
            if not 0<prepared.stat().st_size<=MAX_FILE or mesh_asset.sha256(prepared)!=entry.get('prepared_sha256'):
                raise ValueError('去背景输入 hash 不匹配')
    if total>MAX_TOTAL_PIXELS:raise ValueError('多图总像素超过预算')
    if data.get('input_digest')!=mesh_asset.canonical_digest(dict(views=ordered,settings=data.get('settings'))):
        raise ValueError('输入组合摘要不匹配')
    return data


def prepare_images(path, output, progress=lambda *_:None, cancel=lambda:False):
    """Normalize EXIF/color once; preserve aspect and package the supplied masks."""
    import numpy as np
    from PIL import Image, ImageOps, ImageCms
    import io
    data=read(path);root=mesh_asset.no_links(output);root.mkdir(parents=True,exist_ok=True)
    images={};records={};resources={}
    for view,entry in ordered_views(data['views']).items():
        if cancel():raise InterruptedError('准备图片已取消')
        file=mesh_asset.relative_file(Path(path).parent,entry.get('prepared_file') or entry['file'])
        with Image.open(file) as raw:
            if raw.width*raw.height>MAX_PIXELS:raise ValueError('输入解码尺寸超出预算')
            oriented=ImageOps.exif_transpose(raw)
            image=oriented.convert('RGBA')
            if oriented.info.get('icc_profile'):
                profile=oriented.info['icc_profile']
                if len(profile)>1024**2:raise ValueError('颜色配置文件超过预算')
                alpha=image.getchannel('A')
                rgb=ImageCms.profileToProfile(oriented.convert('RGB'),
                    ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile('sRGB'),outputMode='RGB')
                image=rgb.convert('RGBA');image.putalpha(alpha)
            image.thumbnail((4096,4096),Image.Resampling.LANCZOS)
        alpha=np.asarray(image)[:,:,3]
        foreground=alpha>127
        if foreground.sum()<16:raise ValueError('图片没有有效前景：'+view)
        ys,xs=np.nonzero(foreground)
        if min(int(np.ptp(xs)),int(np.ptp(ys)))<2:raise ValueError('前景过小：'+view)
        target=root/(view+'.png');image.save(target)
        records[view]=dict(entry,prepared_sha256=mesh_asset.sha256(target),mask_sha256=hashlib.sha256(alpha.tobytes()).hexdigest(),
            resource='input_'+view,size=list(image.size),foreground_box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],
            normalization='EXIF-transposed; aspect-preserving; per-view foreground bounds retained',
            valid_alpha=bool((alpha<128).any()))
        images[view]=image;resources['input_'+view]=target
        # The original remains available for a later explicit regeneration.
        original=mesh_asset.relative_file(Path(path).parent,entry['file'])
        with Image.open(original) as raw:
            if raw.width*raw.height>MAX_PIXELS:raise ValueError('原图尺寸超出预算')
            original_image=ImageOps.exif_transpose(raw).convert('RGBA')
            original_image.thumbnail((4096,4096),Image.Resampling.LANCZOS)
            original_target=root/(view+'-original.png');original_image.save(original_target)
        resources['original_'+view]=original_target
        records[view]['original_resource']='original_'+view
        progress('prepare_images',dict(completed=len(images),total=len(data['views'])))
    return data,images,records,resources


def copy_snapshot(path, destination):
    path=mesh_asset.no_links(path);destination=mesh_asset.no_links(destination)
    data=read(path);names={'input.json':mesh_asset.sha256(path)}
    for entry in data['views'].values():
        names[entry['file']]=entry['sha256']
        if entry.get('prepared_file'):names[entry['prepared_file']]=entry['prepared_sha256']
    for name,digest in names.items():
        source=path if name=='input.json' else mesh_asset.relative_file(path.parent,name)
        target=mesh_asset.relative_file(destination,name)
        if target.exists():raise FileExistsError(str(target))
        if mesh_asset.sha256(source)!=digest:raise ValueError('原输入已改变')
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        if mesh_asset.sha256(target)!=digest:raise ValueError('输入复制校验失败')
    read(destination/'input.json')
    return destination/'input.json'
