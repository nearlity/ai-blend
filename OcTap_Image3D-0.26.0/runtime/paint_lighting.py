"""Transfer only broad delight exposure, retaining the photographed features."""
import numpy as np
from PIL import Image
try:
    from . import view_projection as projection
except ImportError:
    import view_projection as projection


def preserve_reference_detail(original,delighted):
    """Use delight for broad exposure only, keeping source markings and weave."""
    from scipy.ndimage import gaussian_filter
    before=np.asarray(original.convert('RGBA'),np.float32)/255
    after=np.asarray(delighted.convert('RGB'),np.float32)/255
    if before.shape[:2]!=after.shape[:2]:raise ValueError('Delight reference size changed')
    mask=before[:,:,3];support=gaussian_filter(mask,16)
    source=projection.linear_rgb(before[:,:,:3]);target=projection.linear_rgb(after)
    luma=np.array([.2126,.7152,.0722],np.float32)
    old=gaussian_filter((source@luma)*mask,16)/np.maximum(support,1e-6)
    new=gaussian_filter((target@luma)*mask,16)/np.maximum(support,1e-6)
    gain=np.clip((new+.02)/(old+.02),.75,1.5)
    rgb=np.clip(projection.srgb(source*gain[:,:,None]),0,1)
    rgb=rgb*mask[:,:,None]+1-mask[:,:,None]
    return Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)),dict(
        method='original reference with masked low-frequency delight exposure',
        retained_source_detail=True,gain_min=float(gain[mask>.5].min()),gain_max=float(gain[mask>.5].max()))


def prepare(info, manifest, directory):
    from scipy.ndimage import gaussian_filter
    before_path=directory/'reference-before-delight.png'
    after_path=directory/'reference.png'
    camera=((info['provenance'].get('bake_report') or {}).get('projection') or {}).get('views',{}).get('front')
    ref=info['provenance'].get('views',{}).get('front',{}).get('resource')
    if not camera or not camera.get('used') or not ref or not before_path.is_file() or not after_path.is_file():
        return None,dict(applied=False,reason='no aligned delight reference')
    reference=Image.open(manifest.parent/info['resources'][ref]['file']).convert('RGBA')
    bbox=reference.getchannel('A').getbbox()
    if not bbox:return None,dict(applied=False,reason='empty reference')
    crop=reference.crop(bbox);crop.thumbnail((460,460),Image.Resampling.LANCZOS)
    before=np.asarray(Image.open(before_path).convert('RGBA'),np.float32)/255
    after=np.asarray(Image.open(after_path).convert('RGB'),np.float32)/255
    if before.shape[:2]!=(512,512) or after.shape[:2]!=(512,512):
        return None,dict(applied=False,reason='unexpected reference dimensions')
    mask=(before[:,:,3]>.95).astype(np.float32)
    if mask.sum()<256:return None,dict(applied=False,reason='insufficient foreground')
    support=gaussian_filter(mask,24)
    def luminance(rgb):
        return projection.linear_rgb(rgb)@np.array([.2126,.7152,.0722],np.float32)
    old=gaussian_filter(luminance(before[:,:,:3])*mask,24)/np.maximum(support,1e-6)
    new=gaussian_filter(luminance(after)*mask,24)/np.maximum(support,1e-6)
    gain=np.clip(new/np.maximum(old,.015),.75,1.5)
    gain=np.where(support>.1,gain,1.).astype(np.float32)
    state=dict(gain=gain[:,:,None],camera=camera,source_size=np.array(reference.size),
               origin=np.array(bbox[:2]),crop_size=np.array([bbox[2]-bbox[0],bbox[3]-bbox[1]]),
               resized_size=np.array(crop.size),padding=np.array([(512-crop.width)//2,(512-crop.height)//2]))
    report=dict(applied=True,method='masked 24px low-frequency luminance ratio; original feature positions and hue retained',
                min_gain=float(gain[mask>0].min()),max_gain=float(gain[mask>0].max()),
                mean_gain=float(gain[mask>0].mean()),not_intrinsic_albedo=True)
    return state,report


def sample(state,points):
    uv,_=projection.project(points,state['camera'])
    pixels=np.column_stack((uv[:,0],1-uv[:,1]))*state['source_size']
    canvas=(pixels-state['origin'])/state['crop_size']*state['resized_size']+state['padding']
    return projection.sample(state['gain'],canvas/512)
