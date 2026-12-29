"""Conservative repair of inverted selected-to-active generated normal texels."""
import numpy as np


def generated_surface(info):
    provenance=info.get('provenance',{})
    return (provenance.get('backend') in {'hunyuan','triposr'}
            or provenance.get('refinement',{}).get('engine')=='Hi3D 1.0'
            or provenance.get('detail_transfer',{}).get('method')=='bounded_geometry_transfer')


def repair_generated_normals(rgb):
    """Fade backwards/grazing bake rays to the low-poly surface normal.

    Only for our generated high-to-low bake, never arbitrary artist normal maps.
    Good forward normals remain byte-for-byte unchanged. This does not create
    microdetail or change geometry.
    """
    source=np.asarray(rgb,np.float32)
    normal=source*2-1
    z=normal[:,:,2]
    confidence=np.clip(z/.35,0,1)
    confidence=confidence*confidence*(3-2*confidence)
    repair=confidence<1
    corrected=normal*confidence[:,:,None]
    corrected[:,:,2]+=1-confidence
    corrected/=np.maximum(np.linalg.norm(corrected,axis=2)[:,:,None],1e-8)
    grazing=repair&(corrected[:,:,2]<.36)
    xy=corrected[:,:,:2]
    xy[grazing]*=(np.sqrt(1-.36**2)/np.maximum(np.linalg.norm(xy[grazing],axis=1),1e-8))[:,None]
    corrected[grazing,2]=.36
    result=source.copy();result[repair]=(corrected[repair]+1)*.5
    return result,dict(method='fade inverted or grazing generated bake rays to surface normal',
                       affected_texels=int(repair.sum()),inverted_texels=int((z<0).sum()),
                       threshold_z=.35,geometry_changed=False)


def repair_asset(info,manifest,directory):
    """Repair only a verifiably bound generated bake, producing a new resource."""
    from PIL import Image
    report=info['provenance'].get('bake_report',{})
    binding=report.get('binding',{})
    if not generated_surface(info) or report.get('normal_bake')!='RUN':return None,None
    if not all(binding.get(key)==info['digests'][key] for key in ('topology','geometry','uv')):return None,None
    slots=[m.get('textures',{}).get('normal') for m in info['materials']]
    if not slots or any(s is None or s.get('resource')!='baked_normal' or s.get('convention')!='OpenGL' for s in slots):return None,None
    image=Image.open(manifest.parent/info['resources']['baked_normal']['file']).convert('RGB')
    rgb,diagnostic=repair_generated_normals(np.asarray(image,np.float32)/255)
    if not diagnostic['affected_texels']:return None,diagnostic
    path=directory/'normal_repaired.png';Image.fromarray(np.uint8(np.clip(rgb,0,1)*255+.5)).save(path)
    return path,diagnostic
