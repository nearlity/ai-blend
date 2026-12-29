"""Geometry-locked view rendering and UV transfer for material enhancement.

Images are conditioned one view at a time. All cameras, visibility and UVs come
from the existing mesh; a generated image never supplies a new camera or mesh.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt, binary_erosion
try:
    from . import mesh_asset, view_projection as vp
except ImportError:
    import mesh_asset, view_projection as vp


def pixels(path):
    return np.asarray(Image.open(path).convert('RGB'), np.float32)[::-1] / 255


def save(path, data):
    Image.fromarray(np.uint8(np.clip(data[::-1], 0, 1)*255+.5)).save(path)


def cameras(vertices):
    center = (vertices.min(0)+vertices.max(0))*.5
    extent = float(np.ptp(vertices, axis=0).max())
    result = []
    for name, basis in [('front', vp.basis('front')), ('right',vp.basis('right')),
                         ('back',vp.basis('back')), ('left',vp.basis('left')),
                         ('top',vp.basis('front',pitch=90)), ('bottom',vp.basis('front',pitch=-90))]:
        scale = .84/max(extent,1e-8)
        result.append(dict(name=name,basis=basis.tolist(),scale=scale,
                           offset=(.5-(center@basis.T)[:2]*scale).tolist()))
    return result


def render(info, root, camera, size):
    work = info['working']; vertices, faces = work['vertices'],work['faces']
    positions,z = vp.project(vertices,camera)
    depth = vp.depth_buffer(vertices,faces,camera,(size,size)).ravel()
    rgb = np.full((size*size,3),.5,np.float32)
    normals = np.zeros_like(rgb)
    charts = []
    for material in info['materials']:
        desc=material.get('textures',{}).get('base_color')
        if not desc: raise ValueError('请先绘制颜色贴图，再增强贴图')
        charts.append(pixels(root/info['resources'][desc['resource']]['file']))
    ids_material=work['material_indices'];corner_uv=work['uv_sets']['ISBWorkUV']
    for px,ids,w in vp.raster_batches(positions,faces,(size,size)):
        depths=np.einsum('ij,ij->i',w,z[faces[ids]])
        visible=depths<=depth[px]+1e-7
        px,ids,w=px[visible],ids[visible],w[visible]
        uv=np.einsum('ij,ijk->ik',w,corner_uv[ids])
        for m,atlas in enumerate(charts):
            selected=ids_material[ids]==m
            rgb[px[selected]]=vp.sample(atlas,uv[selected])
        if 'normals' in work:
            n=np.einsum('ij,ijk->ik',w,work['normals'][ids])
        else:
            tri=vertices[faces[ids]];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        normals[px]=n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-8)
    mask=np.isfinite(depth).reshape(size,size)
    return rgb.reshape(size,size,3),mask,depth.reshape(size,size)


def restore_fine_detail(generated, albedo, mask):
    """Keep fine image detail independently of low-resolution illumination."""
    a=np.asarray(generated,np.float32);b=np.asarray(albedo,np.float32)
    sigma=max(2.,min(a.shape[:2])/256.)
    fine=a-gaussian_filter(a,(sigma,sigma,0))
    restored=gaussian_filter(b,(sigma,sigma,0))+np.clip(fine,-.16,.16)
    return np.where(mask[...,None],np.clip(restored,0,1),a)


def guarded_detail(original, generated, mask, strength=.65):
    """Preserve base color and large features, retain bounded new material detail.

    This is not a semantic artifact detector: coarse source errors require
    Repaint first. Large deviations are reduced rather than painted on blindly.
    """
    a=np.asarray(original,np.float32);b=np.asarray(generated,np.float32)
    low_a=gaussian_filter(a,(5,5,0));low_b=gaussian_filter(b,(5,5,0))
    # The albedo estimator may shift the whole view's exposure/color. That
    # constant cannot be transferred by the high-pass update anyway.
    offset=np.median((low_b-low_a)[mask],axis=0) if mask.any() else np.zeros(3)
    deviation=np.max(np.abs(low_b-low_a-offset),axis=2)
    confidence=np.clip((.22-deviation)/.16,0,1)
    # Foreground edges never use hallucinated background or shifted silhouettes.
    feather=np.clip(distance_transform_edt(mask)/6,0,1)
    fine=np.clip((b-low_b)-(a-low_a),-.11,.11)
    result=a+fine*(strength*confidence*feather)[...,None]
    return np.clip(result,0,1),dict(reduced_fraction=float(np.mean(confidence[mask]<.5)),
                                   method='bounded material residual; base colors and silhouette retained')


def samples(work,resolution):
    points=np.zeros((resolution**2,3),np.float32);normals=np.zeros_like(points)
    occupied=np.zeros(resolution**2,bool);materials=np.zeros(resolution**2,np.int32)
    for px,ids,w in vp.raster_batches(work['uv_sets']['ISBWorkUV'],None,(resolution,resolution)):
        tri=work['vertices'][work['faces'][ids]]
        points[px]=np.einsum('ij,ijk->ik',w,tri)
        if 'normals' in work:n=np.einsum('ij,ijk->ik',w,work['normals'][ids])
        else:n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        normals[px]=n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-8)
        occupied[px]=True;materials[px]=work['material_indices'][ids]
    return points,normals,occupied,materials


def publish(source, destination, views, report, resolution):
    info=mesh_asset.read_asset(source);points,normals,occupied,material_ids=samples(info['working'],resolution)
    total=np.zeros(resolution**2,np.float32);delta=np.zeros((resolution**2,3),np.float32)
    covered={}
    # Transfer changes, not rendered lighting or a second copy of the old atlas.
    for view in views:
        uv,z=vp.project(points,view['camera']);depth=view['depth'];size=len(depth)
        xy=np.clip((uv*size).astype(np.int32),0,size-1)
        facing=np.clip(normals@np.asarray(view['camera']['basis'])[2],0,1)
        visible=occupied & (facing>.2) & np.all((uv>=0)&(uv<=1),axis=1)
        front=depth[xy[:,1],xy[:,0]]
        visible &= np.isfinite(front)&(z<=front+.0025)
        ids=np.flatnonzero(visible)
        if not len(ids):continue
        weight=facing[ids]**6
        mask=binary_erosion(view['mask'],iterations=2).astype(np.float32)
        weight*=vp.sample(mask[...,None],uv[ids])[:,0]
        change=vp.linear_rgb(view['after'])-vp.linear_rgb(view['before'])
        delta[ids]+=vp.sample(change,uv[ids])*weight[:,None];total[ids]+=weight
        covered[view['camera']['name']]=int((weight>0).sum())
    seen=total>1e-6;delta[seen]/=total[seen,None]
    resources={k:Path(source).parent/v['file'] for k,v in info['resources'].items()}
    materials=deepcopy(info['materials']);out=Path(destination);out.parent.mkdir(parents=True,exist_ok=True)
    for index,material in enumerate(materials):
        old=material['textures']['base_color']['resource']
        original=np.asarray(Image.open(resources[old]).convert('RGB').resize((resolution,resolution),Image.Resampling.LANCZOS),np.float32)[::-1]/255
        edited=vp.linear_rgb(original).reshape(-1,3).copy()
        take=seen&(material_ids==index)
        edited[take]+=delta[take];edited=vp.srgb(np.clip(edited,0,1)).reshape(resolution,resolution,3)
        # Extend only adjacent gutter texels; unseen surfaces retain old pixels.
        occ=(occupied&(material_ids==index)).reshape(resolution,resolution)
        if occ.any():
            distance,nearest=distance_transform_edt(~occ,return_indices=True)
            gutter=(distance>0)&(distance<=3)
            edited[gutter]=edited[nearest[0][gutter],nearest[1][gutter]]
        path=out.parent/f'flux-color-{index}.png';save(path,edited)
        key='flux_color_'+str(index);resources[key]=path
        material['textures']['base_color']=dict(resource=key,uv_set='ISBWorkUV',color_space='sRGB')
    report.update(covered_views=covered,covered_texels=int(seen.sum()),occupied_texels=int(occupied.sum()),
                  geometry_preserved=True,uv_preserved=True)
    result=mesh_asset.write_asset(out,source=info['source'],working=info['working'],materials=materials,
        source_materials=info.get('source_materials',info['materials']),resources=resources,
        provenance=dict(info['provenance'],flux_report=report),coordinates=info['coordinates'],
        asset_id=info['asset_id'],parent_revision_id=info['revision_id'])
    after=mesh_asset.read_asset(result)
    for name in ('geometry','topology','uv'):
        if info['digests'][name]!=after['digests'][name]:raise ValueError('增强意外改变网格或 UV')
    return result
