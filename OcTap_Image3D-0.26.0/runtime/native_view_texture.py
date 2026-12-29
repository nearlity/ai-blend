"""Multi-view color transfer into the existing UV atlas in an owned CPU stage."""
import time

import bpy
import numpy as np

try:
    from . import mesh_asset, native_mesh, native_progress, view_projection as projection
except ImportError:
    import mesh_asset, native_mesh, native_progress
    import view_projection as projection


def image_pixels(path,*,packed=False):
    mesh_asset.png_dimensions(path)
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        image.colorspace_settings.name = 'Non-Color'
        if packed:image.alpha_mode='CHANNEL_PACKED'
        width,height = image.size
        pixels = np.empty(width*height*4,np.float32); image.pixels.foreach_get(pixels)
        return pixels.reshape(height,width,4)
    finally:
        bpy.data.images.remove(image)


def save_pixels(path, rgb, *, data=False):
    height,width = rgb.shape[:2]
    image = bpy.data.images.new('ISB Projection',width=width,height=height,alpha=True)
    try:
        image.colorspace_settings.name = 'Non-Color'
        rgba = np.ones((height,width,4),np.float32)
        rgba[:,:,:3] = np.clip(rgb,0.,1.)
        image.pixels.foreach_set(rgba.ravel());image.update()
        image.file_format='PNG';image.filepath_raw=str(path);image.save()
    finally:
        bpy.data.images.remove(image)


def overlay_generated(info,root,source_object,scratch,*,resolution,uv_set,margin):
    """Observed photo on visible front; keep native generated detail elsewhere."""
    try:
        from . import palette_transfer
    except ImportError:
        import palette_transfer
    started=time.monotonic()
    entry=info['provenance']['views']['front']
    photo=image_pixels(root/info['resources'][entry['resource']]['file'])
    material=info['materials'][0]
    base_entry=material.get('textures',{}).get('base_color')
    if len(info['materials'])!=1 or not base_entry or base_entry['uv_set']!=uv_set:
        raise ValueError('完整剪出需要原生单材质 UV 贴图')
    native=image_pixels(root/info['resources'][base_entry['resource']]['file'])
    if native.shape[:2]!=(resolution,resolution):raise ValueError('原生贴图尺寸不匹配')
    base=projection.linear_rgb(native[:,:,:3]).reshape(-1,3)
    pv,pf=proxy_mesh(source_object)
    camera=projection.fit_camera(pv,pf,photo[:,:,3],'front',rgba=photo)
    points,normals,occupied=atlas_samples(info['working'],uv_set,resolution)
    weights=np.zeros(len(points),np.float32)
    colors=np.zeros_like(base)
    if camera.get('used'):
        mesh=info['working']
        depth=projection.depth_buffer(mesh['vertices'],mesh['faces'],camera,(1024,1024))
        tolerance=max(float(np.ptp(mesh['vertices'],axis=0).max())*.002,1e-5)
        for begin in range(0,len(points),65536):
            end=begin+65536
            colors[begin:end],weights[begin:end]=projection.project_samples(points[begin:end],normals[begin:end],photo,camera,depth,tolerance,feather_depth=True)
    weights=np.clip((np.cbrt(weights)-.25)/.55,0,1)
    weights=weights*weights*(3-2*weights);weights[~occupied]=0
    pairs=occupied&(weights>.8)&(colors.mean(1)>.004)&(colors.mean(1)<.85)
    fit=palette_transfer.fit(base[pairs],colors[pairs]) if pairs.sum()>128 else None
    corrected=palette_transfer.apply(fit,base) if fit is not None else base
    rgb=(corrected*(1-weights[:,None])+colors*weights[:,None]).reshape(resolution,resolution,3)
    valid=occupied.reshape(resolution,resolution).copy()
    for _ in range(margin):
        total=np.zeros_like(rgb);count=np.zeros(valid.shape,np.float32)
        for axis in (0,1):
            for step in (-1,1):
                good=np.roll(valid,step,axis)
                total+=np.roll(rgb,step,axis)*good[:,:,None];count+=good
        grow=~valid&(count>0);rgb[grow]=total[grow]/count[grow,None];valid|=grow
    color=scratch/'base_color.png';coverage=scratch/'color_coverage.png'
    save_pixels(color,projection.srgb(np.clip(rgb,0,1)))
    save_pixels(coverage,np.repeat(weights.reshape(resolution,resolution,1),3,axis=2),data=True)
    camera.update(input_resource=entry['resource'],input_sha256=info['resources'][entry['resource']]['sha256'])
    report=dict(method='visible-photo over native PBR; inferred back retained',views={'front':camera},
        observed_fraction=float(np.count_nonzero(weights)/max(int(occupied.sum()),1)),
        palette=fit['report'] if fit else None,geometry_transform='none',seconds=time.monotonic()-started)
    return color,coverage,report


def proxy_mesh(source):
    obj=source.copy();obj.data=source.data.copy();bpy.context.collection.objects.link(obj)
    try:
        for item in bpy.context.selected_objects:item.select_set(False)
        obj.select_set(True);bpy.context.view_layer.objects.active=obj
        if len(obj.data.polygons)>6000:
            modifier=obj.modifiers.new('ISB Camera Proxy','DECIMATE');modifier.ratio=6000/len(obj.data.polygons)
            modifier.use_collapse_triangulate=True
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        vertices=np.empty(len(obj.data.vertices)*3,np.float32);obj.data.vertices.foreach_get('co',vertices)
        faces=np.empty(len(obj.data.loops),np.int32);obj.data.loops.foreach_get('vertex_index',faces)
        return vertices.reshape(-1,3),faces.reshape(-1,3)
    finally:
        data=obj.data;bpy.data.objects.remove(obj,do_unlink=True);bpy.data.meshes.remove(data)


def atlas_samples(working, uv_set, resolution):
    points=np.zeros((resolution*resolution,3),np.float32)
    normals=np.zeros_like(points);occupied=np.zeros(len(points),bool)
    faces,vertices=working['faces'],working['vertices']
    corner=working.get('normals')
    for pixels, ids, weights in projection.raster_batches(working['uv_sets'][uv_set],None,(resolution,resolution)):
        triangles=vertices[faces[ids]]
        points[pixels]=np.einsum('ij,ijk->ik',weights,triangles)
        if corner is not None:
            value=np.einsum('ij,ijk->ik',weights,corner[ids])
        else:value=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        normals[pixels]=value/np.maximum(np.linalg.norm(value,axis=1)[:,None],1e-12)
        occupied[pixels]=True
    if not occupied.any():raise ValueError('工作 UV 没有可用贴图像素')
    return points,normals,occupied


def fill_charts(rgb, seen, occupied, points, surface_seed=None):
    from mathutils.kdtree import KDTree
    try:labels,boxes=projection.chart_regions(occupied)
    except ValueError as exc:
        if 'UV 碎片过多' not in str(exc):raise
        # Dense 4K atlases can exceed the diagnostic run-label budget. Surface
        # seeds and local masked diffusion need no chart labels or global graph.
        labels,boxes=None,None
    visible=np.flatnonzero(seen)
    sampled=visible[::max(1,len(visible)//50000)]
    tree=KDTree(len(sampled))
    flat_points=points.reshape(-1,3);flat_rgb=rgb.reshape(-1,3)
    for i,index in enumerate(sampled):tree.insert(flat_points[index],i)
    tree.balance()
    result=rgb.copy();empty=0
    # Seed each unseen surface point independently. One average for a whole
    # chart can paint a small red appendage blue when the chart center is
    # closer to the body. UV packing must not determine missing color.
    missing_mask=occupied&~seen
    if surface_seed is not None:missing_mask=missing_mask&~surface_seed[1].reshape(seen.shape)
    missing=np.flatnonzero(missing_mask)
    flat_result=result.reshape(-1,3)
    for begin in range(0,len(missing),65536):
        indexes=missing[begin:begin+65536]
        nearest=np.fromiter((tree.find(flat_points[i])[1] for i in indexes),np.int64,count=len(indexes))
        flat_result[indexes]=flat_rgb[sampled[nearest]]
    if surface_seed is not None:
        seed,valid=surface_seed
        indexes=np.flatnonzero(valid.reshape(-1)&~seen.reshape(-1)&occupied.reshape(-1))
        flat_result[indexes]=seed.reshape(-1,3)[indexes]
    if boxes is None:
        height,width=occupied.shape;fill=occupied&~seen
        valid=np.pad(occupied,1)
        for _ in range(2):
            padded=np.pad(result,((1,1),(1,1),(0,0)))
            for start in range(0,height,128):
                end=min(height,start+128);total=np.zeros((end-start,width,3),np.float32)
                count=np.zeros((end-start,width),np.float32)
                for y,x in ((0,1),(1,0),(1,1),(1,2),(2,1)):
                    neighbor=valid[start+y:end+y,x:x+width]
                    total+=padded[start+y:end+y,x:x+width]*neighbor[...,None];count+=neighbor
                local=result[start:end];mask=fill[start:end]
                local[mask]=total[mask]/np.maximum(count[mask,None],1)
        return result,dict(charts=None,wholly_unseen_charts=None,
                           method='bounded row-block masked diffusion; chart-count budget exceeded')
    for root,(x0,y0,x1,y1) in boxes.items():
        mask=labels[y0:y1,x0:x1]==root
        observed=seen[y0:y1,x0:x1]&mask
        if not observed.any():empty+=1
        local=result[y0:y1,x0:x1]
        fill=mask&~observed
        # Short masked UV diffusion removes nearest-sample speckle without
        # touching photographed pixels or crossing unrelated chart boundaries.
        h,w=mask.shape;valid=np.pad(mask,1)
        for _ in range(2):
            padded=np.pad(local,((1,1),(1,1),(0,0)))
            total=np.zeros_like(local);count=np.zeros((h,w),np.float32)
            for y,x in ((0,1),(1,0),(1,1),(1,2),(2,1)):
                neighbor=valid[y:y+h,x:x+w]
                total+=padded[y:y+h,x:x+w]*neighbor[...,None];count+=neighbor
            local[fill]=total[fill]/np.maximum(count[fill,None],1)
    return result,dict(charts=len(boxes),wholly_unseen_charts=empty)


def surface_seeds(working,prepared,gains,tolerance,resolution,uv_set, *, report=None,low_images=None):
    vertices,faces=working['vertices'],working['faces']
    normal=np.zeros_like(vertices)
    corner=working.get('normals')
    if corner is None:
        triangles=vertices[faces]
        values=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        for side in range(3):np.add.at(normal,faces[:,side],values)
    else:np.add.at(normal,faces.ravel(),corner.reshape(-1,3))
    normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
    colors=np.zeros_like(vertices);weights=np.zeros(len(vertices),np.float32)
    for begin in range(0,len(vertices),65536):
        region=slice(begin,begin+65536);values=[];strength=[];lows=[]
        for view,rgba,camera,depth in prepared:
            value,weight=projection.project_samples(vertices[region],normal[region],rgba,camera,depth,tolerance,primary=view=='front')
            values.append(value*gains[view]);strength.append(weight*(4. if view=='front' else 1.))
            if low_images:lows.append(projection.sample_low(vertices[region],camera,low_images[view],weight)*gains[view])
        colors[region],weights[region]=(projection.blend_multiband(values,strength,lows) if low_images else projection.blend_views(values,strength))
    known=weights>1e-6
    if not known.any():return None
    colors,reachable=projection.propagate_surface(vertices,faces,colors,known,report=report)
    seed=np.zeros((resolution*resolution,3),np.float32);valid=np.zeros(len(seed),bool)
    for pixels,ids,bary in projection.raster_batches(working['uv_sets'][uv_set],None,(resolution,resolution)):
        seed[pixels]=np.einsum('ij,ijk->ik',bary,colors[faces[ids]])
        valid[pixels]=reachable[faces[ids]].all(axis=1)
    return seed,valid


def transfer(info, root, source_object, scratch, *, resolution, uv_set, margin):
    started=time.monotonic();views=info['provenance'].get('views',{})
    if not views or set(views)-set(projection.VIEWS):raise ValueError('缺少可用的来源视图')
    native_progress.report('贴图：对齐视图')
    proxy_vertices,proxy_faces=proxy_mesh(source_object)
    prepared=[];records={}
    for view in ('front','back','left','right'):
        if view not in views:continue
        entry=views[view];resource=entry['resource']
        rgba=image_pixels(root/info['resources'][resource]['file'])
        camera=projection.fit_camera(proxy_vertices,proxy_faces,rgba[:,:,3],view,rgba=rgba)
        records[view]=dict(camera,input_resource=resource,input_sha256=info['resources'][resource]['sha256'])
        if not camera['used']:
            records[view]['reason']='轮廓重合度过低';continue
        depth=projection.depth_buffer(info['source']['vertices'],info['source']['faces'],camera,(768,768))
        prepared.append((view,rgba,camera,depth))
    if not prepared:raise ValueError('视图与模型轮廓不匹配，请检查方向或换图')
    low_images={view:projection.low_frequency(rgba) for view,rgba,_,_ in prepared} if len(prepared)>1 else None
    native_progress.report('贴图：展开采样')
    points,normals,occupied=atlas_samples(info['working'],uv_set,resolution)
    diagonal=float(np.linalg.norm(np.ptp(info['working']['vertices'],axis=0)))
    tolerance=max(diagonal*.0025,1e-5)
    # Exposure matching uses only mutually visible surface samples. A bounded
    # scalar preserves hue and cannot flatten intentionally different sides.
    probe=np.flatnonzero(occupied)[::max(1,int(occupied.sum())//20000)]
    reference=None;gains={}
    for view,rgba,camera,depth in prepared:
        color,weight=projection.project_samples(points[probe],normals[probe],rgba,camera,depth,tolerance,primary=view=='front')
        gain=1.
        if reference is not None:
            previous,visible=reference
            overlap=(weight>.12)&(visible>.12)
            luminance=color.mean(1);previous_luma=previous.mean(1)
            overlap&=(luminance>.04)&(previous_luma>.04)
            if overlap.sum()>=64:
                gain=float(np.clip(np.median(previous_luma[overlap]/luminance[overlap]),.85,1.18))
        else:reference=(color,weight)
        gains[view]=gain;records[view]['exposure_gain']=gain
    rgb=np.zeros_like(points);weights=np.zeros(len(points),np.float32)
    used=np.flatnonzero(occupied)
    for view,_,_,_ in prepared:records[view]['observed_texels']=0
    native_progress.report('贴图：投射与重影抑制')
    for begin in range(0,len(used),65536):
        index=used[begin:begin+65536];values=[];strength=[];lows=[]
        for view,rgba,camera,depth in prepared:
            color,weight=projection.project_samples(points[index],normals[index],rgba,camera,depth,tolerance,primary=view=='front')
            values.append(color*gains[view]);strength.append(weight*(4. if view=='front' else 1.))
            if low_images:lows.append(projection.sample_low(points[index],camera,low_images[view],weight)*gains[view])
            records[view]['observed_texels']+=int(np.count_nonzero(weight))
        rgb[index],weights[index]=(projection.blend_multiband(values,strength,lows) if low_images else projection.blend_views(values,strength))
    del normals
    seen=weights>1e-6
    if not seen.any():raise ValueError('视图未覆盖模型表面')
    coverage=float(np.count_nonzero(seen)/np.count_nonzero(occupied))
    native_progress.report('贴图：接缝与未见区域')
    shape=(resolution,resolution)
    surface_report={}
    seed=surface_seeds(info['working'],prepared,gains,tolerance,resolution,uv_set,report=surface_report,low_images=low_images)
    rgb,chart_report=fill_charts(rgb.reshape(*shape,3),seen.reshape(shape),occupied.reshape(shape),points,seed)
    del seed
    try:
        from . import native_surface
    except ImportError:
        import native_surface
    structure=info['provenance'].get('structure',{})
    continuation=dict(applied=False)
    tile=info['resources'].get('shell_surface_tile')
    if structure.get('rear_shell',{}).get('applied') and tile:
        rgb,continuation=native_surface.rear_color(rgb,seen,occupied,points,structure,image_pixels(root/tile['file'],packed=True))
    del points
    # A small gutter only expands outside the atlas surface, never overwrites
    # measured texels or labels inferred colors as observed.
    known=occupied.reshape(shape).copy()
    for _ in range(margin):
        pad=np.pad(known,1);adjacent=np.zeros_like(known);total=np.zeros_like(rgb);count=np.zeros(shape,np.float32)
        pixels=np.pad(rgb,((1,1),(1,1),(0,0)))
        for y,x in ((0,1),(1,0),(1,2),(2,1)):
            valid=pad[y:y+resolution,x:x+resolution]
            adjacent|=valid;count+=valid;total+=pixels[y:y+resolution,x:x+resolution]*valid[...,None]
        grow=~known&adjacent
        rgb[grow]=total[grow]/np.maximum(count[grow,None],1)
        known|=grow
    color_path=scratch/'base_color.png';save_pixels(color_path,projection.srgb(rgb))
    coverage_path=scratch/'color_coverage.png'
    mask=np.repeat(seen.reshape(*shape,1),3,axis=2).astype(np.float32);save_pixels(coverage_path,mask,data=True)
    report=dict(method='cpu-multiview-projection',views=records,observed_fraction=coverage,
        inferred_fraction=1-coverage,coverage_resource='color_coverage',
        fill='mesh harmonic Dirichlet extension; measured color fixed; masked UV-chart diffusion',charts=chart_report,
        surface_fill=surface_report,
        occlusion='source mesh depth 768x768',depth_tolerance=tolerance,blend='linear sRGB; visible primary facing linear, other views cubed; front priority 4; dominant detail',
        geometry_transform='none',seconds=time.monotonic()-started,
        rejected_views=[view for view,entry in records.items() if not entry['used']])
    report['surface_continuation']=continuation
    if low_images:report['blend']='low-frequency lighting blend; visible primary linear-facing priority; single dominant fine detail'
    return color_path,coverage_path,report
