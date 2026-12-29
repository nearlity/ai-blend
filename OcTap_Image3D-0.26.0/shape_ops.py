"""Image-reference cutouts: constrained topology, persistent fields and live nodes."""
from collections import Counter, OrderedDict
import hashlib
import json
import time
import uuid

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt

from .adapters.materials import attach_normal_map, create_shape_material, create_side_material, shape_material, copy_surface_controls
from .adapters.meshes import mesh_signature
from .clipboard_ops import copy_reference_image
from .error_reporting import report_error
from .geometry.cutout import analyze_cutout, decode_path, encode_path, normalize_path, points_in_domain, VertexBudgetError
from .image_ops import _remove_unused
from . import nodes_builder

SHAPE_NAMES = {'FLAT': '平面', 'SOLID': '加厚', 'BALLOON': '鼓起', 'SYMMETRIC': '对称',
               'DEPTH_SOLID': '深度加厚', 'DEPTH_SYMMETRIC': '深度对称'}
# Size-relative defaults (schema 2): thickness is a fraction of the cutout's
# longest side, inflation a fraction of each island's inscribed radius.
DEFAULT_THICKNESS = .06
SHAPE_INFLATE = {'FLAT': 0., 'SOLID': .15, 'BALLOON': .6, 'SYMMETRIC': .6,
                 'DEPTH_SOLID': 0., 'DEPTH_SYMMETRIC': .3}
_PIXELS = OrderedDict()
_PIXEL_CACHE_SIZE = 3
PREVIEW_SIDE = 512


def reference_frame(reference):
    if reference is None or reference.type != 'EMPTY' or reference.empty_display_type != 'IMAGE' or not reference.data:
        raise ValueError('请选中图片参考对象')
    w,h = reference.data.size
    if min(w,h) <= 0 or reference.empty_display_size <= 0:
        raise ValueError('参考图片尺寸无效')
    width,height = reference.empty_display_size*w/max(w,h), reference.empty_display_size*h/max(w,h)
    offset=reference.empty_image_offset
    matrix=reference.matrix_world @ Matrix.Translation(((offset[0]+.5)*width,(offset[1]+.5)*height,0))
    loc,rot,scale=matrix.decompose()
    restored=Matrix.LocRotScale(loc,rot,scale)
    if max(abs(matrix[i][j]-restored[i][j]) for i in range(3) for j in range(3)) > 1e-5*max(1,*(abs(v) for row in matrix for v in row)):
        raise ValueError('参考图含剪切变换，请先在副本中处理变换')
    if abs(matrix.to_3x3().determinant()) < 1e-12:
        raise ValueError('参考图缩放不可为零')
    return width,height,matrix


def _fingerprint(image):
    from .ai_jobs import image_fingerprint
    return image_fingerprint(image)


def image_pixels(image, fingerprint=None):
    """Full-resolution 8-bit alpha plus a small RGBA preview, cached per content."""
    w,h=image.size
    if not 0<w<=16384 or not 0<h<=16384 or w*h>33554432:
        raise ValueError('图片尺寸超过处理预算')
    fingerprint=fingerprint or _fingerprint(image)
    key=(image.as_pointer(),fingerprint,(w,h),image.colorspace_settings.name,image.alpha_mode)
    cached=_PIXELS.get(key)
    if cached is not None:
        _PIXELS.move_to_end(key)
        return cached
    pixels=np.empty(w*h*4,dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels=pixels.reshape(h,w,4)
    alpha=np.clip(np.rint(pixels[:,:,3]*255),0,255).astype(np.uint8)
    step=max(1,int(np.ceil(max(w,h)/PREVIEW_SIDE)))
    preview=np.ascontiguousarray(pixels[::step,::step]).copy()
    del pixels
    cached={'alpha':alpha,'preview':preview,'step':step,'size':(w,h)}
    _PIXELS[key]=cached
    while len(_PIXELS)>_PIXEL_CACHE_SIZE: _PIXELS.popitem(last=False)
    return cached


def alpha_pixels(image):
    """Compatibility helper: normalized float alpha of the whole image."""
    return image_pixels(image)['alpha'].astype(np.float32)/255.


def clear_pixel_cache():
    _PIXELS.clear()
    from .geometry.image_features import clear_refinement_cache
    clear_refinement_cache()


def shared_reference_image(image, fingerprint=None):
    """Reuse one packed owned copy per source content instead of one per cutout."""
    fingerprint=fingerprint or _fingerprint(image)
    for candidate in bpy.data.images:
        if (candidate.get('isb_owned_image') and candidate.get('isb_content_sha')==fingerprint
                and candidate.packed_file is not None and not candidate.is_dirty
                and candidate.library is None and tuple(candidate.size)==tuple(image.size)):
            packed=candidate.get('isb_packed_sha')
            if packed and hashlib.sha256(candidate.packed_file.data).hexdigest()==packed:
                return candidate,{'source_path':candidate.get('isb_source_path','blender://reference-image'),
                                  'source_hash':packed,'reused':True}
    copied,source=copy_reference_image(image)
    copied['isb_content_sha']=fingerprint
    copied['isb_packed_sha']=source['source_hash']
    copied['isb_source_path']=source['source_path']
    source['reused']=False
    return copied,source


def split_pinches(points, faces, *, edge_counts=None):
    """Give every face fan around a pinched outline vertex its own copy.

    Alpha masks often touch themselves at a single pixel corner (shadows,
    hair, thin gaps). The fans meeting there share no interior edge, so a
    private vertex per fan turns one figure-eight outline into two simple
    loops that can be thickened. Coordinates and UVs stay identical.
    """
    counts=(edge_counts if edge_counts is not None else
            Counter(tuple(sorted((f[i],f[(i+1)%3]))) for f in faces for i in range(3)))
    degree=Counter(v for edge,count in counts.items() if count==1 for v in edge)
    pinched=[v for v,d in degree.items() if d>2]
    if not pinched:
        return points,faces
    faces=[list(face) for face in faces]
    incident={}
    for index,face in enumerate(faces):
        for v in face: incident.setdefault(v,[]).append(index)
    extra=[]
    for v in pinched:
        fan=incident[v]
        parent={index:index for index in fan}
        def find(index):
            while parent[index]!=index:
                parent[index]=parent[parent[index]]; index=parent[index]
            return index
        sharing={}
        for index in fan:
            for w in faces[index]:
                if w!=v: sharing.setdefault(w,[]).append(index)
        for w,owners in sharing.items():
            # Earlier pinches may already have duplicated w. The original
            # edge-count table has no entry for that new vertex, whereas the
            # current fan still shares a valid interior edge with two owners.
            if len(owners)==2:
                parent[find(owners[0])]=find(owners[1])
        groups={}
        for index in fan: groups.setdefault(find(index),[]).append(index)
        for group in list(groups.values())[1:]:
            copy=len(points)+len(extra)
            extra.append(points[v])
            for index in group:
                faces[index]=[copy if x==v else x for x in faces[index]]
    return (np.concatenate((np.asarray(points),np.asarray(extra))) if extra else points),[tuple(face) for face in faces]


def triangulate(analysis, *, refine=True):
    vertices=[Vector(p) for p in analysis['vertices']]
    result=delaunay_2d_cdt(vertices,analysis['edges'],[],0,1e-7,False)
    points=np.array([(p.x,p.y) for p in result[0]],dtype=np.float64)
    triangles=[tuple(f) for f in result[2] if len(f)==3]
    if not triangles:
        raise ValueError('选区无法生成有效表面')
    triangle_points=points[np.asarray(triangles, dtype=np.int32)]
    centers=triangle_points.mean(axis=1)
    inside=points_in_domain(centers,analysis['rings'])
    a,b,c=triangle_points.transpose(1,0,2)
    area=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    # Preserve CDT order, winding and the existing float32 sliver threshold.
    faces=[triangles[i] if area[i]>0 else tuple(reversed(triangles[i]))
           for i in np.flatnonzero(inside & (np.abs(area)>2e-9))]
    used=sorted({v for f in faces for v in f})
    if not used:
        raise ValueError('选区为空')
    if len(used)*2>65536:
        raise VertexBudgetError('选区超过 65,536 顶点预算，请增大边长')
    remap={old:new for new,old in enumerate(used)}
    faces=[tuple(remap[v] for v in f) for f in faces]
    points=points[used]
    from .geometry.balloon import refine_boundary_chords
    if refine:
        points,faces=refine_boundary_chords(points,faces,max_vertices=32768)
    points=np.asarray(points,dtype=np.float64)
    counts=Counter(tuple(sorted((f[i],f[(i+1)%3]))) for f in faces for i in range(3))
    if any(count>2 for count in counts.values()):
        raise ValueError('轮廓产生非流形表面，请提高 Alpha 阈值或调整圈选')
    old_points=points
    points,faces=split_pinches(points,faces,edge_counts=counts)
    if len(points)*2>65536:
        raise VertexBudgetError('选区超过 65,536 顶点预算，请增大边长')
    if points is not old_points:
        counts=Counter(tuple(sorted((f[i],f[(i+1)%3]))) for f in faces for i in range(3))
    boundary=[(f[i],f[(i+1)%3]) for f in faces for i in range(3)
              if counts[tuple(sorted((f[i],f[(i+1)%3])))]==1]
    # Every manifold boundary vertex has precisely two boundary neighbors.
    degree=Counter(v for edge in boundary for v in edge)
    if any(count!=2 for count in degree.values()):
        raise ValueError('轮廓在一个点相接，无法加厚；请调整 Alpha 阈值')
    return points,faces,boundary


def terrain_topology(alpha,path_uv,density,alpha_threshold,fine_outline,edge_guidance=None):
    """Enforce the budget after CDT and pinch splitting as well as sampling."""
    from .geometry.terrain import analyze_terrain
    requested=effective=density
    while True:
        analysis=analyze_terrain(alpha,path_uv,density=effective,
            alpha_threshold=alpha_threshold,fine_outline=fine_outline,
            refine_edges=True,edge_guidance=edge_guidance)
        effective=analysis['stats']['effective_density']
        try:
            topology=triangulate(analysis,refine=False)
            break
        except VertexBudgetError:
            if effective>=1.:
                raise
            effective=min(1.,effective*1.5)
    analysis['stats'].update(requested_density=requested,density_relaxed=effective>requested)
    if effective>requested:
        analysis['warnings']=['地形已降低密度以保持顶点预算']
    return analysis,topology


def cutout_crop(alpha, path_uv, alpha_threshold):
    """Pixel box of the lasso ∩ visible alpha, so analysis resolution follows the cutout."""
    h,w=alpha.shape
    path=np.asarray(path_uv,dtype=np.float64)
    if path.ndim!=2 or path.shape[1]!=2 or len(path)<3 or not np.isfinite(path).all():
        raise ValueError('圈选路径无效')
    lo,hi=np.clip(path.min(axis=0),0,1),np.clip(path.max(axis=0),0,1)
    if np.any(hi<=lo): raise ValueError('圈选不在图片范围内')
    x0,y0=int(np.floor(lo[0]*w)),int(np.floor(lo[1]*h))
    x1,y1=max(x0+1,int(np.ceil(hi[0]*w))),max(y0+1,int(np.ceil(hi[1]*h)))
    visible=alpha[y0:y1,x0:x1]>int(alpha_threshold*255)
    rows,cols=np.flatnonzero(visible.any(axis=1)),np.flatnonzero(visible.any(axis=0))
    if len(rows) and len(cols):
        x0,x1=x0+int(cols[0]),x0+int(cols[-1])+1
        y0,y1=y0+int(rows[0]),y0+int(rows[-1])+1
    pad=max(2,int(round(max(x1-x0,y1-y0)*.02)))
    return max(0,x0-pad),max(0,y0-pad),min(w,x1+pad),min(h,y1+pad)


def prepare_reference_geometry(reference, *, alpha_threshold=.1):
    """Warm content-only Alpha kernels for the whole visible reference.

    No predicted selection, topology, Blender IDs or AI. A later partial ROI
    or changed source has a different content/crop key and computes normally.
    Oversized sources skip this optional entry work; ordinary drawing retains
    its existing image budget.
    """
    started = time.perf_counter()
    image = reference.data
    w, h = image.size
    if not 0 < w*h <= 16_777_216:
        return dict(prepared=False, reason='source_budget', seconds=time.perf_counter()-started)
    cached = image_pixels(image)
    crop = cutout_crop(cached['alpha'], ((0.,0.),(1.,0.),(1.,1.),(0.,1.)), alpha_threshold)
    x0,y0,x1,y1 = crop
    cw,ch = x1-x0,y1-y0
    alpha = cached['alpha'][y0:y1,x0:x1].astype(np.float32)/255.
    guidance = dict(values=cached['preview'], crop=(x0/w,y0/h,cw/w,ch/h),
                    intermediate_shape=(min(ch,1024),min(cw,1024)))
    from .geometry.cache import prepare_alpha
    reduced = prepare_alpha(alpha, guidance, threshold=alpha_threshold)
    return dict(prepared=True, seconds=time.perf_counter()-started,
                source_size=[w,h], crop_pixels=list(crop), analysis_shape=list(reduced.shape))


def _srgb_to_linear(values):
    values=np.clip(values,0,1)
    return np.where(values<=.04045,values/12.92,((values+.055)/1.055)**2.4)


def side_color(cached, crop, image):
    preview,step=cached['preview'],cached['step']
    x0,y0,x1,y1=(int(v//step) for v in crop)
    region=preview[y0:max(y0+1,y1),x0:max(x0+1,x1)].reshape(-1,4)
    region=region[region[:,3]>.5]
    if not len(region): return (.18,.18,.18)
    color=np.median(region[:,:3],axis=0)
    if image.colorspace_settings.name in {'sRGB','Filmic sRGB','AgX Base sRGB'} or not image.is_float:
        color=_srgb_to_linear(color)
    return tuple(float(c)*.7 for c in color)


def _attribute(mesh,name,kind,domain,values):
    attr=mesh.attributes.new(name,kind,domain)
    attr.data.foreach_set('value',values)


def depth_fields(depth, points, xy, front, width, *, flat=False, continuation_report=None):
    """Return (relief, seam base, distance ratio) per front vertex in object units."""
    n=len(points)
    if depth is None:
        return np.zeros(n,np.float32),np.zeros(n,np.float32),np.ones(n,np.float32)
    normalized,ratio=depth.sample(points)
    relief=np.asarray(normalized,dtype=np.float64)*depth.relief_scale(width)
    if relief.shape!=(n,) or not np.isfinite(relief).all() or not np.isfinite(ratio).all():
        raise ValueError('深度采样无效')
    if continuation_report is not None and hasattr(depth, 'valid') and hasattr(depth, '_bilinear'):
        from .geometry.balloon import continue_depth_on_mesh
        uv = np.asarray(points, dtype=float)
        crop = np.asarray(depth.uv_rect(), dtype=float)
        supported = depth._bilinear(np.asarray(depth.valid, dtype=float), points) >= 1.-1e-6
        supported &= np.all((uv >= crop[:2]) & (uv <= crop[:2]+crop[2:]), axis=1)
        relief, diagnostic = continue_depth_on_mesh(xy, front, relief, supported)
        continuation_report.update(diagnostic)
        # Depth Split reads camera-distance ratio, so its unsupported samples
        # must follow the same mesh support instead of retaining image-filled
        # values that could tear a surface whose height was just repaired.
        ratio, ratio_diagnostic = continue_depth_on_mesh(xy, front, ratio, supported)
        continuation_report['ratio'] = ratio_diagnostic
    if flat:
        return relief.astype(np.float32),np.zeros(n,np.float32),np.asarray(ratio,dtype=np.float32)
    from .geometry.balloon import boundary_interpolation
    try:
        base=np.asarray(boundary_interpolation(xy,front,relief),dtype=np.float64)
    except ValueError:
        base=np.full(n,float(relief.min()))
    return relief.astype(np.float32),base.astype(np.float32),np.asarray(ratio,dtype=np.float32)


def build_local_attachment(mask, width, height, values):
    """Closed local shells retaining every contour and hole in the mask."""
    analysis = analyze_cutout(mask.astype(np.float32), [(0,0),(1,0),(1,1),(0,1)],
        edge_length=max(values['edge_length'], .008), preserve_holes=True, max_vertices=4096)
    points, front, boundary = triangulate(analysis)
    xy = (points - .5) * np.array((width, height))
    from .geometry.balloon import balloon_field
    heights, radii = balloon_field(xy, front, boundary, return_radius=True, local=True)
    half = np.maximum(np.asarray(heights) * np.asarray(radii) * .65,
                      max(width, height) * .001) * values['depth_ratio']
    n = len(points)
    vertices = np.concatenate((np.column_stack((xy, half)), np.column_stack((xy, -half))))
    faces = list(front) + [tuple(v+n for v in reversed(face)) for face in front]
    faces.extend((b,a,a+n,b+n) for a,b in boundary)
    return dict(vertices=vertices, faces=faces, uv=np.tile(points, (2,1)),
                surface=np.array([0]*len(front)+[1]*len(front)+[2]*len(boundary), np.int32))


def build_vessel_components(analysis, values, width, height, payload=None):
    """Build a supported trunk plus silhouette-safe attachments as one mesh.

    AUTO requires independent depth evidence for a round trunk. An explicit
    round choice supplies that intent; neither path fills attachment holes.
    """
    plan=analysis.get('component_plan')
    if plan is None:return None
    from .geometry.body import analyze_body,build_body
    from .geometry.body_components import combine_surfaces
    core=analyze_body(plan['trunk_mask'].astype(np.float32),[(0,0),(1,0),(1,1),(0,1)],
                      kind='ROUND',preserve_topology=True)
    core['image_size']=analysis['image_size']
    fit=None
    if values['kind']=='AUTO':
        if payload is None:return None
        from .geometry.body_depth import fit_body_depth
        try:
            fit=fit_body_depth(dict(core,requested_kind='AUTO'),payload)
        except (ValueError,TimeoutError):return None
        if fit['confidence']<.7 and plan.get('upper_rim'):
            from .geometry.body_depth import rounded_sections
            groups=fit.get('normal_groups',{})
            if groups.get('plane_support',1.)<.72 and groups.get('continuous_coverage',0.)>=.67:
                evidence=rounded_sections(core,payload)
                if evidence['confidence']>=.7:
                    fit.update(kind='ROUND',confidence=evidence['confidence'],rounded_sections=evidence)
        if fit['confidence']<.7 or fit['kind'] not in {'ROUND','CYLINDER','CONE','SPHERE'}:return None
    core['resolved_kind']='ROUND'
    body=build_body(core,width=width,height=height,edge_length=values['edge_length'],
        segments=values['segments'],depth_ratio=values['depth_ratio'],rotation=values['rotation'],
        open_top=values['open_top'] or plan.get('upper_rim',False),wall_thickness=values['wall_thickness'],
        preserve_profile=True,max_vertices=16384)
    attachment_alpha=plan['attachment_mask'].astype(np.float32)
    attachment_analysis=analyze_cutout(attachment_alpha,[(0,0),(1,0),(1,1),(0,1)],
        edge_length=max(values['edge_length'],.008),preserve_holes=True,max_vertices=8192)
    points,front,boundary=triangulate(attachment_analysis)
    xy=(points-.5)*np.array((width,height))
    from .geometry.balloon import balloon_field
    heights,radii=balloon_field(xy,front,boundary,return_radius=True,local=True)
    half=np.maximum(np.asarray(heights)*np.asarray(radii)*.65,max(width,height)*.002)
    # An upper handle/rim belongs against the far wall, not on a disk across
    # the mouth. Keep its image projection, move only its unseen depth.
    zcenter=np.zeros(len(points))
    upper=points[:,1] >= (plan['body_rows'][1]-max(2,round(analysis['mask'].shape[0]*.03)))/analysis['mask'].shape[0]
    body_points=np.asarray(body['vertices'])
    rim=body_points[body_points[:,1]>=body_points[:,1].max()-.03*np.ptp(body_points[:,1])]
    radius=max(np.ptp(rim[:,0])*.5,1e-8)
    center_x=float((rim[:,0].max()+rim[:,0].min())*.5)
    zcenter[upper]=-np.sqrt(np.maximum(0.,radius**2-(xy[upper,0]-center_x)**2))*values['depth_ratio']
    half[upper]=np.minimum(half[upper],radius*.08)
    n=len(points)
    verts=np.concatenate((np.column_stack((xy,zcenter+half)),np.column_stack((xy,zcenter-half))))
    faces=front+[tuple(v+n for v in reversed(face)) for face in front]
    faces.extend((b,a,a+n,b+n) for a,b in boundary)
    attachment=dict(vertices=verts,faces=faces,uv=np.tile(points,(2,1)),
                    surface=np.array([0]*len(front)+[1]*len(front)+[2]*len(boundary),np.int32))
    result=combine_surfaces(body,attachment)
    # Inner curved walls share the side tag with the horizontal lip/bottom.
    # Smooth the walls but retain crisp planar caps; smoothing by tag alone
    # leaves visible radial facets inside an otherwise round vessel.
    vertices=np.asarray(result['vertices'])
    height_epsilon=max(float(np.ptp(vertices[:,1]))*1e-5,1e-8)
    result['face_smooth']=np.asarray([
        int(tag)!=2 or np.ptp(vertices[list(face),1])>height_epsilon
        for face,tag in zip(result['faces'],result['surface'])],bool)
    if plan.get('upper_rim'):
        # The source does not show the interior wall. Use its material color
        # there instead of projecting exterior carvings through the vessel.
        result['plain_surface']=np.asarray(result['surface'])==2
    confidence=min(plan['confidence'],fit['confidence'] if fit is not None else 1.)
    fit=dict(fit or {},kind='ROUND',confidence=confidence,components=True,
             warnings=result['warnings'])
    joined=dict(analysis,resolved_kind='ROUND',fallback=False,requires_local_geometry=False,
        warnings=result['warnings'],component_plan=plan,
        auto_form=dict(strategy='COMPONENTS',body_kind='ROUND',reason=plan['reason'],
                       confidence=confidence,version=2,features={}))
    result['stats'].update(component_confidence=confidence,kind='ROUND')
    return result,fit,joined


def create_shape(context, reference, path_uv, *, shape='SOLID', edge_length=.025,
                 alpha_threshold=.1, fine_outline=True, thickness=DEFAULT_THICKNESS, inflate=None,
                 depth=None, depth_strength=1., terrain=False, terrain_density=1./128., adaptive=False,
                 terrain_preserve_alpha=False, closure=False, normal_depth=None):
    from .licensing import require_active
    require_active()
    started=time.perf_counter()
    path_uv=normalize_path(path_uv)
    symmetric=shape in {'BALLOON','SYMMETRIC','DEPTH_SYMMETRIC'}
    width,height,matrix=reference_frame(reference)
    fingerprint=_fingerprint(reference.data)
    cached=image_pixels(reference.data,fingerprint)
    w,h=cached['size']
    alpha=cached['alpha']
    if terrain:
        if depth is None:
            raise ValueError('地形需要有效深度')
        if not terrain_preserve_alpha:
            alpha=depth.mask_source_alpha(alpha)
    crop=cutout_crop(alpha,path_uv,alpha_threshold)
    x0,y0,x1,y1=crop
    cw,ch=x1-x0,y1-y0
    local=[((u*w-x0)/cw,(v*h-y0)/ch) for u,v in path_uv]
    # Edge length is relative to the cutout's longest side, not the sheet's.
    cropped_alpha=alpha[y0:y1,x0:x1].astype(np.float32)/255.
    # Defer RGB sampling until the bounded analysis grid and edge tiles are
    # known; do not enlarge the entire preview and then resample it again.
    guidance=dict(values=cached['preview'],crop=(x0/w,y0/h,cw/w,ch/h),
                  intermediate_shape=(min(ch,1024),min(cw,1024)))
    if terrain or (adaptive and depth is not None):
        density = terrain_density if terrain else min(edge_length, 1./96.)
        analysis,topology=terrain_topology(cropped_alpha,local,density,alpha_threshold,fine_outline,guidance)
        crop_points,front,boundary=topology
        if not terrain:
            # Preserve the terrain sampler's holes while avoiding pinched seams
            # when the same surface is inflated symmetrically.
            from .geometry.balloon import refine_boundary_chords
            crop_points,front=refine_boundary_chords(crop_points,front,max_vertices=32768)
            crop_points=np.asarray(crop_points,dtype=np.float64)
    else:
        analysis=analyze_cutout(cropped_alpha,local,edge_length=edge_length,
            alpha_threshold=alpha_threshold,fine_outline=fine_outline,
            refine_edges=True,edge_guidance=guidance)
        crop_points,front,boundary=triangulate(analysis)
    points=np.column_stack(((x0+crop_points[:,0]*cw)/w,(y0+crop_points[:,1]*ch)/h))
    stable_sampling = depth is not None and ((symmetric and adaptive) or terrain)
    if stable_sampling:
        # Sample the same precision saved by Blender's UV layer. Otherwise a
        # border sample can cross the valid-depth mask after a save/refresh.
        points = points.astype(np.float32).astype(np.float64)
    n=len(points)
    xy=[((float(u)-.5)*width,(float(v)-.5)*height) for u,v in points]
    if stable_sampling:
        xy = np.asarray(xy,dtype=np.float32).astype(np.float64).tolist()
    verts=[(x,y,0) for x,y in xy]*2
    faces=front+[tuple(v+n for v in reversed(face)) for face in front]
    faces.extend((b,a,a+n,b+n) for a,b in boundary)
    tags=[0]*len(front)+[1]*len(front)+[2]*len(boundary)
    boundary_vertices={v for edge in boundary for v in edge}
    from .geometry.balloon import balloon_field
    try:
        if terrain:
            balloon=np.zeros(n)
        else:
            heights,radii=balloon_field(xy,front,boundary,return_radius=True,local=True)
            balloon=np.asarray(heights,dtype=np.float64)*np.asarray(radii,dtype=np.float64)
    except ValueError:
        if shape in {'BALLOON','SYMMETRIC'}: raise
        balloon=np.zeros(n)
    balloon=balloon.astype(np.float32)
    continuation = {}
    relief,base,ratio=depth_fields(depth,points,xy,front,width,flat=terrain,
        continuation_report=continuation if adaptive or symmetric else None)
    signed_detail = depth is not None and symmetric and adaptive
    original_balloon = balloon.copy() if signed_detail else None
    supported = None
    if depth is not None and hasattr(depth, 'valid') and hasattr(depth, '_bilinear'):
        supported = depth._bilinear(np.asarray(depth.valid, dtype=float), points) >= 1.-1e-6
    if signed_detail:
        from .geometry.balloon import depth_guided_radius
        balloon = depth_guided_radius(relief,base,balloon,supported,preserve_cavities=True)
    surface_trend = None
    surface_diagnostic = None
    if depth is not None and terrain:
        from .geometry.surface_relief import surface_trend as measure_trend
        surface_trend, surface_diagnostic = measure_trend(xy, relief, supported)
    if depth is not None and symmetric:
        # Global depth normalization must not give a thin leg the torso's
        # thickness. Keep local variation inside its silhouette-supported
        # radius; smooth saturation avoids an artificial flat cap.
        from .geometry.balloon import local_depth_relief
        # A symmetric cutout uses one mirror plane. Boundary depth is the
        # reference for local detail, not an observed centerline: moving each
        # seam point by it stretches silhouettes at noisy/occluded edges.
        # Legacy shapes keep positive detail; the new adaptive path also
        # retains bounded depressions without moving the shared silhouette.
        relief=local_depth_relief(relief,base,balloon,signed=signed_detail)
    image=mesh=obj=normal_image=None
    materials=[]
    selected=list(context.selected_objects)
    active=context.view_layer.objects.active
    try:
        image,source=shared_reference_image(reference.data,fingerprint)
        # A flat/thick cutout may use AI shading while its geometry stays local.
        normal_source = normal_depth if normal_depth is not None else depth
        if normal_source is not None:
            normal_image=normal_source.normal_image()
        entry=bpy.context.preferences.addons.get(__package__)
        preserve=bool(getattr(entry.preferences,'preserve_image_colors',False)) if entry else False
        materials.append(create_shape_material(image,name='ISB '+SHAPE_NAMES.get(shape,shape),
                                               preserve=1. if preserve else 0.,
                                               normal_image=normal_image,
                                               normal_rect=normal_source.uv_rect() if normal_source is not None else None))
        materials.append(create_side_material(side_color(cached,crop,reference.data)))
        copy_surface_controls(materials[0], materials[1])
        mesh=bpy.data.meshes.new('ISB Shape')
        mesh['isb_owned_mesh']=True
        mesh.from_pydata(verts,[],faces)
        for material in materials: mesh.materials.append(material)
        uv=mesh.uv_layers.new(name='UVMap')
        loop_vertices=np.empty(len(mesh.loops),dtype=np.int32)
        mesh.loops.foreach_get('vertex_index',loop_vertices)
        uv.data.foreach_set('uv',np.ascontiguousarray(points[loop_vertices%n],dtype=np.float32).ravel())
        mesh.polygons.foreach_set('material_index',[int(tag==2) for tag in tags])
        _attribute(mesh,'isb_part','INT','POINT',[0]*n+[1]*n)
        _attribute(mesh,'isb_surface','INT','FACE',tags)
        _attribute(mesh,'isb_boundary','BOOLEAN','POINT',[i in boundary_vertices for i in range(n)]*2)
        _attribute(mesh,'isb_balloon','FLOAT','POINT',np.tile(balloon,2))
        if original_balloon is not None:
            _attribute(mesh,'isb_balloon_source','FLOAT','POINT',np.tile(original_balloon,2))
        _attribute(mesh,'isb_depth','FLOAT','POINT',np.tile(relief,2))
        _attribute(mesh,'isb_depth_base','FLOAT','POINT',np.tile(base,2))
        _attribute(mesh,'isb_depth_ratio','FLOAT','POINT',np.tile(ratio,2))
        if surface_trend is not None:
            _attribute(mesh,'isb_surface_trend','FLOAT','POINT',np.tile(surface_trend,2))
        mesh.update()
        obj=bpy.data.objects.new('ISB '+SHAPE_NAMES.get(shape,shape),mesh)
        obj.matrix_world=matrix
        p=obj.isb
        p.managed=True; p.geometry_type='SHAPE'; p.schema_version=2
        p.source_image=image; p.object_uuid=str(uuid.uuid4()); p.source_revision=1
        p.source_hash=source['source_hash']; p.source_path=source['source_path']
        p.image_width,p.image_height=image.size
        p.height=p.applied_height=height
        p.mesh_signature=mesh_signature(mesh)
        obj['isb_shape_version']=2
        obj['isb_source_reference']=reference.name
        obj['isb_source_reference_object']=reference
        obj['isb_path_uv']=encode_path(path_uv)
        mode='FLAT' if shape=='FLAT' else ('SYMMETRIC' if shape in {'BALLOON','SYMMETRIC','DEPTH_SYMMETRIC'} else 'SOLID')
        inflation=0. if shape=='FLAT' else (SHAPE_INFLATE.get(shape,0.) if inflate is None else inflate)
        schema=(7 if signed_detail else 6) if mode=='SYMMETRIC' else (10 if terrain and depth is not None else (5 if adaptive else 3))
        node_options = dict(depth_split=0.) if signed_detail else {}
        nodes_builder.attach_shape_modifier(obj,mode=mode,node_schema=schema,thickness=thickness,inflate=inflation,
             depth_strength=depth_strength if depth is not None else 0.,**node_options)
        context.collection.objects.link(obj)
        for other in selected: other.select_set(False)
        obj.select_set(True); context.view_layer.objects.active=obj
        if closure:
            from .closure_ops import apply_generated
            apply_generated(context, obj, True)
        obj['isb_creation_seconds']=time.perf_counter()-started
        obj['isb_image_reused']=bool(source.get('reused'))
        obj['isb_has_depth']=depth is not None
        obj['isb_local_inflation']=True
        obj['isb_edge_refinement']=True
        if symmetric:
            obj['isb_symmetric_depth_version']=1
            obj['isb_depth_continuation_version']=1
        if signed_detail:
            obj['isb_signed_thickness_version']=1
            obj['isb_relief_diagnostic']=json.dumps(dict(version=3, signed=True,
                negative_vertices=int(np.count_nonzero(relief < base-1e-8)),
                policy='depth-guided local width; bounded concavity; closed organic surface'),sort_keys=True)
        if adaptive:
            obj['isb_adaptive']=True
            obj['isb_depth_continuation_version']=1
            if continuation:
                obj['isb_depth_continuation']=json.dumps(continuation, sort_keys=True)
            if depth is not None:
                obj['isb_adaptive_density']=analysis['stats']['effective_density']
        if terrain:
            obj.name='ISB 地形'
            obj['isb_terrain']=True
            obj['isb_terrain_preserve_alpha']=bool(terrain_preserve_alpha)
            obj['isb_terrain_density']=analysis['stats']['effective_density']
            obj['isb_terrain_requested_density']=terrain_density
            obj['isb_terrain_warning']='；'.join(analysis['warnings'])
            obj['isb_surface_diagnostic']=json.dumps(surface_diagnostic,sort_keys=True,ensure_ascii=False)
        try:
            from .feedback import generated
            generated(obj,seconds=obj['isb_creation_seconds'])
        except Exception:
            from . import log
            log.logger().warning('Shape committed but result feedback was unavailable')
        return obj
    except Exception:
        if obj is not None: bpy.data.objects.remove(obj,do_unlink=True)
        _remove_unused([mesh],materials,[image,normal_image])
        for other in selected: other.select_set(True)
        context.view_layer.objects.active=active
        raise


def update_shape_depth(obj, depth, depth_strength=None):
    """Replace AI relief on an existing schema-2 shape in a fresh mesh copy."""
    previous=obj.data
    if nodes_builder.mesh_schema(previous)!=2:
        raise ValueError('旧版形状不支持重新取深度，请重新剪出')
    previous_material=shape_material(obj)
    shared_material=bool(previous_material and (previous_material.users>1 or previous.users>1 or previous_material.library))
    mesh=previous.copy()
    normal_image=None
    material=None
    try:
        count=len(mesh.vertices)//2
        uv_by_vertex=np.zeros((len(mesh.vertices),2))
        uv_layer=mesh.uv_layers.active
        for loop in mesh.loops:
            uv_by_vertex[loop.vertex_index]=uv_layer.data[loop.index].uv
        points=uv_by_vertex[:count]
        width,height=obj.isb.height*obj.isb.image_width/max(1,obj.isb.image_height),obj.isb.height
        xy=[((float(u)-.5)*width,(float(v)-.5)*height) for u,v in points]
        modifiers=nodes_builder.shape_modifiers(obj)
        if len(modifiers)!=1: raise ValueError('形状修改器缺失，请重新剪出')
        schema=nodes_builder.modifier_schema(modifiers[0])
        if schema in (7,8,9,10):
            xy = [vertex.co[:2] for vertex in mesh.vertices[:count]]
        surface=np.empty(len(mesh.polygons),dtype=np.int32)
        mesh.attributes['isb_surface'].data.foreach_get('value',surface)
        front=[tuple(polygon.vertices) for polygon,tag in zip(mesh.polygons,surface) if tag==0]
        continuation = {} if obj.get('isb_depth_continuation_version') == 1 else None
        relief,base,ratio=depth_fields(depth,points,xy,front,width,flat=bool(obj.get('isb_terrain')),
            continuation_report=continuation)
        if (obj.get('isb_adaptive') or schema in (6,7)) and nodes_builder.get_shape_input(modifiers[0],'mode')==2:
            from .geometry.balloon import local_depth_relief
            radius=np.empty(len(mesh.vertices),dtype=np.float32)
            mesh.attributes['isb_balloon_source' if schema==7 else 'isb_balloon'].data.foreach_get('value',radius)
            if schema==7:
                from .geometry.balloon import depth_guided_radius
                supported=depth._bilinear(np.asarray(depth.valid,dtype=float),points)>=1.-1e-6 if hasattr(depth,'valid') and hasattr(depth,'_bilinear') else None
                local=depth_guided_radius(relief,base,radius[:count],supported,
                    preserve_cavities=obj.get('isb_signed_thickness_version') == 1)
                radius=np.tile(local,2)
                mesh.attributes['isb_balloon'].data.foreach_set('value',radius)
            relief=local_depth_relief(relief,base,radius[:count],
                signed=schema in (4,5,7))
        if schema in (8,9,10):
            from .geometry.surface_relief import surface_trend
            supported=depth._bilinear(np.asarray(depth.valid,dtype=float),points)>=1.-1e-6 if hasattr(depth,'valid') and hasattr(depth,'_bilinear') else None
            trend,diagnostic=surface_trend(xy,relief,supported)
            mesh.attributes['isb_surface_trend'].data.foreach_set('value',np.tile(trend,2))
        for name,values in (('isb_depth',relief),('isb_depth_base',base),('isb_depth_ratio',ratio)):
            mesh.attributes[name].data.foreach_set('value',np.tile(values,2))
        normal_image=depth.normal_image()
        if normal_image is not None and previous_material is not None and previous_material.get('isb_shape_material')==2:
            # Single-user material identity survives; a shared material is copied
            # so another object's normal map and edits stay untouched.
            material=previous_material.copy() if shared_material else None
            attach_normal_map(material or previous_material,normal_image,depth.uv_rect())
            if material is not None and obj.material_slots[0].link=='DATA':
                mesh.materials[0]=material
        obj.data=mesh
        if material is not None and obj.material_slots[0].link=='OBJECT':
            obj.material_slots[0].material=material
        # Refreshing data must not undo a user's F gesture or explicit zero.
        # The first depth application to a plain local mesh enables the field.
        if depth_strength is not None or not obj.get('isb_has_depth'):
            nodes_builder.set_shape_inputs(modifiers[0],depth_strength=1. if depth_strength is None else depth_strength)
        obj['isb_has_depth']=True
        if schema in (8,9,10):
            obj['isb_surface_diagnostic']=json.dumps(diagnostic,sort_keys=True,ensure_ascii=False)
        if continuation:
            obj['isb_depth_continuation']=json.dumps(continuation, sort_keys=True)
        return obj
    except Exception:
        obj.data=previous
        if previous_material is not None and obj.material_slots and obj.material_slots[0].link=='OBJECT':
            obj.material_slots[0].material=previous_material
        if mesh.users==0: bpy.data.meshes.remove(mesh)
        _remove_unused([],[material],[normal_image])
        raise


class ISB_OT_create_shape(bpy.types.Operator):
    bl_idname='isb.create_shape'
    bl_label='创建剪出形状'
    bl_options={'REGISTER','UNDO'}
    reference_name: StringProperty(options={'HIDDEN'})
    path_uv: StringProperty(options={'HIDDEN'},default='[]')
    shape: EnumProperty(name='形状',items=[('FLAT','平面',''),('SOLID','加厚',''),('BALLOON','鼓起','')],default='SOLID')
    edge_length: FloatProperty(name='边长',description='网格间距，相对剪出范围',default=.025,min=.005,max=.2,soft_min=.005,soft_max=.05)
    alpha_threshold: FloatProperty(name='Alpha 阈值',default=.1,min=0,max=.99)
    fine_outline: BoolProperty(name='精细轮廓',default=True)
    closure: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
    thickness: FloatProperty(name='厚度',description='相对形状尺寸',default=DEFAULT_THICKNESS,min=0,max=100)
    inflate: FloatProperty(name='鼓起',description='负数 = 默认',default=-1,min=-1,max=100)

    def execute(self,context):
        try:
            path=decode_path(self.path_uv)
            reference=bpy.data.objects.get(self.reference_name)
            from . import reference_ai
            reference_ai.discard_speculative(reference)
            create_shape(context,reference,path,shape=self.shape,edge_length=self.edge_length,
                         alpha_threshold=self.alpha_threshold,fine_outline=self.fine_outline,
                         thickness=self.thickness,inflate=None if self.inflate<0 else self.inflate,closure=self.closure)
            from .cutout_tool import show_textures
            show_textures(context)
        except Exception as exc:
            report_error(self,exc)
            return {'CANCELLED'}
        return {'FINISHED'}


CLASSES=(ISB_OT_create_shape,)
