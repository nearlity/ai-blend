"""Bounded, conservative depth fits. Invalid depth is never filled for fitting."""
import math
import time

import numpy as np

from .camera import project_points, validate_intrinsics
from .cutout import area_downsample

MAX_SAMPLES = 20000


def rounded_sections(analysis, payload):
    """Independent depth evidence for an axial body with noisy carved normals.

    Compare a plane with a convex cross-section in multiple height bands.
    Called only after a continuous symmetric trunk and split upper rim have
    been detected; a flat picture or a box must not become a round vessel.
    """
    points, _, uv = _sample(analysis, payload)
    bands=np.linspace(uv[:,1].min(),uv[:,1].max(),14)
    supported=0;count=0
    for low,high in zip(bands[:-1],bands[1:]):
        q=points[(uv[:,1]>=low)&(uv[:,1]<high)]
        if len(q)<100:continue
        left,right=np.quantile(q[:,0],(.03,.97))
        width=right-left
        if width<=1e-8:continue
        xx=(q[:,0]-(left+right)*.5)/(width*.5)
        grid=np.linspace(-.95,.95,13);samples=[]
        for a,b in zip(grid[:-1],grid[1:]):
            select=(xx>=a)&(xx<b)
            if select.sum()>=4:samples.append(((a+b)*.5,float(np.median(q[select,2]))))
        if len(samples)<10:continue
        x,z=np.asarray(samples).T
        plane=np.column_stack((np.ones(len(x)),x))
        curve=np.column_stack((plane,x*x))
        coefficients=np.linalg.lstsq(curve,z,rcond=None)[0]
        flat_error=np.linalg.norm(z-plane@np.linalg.lstsq(plane,z,rcond=None)[0])
        curve_error=np.linalg.norm(z-curve@coefficients)
        corner=np.column_stack((plane,np.abs(x)))
        corner_error=np.linalg.norm(z-corner@np.linalg.lstsq(corner,z,rcond=None)[0])
        count+=1
        supported+=bool(.07 < -coefficients[2]/width < .6 and curve_error<flat_error*.4
                        and curve_error<corner_error*.85)
    ratio=supported/max(count,1)
    return dict(confidence=ratio if count>=8 and ratio>=.7 else 0.,
                sections=count,supported_sections=supported)


def _sample(analysis, payload):
    depth=np.asarray(payload['raw_z'],dtype=np.float64)
    valid=np.asarray(payload['valid'],dtype=bool)
    if depth.ndim!=2 or valid.shape!=depth.shape or not min(depth.shape):
        raise ValueError('深度有效域尺寸不匹配')
    valid=valid & np.isfinite(depth) & (depth>1e-8)
    h,w=depth.shape
    stride=max(1,int(math.ceil(math.sqrt(depth.size/MAX_SAMPLES))))
    rows,cols=np.arange(0,h,stride),np.arange(0,w,stride)
    z=depth[np.ix_(rows,cols)]
    mask=valid[np.ix_(rows,cols)]
    v,u=np.meshgrid((rows+.5)/h,(cols+.5)/w,indexing='ij')
    k=payload.get('intrinsics')
    if k is None:
        x,y=u-.5,v-.5
    else:
        k=validate_intrinsics(k)
        x=(u-k[0,2])*z/k[0,0]
        y=(v-(1-k[1,2]))*z/k[1,1]
    points=np.stack((x,y,-z),axis=2)
    crop=np.asarray(payload.get('crop_uv',(0,0,1,1)),dtype=float)
    if crop.shape!=(4,) or not np.isfinite(crop).all() or min(crop[2:])<=0:
        raise ValueError('深度范围无效')
    uv=np.stack((crop[0]+u*crop[2],crop[1]+v*crop[3]),axis=2)
    source_mask=np.asarray(analysis['mask'],bool)
    px=np.clip((uv[:,:,0]*source_mask.shape[1]).astype(int),0,source_mask.shape[1]-1)
    py=np.clip((uv[:,:,1]*source_mask.shape[0]).astype(int),0,source_mask.shape[0]-1)
    mask &= source_mask[py,px]
    clean=np.where(mask[:,:,None],points,0.)
    dx=np.gradient(clean,axis=1)
    dy=np.gradient(clean,axis=0)
    normals=np.cross(dx,dy)
    length=np.linalg.norm(normals,axis=2)
    normal_valid=mask & (length>1e-12)
    for axis in (0,1):
        normal_valid &= np.roll(mask,1,axis=axis)&np.roll(mask,-1,axis=axis)
    normal_valid[[0,-1],:]=False;normal_valid[:,[0,-1]]=False
    normals/=np.maximum(length[:,:,None],1e-12)
    normals=np.where((normals[:,:,2]<0)[:,:,None],-normals,normals)
    if np.count_nonzero(normal_valid)<32:
        raise ValueError('有效深度点不足')
    return points[normal_valid],normals[normal_valid],uv[normal_valid]


def _sphere(points):
    p=np.asarray(points,float)
    if len(p)>4096:
        p=p[::int(math.ceil(len(p)/4096))]
    center0=np.median(p,axis=0)
    q=p-center0
    extent=float(np.linalg.norm(np.quantile(q,.95,axis=0)-np.quantile(q,.05,axis=0)))
    if extent<1e-7:
        return None
    rng=np.random.default_rng(1703)
    samples=q[rng.integers(0,len(q),(64,4))]
    a=np.concatenate((2*samples,np.ones((64,4,1))),axis=2)
    b=np.sum(samples*samples,axis=2)
    valid=np.abs(np.linalg.det(a))>extent**3*1e-7
    if not np.any(valid):
        return None
    fitted=np.linalg.solve(a[valid],b[valid][...,None])[...,0]
    centers=fitted[:,:3]
    radius2=fitted[:,3]+np.sum(centers*centers,axis=1)
    keep=(radius2>(extent*.1)**2)&(radius2<(extent*4)**2)
    if not np.any(keep):
        return None
    centers,radii=centers[keep],np.sqrt(radius2[keep])
    norm2=np.sum(q*q,axis=1)
    distances=np.sqrt(np.maximum(0,norm2[:,None]-2*np.einsum('ij,kj->ik',q,centers)+np.sum(centers*centers,axis=1)))
    residual=np.abs(distances-radii)
    tolerance=extent*.018
    counts=np.count_nonzero(residual<tolerance,axis=0)
    best=int(np.argmax(counts))
    inliers=residual[:,best]<tolerance
    if np.count_nonzero(inliers)<32:
        return None
    design=np.column_stack((2*q[inliers],np.ones(np.count_nonzero(inliers))))
    final=np.linalg.lstsq(design,np.sum(q[inliers]**2,axis=1),rcond=None)[0]
    r2=final[3]+np.dot(final[:3],final[:3])
    if r2<=0:
        return None
    radius=float(np.sqrt(r2))
    error=np.abs(np.linalg.norm(q-final[:3],axis=1)-radius)
    ratio=float(np.mean(error<tolerance))
    return {'center':final[:3]+center0,'radius':radius,'inlier_ratio':ratio,
            'error':float(np.median(error)),'tolerance':tolerance}


def _normal_clusters(normals):
    n=np.asarray(normals)
    seeds=[n[np.argmax(n[:,2])]]
    for _ in range(2):
        nearest=np.max(n@np.asarray(seeds).T,axis=1)
        seeds.append(n[np.argmin(nearest)])
    centers=np.asarray(seeds)
    for _ in range(7):
        labels=np.argmax(n@centers.T,axis=1)
        for index in range(3):
            group=n[labels==index]
            if len(group):
                centers[index]=group.mean(axis=0)
                centers[index]/=max(np.linalg.norm(centers[index]),1e-12)
    clusters=[]
    for i,normal in enumerate(centers):
        group=labels==i
        tight=group & (n@normal>math.cos(math.radians(12)))
        fraction=np.count_nonzero(tight)/len(n)
        if fraction>=.06:
            clusters.append({'normal':normal.copy(),'fraction':fraction,
                             'count':int(np.count_nonzero(tight))})
    merged=[]
    for cluster in sorted(clusters,key=lambda item:-item['fraction']):
        neighbor=next((item for item in merged if np.dot(item['normal'],cluster['normal'])>math.cos(math.radians(15))),None)
        if neighbor is None:
            merged.append(cluster)
        else:
            normal=neighbor['normal']*neighbor['count']+cluster['normal']*cluster['count']
            neighbor['normal']=normal/np.linalg.norm(normal)
            neighbor['count']+=cluster['count'];neighbor['fraction']+=cluster['fraction']
    return merged


def fit_body_depth(analysis,payload):
    start=time.perf_counter()
    points,normals,uv=_sample(analysis,payload)
    clusters=_normal_clusters(normals)
    sphere=_sphere(points)
    requested=analysis.get('requested_kind',analysis['resolved_kind'])
    current=analysis['resolved_kind']
    output={'kind':current,'confidence':0.,'inlier_ratio':0.,'yaw':0.,'axis_tilt':0.,
            'axis_angle':float(analysis['axis_angle']),'depth_ratio':1.,'sample_count':len(points),
            'warnings':[],'normal_clusters':clusters,'intrinsics_available':payload.get('intrinsics') is not None}
    wall_normals=normals[np.abs(normals[:,1])<.3]
    vertical=_normal_clusters(wall_normals) if len(wall_normals)>=32 else []
    pair=None
    for a in vertical:
        for b in vertical:
            if a is not b and abs(np.dot(a['normal'],b['normal']))<.22:
                pair=(a,b);break
        if pair:break
    plane_ratio=sum(c['fraction'] for c in vertical)
    angles=np.arctan2(wall_normals[:,0],wall_normals[:,2]) if len(wall_normals) else np.zeros(0)
    if len(angles):
        lo,hi=np.quantile(angles,(.05,.95))
        histogram=np.histogram(angles,bins=np.linspace(lo-1e-6,hi+1e-6,13))[0]
        continuous=float(np.count_nonzero(histogram>=len(angles)*.025)/12)
    else:lo=hi=continuous=0.
    output['normal_groups']=dict(count=len(vertical),plane_support=float(plane_ratio),
        horizontal_span=float(hi-lo),continuous_coverage=continuous)
    # Two mutually perpendicular wall planes distinguish a box corner from a
    # curved cylinder. A single flat face cannot reveal its hidden depth.
    if pair is not None and plane_ratio>=.72 and len(wall_normals)>=len(normals)*.3:
        front=min(pair,key=lambda c:abs(c['normal'][0]))['normal']
        yaw=float(math.atan2(front[0],front[2]))
        width_axis=np.array((math.cos(yaw),0.,-math.sin(yaw)))
        depth_axis=np.array((math.sin(yaw),0.,math.cos(yaw)))
        width=float(np.ptp(np.quantile(points@width_axis,(.01,.99))))
        depth=float(np.ptp(np.quantile(points@depth_axis,(.01,.99))))
        output.update(kind='HOUSE' if current=='HOUSE' else 'SQUARE',confidence=plane_ratio,
                      inlier_ratio=plane_ratio,yaw=yaw,depth_ratio=float(np.clip(depth/max(width,1e-8),.1,5.)))
        if current=='HOUSE':
            roof_normals=normals[normals[:,1]>.3]
            roofs=_normal_clusters(roof_normals) if len(roof_normals)>=32 else []
            roof_kind='FLAT'
            if roofs:
                roof_kind='HIP' if (len(roofs)>1 and np.dot(roofs[0]['normal'],roofs[1]['normal'])<.95) else 'GABLE'
            output['roof']=roof_kind
            # A gable's triangular end shares the wall normal and reaches the
            # ridge; normal labels alone must not mistake that for the eave.
            output['roof_height']=analysis.get('roof_height',.25)
    elif current=='HOUSE' and vertical and vertical[0]['fraction']>.85:
        front=vertical[0]['normal']
        output.update(kind='HOUSE',confidence=.85,inlier_ratio=vertical[0]['fraction'],
                      yaw=float(math.atan2(front[0],front[2])),roof=analysis.get('roof_hint','AUTO'),
                      roof_height=analysis.get('roof_height',.25))
        output['warnings'].append('单面深度，拉伸使用当前值')
    elif (payload.get('intrinsics') is not None and vertical and vertical[0]['fraction']>=.88 and plane_ratio>=.88
          and analysis.get('scores',{}).get('straight_error',1.)<=.025
          and analysis.get('scores',{}).get('symmetry',0.)>=.92
          and len(wall_normals)>=len(normals)*.65):
        front=vertical[0]['normal']
        confidence=min(vertical[0]['fraction'],analysis['scores']['symmetry'])
        output.update(kind='SQUARE',confidence=confidence,inlier_ratio=vertical[0]['fraction'],
                      yaw=float(math.atan2(front[0],front[2])))
        output['warnings'].append('单组平面与直边轮廓支持正面盒体；不可见深度保留当前拉伸')
    elif sphere is not None and sphere['inlier_ratio']>=.8 and sphere['radius']<np.linalg.norm(np.ptp(points,axis=0))*1.3:
        output.update(kind='SPHERE',confidence=sphere['inlier_ratio'],inlier_ratio=sphere['inlier_ratio'],sphere=sphere)
    else:
        # Cylinder surface normals are perpendicular to its axis. Use the
        # least-variance direction, excluding near-horizontal bottle shoulders.
        lateral=normals[np.abs(normals[:,1])<.6]
        if len(lateral)>=32:
            covariance=lateral.T@lateral/len(lateral)
            values,vectors=np.linalg.eigh(covariance)
            axis=vectors[:,0]
            if axis[1]<0:axis=-axis
            axial = normals @ axis
            # A cone has a constant nonzero axial normal component. Subtract
            # that component before testing rotational consistency.
            axial_offset = float(np.median(lateral @ axis))
            ratio=float(np.mean(np.abs(axial-axial_offset)<.16))
            curvature=float(values[1]/max(values[2],1e-9))
            if (ratio>.7 and curvature>.06 and abs(axis[1])>.75 and plane_ratio<.72
                    and continuous>=.67 and hi-lo>math.radians(25)):
                output.update(kind='ROUND',confidence=ratio,inlier_ratio=ratio,axis=axis,
                    axis_angle=float(math.atan2(-axis[0],axis[1])),
                    axis_tilt=float(math.atan2(axis[2],math.hypot(axis[0],axis[1]))))
                # Confirm a constant cylinder from the measured lateral
                # surface. Its projected round caps must not be interpreted
                # as tapered geometry and then tilted a second time.
                lateral_points=points[np.abs(axial-axial_offset)<.16]
                across=np.cross(axis,(0.,0.,1.))
                across/=np.linalg.norm(across)
                other=np.cross(axis,across)
                q=np.column_stack((lateral_points@across,lateral_points@other))
                center=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),
                                       np.sum(q*q,axis=1),rcond=None)[0][:2]
                radii=np.linalg.norm(q-center,axis=1)
                radius=float(np.median(radii))
                residual=float(np.quantile(np.abs(radii-radius),.9)/max(radius,1e-8))
                t=np.asarray(analysis['profile_t']);r=np.asarray(analysis['profile_radius'])
                central=np.abs(t)<np.ptp(t)*.35
                if (payload.get('intrinsics') is not None and residual<.035 and
                        np.count_nonzero(central)>=3 and np.ptp(r[central])/max(r.max(),1e-8)<.08):
                    output['cylinder']={'radius':radius,'radial_residual':residual}
    if output['kind'] == 'ROUND' and output['confidence'] >= .7:
        from .body import round_profile_kind
        output['kind'] = 'CYLINDER' if output.get('cylinder') is not None else round_profile_kind(analysis)
    if requested not in {'AUTO','FREE'}:
        if output['kind']!=requested:
            output['warnings'].append('深度类型与所选形状不符，保留所选形状')
        output['kind']=requested
    if output['confidence']<.7:
        output['kind']=current
        output['warnings'].append('深度拟合不稳定，保留轮廓')
    if payload.get('intrinsics') is None:
        output['warnings'].append('旧深度按正交处理')
    output['elapsed_seconds']=time.perf_counter()-start
    if output['elapsed_seconds']>.3:
        raise TimeoutError('深度拟合超过主线程预算')
    return output


def _sample_image(values,uv,crop):
    h,w=values.shape
    u=(uv[:,0]-crop[0])/crop[2]
    v=(uv[:,1]-crop[1])/crop[3]
    x=np.clip(np.rint(u*w-.5).astype(int),0,w-1)
    y=np.clip(np.rint(v*h-.5).astype(int),0,h-1)
    return values[y,x],(u>=0)&(u<=1)&(v>=0)&(v<=1)


def _vertex_normals(vertices,faces):
    result=np.zeros_like(vertices)
    for face in faces:
        ids=np.asarray(face)
        p=vertices[ids]
        normal=np.cross(p[1]-p[0],p[2]-p[0])
        result[ids]+=normal
    return result/np.maximum(np.linalg.norm(result,axis=1)[:,None],1e-12)


def _projection_iou(uv,faces,source_mask):
    if not np.isfinite(uv).all():
        return 0.
    # 192px was optimistic by several tenths of one percent near the 95%
    # acceptance boundary. Use the source resolution up to 512px so a small
    # projection error cannot silently pass a coarser silhouette test.
    mask=area_downsample(np.asarray(source_mask,float),512)>.5
    h,w=mask.shape
    # Body cross-sections are connected intervals. Intersect every projected
    # mesh edge with scan rows, then fill the outer interval (holes cannot be
    # supplied by a rotational body and therefore fail this guard).
    edges=np.asarray(sorted({tuple(sorted((face[i],face[(i+1)%len(face)])))
                             for face in faces for i in range(len(face))}))
    if len(edges)>12000:
        return 0.
    a,b=uv[edges[:,0]],uv[edges[:,1]]
    raster=np.zeros_like(mask)
    rows=(np.arange(h)+.5)/h
    for y,row in enumerate(rows):
        active=(a[:,1]>row)!=(b[:,1]>row)
        if not np.any(active):continue
        aa,bb=a[active],b[active]
        x=aa[:,0]+(row-aa[:,1])*(bb[:,0]-aa[:,0])/(bb[:,1]-aa[:,1])
        lo=max(0,int(math.ceil(x.min()*w-.5)))
        hi=min(w,int(math.ceil(x.max()*w-.5)))
        raster[y,lo:hi]=True
    union=np.count_nonzero(mask|raster)
    return float(np.count_nonzero(mask&raster)/union) if union else 0.


def _camera_embedding(result,analysis,payload,fit):
    """Fit one explicit affine object-to-camera transform, never UV-only data."""
    vertices=np.asarray(result['vertices'],float)
    points,_,_=_sample(analysis,payload)
    yaw=fit.get('yaw',0.)
    horizontal=np.array((math.cos(yaw),0.,-math.sin(yaw)))
    forward=np.array((math.sin(yaw),0.,math.cos(yaw)))
    pu=np.quantile(points@horizontal,(.001,.999))
    pd=np.quantile(points@forward,(.001,.999))
    py=np.quantile(points[:,1],(.001,.999))
    middle=(vertices.max(axis=0)+vertices.min(axis=0))*.5
    local=vertices-middle
    scales=[np.ptp(pu)/max(np.ptp(local@horizontal),1e-8),
            np.ptp(py)/max(np.ptp(local[:,1]),1e-8)]
    scale=float(np.sqrt(max(scales[0],1e-8)*max(scales[1],1e-8)))
    if fit.get('sphere') is not None and fit.get('kind')=='SPHERE':
        center=np.asarray(fit['sphere']['center'],float).copy()
        scale=float(fit['sphere']['radius']/max(np.ptp(local[:,2])*.5,1e-8))
    elif len([c for c in fit['normal_clusters'] if abs(c['normal'][1])<.3])<2:
        center=np.median(points,axis=0)
        center[1]=np.mean(py)
        center[2]=float(np.median(points[:,2])-scale*local[:,2].max())
    else:
        center=horizontal*np.mean(pu)+forward*np.mean(pd)
        center[1]=np.mean(py)
    matrix=np.eye(4);matrix[:3,:3]*=scale;matrix[:3,3]=center-middle*scale
    k=validate_intrinsics(payload['intrinsics'])
    crop=np.asarray(payload.get('crop_uv',(0,0,1,1)),float)
    target=np.asarray(analysis['bounds_uv'],float)
    def project():
        camera=vertices@matrix[:3,:3].T+matrix[:3,3]
        return project_points(camera,k)*crop[2:]+crop[:2],camera
    # Calibrate framing using silhouette bounds while retaining fitted yaw,
    # perspective depth and true 3-D topology. The returned matrix is sufficient
    # for independent Blender/raster validation against the original image.
    for _ in range(3):
        uv,camera=project()
        if not np.isfinite(uv).all():break
        bounds=np.array((uv.min(axis=0),uv.max(axis=0)))
        ratio=np.clip((target[1]-target[0])/np.maximum(bounds[1]-bounds[0],1e-8),.5,2.)
        distance=float(np.median(-camera[:,2]))
        for axis in (0,1):
            anchor=float(np.median(camera[:,axis]))
            matrix[axis,:3]*=ratio[axis]
            matrix[axis,3]=anchor+(matrix[axis,3]-anchor)*ratio[axis]
        uv,camera=project()
        bounds=np.array((uv.min(axis=0),uv.max(axis=0)))
        shift=(target.mean(axis=0)-bounds.mean(axis=0))/crop[2:]
        matrix[0,3]+=shift[0]*distance/k[0,0]
        matrix[1,3]+=shift[1]*distance/k[1,1]
    uv,_=project()
    return matrix,uv


def refine_body(result,analysis,payload,*,width,height,strength=.5,fit=None):
    if not isinstance(strength,(int,float)) or not np.isfinite(strength) or not 0<=strength<=1:
        raise ValueError('深度细节必须在 0–1 范围内')
    fit=dict(fit) if fit is not None else fit_body_depth(analysis,payload)
    fit['warnings']=list(fit.get('warnings',[]))
    fit['applied']=False;fit['projection_iou']=None
    if fit['confidence']<.7 or strength==0:
        return result,fit
    original=np.asarray(result['vertices'],float)
    uv=np.asarray(result['uv'],float)
    crop=np.asarray(payload.get('crop_uv',(0,0,1,1)),float)
    measured,inside=_sample_image(np.asarray(payload['raw_z'],float),uv,crop)
    valid,_=_sample_image(np.asarray(payload['valid'],bool),uv,crop)
    selected=set(v for face,tag in zip(result['faces'],result['surface']) if tag==0 for v in face)
    front=np.zeros(len(original),bool);front[list(selected)]=True
    front &= original[:,2]>max(np.ptp(original[:,2])*.001,1e-8)
    usable=front & inside & valid & np.isfinite(measured) & (measured>0)
    if np.count_nonzero(usable)<16:
        fit['warnings'].append('正面有效深度不足，保留轮廓')
        return result,fit
    a=np.column_stack((original[usable,2],np.ones(np.count_nonzero(usable))))
    if fit.get('camera_transform') is not None:
        transform=np.asarray(fit['camera_transform'],float)
        scale,offset=transform[2,2],transform[2,3]
    else:
        scale,offset=np.linalg.lstsq(a,-measured[usable],rcond=None)[0]
    if not np.isfinite(scale) or scale<=1e-8:
        fit['warnings'].append('深度方向不可靠，保留轮廓')
        return result,fit
    residual=(-measured-(original[:,2]*scale+offset))/scale
    bound=max(np.ptp(original[:,0]),np.ptp(original[:,1]))*.03
    if result.get('stats',{}).get('open_top'):
        bound=min(bound,max(np.ptp(original[:,0]),np.ptp(original[:,1]))*
                  result['stats'].get('wall_thickness',.03)*.4)
    delta=np.where(usable,np.clip(residual,-bound,bound)*strength,0.)
    normals=_vertex_normals(original,result['faces'])
    # Grazing surfaces define the visible silhouette. Depth noise there has
    # little reliable surface support and must not push the outer rim inward
    # or outward; retain detail on the front-facing interior instead.
    frontal=np.clip((normals[:,2]-.2)/.6,0.,1.)
    delta*=frontal*frontal
    candidate=original+normals*delta[:,None]
    triangles=np.asarray([face[:3] for face in result['faces']])
    old=original[triangles]
    old_normals=np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0])
    for attempt in range(5):
        moved=candidate[triangles]
        moved_normals=np.cross(moved[:,1]-moved[:,0],moved[:,2]-moved[:,0])
        if np.all(np.einsum('ij,ij->i',old_normals,moved_normals)>1e-18):break
        delta*=.5
        candidate=original+normals*delta[:,None]
    else:
        fit['warnings'].append('深度细节可能翻面，保留原形')
        return result,fit
    if attempt:
        fit['warnings'].append('已限制深度细节以保持表面')
    candidate_uv=uv.copy()
    k=payload.get('intrinsics')
    if k is not None:
        # Embed into the measured camera only if the projected mesh retains
        # the observed silhouette. This gate protects perspective mismatches.
        transform=np.asarray(fit.get('camera_transform'))
        if transform.shape!=(4,4):
            temporary=dict(result);temporary['vertices']=candidate
            transform,_=_camera_embedding(temporary,analysis,payload,fit)
        fit['camera_transform']=transform.tolist()
        camera=candidate@transform[:3,:3].T+transform[:3,3]
        projected=project_points(camera,k)
        candidate_uv=projected*crop[2:]+crop[:2]
        score=_projection_iou(candidate_uv,result['faces'],analysis['mask'])
        if score<.95:
            fit['rejected_detail_projection_iou']=score
            fit['warnings'].append('深度投影不匹配，保留轮廓')
            return result,fit
        fit['projection_iou']=score
    else:
        projected=np.column_stack((candidate[:,0]/width+.5,candidate[:,1]/height+.5))
        score=_projection_iou(projected,result['faces'],analysis['mask'])
        if score<.95:
            fit['rejected_detail_projection_iou']=score
            fit['warnings'].append('深度细节改变轮廓，已保留原形')
            return result,fit
        fit['projection_iou']=score
    updated=dict(result)
    updated['vertices']=candidate
    updated['uv']=np.clip(candidate_uv,0,1)
    updated['warnings']=list(result.get('warnings',[]))+fit['warnings']
    fit['applied']=True
    fit['max_displacement']=float(np.max(np.linalg.norm(candidate-original,axis=1)))
    return updated,fit


def _limit_profile_displacement(vertices, faces, delta, *, max_iterations=24):
    """Limit only vertices involved in flipped facets, checking every fan face.

    Halving one shared vertex can invalidate a previously safe neighbor, so each
    bounded iteration rechecks the complete mesh. Dense profiles can propagate
    beyond twelve rounds; the default keeps a fixed 24-round budget. On
    exhaustion the caller keeps
    the original mesh; topology, XY, source UVs and unrelated depths never change.
    """
    triangles = np.asarray([(face[0], face[i], face[i+1])
        for face in faces for i in range(1, len(face)-1)], dtype=np.intp)
    original = vertices[triangles]
    normals = np.cross(original[:, 1]-original[:, 0], original[:, 2]-original[:, 0])
    limited = np.asarray(delta, dtype=float).copy()
    affected = np.zeros(len(vertices), dtype=bool)
    for iteration in range(max_iterations+1):
        candidate = vertices.copy()
        candidate[:, 2] += limited
        moved = candidate[triangles]
        current = np.cross(moved[:, 1]-moved[:, 0], moved[:, 2]-moved[:, 0])
        safe = np.einsum('ij,ij->i', normals, current) > 1e-18
        if np.all(safe):
            return candidate, int(np.count_nonzero(affected)), iteration
        if iteration == max_iterations:
            break
        touched = np.unique(triangles[~safe])
        affected[touched] |= limited[touched] != 0
        limited[touched] *= .5
    return None, int(np.count_nonzero(affected)), max_iterations


def refine_profile_depth(result, payload, *, strength=.5):
    """Use measured relief without moving the observed silhouette or UVs.

    This is a relative front-surface refinement, not a recovered camera pose or
    a claim that a primitive fit succeeded. The back remains an explicit guess.
    """
    if not isinstance(strength, (int, float)) or not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('深度细节必须在 0–1 范围内')
    report = dict(detail_applied=False, max_displacement=0.)
    if strength == 0:
        return result, report
    vertices = np.asarray(result['vertices'], float)
    uv = np.asarray(result['uv'], float)
    crop = np.asarray(payload.get('crop_uv', (0, 0, 1, 1)), float)
    measured, inside = _sample_image(np.asarray(payload['raw_z'], float), uv, crop)
    valid, _ = _sample_image(np.asarray(payload['valid'], bool), uv, crop)
    normals = _vertex_normals(vertices, result['faces'])
    front = (vertices[:, 2] > 1e-8) & (normals[:, 2] > .2)
    usable = front & inside & valid & np.isfinite(measured) & (measured > 0)
    if np.count_nonzero(usable) < 16:
        report['detail_reason'] = '正面有效深度不足，保留轮廓体块'
        return result, report
    near, far = np.quantile(measured[usable], (.02, .98))
    if far - near <= max(abs(far), 1.) * 1e-7:
        report['detail_reason'] = '深度起伏不足，保留轮廓体块'
        return result, report
    span = float(np.max(vertices[front, 2]))
    target = np.clip((far - measured) / (far - near), 0., 1.) * span
    frontal = np.clip((normals[:, 2] - .2) / .6, 0., 1.)
    # A bounded relative displacement keeps thin shafts/cavities open and
    # leaves grazing vertices fixed. XY and source UV never change.
    limit = np.minimum(span * .2, np.maximum(vertices[:, 2], 0.) * .4)
    if result.get('stats', {}).get('open_top'):
        limit = np.minimum(limit, max(np.ptp(vertices[:, 0]), np.ptp(vertices[:, 1])) *
                           result['stats'].get('wall_thickness', .03) * .3)
    delta = np.where(usable, np.clip(target - vertices[:, 2], -limit, limit) * strength * frontal, 0.)
    candidate, limited, iterations = _limit_profile_displacement(vertices, result['faces'], delta)
    if candidate is not None:
        updated = dict(result, vertices=candidate)
        report.update(detail_applied=bool(np.any(delta)),
            max_displacement=float(np.max(abs(candidate[:, 2]-vertices[:, 2]))),
            detail_limited_vertices=limited, detail_limit_iterations=iterations)
        return updated, report
    report['detail_reason'] = '深度细节可能翻面，保留轮廓体块'
    return result, report


def build_depth_body(analysis,payload,*,width,height,parameters):
    """Apply a depth fit without changing user parameters or losing silhouette.

    Returns None for the mesh only when an AUTO/FREE silhouette could not be
    safely promoted; the host then uses its existing free/balloon path.
    """
    from .body import build_body, ROUND_KINDS
    if analysis.get('requires_local_geometry'):
        reason = analysis.get('reason') or '深度拟合不能填平轮廓中的孔洞、空隙或分离部分'
        return None, dict(applied=False, pose_applied=False, detail_applied=False,
                          classification_applied=False, confidence=0.,
                          projection_iou=None, requires_local_geometry=True,
                          warnings=[reason]), analysis
    build_keys={'edge_length','segments','rotation','depth_ratio','open_top','wall_thickness',
                'roof','roof_height','eaves','max_vertices','sides','preserve_profile'}
    params={key:value for key,value in parameters.items() if key in build_keys}
    preserve = bool(params.get('preserve_profile', False))
    original_kind=analysis['resolved_kind']
    base=(build_body(analysis,width=width,height=height,**params)
          if original_kind in ROUND_KINDS | {'SQUARE','SPHERE','HOUSE','PRISM'} else None)
    try:
        fit=fit_body_depth(analysis,payload)
    except (ValueError, TimeoutError, np.linalg.LinAlgError) as exc:
        if not preserve:
            raise
        fit=dict(kind=original_kind, confidence=0., warnings=[str(exc)])
    fit.update(applied=False,pose_applied=False,detail_applied=False,
               classification_applied=False,projection_iou=None)
    if preserve:
        # The ordinary workflow keeps the input projection. Classification is
        # allowed to choose a section, never to straighten a twisting outline
        # or discard islands/holes. Model correction owns pose regularization.
        selected = analysis
        automatic = analysis.get('requested_kind', original_kind) == 'AUTO'
        simple = (analysis.get('scores', {}).get('discarded_fraction', 0.) <= .002 and
                  analysis.get('scores', {}).get('profile_fill', 1.) >= .98)
        if automatic and simple and fit['confidence'] >= .7:
            proposed = fit['kind']
            if proposed != original_kind and proposed in ROUND_KINDS | {'SQUARE', 'SPHERE'}:
                proposal = dict(analysis, resolved_kind=proposed, fallback=False, reason='')
                proposal['warnings'] = [w for w in analysis.get('warnings', []) if w != '自动：未识别，按鼓起']
                candidate = build_body(proposal, width=width, height=height, **params)
                score = _projection_iou(candidate['uv'], candidate['faces'], analysis['mask'])
                fit['classification_projection_iou'] = score
                if score >= .95:
                    selected, base = proposal, candidate
                    fit.update(classification_applied=True, projection_iou=score)
                else:
                    fit['warnings'].append('深度识别未通过轮廓校验，保留原形')
        if base is not None:
            base, detail = refine_profile_depth(base, payload, strength=float(parameters.get('depth_detail', .5)))
            fit.update(detail)
            fit['applied'] = fit['classification_applied'] or fit['detail_applied']
            fit['projection_space'] = 'reference_orthographic'
            fit['preserve_profile'] = True
            fit['silhouette_locked'] = True
        return base, fit, selected
    if fit['confidence']<.7:
        return base,fit,analysis
    automatic=analysis.get('requested_kind',original_kind)=='AUTO'
    classified_analysis=dict(analysis)
    if automatic:
        classified_analysis.update(resolved_kind=fit['kind'],fallback=False,reason='')
        classified_analysis['warnings']=[warning for warning in analysis.get('warnings',[])
                                         if warning!='自动：未识别，按鼓起']
    applied_analysis=dict(classified_analysis)
    chosen=applied_analysis['resolved_kind']
    if chosen not in ROUND_KINDS | {'SQUARE','SPHERE','HOUSE','PRISM'}:
        return base,fit,analysis
    fitted=dict(params)
    if chosen in {'SQUARE','HOUSE'}:
        fitted['rotation']=float(params.get('rotation',0.))-fit['yaw']
        fitted['depth_ratio']=float(params.get('depth_ratio',1.))*fit['depth_ratio']
        if chosen=='SQUARE' and fitted.get('segments',48) not in {4,6,8}:
            fitted['segments']=4
        if chosen=='HOUSE':
            if params.get('roof','AUTO')=='AUTO' and fit.get('roof'):
                fitted['roof']=fit['roof']
            fitted['roof_height']=float(np.clip(fit.get('roof_height',.25)+params.get('roof_height',.25)-.25,0,.95))
    elif chosen in ROUND_KINDS:
        applied_analysis['axis_angle']=fit['axis_angle']
        if fit.get('cylinder') is not None:
            t=np.asarray(analysis['profile_t']);r=np.asarray(analysis['profile_radius'])
            radius=float(np.median(r[np.abs(t)<np.ptp(t)*.35]))
            applied_analysis['profile_radius']=np.full_like(r,radius)
    candidate=build_body(applied_analysis,width=width,height=height,**fitted)
    if chosen in ROUND_KINDS and abs(fit['axis_tilt'])>1e-5:
        points=candidate['vertices'].copy()
        center=(np.max(points,axis=0)+np.min(points,axis=0))*.5
        p=points-center
        c,s=math.cos(fit['axis_tilt']),math.sin(fit['axis_tilt'])
        p[:,1],p[:,2]=c*p[:,1]-s*p[:,2],s*p[:,1]+c*p[:,2]
        # Depth tilt is observable; retain the traced silhouette's height.
        ratio=np.ptp(points[:,1])/max(np.ptp(p[:,1]),1e-12)
        p[:,1]*=ratio
        candidate['vertices']=p+center
        candidate['uv']=np.column_stack((candidate['vertices'][:,0]/width+.5,candidate['vertices'][:,1]/height+.5))
    if payload.get('intrinsics') is not None:
        transform,projected=_camera_embedding(candidate,analysis,payload,fit)
        fit['camera_transform']=transform.tolist()
        fit['projection_space']='camera_intrinsics'
    else:
        projected=np.column_stack((candidate['vertices'][:,0]/width+.5,candidate['vertices'][:,1]/height+.5))
        fit['projection_space']='reference_orthographic'
    score=_projection_iou(projected,candidate['faces'],analysis['mask'])
    fit['pose_projection_iou']=score
    if score<.95:
        fit['pose_rejection_reason']='深度姿态与轮廓不符'
        if fit.get('camera_transform') is not None:
            fit['candidate_camera_transform']=fit.pop('camera_transform')
            fit['projection_space']='candidate_rejected'
        if automatic and chosen!=original_kind:
            # Reliable surface classification does not imply a reliable pose.
            # Retry only that type with the original traced profile and user
            # offsets, independently guarding its unposed projection too.
            unposed_params=dict(params)
            if chosen=='SQUARE' and unposed_params.get('segments',48) not in {4,6,8}:
                unposed_params['segments']=4
            unposed=build_body(classified_analysis,width=width,height=height,**unposed_params)
            unposed_score=_projection_iou(unposed['uv'],unposed['faces'],analysis['mask'])
            fit['classification_projection_iou']=unposed_score
            if unposed_score>=.95:
                fit.update(applied=True,classification_applied=True,projection_iou=unposed_score,
                           projection_space='reference_orthographic',applied_parameters=unposed_params)
                fit['warnings'].append('深度姿态与轮廓不符，已按识别形状保留轮廓')
                return unposed,fit,classified_analysis
        fit['warnings'].append('深度体块与轮廓不符，保留原形')
        return base,fit,analysis
    if payload.get('intrinsics') is not None:
        candidate['uv']=np.clip(projected,0,1)
    candidate,detail_fit=refine_body(candidate,applied_analysis,payload,width=width,height=height,
                    strength=float(parameters.get('depth_detail',.5)),fit=fit)
    fit.update(detail_fit)
    fit['detail_applied']=fit['applied']
    fit['pose_applied']=True
    fit['classification_applied']=automatic
    fit['applied']=True
    fit['applied_parameters']=fitted
    if fit.get('projection_iou') is None:
        fit['projection_iou']=score
    return candidate,fit,applied_analysis


def fit_ground(points,valid=None):
    """RANSAC ground plane: favor lower image samples and camera-up normals."""
    start=time.perf_counter()
    p=np.asarray(points,dtype=float)
    if p.ndim not in (2,3) or p.shape[-1]!=3:
        raise ValueError('地面点必须为三维坐标')
    mask=np.isfinite(p).all(axis=-1)
    if valid is not None:
        supplied=np.asarray(valid,bool)
        if supplied.shape!=mask.shape:raise ValueError('地面有效域尺寸不匹配')
        mask &= supplied
    if p.ndim==3:
        # Bottom-left row order: lower rows receive larger consensus weight.
        weight=np.broadcast_to(np.linspace(2.,.5,p.shape[0])[:,None],mask.shape)[mask]
    else:
        weight=np.ones(np.count_nonzero(mask))
    p=p[mask]
    if len(p)<32:raise ValueError('有效地面点不足')
    stride=max(1,int(math.ceil(len(p)/MAX_SAMPLES)))
    p,weight=p[::stride],weight[::stride]
    extent=float(np.linalg.norm(np.quantile(p,.95,axis=0)-np.quantile(p,.05,axis=0)))
    threshold=max(extent*.012,1e-6)
    rng=np.random.default_rng(1705)
    triplets=p[rng.integers(0,len(p),(80,3))]
    normals=np.cross(triplets[:,1]-triplets[:,0],triplets[:,2]-triplets[:,0])
    lengths=np.linalg.norm(normals,axis=1)
    normals/=np.maximum(lengths[:,None],1e-12)
    normals=np.where((normals[:,1]<0)[:,None],-normals,normals)
    eligible=(lengths>1e-10)&(normals[:,1]>.35)
    if not np.any(eligible):raise ValueError('未找到可靠地面')
    normals=normals[eligible]
    offsets=np.sum(normals*triplets[eligible,0],axis=1)
    distance=np.abs(np.einsum('ij,kj->ik',p,normals)-offsets)
    inliers=distance<threshold
    scores=np.sum(inliers*weight[:,None],axis=0)*normals[:,1]
    chosen=int(np.argmax(scores));selected=inliers[:,chosen]
    ratio=float(np.mean(selected))
    if ratio<.45:raise ValueError('未找到可靠地面')
    center=np.mean(p[selected],axis=0)
    _,_,vectors=np.linalg.svd(p[selected]-center,full_matrices=False)
    normal=vectors[-1]
    if normal[1]<0:normal=-normal
    if normal[1]<.35:raise ValueError('主平面不是地面')
    return {'normal':normal,'center':center,'inlier_ratio':ratio,'sample_count':len(p),
            'confidence':ratio*float(normal[1]),'elapsed_seconds':time.perf_counter()-start}
