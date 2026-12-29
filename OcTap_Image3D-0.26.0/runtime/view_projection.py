"""Bounded CPU projection math; cameras change sampling, never mesh geometry."""
import math

import numpy as np

VIEWS = {'front': 0., 'left': -90., 'back': 180., 'right': 90.}


def basis(view, yaw=0., pitch=0.):
    angle, tilt = np.radians((VIEWS[view] + yaw, pitch))
    forward = np.array((math.sin(angle)*math.cos(tilt), math.sin(tilt), math.cos(angle)*math.cos(tilt)))
    right = np.array((math.cos(angle), 0., -math.sin(angle)))
    return np.stack((right, np.cross(forward, right), forward))


def project(points, camera):
    local = points @ np.asarray(camera['basis']).T
    return local[..., :2]*camera['scale']+np.asarray(camera['offset']), -local[..., 2]


def raster_batches(uv, faces, shape, *, limit=131072):
    """Yield pixel centers, global triangle ids and barycentrics within a budget."""
    height, width = shape
    for start in range(0, len(uv) if faces is None else len(faces), 2048):
        tri = uv[faces[start:start+2048]] if faces is not None else uv[start:start+2048]
        p = np.asarray(tri, np.float64)*(width,height)-.5
        low = np.maximum(np.ceil(p.min(1)).astype(np.int64), (0,0))
        high = np.minimum(np.floor(p.max(1)).astype(np.int64), (width-1,height-1))
        e, f = p[:,1]-p[:,0], p[:,2]-p[:,0]
        det = e[:,0]*f[:,1]-e[:,1]*f[:,0]
        valid = np.all(high >= low, axis=1) & (np.abs(det) > 1e-16)
        size = np.maximum(high-low+1, 0)
        counts = np.where(valid, size.prod(1), 0)
        ends = np.cumsum(counts)
        for offset in range(0, int(ends[-1]), limit):
            linear = np.arange(offset, min(offset+limit, ends[-1]))
            ids = np.searchsorted(ends, linear, side='right')
            pixel = linear-(ends-counts)[ids]
            xy = low[ids]+np.stack((pixel % size[ids,0], pixel // size[ids,0]), -1)
            q = xy-p[ids,0]
            u = (q[:,0]*f[ids,1]-q[:,1]*f[ids,0])/det[ids]
            v = (e[ids,0]*q[:,1]-e[ids,1]*q[:,0])/det[ids]
            inside = (u >= -1e-7) & (v >= -1e-7) & (u+v <= 1+1e-7)
            yield (xy[inside,1]*width+xy[inside,0], ids[inside]+start,
                   np.stack((1-u-v,u,v), -1)[inside])


def depth_buffer(vertices, faces, camera, shape):
    uv, z = project(vertices, camera)
    raster = np.full(np.prod(shape), np.inf, np.float32)
    for pixels, ids, weights in raster_batches(uv, faces, shape):
        depths = np.einsum('ij,ij->i', weights, z[faces[ids]])
        np.minimum.at(raster, pixels, depths)
    return raster.reshape(shape)


def sample(image, uv):
    height, width = image.shape[:2]
    xy = np.clip(uv*(width,height)-.5, (0,0), (width-1,height-1))
    lo = np.floor(xy).astype(np.int64); hi = np.minimum(lo+1, (width-1,height-1))
    weight = xy-lo
    a = image[lo[:,1],lo[:,0]]*(1-weight[:,0,None])+image[lo[:,1],hi[:,0]]*weight[:,0,None]
    b = image[hi[:,1],lo[:,0]]*(1-weight[:,0,None])+image[hi[:,1],hi[:,0]]*weight[:,0,None]
    return a*(1-weight[:,1,None])+b*weight[:,1,None]


def _mask_sample(alpha, shape):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    uv = np.column_stack(((xx.ravel()+.5)/shape[1],(yy.ravel()+.5)/shape[0]))
    return sample(alpha[...,None], uv).reshape(shape) > .5


def _gradient(value):
    result=np.zeros(value.shape[:2],np.float32)
    result[1:-1,1:-1]=(np.linalg.norm(value[2:,1:-1]-value[:-2,1:-1],axis=-1)
        +np.linalg.norm(value[1:-1,2:]-value[1:-1,:-2],axis=-1))
    return result


def _surface_edges(vertices,faces,camera,shape):
    uv,z=project(vertices,camera)
    depth=depth_buffer(vertices,faces,camera,shape).ravel()
    triangles=vertices[faces]
    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-10)
    raster=np.zeros((len(depth),3),np.float32)
    for pixels,ids,weights in raster_batches(uv,faces,shape):
        distances=np.einsum('ij,ij->i',weights,z[faces[ids]])
        visible=distances<=depth[pixels]+1e-6
        raster[pixels[visible]]=normal[ids[visible]]
    return _gradient(raster.reshape(*shape,3)),np.isfinite(depth.reshape(shape))


def _upper_symmetry(mask):
    """Conservative frontal silhouette cue; alpha arrays use bottom-up image coordinates."""
    rows=np.flatnonzero(mask.any(axis=1))
    if len(rows)<16:return 0.
    upper=mask[rows.min()+(rows.max()-rows.min())//2:rows.max()+1]
    centers=[np.flatnonzero(row).mean() for row in upper if row.any()]
    if len(centers)<8:return 0.
    center=int(round(float(np.median(centers))))
    x=np.arange(mask.shape[1]);mirror=2*center-x
    valid=(mirror>=0)&(mirror<mask.shape[1]);reflected=np.zeros_like(upper)
    reflected[:,valid]=upper[:,mirror[valid]]
    return float(np.count_nonzero(upper&reflected)/max(1,np.count_nonzero(upper|reflected)))


def fit_camera(vertices, faces, alpha, view, *, rgba=None):
    """Fit bounded camera angles and image-plane similarity on a small proxy."""
    height, width = alpha.shape
    shape = (max(32,round(128*height/max(height,width))), max(32,round(128*width/max(height,width))))
    mask = _mask_sample(alpha, shape)
    yy, xx = np.nonzero(mask)
    if not len(xx): raise ValueError('贴图视图没有前景')
    # Use height-normalized image coordinates to preserve the image aspect.
    aspect = width/height
    lower = np.array((xx.min()/shape[1]*aspect, yy.min()/shape[0]))
    upper = np.array(((xx.max()+1)/shape[1]*aspect, (yy.max()+1)/shape[0]))
    desired = upper-lower; center = (upper+lower)*.5
    def evaluate(view_basis, scale=None, offset=None):
        points = vertices @ view_basis.T
        lo, hi = points[:,:2].min(0), points[:,:2].max(0)
        extent = np.maximum(hi-lo, 1e-8)
        uniform = float(np.dot(desired,extent)/np.dot(extent,extent)) if scale is None else scale
        shift = center-(lo+hi)*.5*uniform if offset is None else np.asarray(offset)
        camera = dict(basis=view_basis.tolist(), scale=[uniform/aspect,uniform], offset=(shift/(aspect,1)).tolist())
        rendered = np.isfinite(depth_buffer(vertices, faces, camera, shape))
        union = np.count_nonzero(rendered | mask)
        score = np.count_nonzero(rendered & mask)/max(union,1)
        return score, camera, uniform, shift
    nominal = evaluate(basis(view))
    best = nominal; angles = (0.,0.)
    for yaw in (-12.,0.,12.):
        for pitch in (-12.,0.,12.):
            if yaw == pitch == 0: continue
            candidate = evaluate(basis(view,yaw,pitch))
            # Tiny gains do not justify changing a nominal view direction.
            if candidate[0] > best[0]+.005: best, angles = candidate, (yaw,pitch)
    for step in (.04,.015):
        initial = best
        for ds, dx, dy in ((-step,0,0),(step,0,0),(0,-step,0),(0,step,0),(0,0,-step),(0,0,step)):
            candidate = evaluate(np.asarray(initial[1]['basis']), initial[2]*(1+ds), initial[3]+(dx,dy))
            if candidate[0] > best[0]: best = candidate
    evidence=dict(applied=False)
    if rgba is not None:
        # Silhouettes can be almost identical at opposite tilts while eyes,
        # rims and relief details project onto different places. Use interior
        # surface edges only when they agree strongly with photographed edges.
        yy,xx=np.mgrid[:shape[0],:shape[1]]
        uv=np.column_stack(((xx.ravel()+.5)/shape[1],(yy.ravel()+.5)/shape[0]))
        color=sample(rgba,uv).reshape(*shape,4)
        edges=_gradient(color[:,:,:3]);interior=mask.copy()
        for _ in range(3):
            padded=np.pad(interior,1)
            interior=(interior&padded[2:,1:-1]&padded[:-2,1:-1]&padded[1:-1,2:]&padded[1:-1,:-2])
        def agreement(candidate):
            normal_edges,visible=_surface_edges(vertices,faces,candidate[1],shape)
            use=interior&visible;a,b=edges[use],normal_edges[use]
            if np.count_nonzero(a>.04)<32 or np.count_nonzero(b>.04)<32:return 0.
            return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-8))
        baseline=agreement(best);winner=best;winner_angles=angles;score=baseline
        merit=baseline*.6+best[0]*.4
        if baseline>.15:
            side=view in {'left','right'}
            yaws=(-45.,-30.,-12.,0.,12.,30.,45.,135.,150.,180.,210.,225.) if side else (-12.,0.,12.)
            for yaw in yaws:
                for pitch in (-24.,-12.,0.,12.,24.):
                    candidate=evaluate(basis(view,yaw,pitch))
                    if candidate[0]<best[0]-.04:continue
                    content=agreement(candidate)
                    value=content*.6+candidate[0]*.4
                    if value>merit+.005:winner,winner_angles,score,merit=candidate,(yaw,pitch),content,value
            improved=score>baseline+.05 or (winner[0]>best[0]+.06 and score>=baseline-.02)
            if score>=.4 and improved:
                for step in (.02,.008):
                    initial=winner
                    for ds,dx,dy in ((-step,0,0),(step,0,0),(0,-step,0),(0,step,0),(0,0,-step),(0,0,step)):
                        candidate=evaluate(np.asarray(initial[1]['basis']),initial[2]*(1+ds),initial[3]+(dx,dy))
                        if candidate[0]<best[0]-.04:continue
                        content=agreement(candidate);value=content*.6+candidate[0]*.4
                        if value>merit+.002:winner,score,merit=candidate,content,value
                best,angles=winner,winner_angles;evidence['applied']=True
        evidence.update(baseline_agreement=baseline,selected_agreement=score if evidence['applied'] else baseline,
                        side_orientation_corrected=bool(evidence['applied'] and abs(angles[0])>90),
                        method='interior normal-edge / photo-edge correlation; silhouette loss bounded to 0.04')
    # A strong frontal silhouette is already evidence for the shape model's
    # nominal input camera. A tiny IoU gain can otherwise tilt the texture and
    # move a pocket/eye off its geometric relief. Keep the nominal camera when
    # a small tilt has only weak evidence; genuinely oblique inputs still fit.
    symmetry=_upper_symmetry(mask) if view=='front' else 0.
    nominal_refined=nominal
    if view=='front' and symmetry>=.94:
        # Refit size/offset while holding yaw and pitch at zero. The raw nominal
        # bounding-box fit is not equivalent to a fixed-orientation fit.
        for step in (.04,.015):
            initial=nominal_refined
            for ds,dx,dy in ((-step,0,0),(step,0,0),(0,-step,0),(0,step,0),(0,0,-step),(0,0,step)):
                candidate=evaluate(np.asarray(initial[1]['basis']),initial[2]*(1+ds),initial[3]+(dx,dy))
                if candidate[0]>nominal_refined[0]:nominal_refined=candidate
    nominal_agreement=agreement(nominal_refined) if rgba is not None and view=='front' else 0.
    # A lateral appendage can drive silhouette fit to rotate an otherwise
    # symmetric front photo. Protect nominal only when normal-edge evidence
    # is not worse, and the required silhouette concession stays bounded.
    symmetric_front=(symmetry>=.94 and nominal_agreement>=.4
                     and nominal_agreement>=evidence.get('selected_agreement',0.)-.035
                     and best[0]-nominal_refined[0]<.08)
    legacy_nominal_prior=(nominal[0]>=.80 and best[0]-nominal[0]<.025)
    nominal_prior = (view=='front' and not evidence['applied']
                     and 0<max(abs(angles[0]),abs(angles[1]))<=12.
                     and (legacy_nominal_prior or symmetric_front))
    if nominal_prior:
        best,angles=(nominal if legacy_nominal_prior else nominal_refined),(0.,0.)
        evidence.update(applied=False, selected_agreement=agreement(best) if rgba is not None else 0.)
    camera = best[1]
    camera.update(view=view, kind='bounded-orthographic-camera', yaw_degrees=angles[0], pitch_degrees=angles[1],
                  silhouette_iou=best[0], nominal_iou=nominal[0], used=bool(best[0] >= .35),
                  mesh_transform='unchanged', fit_resolution=list(shape), interior_alignment=evidence,
                  nominal_front_prior=nominal_prior,front_upper_symmetry=symmetry,nominal_edge_agreement=nominal_agreement,
                  nominal_optimized_iou=nominal_refined[0])
    return camera


def blend_views(colors,weights):
    """Do not average conflicting features into two eyes or two object edges."""
    colors=np.asarray(colors);weights=np.asarray(weights)
    total=weights.sum(0);winner=weights.argmax(0);index=np.arange(len(total))
    reference=colors[winner,index]
    difference=np.max(np.abs(colors-reference[None]),axis=2)
    # Similar colors retain a soft seam; disagreeing views use the most
    # front-facing visible observation. Never borrow an occluded sample.
    agreement=np.clip((.12-difference)/.08,0.,1.)
    accepted=weights*agreement
    result=(colors*accepted[:,:,None]).sum(0)/np.maximum(accepted.sum(0)[:,None],1e-8)
    return result,total


def linear_rgb(rgb):
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def low_frequency(rgba):
    """Alpha-normalized broad color, avoiding background bleed at silhouettes."""
    radius=max(2,min(24,round(max(rgba.shape[:2])/48)))
    alpha=rgba[:,:,3:4]
    value=np.concatenate((linear_rgb(rgba[:,:,:3])*alpha,alpha),axis=2).astype(np.float64)
    for _ in range(2):
        for axis in (0,1):
            pads=[(0,0)]*3;pads[axis]=(radius,radius)
            padded=np.pad(value,pads,mode='edge')
            summed=np.cumsum(padded,axis=axis)
            shape=list(summed.shape);shape[axis]=1
            summed=np.concatenate((np.zeros(shape),summed),axis=axis)
            hi=[slice(None)]*3;lo=hi.copy();hi[axis]=slice(2*radius+1,None);lo[axis]=slice(None,-2*radius-1)
            value=(summed[tuple(hi)]-summed[tuple(lo)])/(2*radius+1)
    return (value[:,:,:3]/np.maximum(value[:,:,3:4],1e-8)).astype(np.float32)


def sample_low(points,camera,image,weight):
    result=np.zeros((len(points),3),np.float32);valid=weight>0
    if valid.any():result[valid]=sample(image,project(points[valid],camera)[0])
    return result


def blend_multiband(colors,weights,lows,*,continuous=False):
    """Smooth broad lighting; take fine features from one visible source."""
    colors=np.asarray(colors);weights=np.asarray(weights);lows=np.asarray(lows)
    total=weights.sum(0);winner=weights.argmax(0);index=np.arange(len(total))
    broad=(lows*weights[:,:,None]).sum(0)/np.maximum(total[:,None],1e-8)
    if continuous:
        # A hard winner switches an entire fine residual at the view border.
        # Concentrate the weights to retain detail, but keep that switch smooth.
        fine_weights=(weights/np.maximum(weights.max(0),1e-8))**8
        detail=((colors-lows)*fine_weights[:,:,None]).sum(0)/np.maximum(fine_weights.sum(0)[:,None],1e-8)
    else:
        detail=colors[winner,index]-lows[winner,index]
    return np.clip(broad+detail,0.,1.),total


def srgb(rgb):
    return np.where(rgb <= .0031308, rgb*12.92, 1.055*np.maximum(rgb,0)**(1/2.4)-.055)


def project_samples(points, normals, rgba, camera, depths, tolerance,*,feather_depth=False,primary=False,two_sided=False):
    uv, distance = project(points, camera)
    height, width = depths.shape
    xy = np.clip((uv*(width,height)).astype(np.int64), (0,0), (width-1,height-1))
    front = depths[xy[:,1],xy[:,0]]
    facing = normals @ np.asarray(camera['basis'])[2]
    if two_sided:facing = np.abs(facing)
    facing = np.clip(facing, 0.,1.)
    visible = np.all((uv >= 0) & (uv <= 1),axis=1) & np.isfinite(front)
    visible &= (distance <= front+tolerance) & (facing > .08)
    # Most samples face away from any one camera. Do not bilinearly sample
    # and gamma-decode those rejected points (six times per Paint texel).
    selected = np.flatnonzero(visible)
    result = np.zeros((len(points),3),np.float32)
    weight = np.zeros(len(points),np.float32)
    if len(selected):
        color = sample(rgba, uv[selected])
        accepted = color[:,3] > .8
        selected, color = selected[accepted], color[accepted]
        result[selected] = linear_rgb(np.clip(color[:,:3],0.,1.))
        weight[selected] = facing[selected]**3 * color[:,3]**2
        if feather_depth:
            weight[selected] *= np.clip((front[selected]+tolerance-distance[selected])/max(tolerance,1e-8),0.,1.)
        if primary:
            # Preserve the main photograph across oblique, still-visible relief.
            # Cubic facing weights let a misregistered side eye displace it.
            weight[selected] = np.cbrt(weight[selected])
    return result, weight


def fill_unseen(rgb, seen, occupied, fallback):
    """Multiscale UV diffusion; filled texels remain explicitly unobserved."""
    # Coarse normalized color supports entirely unobserved islands without
    # inventing details. Fine levels replace only unknown pixels.
    levels = [(rgb.copy(),seen.copy())]
    while min(levels[-1][1].shape) > 1:
        color, valid = levels[-1]
        h,w = valid.shape
        pad = ((0,h%2),(0,w%2))
        v = np.pad(valid.astype(np.float32),pad)
        c = np.pad(color*valid[...,None],(*pad,(0,0)))
        count = v[::2,::2]+v[1::2,::2]+v[::2,1::2]+v[1::2,1::2]
        value = c[::2,::2]+c[1::2,::2]+c[::2,1::2]+c[1::2,1::2]
        levels.append((value/np.maximum(count[...,None],1),count>0))
    coarse, valid = levels[-1]; coarse[~valid] = fallback
    for fine, valid in reversed(levels[:-1]):
        up = np.repeat(np.repeat(coarse,2,axis=0),2,axis=1)[:len(fine),:fine.shape[1]]
        # A short box filter suppresses coarse-grid boundaries in inferred color.
        padded = np.pad(up,((1,1),(1,1),(0,0)),mode='edge')
        smooth = sum(padded[y:y+len(fine),x:x+fine.shape[1]] for y,x in ((0,1),(1,0),(1,1),(1,2),(2,1)))/5
        fine[~valid] = smooth[~valid]; coarse = fine
    coarse[~occupied] = 0.
    return coarse


def chart_regions(mask):
    """Connected raster charts, with run storage bounded independently of faces."""
    changes=np.diff(np.pad(mask.astype(np.int8),((0,0),(1,1))),axis=1)
    rows,starts=np.nonzero(changes==1);_,ends=np.nonzero(changes==-1)
    if len(rows)>524288:raise ValueError('UV 碎片过多，请重新展开工作 UV')
    parent=np.arange(len(rows))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    offsets=np.searchsorted(rows,np.arange(mask.shape[0]+1))
    for y in range(1,len(mask)):
        a,b=int(offsets[y]),int(offsets[y-1])
        while a<offsets[y+1] and b<offsets[y]:
            if starts[a]<=ends[b] and starts[b]<=ends[a]:
                ra,rb=find(a),find(b)
                if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
            if ends[a]<ends[b]:a+=1
            else:b+=1
    labels=np.full(mask.shape,-1,np.int32);boxes={}
    for i,y in enumerate(rows):
        root=int(find(i));left,right=int(starts[i]),int(ends[i])
        labels[y,left:right]=root
        if root not in boxes:boxes[root]=[left,int(y),right,int(y)+1]
        else:
            box=boxes[root];box[0]=min(box[0],left);box[2]=max(box[2],right);box[3]=int(y)+1
    return labels,boxes


def propagate_surface(vertices,faces,colors,known, *, report=None):
    """Dirichlet color extension on mesh edges; observed vertices stay fixed.

    Geodesic nearest seeds initialize the solve and identify reachable parts.
    A harmonic solve removes their Voronoi color bands without blurring any
    photograph, crossing disconnected surfaces, or claiming new observations.
    """
    import heapq
    count=len(vertices)
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]],
                          faces[:,[1,0]],faces[:,[2,1]],faces[:,[0,2]]])
    order=np.argsort(edges[:,0],kind='stable');edges=edges[order]
    starts=np.searchsorted(edges[:,0],np.arange(count+1))
    lengths=np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1)
    distance=np.full(count,np.inf);distance[known]=0
    owner=np.full(count,-1,np.int32);owner[known]=np.flatnonzero(known)
    boundary=np.flatnonzero(known[edges[:,0]]&~known[edges[:,1]])
    heap=[]
    for index in boundary:
        a,b=edges[index];length=float(lengths[index])
        if length<distance[b]:
            distance[b]=length;owner[b]=a;heapq.heappush(heap,(length,int(b)))
    while heap:
        length,a=heapq.heappop(heap)
        if length!=distance[a]:continue
        for index in range(starts[a],starts[a+1]):
            b=edges[index,1];candidate=length+float(lengths[index])
            if candidate<distance[b]:
                distance[b]=candidate;owner[b]=owner[a];heapq.heappush(heap,(candidate,int(b)))
    result=colors.copy();reachable=owner>=0
    result[reachable]=colors[owner[reachable]]
    unknown=reachable&~known
    iterations=0;relative=0.
    if unknown.any():
        # Unique undirected edges avoid topology-dependent weighting from
        # triangles sharing an edge. Positive weights obey the maximum principle.
        pairs=np.unique(np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
        pairs=pairs[(pairs[:,0]!=pairs[:,1])&reachable[pairs].all(axis=1)]
        size=np.linalg.norm(vertices[pairs[:,0]]-vertices[pairs[:,1]],axis=1)
        positive=size[size>1e-12]
        floor=max(float(np.median(positive))*.1 if len(positive) else 1.,1e-12)
        conductance=1/np.maximum(size,floor)
        a,b=np.concatenate((pairs,pairs[:,::-1])).T
        conductance=np.tile(conductance,2)
        keep=unknown[a];a,b,w=a[keep],b[keep],conductance[keep]
        indices=np.flatnonzero(unknown);mapping=np.full(count,-1,np.int32)
        mapping[indices]=np.arange(len(indices));rows=mapping[a]
        degree=np.bincount(rows,weights=w,minlength=len(indices))
        movable=unknown[b];r,c,weight=rows[movable],mapping[b[movable]],w[movable]
        rhs=np.zeros((len(indices),3),np.float64)
        for channel in range(3):
            rhs[:,channel]=np.bincount(rows[~movable],weights=w[~movable]*colors[b[~movable],channel],minlength=len(indices))
        def multiply(value):
            product=degree[:,None]*value
            for channel in range(3):
                product[:,channel]-=np.bincount(r,weights=weight*value[c,channel],minlength=len(indices))
            return product
        value=result[indices].astype(np.float64)
        residual=rhs-multiply(value)
        preconditioned=residual/np.maximum(degree[:,None],1e-12)
        direction=preconditioned.copy();dot=(residual*preconditioned).sum(0)
        initial=np.maximum(np.linalg.norm(residual,axis=0),1e-12)
        for iterations in range(1,401):
            active=np.linalg.norm(residual,axis=0)>initial*1e-5
            if not active.any():break
            product=multiply(direction);denominator=(direction*product).sum(0)
            step=np.divide(dot,denominator,out=np.zeros(3),where=active&(denominator>1e-30))
            value+=direction*step;residual-=product*step
            preconditioned=residual/np.maximum(degree[:,None],1e-12)
            updated=(residual*preconditioned).sum(0)
            beta=np.divide(updated,dot,out=np.zeros(3),where=active&(dot>1e-30))
            direction=preconditioned+direction*beta;dot=updated
        relative=float(np.max(np.linalg.norm(residual,axis=0)/initial))
        result[indices]=np.clip(value,0.,1.)
    if report is not None:
        report.update(method='mesh harmonic Dirichlet extension',iterations=iterations,
                      relative_residual=relative,observed_vertices=int(known.sum()),
                      inferred_vertices=int(unknown.sum()),unreachable_vertices=int((~reachable).sum()),
                      max_geodesic_distance=float(distance[reachable].max()) if reachable.any() else 0.,
                      observed_vertices_unchanged=bool(np.array_equal(result[known],colors[known])))
    return result,reachable
