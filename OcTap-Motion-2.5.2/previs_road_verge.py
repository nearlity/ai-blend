"""Measure a dark roadway meeting a textured, raised green verge in a high view."""
import numpy as np


def _paint(image,depth,valid,edge,slope):
    # Actor rectangles often cover quite a bit of road. Require the paint
    # candidate itself to be at the depth of independently visible pavement.
    h,w=valid.shape
    lum=image.mean(axis=2)
    xx=np.arange(w)
    rows=[]
    for y in range(int(.06*h),int(.97*h),max(2,h//45)):
        at=(edge+slope*(y/h-.5))*w
        p=(xx<at-.05*w)&(xx>at-.56*w)&valid[y]
        if p.sum()<.055*w:
            continue
        road=np.median(depth[y,p])
        level=np.median(lum[y,p])
        stripe=((xx>at-.38*w)&(xx<at-.085*w)&(abs(depth[y]-road)<.062*road)
                &(image[y].min(axis=1)>level*.96)&(lum[y]>level*1.28))
        x=np.flatnonzero(stripe)
        if not len(x):
            continue
        groups=np.split(x,np.where(np.diff(x)>1)[0]+1)
        for group in groups:
            lo,hi=group[0],group[-1]+1
            n=hi-lo
            if not (.012*w<n<.063*w and lo>=n and hi+n<w):
                continue
            l=np.median(lum[y,lo-n:lo])
            r=np.median(lum[y,hi:hi+n])
            if (max(l,r)*1.27<np.median(lum[y,lo:hi])
                    and np.std(lum[y,lo:hi])<.2*level):
                rows.append([y/h,(lo+hi)*.5/w,n/w,*np.median(image[y,lo:hi],axis=0)[::-1]])
    if len(rows)<5:
        return
    y,x,n=np.asarray(rows)[:,:3].T
    gap=edge+slope*(y-.5)-x
    keep=np.abs(gap-np.median(gap))<.035
    if (keep.sum()<5 or np.ptp(y[keep])<.13 or np.std(n[keep])>.011):
        return
    return np.median(np.array(rows)[keep],axis=0).tolist()


def _line(points):
    if len(points)<5:
        return
    y,x=np.asarray(points).T
    dy=y[:,None]-y
    i,j=np.where(dy>.22)
    if len(i)<3:
        return
    slope=np.median((x[i]-x[j])/dy[i,j])
    at_half=np.median(x-slope*(y-.5))
    mask=np.abs(x-at_half-(y-.5)*slope)<.032
    if (mask.sum()<5 or np.ptp(y[mask])<.51 or abs(slope)>.36
            or not .25<at_half<.8):
        return
    return float(at_half),float(slope)


def _sample(image,depth,known):
    import cv2
    h,w=known.shape
    b,g,r=image.astype('f4').transpose(2,0,1)
    lum=(b+g+r)/3.
    detail=np.abs(lum-cv2.blur(lum,(7,7)))
    valid=known & np.isfinite(depth) & (depth>.05)
    # Cool continuous pavement flanked by a change in chroma, a depth
    # step and irregular fine detail. No single colour is sufficient.
    blue=(b-g>6)&(b-r>8)&(b<100)&(r>7)
    leaf=(2*g-b-r>3)&(g>r)&(g>10)
    def frac(arr):
        return cv2.blur(arr.astype('f4'),(max(3,w//28),max(3,h//15)))
    dull=frac((g>=b-1)&(g>=r)&(g>9)&valid)
    green=frac(leaf&valid)
    edge=[]
    for y in np.linspace(.08,.92,12):
        j=int(y*h)
        candidates=np.flatnonzero((dull[j]>.68)&(np.arange(w)>.23*w))
        for i in candidates:
            if (i<.80*w and green[j,i:i+int(.26*w)].max()>.52):
                edge.append([y,i/w])
                break
    line=_line(edge)
    if line is None:
        return
    u,slope=line
    dy,dx=np.mgrid[:h,:w]
    gap=dx/w-u-(dy/h-.5)*slope
    left=(gap<-.02)&(gap>-.64)&valid&blue
    right=(gap>.01)&(gap<.26)&valid&leaf
    if left.mean()<.035 or right.mean()<.041:
        return
    # Require raised relief relative to independent road observations
    # on the same scanlines. A sloping floor is not a vertical step.
    ratios=[]
    for ys in np.array_split(np.arange(h),9):
        a,bg=left[ys],right[ys]
        if min(a.mean(),bg.mean())<.025:
            continue
        paved=depth[ys][a]
        if np.ptp(np.percentile(paved,[15,85]))>.145*np.median(paved):
            continue
        # A flat inclined surface follows an affine inverse-depth field.
        # Reject colour changes explained by that same plane.
        xs=dx[ys][a].astype(float)/w
        l,r0=np.percentile(xs,[25,75])
        if r0-l<.032:
            continue
        left_q,right_q=xs<=l,xs>=r0
        x1,x2=np.median(xs[left_q]),np.median(xs[right_q])
        z1,z2=np.median(1./paved[left_q]),np.median(1./paved[right_q])
        plane=z1+(dx[ys][bg]/w-x1)*(z2-z1)/(x2-x1)
        relief=depth[ys][bg]*plane
        if not .40<np.median(relief)<.94:
            continue
        ratios.append(np.median(depth[ys][bg])/np.median(paved))
    if len(ratios)<4 or not .52<np.median(ratios)<.922:
        return
    if (np.mean(detail[right]>3.5)<.17 or
            np.percentile(detail[right],75)<max(2.6,np.percentile(detail[left],75)*1.35)):
        return
    # Infer the narrow dark margin between the two surfaces independently.
    near=right & (green>.38)
    if near.mean()<.024:
        return
    border=float(np.percentile(gap[near],10))
    outer=float(np.percentile(gap[near],90))
    shoulder=(gap>.005)&(gap<border)&valid
    if (shoulder.mean()<.02 or outer-border<.062
            or np.median(lum[shoulder])>.84*np.median(lum[left])):
        return
    def rgb(mask):
        return np.median(image[mask],axis=0)[::-1].tolist()
    behind=(gap>outer+.045)&(gap<outer+.22)&valid
    backdrop=rgb(behind) if behind.mean()>.022 and np.median(lum[behind])<.8*np.median(lum[left]) else None
    spans=[]
    for ys in np.array_split(np.arange(h),10):
        support=near[ys]
        if support.mean()>.04:
            lo,hi=np.percentile(gap[ys][support],[15,85])
            spans.append([float(ys.mean()/h),float(lo),float(hi)])
    return dict(spans=spans,backdrop=backdrop,paint=_paint(image,depth,left,u,slope),
                edge=u,slope=slope,border=border,outer=outer,depth_ratio=float(np.median(ratios)),
                pavement=rgb(left),margin=rgb(shoulder),leaves=rgb(near))


def observe(samples,shot,size):
    # An uncertain foreground never votes for an edge. Project the prop
    # envelope as well as the actor rectangles in the supplied validity mask.
    props=shot.get('held_props') or []
    if (len(props)!=1 or props[0].get('kind')!='umbrella' or len(samples)<6):
        return
    keys=np.asarray(props[0].get('keys',()),float)
    if (keys.ndim!=2 or keys.shape[1]<6 or len(keys)<5 or not np.isfinite(keys).all()
            or not np.all(np.diff(keys[:,0])>0)):
        return
    results=[]
    for t,image,depth,known in samples:
        h,w=known.shape
        if w<100 or h<60 or np.median(image)>66:
            continue
        f=int(shot['first']+1+t)
        allowed=known.copy()
        if keys[0,0]<=f<=keys[-1,0]:
            x,y,width=[np.interp(f,keys[:,0],keys[:,i]) for i in (3,4,5)]
            yy,xx=np.ogrid[:h,:w]
            allowed &= ((abs(xx*size[0]/w-x)>.55*width) | (abs(yy*size[1]/h-y)>.54*width))
        for side in (1,-1):
            row=_sample(image[:,::side],depth[:,::side],allowed[:,::side])
            if row:
                results.append(dict(row,frame=f,side=side))
    if (len(results)<max(6,.24*len(samples)) or len({r['side'] for r in results})!=1
            or len({r['frame'] for r in results})!=len(results)
            or np.ptp([r['frame'] for r in results])<.32*(shot['end']-shot['first'])):
        return
    return dict(samples=results,side=results[0]['side'])


def _fit(rows, views, size, side, level):
    """Recover a static roadside on the finished camera without moving the view."""
    points=[]
    span=[]
    relief=[]
    labels=[]
    for row in rows:
        cam,lens=views[row['frame']]
        if cam[2,2]<.28 or cam[2,3]-level<1.5:
            continue
        point=lambda x,y:_floor(cam,lens,level,size,x if side>0 else 1.-x,y)
        a=point(row['edge']-.34*row['slope'],.16)
        b=point(row['edge']+.34*row['slope'],.84)
        if a is None or b is None or np.linalg.norm(a-b)<.5:
            continue
        across=[point(row['edge']+d,.5) for d in (0.,row['border'],row['outer'])]
        if any(p is None for p in across):
            continue
        points.append([a,b])
        span.append(across)
        relief.append((1.-row['depth_ratio'])*(cam[2,3]-level))
        if row.get('paint'):
            y,x,w,*rgb=row['paint']
            ends=[point(x-w*.5,y),point(x+w*.5,y)]
            if all(p is not None for p in ends):
                labels.append(ends)
    if len(points)<6 or not np.isfinite(points).all() or not np.isfinite(span).all():
        return
    a,b=np.asarray(points).transpose(1,0,2)
    dirs=(a-b)/np.linalg.norm(a-b,axis=1)[:,None]
    direction=np.median(dirs,axis=0)
    direction/=max(np.linalg.norm(direction),.01)
    if np.percentile(dirs@direction,10)<.988:
        return
    n=side*direction[[1,0]]*[1.,-1.]
    base=np.asarray(points)@n
    edge=np.median(base)
    if np.percentile(np.abs(base-edge),85)>.25:
        return
    x,y,z=(np.asarray(span)@n).T
    width=np.median(z-y)
    border=np.median(y-x)
    height=np.median(relief)
    if not (.23<width<1.65 and .07<border<.53 and .24<height<1.65):
        return
    paint=None
    if len(labels)>=5 and np.isfinite(labels).all():
        u,v=(np.asarray(labels)@n).T
        centers=(u+v)*.5
        pos=np.median(centers)
        stripe=np.median(v-u)
        if (.045<stripe<.21 and max(.38,border+.5*stripe+.08)<edge-pos<1.8
                and np.percentile(abs(centers-pos),80)<.095):
            paint=(float(pos),float(stripe))
    widths=[]
    for row in rows:
        cam,lens=views[row['frame']]
        for y,lo,hi in row.get('spans',()):
            x=row['edge']+(y-.5)*row['slope']
            if side<0:
                x,lo,hi=1.-x,-lo,-hi
            ends=[_floor(cam,lens,level+height,size,x+v,y) for v in (lo,hi)]
            if any(p is None for p in ends):
                continue
            widths.append([float(np.mean(ends,axis=0)@direction),*(np.asarray(ends)@n)])
    profile=[]
    if len(widths)>12 and np.isfinite(widths).all():
        cloud=np.asarray(widths)
        step=max(.42,width*.77)
        for t in np.unique(np.rint(cloud[:,0]/step)):
            group=cloud[np.abs(cloud[:,0]/step-t)<=.5]
            if len(group)>=4:
                position,low,high=np.median(group,axis=0)
                profile.append((float(position),float(low),float(high)))
    return dict(profile=profile,normal=n,direction=direction,edge=float(edge),width=float(width),height=float(height),
                border=float(border),paint=paint,views=len(base),error=float(np.median(abs(base-edge))))


def _floor(cam,lens,z,size,x,y):
    f,cx,cy=lens
    ray=cam[:3,:3]@np.array([(size[0]*x-cx)/f,(cy-size[1]*y)/f,-1.])
    if ray[2]>=-.025:
        return None
    return cam[:2,3]+ray[:2]*(z-cam[2,3])/ray[2]


def _extent(ground,n,d,offset,width):
    """Intersection of the generated rectangular slab with the two long rails."""
    low,high=ground[:,:2].min(0),ground[:,:2].max(0)
    left,right=-np.inf,np.inf
    for point in [n*offset,n*(offset+width)]:
        for v,k,a,b in zip(point,d,low,high):
            if abs(k)<1.e-6:
                if not a<v<b:
                    return
                continue
            start,end=sorted(((a-v)/k,(b-v)/k))
            left=max(left,start)
            right=min(right,end)
    if right-left>3.:
        return float(left+.03),float(right-.03)


def _points(obj,graph):
    mesh=obj.evaluated_get(graph)
    xyz=np.empty(3*len(mesh.data.vertices),np.float32)
    mesh.data.vertices.foreach_get('co',xyz)
    transform=np.asarray(mesh.matrix_world)
    return xyz.reshape(-1,3)@transform[:3,:3].T+transform[:3,3]


def _clearance(scene,shot,floor,cam,bodies,props,fit):
    """The entire shot, observer and subject stay inside a convex half-space."""
    import bpy
    n=fit['normal']
    limits=[-np.inf,-np.inf,-np.inf]
    for frame in range(shot['first']+1,shot['end']+1):
        scene.frame_set(frame)
        if scene.camera!=cam or floor.hide_render:
            return
        graph=bpy.context.evaluated_depsgraph_get()
        for j,group in enumerate((bodies,props)):
            for obj in group:
                if not obj.hide_render:
                    points=_points(obj,graph)
                    if not len(points) or not np.isfinite(points).all():
                        return
                    limits[j]=max(limits[j],float((points[:,:2]@n).max()))
        limits[2]=max(limits[2],float(np.asarray(cam.matrix_world)[:2,3]@n))
    if not np.isfinite(limits).all():
        return
    limit=max(limits)+.05
    if limit-fit['edge']>.12:
        return
    fit['edge']=max(limit,fit['edge'])
    fit['clearance']=[fit['edge']-v for v in limits]
    return fit


def _colour(samples,key,luma):
    rgb=np.median([row[key] for row in samples],axis=0)
    # Retain night chroma on the same linear brightness scale as the slab.
    rgb=np.maximum(rgb,1.)**2.
    return (*np.clip(rgb/rgb.mean()*luma,0.,1.),1.)


def _markings(floor,fit,level,samples,base):
    """Split faces of the new slab in place, keeping its exact support plane.
    No shallow floating strip, step under the shoe or coincident overlay.
    """
    import bmesh
    from mathutils import Vector
    from .compat import solid_material
    n=fit['normal']
    edge=fit['edge']
    strokes=[('路肩',edge-.5*fit['border'],fit['border'],_colour(samples,'margin',base*.51))]
    beyond=[row for row in samples if row.get('backdrop')]
    if len(beyond)>=6:
        start=edge+fit['width']*.55
        end=max(np.asarray(floor.matrix_world@v.co)[:2]@n for v in floor.data.vertices)+.02
        if end-start>.4:
            strokes.append(('绿篱外侧',.5*(start+end),end-start,_colour(beyond,'backdrop',base*.42)))
    if fit['paint']:
        label=[dict(line=row['paint'][3:]) for row in samples if row['paint']]
        strokes.append(('路面标线',*fit['paint'],_colour(label,'line',base*2.56)))
    mesh=floor.data
    model=floor.matrix_world
    local=model.inverted()
    builder=bmesh.new()
    try:
        builder.from_mesh(mesh)
        normal=Vector((*n,0.))
        for name,c,w,color in strokes:
            for side in (-.5,.5):
                origin=Vector((*(n*(c+side*w)),level))
                geom=[*builder.verts,*builder.edges,*builder.faces]
                bmesh.ops.bisect_plane(builder,geom=geom,dist=.00001,
                        plane_co=local@origin,plane_no=model.to_3x3().transposed()@normal)
        for name,c,w,color in strokes:
            idx=len(mesh.materials)
            mesh.materials.append(solid_material(name,color,roughness=.44))
            for face in builder.faces:
                pt=model@face.calc_center_median()
                if abs(pt.z-level)<.0001 and abs(normal.dot(pt)-c)<.5*w:
                    face.material_index=idx
        builder.to_mesh(mesh)
        mesh.update()
    finally:
        builder.free()


def _hedge(scene,shot,slab,samples,fit,bounds,level,base):
    import bpy
    from .previs_scene import _visibility
    from .compat import solid_material
    from .previs_lighting import include_set
    d,n=fit['direction'],fit['normal']
    w,h=fit['width'],fit['height']
    # One continuous rounded silhouette with a narrow foot and three broad
    # crown facets. Avoid individual leaves, segment seams or a fake wall.
    profile=[(.12,0.),(.88,0.),(1.,.63),(.94,.84),(.74,.97),
             (.33,1.),(.1,.89),(0.,.67),(.02,.33)]
    count=len(profile)
    rings=[(y,float(np.clip((lo-fit['edge'])/w,.0,.19)),
            float(np.clip((hi-fit['edge'])/w,.75,1.))) for y,lo,hi in fit['profile']
            if bounds[0]+.35<y<bounds[1]-.35]
    # Continue the nearest observed contour over the unobserved ends.
    head,tail=(rings[0][1:],rings[-1][1:]) if rings else ((0.,1.),(0.,1.))
    rings=[(bounds[0],*head),*rings,(bounds[1],*tail)]
    verts=[]
    for y,low,high in rings:
        for x,z in profile:
            # Close the entire footprint on the same support plane. Only
            # narrow the outer foliage where supported by its colour extents.
            offset=x+(low+x*(high-1.-low))*z
            verts.append((*((fit['edge']+w*offset)*n+y*d),level+z*h))
    faces=[]
    for j in range(len(rings)-1):
        for i in range(count):
            a=i+j*count
            b=(i+1)%count+j*count
            faces.append((a,a+count,b+count,b))
    start=(len(rings)-1)*count
    faces.extend([tuple(range(count)),tuple(reversed(range(start,start+count)))])
    if n[0]*d[1]-n[1]*d[0]<0:
        faces=[tuple(reversed(f)) for f in faces]
    mesh=bpy.data.meshes.new('路边灌木')
    center=np.mean(verts,axis=0)
    mesh.from_pydata((np.asarray(verts)-center).tolist(),[],faces)
    for value in (.72,1.19,1.75):
        mesh.materials.append(solid_material('夜色灌木',_colour(samples,'leaves',base*value)))
    for index,face in enumerate(mesh.polygons[:start]):
        i=index%count
        face.material_index=2 if i in (3,4,5) else 1 if i in (2,6,7) else 0
    mesh.update()
    obj=bpy.data.objects.new('路边灌木',mesh)
    obj.location=center
    scene.collection.objects.link(obj)
    obj['octap_previs_shot_id']=obj['octap_blockout_shot']=str(shot['id'])
    obj['octap_scene_part_kind']='hedge'
    obj['octap_set_asset']=slab['octap_set_asset'].rsplit('/',1)[0]+'/hedge'
    _visibility([obj],shot['first']+1,shot['end']+1)
    include_set(scene,[obj],[])
    return obj


def install(scene,data,blockout):
    """Initial, isolated single automatic view only. Never touch the camera or cast."""
    import bpy
    if (len(data.get('shots',()))!=1 or len(blockout.get('objects',()))!=1
            or data.get('block_model')!='REFERENCE' or data.get('held_prop_mode')!='AUTO'
            or not data.get('enhanced_blockout') or not data.get('include_blockout')):
        return
    reports=blockout.get('reports',())
    if (len(reports)!=1 or not reports[0].get('unmeasured_overhead_backdrop_omitted')
            or not reports[0].get('road_verge')):
        return
    info=reports[0]['road_verge']
    shot=data['shots'][0]
    samples=info['samples']
    first,end=shot['first']+1,shot['end']
    if (any(not first<=row['frame']<=end for row in samples)
            or len(shot.get('actors',()))!=1 or shot.get('street_context')):
        return
    objects=[o for o in scene.objects if o.type=='MESH']
    floors=[o for o in objects if str(o.get('octap_set_asset','')).endswith('/ground')]
    if len(floors)!=1:
        return
    slab=floors[0]
    if (slab.parent or slab.constraints or slab.modifiers or slab.data.users!=1 or
            slab.get('octap_blockout_kind')!='BOX' or len(slab.data.vertices)!=8 or
            len(slab.data.materials)!=1 or not slab.active_material or not slab.get('octap_blockout_owner') or
            not np.allclose(np.asarray(slab.matrix_world)[:3,:3],np.eye(3),atol=.00001)):
        return
    bodies=[o for o in objects if o.find_armature() and o.find_armature().get('octap_previs_actor')]
    props=[o for o in objects if o.get('octap_prop_role') and o.parent
           and o.parent.get('octap_prop_kind')=='umbrella']
    if not props or not bodies or len(objects)!=len(props)+len(bodies)+1:
        return
    saved=scene.frame_current,scene.frame_subframe
    try:
        scene.frame_set(first)
        cam=scene.camera
        if (not cam or cam.data.type!='PERSP' or not cam.get('octap_prop_image_ruler')
                or cam.data.sensor_fit=='VERTICAL' or cam.parent or cam.constraints):
            return
        ground=_points(slab,bpy.context.evaluated_depsgraph_get())
        level=float(ground[:,2].max())
        width,height=data['width'],data['height']
        views={}
        for row in samples:
            f=row['frame']
            scene.frame_set(f)
            focal=width*cam.data.lens/cam.data.sensor_width
            lens=(focal,width*(.5-cam.data.shift_x),height*.5+width*cam.data.shift_y)
            views[f]=np.asarray(cam.matrix_world).copy(),lens
        fit=_fit(samples,views,(width,height),info['side'],level)
        if not fit or not _clearance(scene,shot,slab,cam,bodies,props,fit):
            return
        extent=_extent(ground,fit['normal'],fit['direction'],fit['edge'],fit['width'])
        if not extent:
            return
        base=np.mean(np.asarray(slab.active_material.diffuse_color)[:3])
        if not 0.<base<.15:
            return
        _markings(slab,fit,level,samples,base)
        obj=_hedge(scene,shot,slab,samples,fit,extent,level,base)
        return dict(shot=str(shot['id']),object=obj.name,extent=extent,**{
            key:value.tolist() if isinstance(value,np.ndarray) else value for key,value in fit.items()})
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
