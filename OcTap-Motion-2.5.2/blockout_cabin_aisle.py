"""An editable open aisle envelope registered to an independently witnessed pair of racks."""
import numpy as np

try:
    from .blockout_structure import _mesh
except ImportError:
    from blockout_structure import _mesh


def _lamp_centerlines(gray, known, prior):
    """Trace both interrupted bright light strips. Each end is bounded by observed pixels."""
    import cv2
    h,w=known.shape
    segments=cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:return None
    result=[]
    for side in (0,1):
        xs=np.linspace(.015*w,.44*w,61) if not side else np.linspace(.56*w,.985*w,61)
        xs=np.unique(xs.round().astype(int))
        candidates=[]
        if prior is not None:candidates.append(prior[side][1:])
        for x,y,X,Y in segments[:,0]:
            if abs(X-x)<.042*w:continue
            slope=(Y-y)/(X-x);mid=(x+X)/2
            if (.11<slope<.60 if not side else -.60<slope<-.11) and (mid<.45*w if not side else mid>.55*w):
                if (y+Y)/2<.62*h:candidates.append((float(slope),float(y-slope*x)))
        best=None
        for a,b in candidates:
            ys=np.rint(a*xs+b).astype(int)
            use=(ys>=2)&(ys<h*.65)&(ys<h-5)
            if use.sum()<6:continue
            x=xs[use];y=ys[use]
            pixels=gray[np.arange(-2,3)[:,None]+y,x].astype(float)
            peak=np.argmax(pixels,axis=0);ridge=y-2+peak
            contrast=pixels.max(0)-np.minimum(gray[(ridge-4).clip(0,h-1),x],gray[(ridge+4).clip(0,h-1),x]).astype(float)
            good=known[ridge,x] & (pixels.max(0)>125) & (contrast>22)
            if good.sum()<6 or np.ptp(x[good])<.14*w:continue
            score=(int(good.sum()),float(np.ptp(x[good])),float(np.median(contrast[good])))
            if best is None or score>best[0]:best=(score,x[good],ridge[good])
        if best is None:return None
        _,x,y=best;a,b=np.polyfit(x,y,1)
        if not (.11<a<.60 if not side else -.60<a<-.11):return None
        result.append(dict(rack=[float(a),float(b)],span=[int(min(x)),int(max(x))],samples=len(x)))
    (a,b),(m,c)=[r['rack'] for r in result];vx=(c-b)/(a-m);vy=a*vx+b
    if not .30*w<vx<.70*w or not .27*h<vy<1.15*h:return None
    return result,float(vx)


def _profile(image, depth, known, bays, strips, aisle):
    import cv2

    h,w=known.shape
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    paired=_lamp_centerlines(gray,known,aisle)
    if paired is None:return None
    lights,vx=paired
    sides=[]
    for side,light in enumerate(lights):
        slope,intercept=light['rack']
        sign=(-1,1)[side]
        caps=sorted(((a+c)*.5,b,a,c) for a,b,c,d in bays if sign*((a+c)*.5-vx)>.07*w)
        if not caps:return None
        cx=np.array([p[0] for p in caps]);cy=np.array([p[1] for p in caps])
        wide=np.ptp(cx)>.04*w
        # Measured window heads bound the opaque upper wall. They may be tilted.
        m,b=np.polyfit(cx,cy,1) if wide else (0.,float(np.median(cy)))
        if abs(m)>.35 or np.max(abs(cy-(m*cx+b)))>max(2.,.046*h):return None
        edge=min(light['span'],key=lambda x:abs(x-vx))
        if sign*(edge-vx)<.04*w:return None
        near=0. if side==0 else w-1.
        far=min(edge,max(cx)+.06*w) if side==0 else max(edge,min(cx)-.06*w)
        if sign*(near-far)<.12*w:return None
        xs=np.linspace(near,far,17)
        boundary=slope*xs+intercept
        sill=m*xs+b
        widths=sill-boundary
        visible=(boundary>=0)&(boundary<h)&(widths>.035*h)
        roof=boundary-.07*h
        wall=boundary+.55*widths
        def raw(y):
            valid=visible & (y>=0) & (y<h)
            xx=xs.round().astype(int).clip(0,w-1);yy=y.round().astype(int).clip(0,h-1)
            ok=known[yy,xx] & np.isfinite(depth[yy,xx]) & (depth[yy,xx]>.05) & valid
            return depth[yy[ok],xx[ok]]
        ceiling_depth=raw(roof);side_depth=raw(wall)
        if len(ceiling_depth)<2 or len(side_depth)<2:return None
        sides.append(dict(rack=[float(slope),float(intercept)],window_top=[float(m),float(b)],
                          x=[float(near),float(far)],depth_top_median=float(np.median(ceiling_depth)),
                          depth_side_median=float(np.median(side_depth)),ceiling_samples=len(ceiling_depth),
                          wall_samples=len(side_depth),lit_samples=light['samples'],window_centres=cx.tolist(),window_heads=cy.tolist(),window_slope_measured=bool(wide)))
    return dict(vanishing_x=float(vx),sides=sides,bays=[list(map(float,rect)) for rect in bays])


def _screen(points,cam,K):
    p=(points-cam[:3,3])@cam[:3,:3]*[1.,-1.,-1.]
    if p[:,2].min()<.04:return None
    uv=p@K.T
    return uv[:,:2]/uv[:,2,None]


def fit(samples,observed,reference,cameras,matrices,base,actor_limit,floor,trim,actor_protection=None):
    import cv2
    images={int(t):(image,depth,known) for t,image,depth,known in samples}
    profiles={}
    for tick,_,bays,strips,_ in observed:
        image,depth,known=images[int(tick)]
        h,w=known.shape
        profile=_profile(image,depth,known,bays,strips,trim(strips,w,h))
        if profile:profiles[int(tick)]=profile
    ref=profiles.get(int(reference))
    info=dict(accepted=False,reference_tick=int(reference),source_size=[w,h],
              witnesses=sorted(profiles),metric_basis='existing_source_registered_rack_depth_with_actor_clearance',
              floor_observation='outside_frame_or_unmeasured',support_floor_world_z=float(floor))
    if ref is None or not all(s['window_slope_measured'] for s in ref['sides']) or len(profiles)<3:return [],dict(info,reason='insufficient_paired_racks_window_heads_and_visible_depth')
    cam=cameras[reference]
    def K(t):return matrices[t] if matrices.ndim==3 else matrices
    inv=np.linalg.inv(K(reference))
    def pos(x,y,z):return cam[:3,3]+cam[:3,:3]@((inv@[x,y,1.])*[z,-z,-z])
    def depth_of_rack(x,side):
        outer=(1.25*w if side else -.25*w)
        inner=ref['vanishing_x']+(.085 if side else -.085)*w
        t=np.clip((x-outer)/(inner-outer),0.,1.)
        return base/( (1-t)/1.04+t/1.24 )+.015*base
    def line_parameter(line,frame,x):
        points=(line-cameras[frame,:3,3])@cameras[frame,:3,:3]*[1.,-1.,-1.]
        projected=points@K(frame).T
        a,d=projected[0],projected[1]-projected[0]
        den=x*d[2]-d[0]
        return (a[0]-x*a[2])/den if abs(den)>1e-8 else None
    # Fit extents from a reference and separated witnesses. Alternate untouched
    # profiles test those extents and the plane. The final independent source
    # frames used for editorial acceptance are not part of the worker inputs.
    times=sorted(profiles); extent_views=list(dict.fromkeys([reference,*times[2::2]]))
    # The observed sloping bright edges are the racks, not the roof/side joint.
    # Preserve those independently registered trims and their depth support as
    # intermediate points on the two vertical walls. A separate level ceiling
    # meets both walls above the racks.
    rail_lines=[];tops=[];bottoms=[];roof_heights=[]
    for side,s in enumerate(ref['sides']):
        a,b=s['rack'];m,c=s['window_top'];line=[];lower=[]
        for x in s['x']:
            z=depth_of_rack(x,side);y=a*x+b
            cap=y+.55*(m*x+c-y)-max(1.5,.025*h)
            if cap<y+.012*h:return [],dict(info,reason='no_measured_upper_wall_clear_of_windows')
            rail=pos(x,y,z);line.append(rail)
            lower.append(np.array([rail[0],rail[1],pos(x,cap,z)[2]]))
            roof_heights.append(pos(x,y-.07*h,z)[2])
        line=np.array(line);lower=np.array(lower);params=[0.,1.]
        for f in extent_views:
            witness=profiles[f]['sides'][side];slope,intercept=witness['rack']
            limit=witness['x'][0];top_exit=(-.025*h-intercept)/slope
            limit=min(limit,top_exit) if side==0 else max(limit,top_exit)
            for x in (limit,witness['x'][1]):
                par=line_parameter(line,f,x)
                if par is not None:params.append(par)
        if min(params)<-12 or max(params)>12:return [],dict(info,reason='unbounded_camera_sweep')
        start,end=min(params),max(params)
        for pair in (line,lower):
            dd=-np.einsum('tvi,ti->tv',pair[None]-cameras[:,None,:3,3],cameras[:,:3,2])
            gradient=dd[:,1]-dd[:,0];limit=max(.05,float(actor_limit))+.012*base
            if np.any((abs(gradient)<1e-8)&(dd[:,0]<limit)):return [],dict(info,reason='actor_depth_blocks_static_surface')
            active=gradient>1e-8
            if active.any():start=max(start,float(np.max((limit-dd[active,0])/gradient[active])))
            active=gradient< -1e-8
            if active.any():end=min(end,float(np.min((limit-dd[active,0])/gradient[active])))
        if end<=start:return [],dict(info,reason='no_clear_surface_extent')
        span=np.array([start,end])[:,None]
        rail_lines.append(line[0]+span*(line[1]-line[0]))
        bottoms.append(lower[0]+span*(lower[1]-lower[0]))
    ceiling=max(max(roof_heights),max(float(np.max(e[:,2])) for e in rail_lines)+.012*base)
    for line in rail_lines:
        upper=line.copy();upper[:,2]=ceiling;tops.append(upper)
    polygons=[np.array([tops[0][0],tops[1][0],tops[1][1],tops[0][1]])]
    polygons.extend(np.array([u[0],u[1],d[1],d[0]]) for u,d in zip(tops,bottoms))
    # Entirely behind the previous per-shot actor envelope, including unsampled native camera ticks.
    all_points=np.concatenate(polygons)
    z=-np.einsum('tvi,ti->tv',all_points[None]-cameras[:,None,:3,3],cameras[:,:3,2])
    if not np.isfinite(z).all() or z.min()<=.04:
        return [],dict(info,reason='intersects_camera')
    clearance=[]
    if actor_protection is None and z.min()<=max(.05,actor_limit):
        return [],dict(info,reason='intersects_protected_actor_depth')
    if actor_protection is not None:
        for f,view in enumerate(cameras):
            person,limit=actor_protection(f)
            if not person.any() or limit<=0:continue
            conflict=np.zeros((h,w),np.uint8)
            for world in polygons:
                q=(world-view[:3,3])@view[:3,:3]*[1.,-1.,-1.]
                # A face can straddle actor depth. Clip it before projecting;
                # its out-of-frame near vertex cannot by itself hide the subject.
                clipped=[];a=q[-1]
                for b in q:
                    a_near=a[2]<=limit;b_near=b[2]<=limit
                    if a_near!=b_near:
                        clipped.append(a+(b-a)*((limit-a[2])/(b[2]-a[2])))
                    if b_near:clipped.append(b)
                    a=b
                if len(clipped)<3:continue
                xy=np.asarray(clipped)@K(f).T
                xy=np.rint(xy[:,:2]/xy[:,2,None]).clip(-100000,100000).astype('int32')
                cv2.fillPoly(conflict,[xy],1)
            blocked=int(np.count_nonzero(conflict & person))
            if blocked:return [],dict(info,reason='geometry_in_front_of_observed_actor',conflict_tick=f,conflict_px=blocked)
            clearance.append(f)
    checks=[]
    for f,measured in sorted(profiles.items()):
        if f==reference:continue
        projected=[_screen(p,cameras[f],K(f)) for p in polygons]
        if any(p is None for p in projected):return [],dict(info,reason='near_clip')
        errors=[]
        for line,s in zip(rail_lines,measured['sides']):
            p,q=_screen(line,cameras[f],K(f))
            lo=max(min(p[0],q[0]),min(s['x']));hi=min(max(p[0],q[0]),max(s['x']))
            if hi-lo<max(8.,.30*min(abs(p[0]-q[0]),np.ptp(s['x']))):
                return [],dict(info,reason='no_common_observed_edge')
            x=np.linspace(lo,hi,7)
            y=p[1]+(x-p[0])*(q[1]-p[1])/(q[0]-p[0])
            a,b=s['rack'];errors.append(float(np.max(abs(y-a*x-b))))
        occupy=np.zeros((h,w),np.uint8)
        for poly in projected:cv2.fillPoly(occupy,[np.rint(poly).astype('int32')],1)
        windows=np.zeros_like(occupy)
        for x,y,X,Y in measured['bays']:
            a0=max(0,int(np.ceil(x))+1);a1=min(w,int(np.floor(X))-1)
            b0=max(0,int(np.ceil(y))+1);b1=min(h,int(np.floor(Y))-1)
            if a0<a1 and b0<b1:windows[b0:b1,a0:a1]=1
        intrusion=int(np.count_nonzero(occupy & windows))
        checks.append(dict(tick=f,rack_error_px=errors,glazing_overlap_px=intrusion))
    info.update(source_edges=ref,checks=checks,extent_views=list(map(int,extent_views)),actor_clearance_frames=len(clearance),minimum_vertex_depth_minus_global_actor_limit=float(z.min()-actor_limit),ceiling_world_z=ceiling)
    if any(max(row['rack_error_px'])>max(2.5,.065*h) or row['glazing_overlap_px'] for row in checks):
        return [],dict(info,reason='heldout_rack_drift_or_window_overlap')
    center_near=np.mean([s[0] for s in tops],0);center_far=np.mean([s[1] for s in tops],0)
    axis=center_far-center_near
    if np.linalg.norm(axis)<.035*base:return [],dict(info,reason='no_resolved_depth_span')
    rows=[];names=('过道连续顶棚','过道左侧上壁','过道右侧上壁')
    for name,role,poly,color in zip(names,('ceiling','left_side','right_side'),polygons,
                                    ([.47,.46,.42],[.31,.37,.39],[.31,.37,.39])):
        outward=np.cross(poly[1]-poly[0],poly[-1]-poly[0])
        length=np.linalg.norm(outward)
        if length<1e-7:return [],dict(info,reason='degenerate_enclosure_surface')
        outward/=length
        expected=np.array([0.,0.,1.]) if role=='ceiling' else poly.mean(0)-(center_near+center_far)/2
        if outward@expected<0:outward=-outward;poly=poly[::-1]
        row=_mesh(name,[(poly,poly+outward*.0025*base)],color)
        row['aisle_surface']=role
        rows.append(row)
    return rows,dict(info,accepted=True,axis_world=(axis/np.linalg.norm(axis)).tolist(),
                     near_center_world=center_near.tolist(),far_center_world=center_far.tolist(),
                     ground_axis_xy=[center_near[:2].tolist(),center_far[:2].tolist()],
                     components=[dict(id=r['id'],name=r['name'],aisle_surface=r['aisle_surface']) for r in rows])

