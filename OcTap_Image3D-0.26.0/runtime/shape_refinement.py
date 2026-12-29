"""Bounded structural deformations. Original meshes and connectivity are immutable."""
import math
import numpy as np

KINDS = ('AUTO', 'SPHERE', 'CYLINDER', 'ROUND', 'OFF')


def settings(value=None):
    value = dict(value or {})
    if set(value) - {'kind', 'strength'}:
        raise ValueError('未知形状修正参数')
    result = dict(kind=value.get('kind', 'AUTO'), strength=value.get('strength', 1.))
    if result['kind'] not in KINDS or type(result['strength']) not in (float, int) or not math.isfinite(result['strength']) or not 0 <= result['strength'] <= 1:
        raise ValueError('形状修正参数无效')
    return result


def smooth(values, reach=2):
    window = np.lib.stride_tricks.sliding_window_view(np.pad(values, reach, mode='edge'), 2*reach+1)
    return np.median(window, axis=1)


def curve(position, knots, values):
    x=np.clip(position,knots[0],knots[-1])
    i=np.clip(np.searchsorted(knots,x)-1,0,len(knots)-2)
    h=knots[i+1]-knots[i];u=(x-knots[i])/h
    slope=np.gradient(values,knots);slope[[0,-1]]=0
    return (2*u**3-3*u*u+1)*values[i]+(u**3-2*u*u+u)*h*slope[i]+(-2*u**3+3*u*u)*values[i+1]+(u**3-u*u)*h*slope[i+1]


def _sections(points, count=48):
    low, high = np.quantile(points[:, 1], (.005, .995))
    bins = np.linspace(low, high, count+1)
    index = np.clip(np.searchsorted(bins, points[:, 1])-1, 0, count-1)
    order = np.argsort(index); groups = np.searchsorted(index[order], np.arange(count+1))
    rows = []
    for i in range(count):
        p = points[order[groups[i]:groups[i+1]]]
        if len(p) < 12: continue
        a, b = np.quantile(p[:, (0, 2)], (.015, .985), axis=0)
        rows.append([(bins[i]+bins[i+1])/2, *((a+b)/2), *((b-a)/2)])
    return np.asarray(rows)


def _auto(points, sections):
    a, b = np.quantile(points, (.005, .995), axis=0)
    half = (b-a)/2; q = (points-(a+b)/2)/half
    radial = np.linalg.norm(q, axis=1)
    residual = float(np.median(abs(radial-1)))
    # Automatic mode does not reinterpret a deliberately flat object as round.
    if .9 < half[0]/half[1] < 1.1 and .85 < half[2]/half[0] < 1.15 and residual < .035:
        return 'SPHERE'
    if len(sections) < 24: return 'OFF'
    middle = sections[4:-4]
    ratio = middle[:,4]/np.maximum(middle[:,3], 1e-8)
    centers = middle[:,1:3]
    drift = np.max(np.std(centers, axis=0))/np.median(middle[:,3])
    variation = np.std(middle[:,3])/np.mean(middle[:,3])
    # Strong rectangular/organic evidence remains untouched without an override.
    cylindrical = np.hypot(q[:,0], q[:,2])
    belt = abs(q[:,1]) < .8
    circle_error = float(np.median(abs(cylindrical[belt]-1)))
    if half[1]/half[0] > 1.4 and np.all((ratio>.88)&(ratio<1.12)) and drift < .06 and circle_error < .025:
        if variation < .035: return 'CYLINDER'
    local_radius=np.hypot((points[:,0]-np.interp(points[:,1],sections[:,0],sections[:,1]))/
                         np.interp(points[:,1],sections[:,0],sections[:,3]),
                         (points[:,2]-np.interp(points[:,1],sections[:,0],sections[:,2]))/
                         np.interp(points[:,1],sections[:,0],sections[:,4]))
    if .95 < half[1]/half[0] < 3 and np.all((ratio>.9)&(ratio<1.1)) and drift<.06 and .06<variation<.4:
        if np.median(abs(local_radius[belt]-1))<.03:return 'ROUND'
    return 'OFF'


def _sphere_basis(direction):
    x,y,z=direction.T
    return np.column_stack([x**i*y**j*z**k for k in (0,1)
                            for i in range(7-k) for j in range(7-k-i)])


def _shell_guide(points,center,radius):
    q=points-center;r=np.linalg.norm(q,axis=1)
    direction=q/np.maximum(r[:,None],1e-10)
    # One outer sample per solid angle excludes the inner wall and inner ball.
    theta=((np.arctan2(direction[:,2],direction[:,0])+np.pi)/(2*np.pi)*48).astype(int)
    phi=((direction[:,1]+1)*24).astype(int)
    bins=np.clip(theta,0,47)+48*np.clip(phi,0,47)
    order=np.lexsort((r,bins));last=np.r_[bins[order][1:]!=bins[order][:-1],True]
    selected=order[last];selected=selected[(r[selected]>radius*.82)&(r[selected]<radius*1.5)]
    if len(selected)<100:return None
    basis=_sphere_basis(direction[selected]);target=r[selected]/radius
    coefficient=np.linalg.solve(basis.T@basis+np.eye(basis.shape[1])*.002,basis.T@target)
    return coefficient


def refine(vertices, faces, options=None, *, core=None, cancel=lambda: False):
    options = settings(options)
    p = np.asarray(vertices, np.float64)
    f = np.asarray(faces)
    if p.ndim != 2 or p.shape[1] != 3 or len(p)<4 or not np.isfinite(p).all():
        raise ValueError('形状修正顶点无效')
    if f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in 'iu' or not len(f) or f.min()<0 or f.max()>=len(p):
        raise ValueError('形状修正面索引无效')
    if cancel(): raise InterruptedError('形状修正已取消')
    before = np.ptp(p, axis=0)
    if options['kind']=='OFF' or options['strength']==0 or options['kind']=='AUTO' and min(before)<max(before)*1e-5:
        return p.copy(),dict(version=1,requested=options['kind'],resolved='OFF',strength=options['strength'],
            applied=False,dimensions_before=before.tolist(),topology_preserved=True,reason='保持原始')
    if min(before) < max(before)*1e-5: raise ValueError('物体厚度不足，无法修正')
    sample = p[::max(1, len(p)//60000)]
    sections = _sections(sample)
    kind = _auto(sample, sections) if options['kind']=='AUTO' else options['kind']
    report = dict(version=1, requested=options['kind'], resolved=kind, strength=options['strength'],
                  applied=False, dimensions_before=before.tolist(), topology_preserved=True,
                  reason='保持原始' if options['kind']=='OFF' else '没有充分的规则主体证据')
    if kind == 'OFF' or options['strength']==0: return p.copy(), report
    candidate = p.copy()
    core_mapping = None
    if kind == 'SPHERE':
        low, high = np.quantile(sample, (.001, .999), axis=0)
        center = (low+high)/2; half=(high-low)/2
        gain = float(np.clip((half[0]+half[1])/(2*half[2]), .5, 3.))
        # A positive axial map preserves all cuts, internal walls and cavities.
        # It restores shell depth without projecting the inner ball onto its shell.
        def mapping(value):
            output=value.copy();output[:,2]=center[2]+(value[:,2]-center[2])*gain
            return output
        candidate=mapping(p)
        report.update(depth_gain=gain, center=center.tolist(), method='shell-preserving-depth')
        radius=float((half[0]+half[1])/2)
        coefficient=_shell_guide(mapping(sample),center,radius)
        if coefficient is not None:
            depth_mapping=mapping
            def mapping(value):
                output=depth_mapping(value);q=output-center;r=np.linalg.norm(q,axis=1)
                field=np.clip(_sphere_basis(q/np.maximum(r[:,None],1e-10))@coefficient,.8,1.4)
                weight=np.clip((r/radius-.6)/.3,0,1);weight=weight**2*(3-2*weight)
                output=center+q*(1+weight*(1/field-1))[:,None]
                return output
            candidate=mapping(p)
            report.update(method='spherical-shell-guide',guide_coefficients=coefficient.tolist())
        if core is not None:
            cx,cy,r=map(float,core)
            rho=((sample[:,0]-cx)**2+(sample[:,1]-cy)**2)/r**2
            chosen=sample[rho<.95]
            if len(chosen)>64:
                # Front envelope only: the shell behind the inner ball is excluded.
                xy=np.floor((chosen[:,:2]-(cx-r,cy-r))/r*24).astype(int)
                cells=xy[:,0]+xy[:,1]*64
                order=np.lexsort((chosen[:,2],cells))
                unique=np.r_[cells[order][1:]!=cells[order][:-1],True]
                surface=chosen[order[unique]]
                surface=surface[surface[:,2]>np.median(surface[:,2])-r*.5]
                basis=np.sqrt(np.maximum(0,1-((surface[:,0]-cx)**2+(surface[:,1]-cy)**2)/r**2))
                fit_values=np.linalg.lstsq(np.column_stack((basis,np.ones(len(basis)))),surface[:,2],rcond=None)[0]
                amplitude,offset=map(float,fit_values)
                error=float(np.median(abs(surface[:,2]-(amplitude*basis+offset))))
                if r*.3<amplitude<r*1.5 and error<r*.12:
                    inner_gain=float(np.clip(r/amplitude,.65,2.))
                    outer=mapping
                    def mapping(value):
                        output=outer(value)
                        radius=np.sqrt(((value[:,0]-cx)**2+(value[:,1]-cy)**2))/r
                        weight=np.clip((1.05-radius)/.18,0,1);weight=weight**2*(3-2*weight)
                        # Fit the core from the original surface. Stretching it
                        # together with the outer shell turned it into a cone.
                        start=offset-r*.8
                        anchor=value.copy();anchor[:,2]=start
                        anchor_z=outer(anchor)[:,2]
                        t=np.clip((value[:,2]-start)/(offset-start),0,1)
                        target=np.where(value[:,2]>=offset,offset+(value[:,2]-offset)*inner_gain,
                                        anchor_z+(offset-anchor_z)*t)
                        target=np.where(value[:,2]<start,output[:,2],target)
                        output[:,2]+=(target-output[:,2])*weight
                        return output
                    core_mapping=mapping
                    mapping=outer
                    candidate=mapping(p)
                    report['inner_ball']=dict(center=[cx,cy],radius=r,front_gain=inner_gain,fit_error=error,
                        scope='visible hemisphere; shell behind remains unchanged')
    else:
        if len(sections)<12: raise ValueError('有效主体截面不足')
        t,cx,cz,rx,rz=sections.T
        cx=smooth(cx);cz=smooth(cz)
        rx=np.maximum(smooth(rx), before[0]*.015);rz=np.maximum(smooth(rz), before[2]*.015)
        middle=slice(4,-4)
        axis=np.polyfit(t[middle],cx[middle],1)
        center_z=np.full(len(t),float(np.median(cz[middle])))
        # Lip, neck and foot retain their own radii. No minimum-radius cylinder.
        target=rx.copy()
        if kind=='CYLINDER':
            radius=float(np.median(rx[middle]))
            core=(abs(rx-radius)<radius*.22)
            target=np.where(core, radius, rx)
        gain=np.clip(target/rz,.5,3.)
        def mapping(value):
            output=value.copy()
            x=value[:,0]-curve(value[:,1],t,cx)
            z=value[:,2]-curve(value[:,1],t,cz)
            radial=abs(x)/np.maximum(curve(value[:,1],t,rx),before[0]*.015)
            weight=np.clip((1.7-radial)/.5,0,1);weight=weight**2*(3-2*weight)
            # The photographed front contour and attachment positions stay fixed.
            output[:,2]+=(curve(value[:,1],t,center_z-cz)+z*(curve(value[:,1],t,gain)-1))*weight
            return output
        candidate=mapping(p)
        report.update(method='axial-sections', section_count=len(t), axis_slope=float(axis[0]),
                      depth_gain_range=[float(gain.min()),float(gain.max())],
                      sections_before=sections.tolist())
    strength=float(options['strength'])
    # Local foldovers must never be traded for a rounder bounding box.
    for attempt in range(7):
        if cancel(): raise InterruptedError('形状修正已取消')
        result=p+(candidate-p)*strength
        valid=True
        for start in range(0,len(f),65536):
            tri=f[start:start+65536]
            a=p[tri];b=result[tri]
            old=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
            new=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
            centroid=a.mean(1);epsilon=max(before)*1e-5;derivatives=[]
            for axis in range(3):
                delta=np.zeros(3);delta[axis]=epsilon
                derivative=(mapping(centroid+delta)-mapping(centroid-delta))/(2*epsilon)
                identity=np.zeros(3);identity[axis]=1
                derivatives.append(identity+(derivative-identity)*strength)
            dx,dy,dz=derivatives
            cross=np.cross(dy,dz)
            expected=old[:,0,None]*cross+old[:,1,None]*np.cross(dz,dx)+old[:,2,None]*np.cross(dx,dy)
            reversed_faces=np.einsum('ij,ij->i',expected,new)<=0
            if np.any(reversed_faces):
                report['protected_face_area']=float(np.max(np.linalg.norm(old[reversed_faces],axis=1)))
            if np.any(np.einsum('ij,ij->i',dx,cross)<=.02) or np.any(reversed_faces):
                valid=False;break
        if valid:break
        strength*=.5
    else: return p.copy(), dict(report,reason='局部结构保护，保持原始')
    if core_mapping is not None:
        # A difficult core must not disable the independently valid shell fix.
        outer_map=mapping
        def base_map(value):return value+(outer_map(value)-value)*strength
        beta=1.
        for _ in range(8):
            if cancel():raise InterruptedError('形状修正已取消')
            def combined(value):return base_map(value)+(core_mapping(value)-outer_map(value))*beta
            adjusted=combined(p)
            if _map_valid(p,f,before,combined,adjusted):
                result=adjusted
                report['inner_ball']['effective_strength']=beta
                break
            beta*=.5
        else:report['inner_ball']['effective_strength']=0.
    report.update(applied=bool(np.max(abs(result-p))>max(before)*1e-7), effective_strength=strength,
                  dimensions_after=np.ptp(result,axis=0).tolist(), reason='')
    return result, report


def _map_valid(p,faces,before,mapping,result):
    for start in range(0,len(faces),65536):
        tri=faces[start:start+65536];a=p[tri];b=result[tri]
        old=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);new=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
        center=a.mean(1);epsilon=max(before)*1e-5;derivatives=[]
        for axis in range(3):
            delta=np.zeros(3);delta[axis]=epsilon
            derivatives.append((mapping(center+delta)-mapping(center-delta))/(2*epsilon))
        dx,dy,dz=derivatives;cross=np.cross(dy,dz)
        expected=old[:,0,None]*cross+old[:,1,None]*np.cross(dz,dx)+old[:,2,None]*np.cross(dx,dy)
        if np.any(np.einsum('ij,ij->i',dx,cross)<=.02) or np.any(np.einsum('ij,ij->i',expected,new)<=0):return False
    return True
