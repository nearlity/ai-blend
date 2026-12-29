"""Explicit round forms fitted per component, keeping all unmatched alpha."""
import hashlib

import numpy as np

from .body import _island_runs, _profile_keys, _largest_island, analyze_body, build_body

FULL = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))


def smooth_profile(position, values):
    """Shape-preserving cubic through significant lip/neck/shoulder turns."""
    keys=_profile_keys(position,values,float(np.max(values))*.05)
    x,y=position[keys],values[keys]
    widths=np.diff(x); slopes=np.diff(y)/widths
    tangents=np.zeros(len(x)); tangents[0]=slopes[0]; tangents[-1]=slopes[-1]
    for i in range(1,len(x)-1):
        if slopes[i-1]*slopes[i]>0:
            a,b=2*widths[i]+widths[i-1],widths[i]+2*widths[i-1]
            tangents[i]=(a+b)/(a/slopes[i-1]+b/slopes[i])
    index=np.clip(np.searchsorted(x,position,side='right')-1,0,len(x)-2)
    span=widths[index]; t=(position-x[index])/span
    return ((2*t**3-3*t**2+1)*y[index]+(t**3-2*t**2+t)*span*tangents[index]
            +(-2*t**3+3*t**2)*y[index+1]+(t**3-t**2)*span*tangents[index+1])


def mask_id(mask, kind):
    digest = hashlib.sha256(str((mask.shape, kind)).encode())
    digest.update(np.packbits(mask).tobytes())
    return digest.hexdigest()[:24]


def components(mask, limit=16):
    """Bound the fitting count; small fragments remain in the unmatched mask."""
    rows, starts, ends, roots, areas = _island_runs(mask)
    selected = sorted(np.flatnonzero(areas >= 32), key=lambda i: (-areas[i], i))[:limit]
    for root in selected:
        part = np.zeros_like(mask)
        for i in np.flatnonzero(roots == root):
            part[rows[i], starts[i]:ends[i]] = True
        yield part


def axial_profile(mask, kind):
    """Fit an inscribed stable axis and a smooth low-frequency radius profile."""
    rows = np.flatnonzero(mask.any(1))
    if len(rows) < 24:
        return None
    counts = mask.sum(0)
    center = int(round(float(np.median(np.flatnonzero(counts >= counts.max() * .97)))))
    edges = np.diff(np.r_[False, mask[:, center], False].astype(np.int8))
    runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    if not runs:
        return None
    low, high = max(runs, key=lambda pair: pair[1] - pair[0])
    if high - low < .6 * (rows[-1] - rows[0] + 1):
        return None
    radius = []
    for row in range(low, high):
        gaps = np.flatnonzero(~mask[row])
        left = int(gaps[gaps < center][-1] + 1) if np.any(gaps < center) else 0
        right = int(gaps[gaps > center][0] - 1) if np.any(gaps > center) else mask.shape[1] - 1
        radius.append(min(center - left, right - center) + .5)
    radius = np.asarray(radius, float)
    if np.median(radius) < 3:
        return None
    if np.quantile(radius, .1) < np.median(radius) * .15:
        return None
    # Each neighbour's minimum includes this row; their positive weighted mean
    # cannot cross this row's alpha boundary, even at a deep notch.
    reach = max(1, min(12, int(round((high - low) * .014))))
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(radius, reach, mode='edge'), reach * 2 + 1)
    envelope = windows.min(1)
    kernel = np.arange(1, reach + 2, dtype=float)
    kernel = np.r_[kernel, kernel[-2::-1]]
    smooth = np.convolve(np.pad(envelope, reach, mode='edge'), kernel / kernel.sum(), 'valid')
    smooth = np.minimum(smooth, radius)
    if kind == 'CYLINDER':
        inset = max(1, len(radius)//20)
        main_radius = float(np.median(radius[inset:-inset]))
        _,backgrounds=_largest_island(np.pad(~mask,1,constant_values=True))
        if backgrounds==1:
            # A sparse exterior groove should not set the radius of the whole shaft.
            desired=np.where(radius>main_radius*.85,main_radius,smooth)
            added=float(np.maximum(desired-radius,0).sum()*2)
            smooth=desired if added<=mask.sum()*.02 else np.minimum(smooth,np.quantile(radius[inset:-inset],.2))
        else:smooth=np.minimum(smooth,float(radius[inset:-inset].min()))
    else:
        # Significant profile turns separate belly/shoulder from sculpted
        # edge ripples. Shift the entire curve inward rather than clipping
        # each row, which would turn decorations into horizontal ridges.
        position = np.linspace(-1., 1., len(radius))
        inner = np.flatnonzero(radius > np.quantile(radius, .5)*.35)
        if len(inner) >= len(radius)*.8:
            first, last = int(inner[0]), int(inner[-1])+1
            curve = smooth_profile(position[first:last], smooth[first:last])
            curve -= max(0., float(np.max(curve-radius[first:last])))
            if curve.min() > .5:
                smooth[first:last] = curve
    core = np.zeros_like(mask)
    columns = np.arange(mask.shape[1])
    core[low:high] = np.abs(columns - center)[None, :] < smooth[:, None]
    core &= mask
    if core.sum() < mask.sum() * .5:
        return None
    h, w = mask.shape
    scale = max(h, w)
    levels = np.r_[low, np.arange(low, high) + .5, high] / scale
    t = levels - (low + high) / (2 * scale)
    r = np.r_[smooth[0], smooth, smooth[-1]] / scale
    analysis = dict(requested_kind=kind, resolved_kind=kind, fallback=False,
        requires_local_geometry=False, mask=core, image_size=(w, h),
        axis_angle=0., center_uv=((center + .5) / w, (low + high) / (2 * h)),
        profile_t=t, profile_radius=r, profile_center=np.zeros_like(t),
        half_height=(high - low) / (2 * scale), ellipse_radius=float(r.max()),
        scores=dict(core_fraction=float(core.sum() / mask.sum())), warnings=[])
    return core, analysis


def attached_ball_core(mask):
    """Conservative central disk supported by a visible arc of a holed mask."""
    height,width=mask.shape
    yy,xx=np.nonzero(mask)
    if not len(xx):return None
    extent=max(int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1))
    step=max(1,int(np.ceil(max(mask.shape)/192)))
    small=mask[::step,::step]
    padded=np.pad(small,1)
    inside=(padded[1:-1,:-2]&padded[1:-1,2:]&padded[:-2,1:-1]&padded[2:,1:-1])
    edge=np.column_stack(np.nonzero(small&~inside)).astype(float)
    candidates=np.column_stack(np.nonzero(small)).astype(float)
    center=np.array(((yy.min()+yy.max())/2,(xx.min()+xx.max())/2))/step
    candidates=candidates[np.all(abs(candidates-center)<=extent*.2/step,axis=1)][::2]
    if not len(candidates) or not len(edge):return None
    best=(-1.,None)
    for begin in range(0,len(candidates),128):
        points=candidates[begin:begin+128]
        distances=((points[:,None,:]-edge[None,:,:])**2).sum(2).min(1)
        index=int(np.argmax(distances))
        if distances[index]>best[0]:best=(float(distances[index]),points[index])
    radius=np.sqrt(best[0])*step-step*1.5
    if radius<max(8.,extent*.16):return None
    cy,cx=best[1]*step
    # A disk buried in arbitrary foreground is not evidence of a sphere.
    radial=np.linalg.norm(edge*step-(cy,cx),axis=1)
    arc=edge[np.abs(radial-radius)<step*3.5]*step-(cy,cx)
    angles=np.arctan2(arc[:,0],arc[:,1])
    bins=np.unique(np.floor((angles+np.pi)*72/(2*np.pi)).astype(int))
    if len(bins)<26:return None
    rows,columns=np.ogrid[:height,:width]
    disk=(rows-cy)**2+(columns-cx)**2<=radius**2
    # Never bridge a real alpha opening, including one smaller than the proxy.
    if np.any(disk&~mask):return None
    return disk


def plan_parts(analysis, kind):
    if kind not in {'SPHERE', 'ROUND', 'CYLINDER'} or 'mask' not in analysis:
        return None
    mask = np.asarray(analysis['mask'], bool)
    remaining = mask.copy()
    fitted = []
    for part in components(mask):
        if kind == 'SPHERE':
            try:
                fit = analyze_body(part.astype(np.float32), FULL, kind=kind, preserve_topology=True)
            except ValueError:
                continue
            if fit.get('requires_local_geometry') or fit['scores'].get('ellipse_iou', 0.) < .95:
                core=attached_ball_core(part) if fit['scores'].get('holes',0) else None
                if core is None:continue
                fit=analyze_body(core.astype(float),FULL,kind=kind,preserve_topology=True)
                if fit.get('requires_local_geometry') or fit['scores'].get('ellipse_iou',0.)<.95:continue
            else:core=part
        else:
            candidate = tilted_profile(part, kind)
            if candidate is None:
                candidate = axial_profile(part, kind)
            if candidate is None:
                continue
            core, fit = candidate
        fit['image_size'] = analysis['image_size']
        fitted.append(dict(id=mask_id(part, kind), mask=core, analysis=fit, kind=kind))
        remaining &= ~core
    if not fitted:
        return None
    return dict(parts=fitted, remaining=remaining, source_mask=mask,
                source_hash=mask_id(mask, kind))


def tilted_profile(mask, kind):
    """Keep a clearly tilted solid's observed axis instead of forcing vertical."""
    try:
        fit = analyze_body(mask.astype(np.float32), FULL, kind=kind, preserve_topology=True)
    except ValueError:
        return None
    if (fit.get('requires_local_geometry') or abs(fit['axis_angle']) < .025
            or fit['scores'].get('symmetry',0) < .95):
        return None
    radius = np.asarray(fit['profile_radius']).copy()
    if kind == 'CYLINDER':
        inset = max(1, len(radius)//20)
        radius[:]=float(np.quantile(radius[inset:-inset],.2))
    fit = dict(fit, profile_radius=radius, profile_center=np.zeros_like(radius))
    h,w = mask.shape; scale=max(h,w)
    yy,xx = np.indices(mask.shape, dtype=float)
    dx=(xx+.5-fit['center_uv'][0]*w)/scale
    dy=(yy+.5-fit['center_uv'][1]*h)/scale
    co,si=np.cos(fit['axis_angle']),np.sin(fit['axis_angle'])
    across,along=co*dx+si*dy,-si*dx+co*dy
    core=mask & (np.abs(across)<=np.interp(along,fit['profile_t'],radius))
    if core.sum()<mask.sum()*.8:
        return None
    return core,fit


def curve_shell(mesh,mask,width,height,ratio,cores=()):
    """Give an explicitly spherical outer ring curvature without closing alpha holes."""
    y,x=np.nonzero(mask)
    low=np.array((x.min()/mask.shape[1],y.min()/mask.shape[0]))
    high=np.array(((x.max()+1)/mask.shape[1],(y.max()+1)/mask.shape[0]))
    center=((low+high)/2-.5)*[width,height];half=(high-low)*[width,height]/2
    if not .85<half[0]/half[1]<1.15:return False
    projected=np.column_stack(((x+.5)/mask.shape[1]-.5,(y+.5)/mask.shape[0]-.5))*[width,height]
    q=(projected-center)/half
    angles=np.clip(((np.arctan2(q[:,1],q[:,0])+np.pi)/(2*np.pi)*64).astype(int),0,63)
    outer=np.zeros(64);np.maximum.at(outer,angles,np.linalg.norm(q,axis=1))
    if np.count_nonzero(outer>.88)<60 or np.median(abs(outer-1))>.06:return False
    vertices=np.array(mesh['vertices'],copy=True)
    rho=((vertices[:,0]-center[0])/half[0])**2+((vertices[:,1]-center[1])/half[1])**2
    depth=half[0]*np.sqrt(np.maximum(0,1-rho))*ratio
    weight=np.ones(len(vertices));offset=np.zeros(len(vertices))
    for core in cores:
        points=np.asarray(core['vertices'])
        core_center=(points[:,:2].min(0)+points[:,:2].max(0))/2
        core_radius=np.ptp(points[:,:2],axis=0)/2
        distance=np.linalg.norm((vertices[:,:2]-core_center)/np.maximum(core_radius,1e-8),axis=1)
        blend=np.clip((distance-1.05)/.3,0,1);blend=blend*blend*(3-2*blend)
        weight=np.minimum(weight,blend)
        shift=half[0]*.3*ratio
        offset=np.maximum(offset,(1-blend)*shift)
        # The separate inner ball stays visible inside the cut, rather than
        # turning its leftover alpha rim into a deep tube around it.
        core['vertices'][:,2]+=shift
    vertices[:,2]=np.sign(vertices[:,2])*np.maximum(abs(vertices[:,2]),depth*weight)+offset
    mesh['vertices']=vertices
    return True


def build_parts(analysis, values, width, height, local_builder):
    plan = plan_parts(analysis, values['kind'])
    if plan is None:
        return None
    meshes, records = [], []
    part_budget = min(12000, 24000 // len(plan['parts']))
    for part in plan['parts']:
        fit = part['analysis']
        mesh = build_body(fit, width=width, height=height, max_vertices=part_budget,
            segments=values['segments'], edge_length=values['edge_length'],
            depth_ratio=values['depth_ratio'], rotation=values['rotation'],
            open_top=values['open_top'] if part['kind'] != 'SPHERE' else False,
            wall_thickness=values['wall_thickness'], preserve_profile=part['kind'] != 'SPHERE')
        meshes.append(mesh)
        records.append(dict(id=part['id'], kind=part['kind'], requested_kind=values['kind'],
            resolved_kind=part['kind'], mask_hash=mask_id(part['mask'], part['kind']), status='fitted',
            axis_angle=fit['axis_angle'], center_uv=list(fit['center_uv']),
            profile_t=np.asarray(fit['profile_t']).tolist(), profile_radius=np.asarray(fit['profile_radius']).tolist(),
            profile_digest=hashlib.sha256(np.asarray(fit['profile_radius'], '<f8').tobytes()).hexdigest()))
    remaining = plan['remaining']
    if remaining.any():
        # Add a one-pixel overlap only inside the original foreground. Closed
        # attachment shells meet inside the core, never across a real opening.
        pad = np.pad(remaining, 1)
        overlap = (pad[1:-1, :-2] | pad[1:-1, 2:] | pad[:-2, 1:-1] | pad[2:, 1:-1] | remaining)
        attachment = overlap & plan['source_mask']
        local=local_builder(attachment, width, height, values)
        curved=values['kind']=='SPHERE' and curve_shell(local,plan['source_mask'],width,height,values['depth_ratio'],meshes)
        meshes.append(local)
        records.append(dict(id=mask_id(remaining, 'LOCAL'), kind='LOCAL', requested_kind=values['kind'],
            resolved_kind='LOCAL', mask_hash=mask_id(remaining, 'LOCAL'), status='preserved', curved_shell=bool(curved),
            reason='孔洞或非旋转附件保留局部体积'))
    vertices, faces, uv, surface, part_tags = [], [], [], [], []
    offset = 0
    for index, mesh in enumerate(meshes):
        vertices.extend(mesh['vertices']); uv.extend(mesh['uv']); surface.extend(mesh['surface'])
        faces.extend(tuple(int(v) + offset for v in face) for face in mesh['faces'])
        part_tags.extend([index] * len(mesh['faces']))
        offset += len(mesh['vertices'])
    if offset > 32768:
        raise ValueError('分件网格超过顶点预算，请增大边长')
    result = dict(vertices=np.asarray(vertices), uv=np.asarray(uv), faces=faces,
        surface=np.asarray(surface, np.int32), part_tags=np.asarray(part_tags, np.int32),
        stats=dict(vertices=offset, faces=len(faces), kind=values['kind'], parts=len(records)), warnings=[])
    joined = dict(analysis, resolved_kind=values['kind'], fallback=False, requires_local_geometry=False,
        reason='', warnings=[], parts=dict(version=1, source_hash=plan['source_hash'], items=records),
        auto_form=dict(strategy='PARTS', body_kind=values['kind'], reason='主体分件构建，附件保留原轮廓',
                       version=3, features=dict(fitted=len(plan['parts']), preserved=int(remaining.any()))))
    return result, dict(applied=False, components=True), joined
