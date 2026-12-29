"""Keep a segmented exterior vehicle behind independently observed foreground people."""
import numpy as np

if __package__:
    from . import previs_source_joints, previs_vehicle_framing as framing, set_parts
else:
    import previs_source_joints, previs_vehicle_framing as framing, set_parts


def _mesh(row):
    vertices, faces = set_parts.geometry(row['set_part']['id'], row['size'], row['set_part'].get('quarter_turn', 0))
    vertices = framing._rotate(np.asarray(vertices), row['rotation'][2])
    triangles = [(face[0], face[i], face[i+1]) for face in faces for i in range(1, len(face)-1)]
    return vertices, np.asarray(triangles)


def _depths(world, triangles, xy, cam, K):
    """Depth of the first mesh triangle at each measured pixel, in camera units."""
    loc = ((world-cam[:3, 3]) @ cam[:3, :3]) * [1., -1., -1.]
    tri = loc[triangles]
    a, u, v = tri[:, 0], tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
    normal = np.cross(u, v)
    rays = np.column_stack(((xy-K[:2, 2])/K[[0, 1], [0, 1]], np.ones(len(xy))))
    denom = rays @ normal.T
    numer = np.einsum('ij,ij->i', a, normal)
    z = np.divide(numer, denom, out=np.full_like(denom, -1.), where=abs(denom)>1e-10)
    distance = rays[:, None, :]*z[:, :, None]-a
    uu = np.sum(u*u, axis=1)
    vv = np.sum(v*v, axis=1)
    uv = np.sum(u*v, axis=1)
    du = np.einsum('ptj,tj->pt', distance, u)
    dv = np.einsum('ptj,tj->pt', distance, v)
    area = uu*vv-uv*uv
    b = vv*du-uv*dv
    c = uu*dv-uv*du
    hit = (z>.04) & (area>1e-12) & (b>=0) & (c>=0) & (b+c<=area)
    return np.where(hit, z, np.inf).min(1)


def _locations(row, frames):
    knots = row.get('sample_vehicle_locations')
    if not knots:
        return np.tile(row['location'], (len(frames), 1))
    time, centers = zip(*knots)
    return np.column_stack([np.interp(frames, time, col) for col in np.asarray(centers).T])


def _body_screen(body,cam,K,size):
    # Sample the projected thickness of a head, trunk and two bent arms. Measuring
    # the regions between joint centers also tests the contour of a lifted sleeve.
    shoulders=body[[16,17]]
    hip=body[0]
    samples=[(body[15]+.06*cam[:3,1],.13)]
    for t in (.0,.33,.66,1.):
        for side in (.0,.5,1.):
            shoulder=shoulders[0]*(1-side)+shoulders[1]*side
            axis=shoulder*(1-t)+(hip+(shoulder-shoulders.mean(0))*.65)*t
            samples.append((axis,.10))
    for shoulder,elbow,hand in ((16,18,20),(17,19,21)):
        for a,b in ((shoulder,elbow),(elbow,hand)):
            for t in (.0,.5,1.):
                samples.append(((1-t)*body[a]+t*body[b],.075))
    centers=np.asarray([p for p,_ in samples])
    radii=np.asarray([r for _,r in samples])
    z=-(centers-cam[:3,3])@cam[:3,2]
    uv=framing._project(centers,cam,K)
    stencil=np.array([[0.,0.],[-1.,0.],[1.,0.],[0.,-1.],[0.,1.]])
    xy=uv[:,None,:]+stencil[None,:,:]*(radii/np.maximum(z,.05))[:,None,None]*K[[0,1],[0,1]]
    near=np.broadcast_to((z+.08)[:,None],xy.shape[:2])
    points=np.dstack((xy,near)).reshape(-1,3)
    return points[(points[:,2]>.10)&(points[:,:2]>=0).all(1)&(points[:,:2]<size).all(1)]


def clear_vehicle_people(row, track, shot, person_geometry, cameras, K, floor, size, fps, *, people=None):
    """Return a new vehicle row only when source joints establish a depth conflict."""
    import cv2
    no_change = {'changed': False}
    if (row.get('source') != 'stock_vehicle_mask_fit' or not person_geometry
            or shot.get('driving_interior') or shot.get('cabin_partition')):
        return row, no_change
    K = np.broadcast_to(K, (len(cameras), 3, 3))
    lo, hi = row.get('sample_range', (0, len(cameras)))
    views = {v['frame']:v for v in track['views'] if lo<=v['frame']<hi and len(v.get('outline', []))>=3}
    if len(views)<3:
        return row, no_change
    vertices, triangles = _mesh(row)
    centers = _locations(row, np.arange(len(cameras)))
    w, h = size
    targets = {}
    screens = {}
    exposures = sorted(views)
    sample_frames = set(exposures) | {(a+b)//2 for a,b in zip(exposures,exposures[1:])}
    for actor, indices, positions in person_geometry:
        source = previs_source_joints.observations(shot, actor, size, fps)[indices, :13]
        # The COCO face samples share the head depth; arms and hips keep their own.
        body = positions[:, [15,15,15,15,15,16,17,18,19,20,21,1,2]]
        conflicts = []
        samples = {}
        for j, frame in enumerate(indices):
            if not lo<=frame<hi:
                continue
            valid = source[j,:,2]>=.58
            if valid[:11].sum()<3:
                continue
            depth = -(body[j]-cameras[frame,:3,3])@cameras[frame,:3,2]
            if np.any(depth[valid]<=.10):
                continue
            if frame in sample_frames:
                samples[frame] = _body_screen(positions[j], cameras[frame], K[frame], size)
            if frame not in views:
                continue
            contour = np.array(views[frame]['outline'], np.float32)
            # An occluded joint inside the measured vehicle is not foreground evidence.
            xy = source[j,:,:2]
            clear = np.array([cv2.pointPolygonTest(contour, tuple(map(float,p)), True)<-.006*h for p in xy])
            selected = np.flatnonzero(valid & clear)
            if not len(selected):
                continue
            surface = _depths(vertices+centers[frame], triangles, xy[selected], cameras[frame], K[frame])
            hit = selected[surface < depth[selected]+.025]
            if len(hit):
                conflicts.append((int(frame), hit.tolist()))
        regions = {max(4,joint) for _,ids in conflicts for joint in ids}
        if len(conflicts)>=2 and len(regions)>=2:
            targets[str(actor['id'])] = conflicts
            for frame, rays in samples.items():
                screens.setdefault(frame, []).append(rays)
    if not targets:
        return row, no_change
    # Candidate visibility is tested only along rays occupied by a source-confirmed
    # actor. The distant side of the person and an unrelated near corner of the
    # vehicle need not be separated in world depth.
    at = sorted(screens)
    forward = np.median(-cameras[at,:2,2], axis=0)
    length = np.linalg.norm(forward)
    if length<.55:
        return row, no_change
    forward = np.r_[forward/length, 0.]
    lateral = np.array([forward[1], -forward[0], 0.])
    pos = np.asarray(row['location'])
    pivot = np.median(cameras[at,:3,3], axis=0)
    shape = (72, max(64, round(72*w/h)))
    masks = {f:framing._mask(v['outline'], size, shape) for f,v in views.items()}
    asset = set_parts.catalog()[row['set_part']['id']]
    dims = np.asarray(asset['dimensions'])
    parts = [np.asarray(piece['vertices'])-[0,0,dims[2]/2] for piece in asset['meshes']]
    initial = row['size'][0]/dims[0]
    # Mask agreement selects a ground-aligned solution along the ambiguity between
    # physical vehicle size and depth. Score only pixels not covered by people.
    known = {f:np.ones(shape,np.uint8) for f in views}
    for f, mask in known.items():
        sample=round(f*(people or {}).get('fps',fps)/fps)
        for actor in (people or {}).get('tracks',()):
            for run in actor.get('runs',()):
                if run['first']<=sample<run['end']:
                    box=np.asarray(run['boxes'][sample-run['first']])[:4]
                    x,y,xx,yy=np.rint(box*np.tile([shape[1]/w,shape[0]/h],2)).astype(int)
                    cv2.rectangle(mask,(x,y),(xx,yy),0,-1)
        mask |= masks[f]
    def agreement(cnew,scale,frames):
        scores=[]
        for f in frames:
            proj=framing._silhouette(parts,cnew[f],row['rotation'][2],cameras[f],K[f],size,shape,initial*scale)
            scores.append(framing._overlap(masks[f] & known[f],proj & known[f]))
        return float(np.median(scores))
    exposures=sorted(masks)
    held=exposures[1::3]
    train=[f for f in exposures if f not in held]
    before = agreement(centers,1.,held)
    # A measured pickup remains a production-sized pickup. Search translations
    # in the ground plane at each plausible stock scale, including sideways exits.
    candidates=[]
    radius=max(row['size'][:2])
    for physical_scale in (.85,.95,1.05,1.15,1.25):
        scale=physical_scale/initial
        grounded=pivot+(centers-pivot)*scale
        grounded[:,2]=floor-scale*vertices[:,2].min()
        for back in np.linspace(0.,.82*radius,12):
            for side in (-.17,-.085,0.,.085,.17):
                proposed=grounded+back*forward+side*radius*lateral
                score=agreement(proposed,scale,train)
                rank=score-.018*abs(physical_scale-1.)-.010*back/radius
                candidates.append((rank,scale,proposed))
    best=None
    # Assess candidates in mask-fit order. Any car behind the whole observed
    # silhouette on train and intervening exposures is preferable to a better
    # outline that cuts into a person's visible body.
    for rank,scale,proposed in sorted(candidates,key=lambda r:-r[0]):
        if best is not None and best[0]>=1.-1e-9:
            break
        visible=1.
        for f in at:
            world=vertices*scale+proposed[f]
            for samples in screens[f]:
                if len(samples):
                    front=_depths(world,triangles,samples[:,:2],cameras[f],K[f])
                    visible=min(visible,float(np.mean(front>samples[:,2])))
            if best is not None and visible<=best[0]:
                break
        if best is None or visible>best[0]:
            best=(visible,rank,scale,proposed)
    visible,_,scale,cnew=best
    score=agreement(cnew,scale,held)
    if visible<.94 or score<.12:
        return row,dict(no_change,reason='insufficient_foreground_or_vehicle_evidence',
                        visible=round(visible,3),proposed_mask_iou=round(score,3))
    offset = cnew[0]-scale*centers[0]
    result=dict(row,location=(scale*pos+offset).tolist(),size=(np.asarray(row['size'])*scale).tolist())
    if row.get('sample_vehicle_locations'):
        result['sample_vehicle_locations']=[[f,cnew[f].tolist()] for f,_ in row['sample_vehicle_locations']]
    detail=dict(changed=True,scale=float(scale),old_mask_iou=round(before,3),mask_iou=round(score,3),
                actors=targets,ground=float(floor),held_out_frames=held,protected_ray_fraction=round(visible,4))
    return result,detail
