"""Conservative local depth-to-primitives fit; no new generative model."""
import json
from pathlib import Path
import numpy as np
try:
    from .blockout_spec import SCHEMA, primitive, validate
except ImportError:
    from blockout_spec import SCHEMA, primitive, validate


def exclusion(man, frame, fps, w, h):
    import cv2
    mask=np.ones((h,w),np.uint8)
    for track in man.get('tracks',[]):
        f=round(frame/fps*man['fps'])
        for run in track['runs']:
            if run['first']<=f<run['end']:
                x1,y1,x2,y2=np.array(run['boxes'][f-run['first']],float)[:4]
                cv2.rectangle(mask,(int(x1-10),int(y1-10)),(int(x2+10),int(y2+10)),0,-1)
    return mask


def doorway(image, known):
    """Suggest a visible vertical opening from long image edges; not semantics."""
    import cv2
    h,w=image.shape[:2]
    edges=cv2.Canny(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),45,100)
    edges[~known]=0
    lines=cv2.HoughLinesP(edges,1,np.pi/180,25,minLineLength=h*.25,maxLineGap=h*.08)
    vertical=[]
    for x1,y1,x2,y2 in ([] if lines is None else lines[:,0]):
        if abs(x2-x1)<max(4,abs(y2-y1)*.1):vertical.append(((x1+x2)/2,min(y1,y2),max(y1,y2)))
    best=None
    for a in vertical:
        for b in vertical:
            width=b[0]-a[0];top=max(a[1],b[1]);bottom=min(a[2],b[2]);height=bottom-top
            if not .18*w<width<.95*w or height<h*.5 or top>h*.35 or bottom<h*.72:continue
            score=height+width*.25-(abs((a[0]+b[0])/2-w/2)*.18)
            if best is None or score>best[0]:best=(score,[a[0],top,b[0],bottom])
    return best[1] if best else None


def _sample_frames(capture, frames, cancel):
    import cv2
    previous = None
    for index, frame in enumerate(frames):
        cancel()
        frame = int(frame)
        # Repeated seeking decodes the same GOP many times on nearby samples.
        if (previous is None or not 0 < frame-previous <= 24 or
                not all(capture.grab() for _ in range(frame-previous-1))):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        previous = frame if ok else None
        if ok:
            yield index, frame, image


def _clip_surface(vertices, near=.05):
    clipped = []
    for previous, current in zip(np.roll(vertices, 1, axis=0), vertices):
        if (previous[2] >= near) != (current[2] >= near):
            ratio = (near-previous[2]) / (current[2]-previous[2])
            clipped.append(previous + ratio*(current-previous))
        if current[2] >= near:
            clipped.append(current)
    return np.asarray(clipped)


def _surface_colors(rows, samples, cameras, intrinsics, cancel, *, anchor_frame, silhouettes):
    """Use only visible, depth-supported pixels from the source exposures."""
    import cv2
    from scipy.spatial.transform import Rotation
    try:from .blockout_spec import mesh_parts
    except ImportError:from blockout_spec import mesh_parts
    if len(samples) < 2 or len(rows) > 60:
        return {}
    faces = []
    for row in rows:
        rotation = Rotation.from_euler('xyz',row.get('rotation',[0,0,0])).as_matrix()
        for _, vertices, polygons in mesh_parts({'size':[1,1,1], **row}):
            world = np.asarray(vertices)@rotation.T + row.get('location',[0,0,0])
            faces.extend((row['id'], world[list(polygon)]) for polygon in polygons)
    colors = {}
    anchor = cameras[anchor_frame]
    anchor_K = intrinsics if intrinsics.ndim==2 else intrinsics[anchor_frame]
    for i in np.linspace(0,len(samples)-1,min(len(samples),5),dtype=int):
        cancel()
        frame,image,measured,known = samples[i]
        camera = cameras[frame]
        K = intrinsics if intrinsics.ndim==2 else intrinsics[frame]
        stationary = (np.linalg.norm(camera[:3,:3]-anchor[:3,:3]) < .035
                      and np.linalg.norm(camera[:3,3]-anchor[:3,3]) < .08
                      and abs(K[0,0]-anchor_K[0,0]) < .015*anchor_K[0,0])
        h,w = measured.shape
        yy,xx = np.mgrid[:h,:w]
        rays = np.stack((xx,yy,np.ones_like(xx)),axis=-1) @ np.linalg.inv(K).T
        observed = rays * np.where(known,measured,np.nan)[:,:,None]
        dy,dx = np.gradient(observed,axis=(0,1))
        surface = np.cross(dx,dy)
        surface /= np.maximum(np.linalg.norm(surface,axis=2,keepdims=True),1e-8)
        nearest = np.full((h,w), np.inf)
        owner = np.full((h,w),-1,dtype=int)
        aligned = np.zeros((h,w),dtype=bool)
        for j,(_,face) in enumerate(faces):
            points = (face-camera[:3,3]) @ camera[:3,:3] * [1.,-1.,-1.]
            normal = np.cross(points[1]-points[0],points[2]-points[0])
            vertices = _clip_surface(points)
            if len(vertices)<3 or np.linalg.norm(normal)<1e-9:
                continue
            uv = (vertices @ K.T)[:,:2]/vertices[:,2,None]
            uv = np.round(uv).clip(-20000,20000).astype('int32')
            mask = np.zeros((h,w),dtype='uint8')
            cv2.fillPoly(mask,[uv],1)
            take = np.nonzero(mask & known)
            if not len(take[0]):
                continue
            with np.errstate(divide='ignore',invalid='ignore'):
                depth = (normal @ points[0]) / (rays[take] @ normal)
            update = (depth>.05) & (depth<nearest[take])
            at = tuple(t[update] for t in take)
            nearest[at] = depth[update]
            owner[at] = j
            aligned[at] = np.abs(surface[at] @ (normal/np.linalg.norm(normal))) >= .72
        supported = aligned & (np.abs(nearest-measured) <= .20+.20*measured)
        for row in rows:
            if (row.get('color_keys') or row.get('tone_samples') or row.get('backlit')
                    or row.get('swing') or row.get('sample_swing') or row['kind']=='MIRROR'):
                continue
            indices = [j for j,(key,_) in enumerate(faces) if key==row['id']]
            region = silhouettes.get(row['id']) if stationary else None
            # A source-derived silhouette can be pushed back to clear people.
            # Use its actual image support when the view itself is stationary.
            covered = region & known if region is not None else supported & np.isin(owner,indices)
            mask = cv2.erode(covered.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
            pixels = image[mask,::-1]/255.
            if len(pixels)<32:
                continue
            median = np.median(pixels,axis=0)
            if (np.linalg.norm(pixels-median,axis=1)<.22).mean() >= .60:
                colors.setdefault(row['id'],[]).append((frame,median))
    evidence = {}
    for row in rows:
        readings = colors.get(row['id'],[])
        if len(readings)<2:
            continue
        values = np.asarray([rgb for _,rgb in readings])
        rgb = np.median(values,axis=0)
        if np.max(np.linalg.norm(values-rgb,axis=1)) > .24:
            continue
        luma = float(rgb @ [.2126,.7152,.0722])
        if luma < .07:
            continue
        if luma<.30:
            rgb = np.clip(rgb * min(1.75,max(1., .30/max(luma,.06))), .045, .90)
        row['color'] = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4).tolist()
        evidence[row['id']] = [f for f,_ in readings]
    return evidence


def _clear_silhouette(center, vertices, cameras, limits, reference):
    """Put a coarse wall behind actor depth in every observed camera frame.

    Move horizontally so its grounded base remains fixed in height. When a
    camera reverses and no finite common placement exists, omit the proxy.
    """
    observed=np.isfinite(limits)&(limits>0)
    if not np.any(observed):return np.asarray(center),0.
    cameras=cameras[observed];limits=limits[observed]
    forward=-cameras[:,:3,2]
    world=np.asarray(vertices)+center
    near=np.min(np.einsum('vi,ti->tv',world,forward),axis=1)-np.einsum('ti,ti->t',cameras[:,:3,3],forward)
    deficit=limits-near
    if np.max(deficit)<=1e-7:return np.asarray(center),0.
    direction=-np.asarray(reference[:3,2]).copy();direction[2]=0.
    length=np.linalg.norm(direction)
    if length<1e-6:return None,0.
    direction/=length
    gain=forward@direction;moving=gain>1e-6;opposing=gain<-1e-6
    if np.any((abs(gain)<=1e-6)&(deficit>1e-7)):return None,0.
    lower=max(0.,float(np.max(deficit[moving]/gain[moving])) if moving.any() else 0.)
    upper=min(80.,float(np.min(deficit[opposing]/gain[opposing])) if opposing.any() else 80.)
    if lower>upper or np.any(near+gain*lower<limits-1e-6):return None,0.
    return np.asarray(center)+direction*lower,lower


def _cover_camera_ground(ground, cameras, matrices, width, height):
    """Extend the reference slab across the foreground of each shot camera."""
    center = np.array(ground['location'][:2])
    half = np.array(ground['size'][:2]) / 2
    low, high = center-half, center+half
    floor = ground['location'][2] + ground['size'][2]/2
    corners = np.array([[0,0,1], [width,0,1], [width,height,1], [0,height,1]])
    inverse = np.linalg.inv(matrices)
    rays = (corners @ inverse.swapaxes(-1,-2)) * [1,-1,-1]
    rays = rays @ cameras[:,:3,:3].transpose(0,2,1)
    origins = cameras[:,:3,3]
    elevation = origins[:,2] - floor
    down = -rays[:,:,2]
    visible = (elevation > .02) & (down.max(1) > 0)
    if not visible.any():
        return
    # Clip grazing rays to a backdrop distance. Include the far endpoints
    # of the upper rays too, so a panning camera cannot expose side edges.
    # Looking straight down, only the true plane intersections are needed.
    far = np.maximum(12*elevation, np.linalg.norm(high-low))
    far = np.minimum(far, elevation / np.maximum(down.min(1), 1e-8))
    endpoints = origins[:,None,:2] + rays[:,:,:2]*far[:,None,None]
    footprint = np.vstack([origins[visible,:2], endpoints[visible].reshape(-1,2)])
    low = np.minimum(low, footprint.min(0)-.25)
    high = np.maximum(high, footprint.max(0)+.25)
    ground['location'][:2] = ((low+high)/2).tolist()
    ground['size'][:2] = (high-low).tolist()


def fit_shot(video, depth, cameras, K, scale, fps, man=None, mode='AUTO', floor=None, cancel=lambda:None, background_depth=0., actor_points=(), actor_depth_limits=None, focal_track=None, enhanced=True, actor_tracks=(), cabin=False, source_shot=None, layout=None, opening_context=None, outdoor_detail=False):
    import cv2
    automatic = mode == 'AUTO'
    h,w=map(int,depth['original_hw']);gw=320;gh=round(h/w*gw)
    sk=K.copy();sk[0]*=gw/w;sk[1]*=gh/h
    depths=depth['depth']
    confidences=depth.get('depth_conf')
    try:from . import previs_exterior
    except ImportError:import previs_exterior
    exterior = previs_exterior.is_open_ground(layout)
    stack=(source_shot or {}).get('stack_contact') if automatic and enhanced else None
    if stack:
        try:from .blockout_library_fit import _exclude_stack
        except ImportError:from blockout_library_fit import _exclude_stack
        if not _exclude_stack((),stack):
            stack=None
    cap=cv2.VideoCapture(str(video));samples=[];colors_upper=[];quality={}
    try:
        for di,frame,image in _sample_frames(cap,depth['indices'],cancel):
            image=cv2.resize(image,(gw,gh));z=cv2.resize(depths[di].astype('f4'),(gw,gh))*scale
            known=cv2.resize(exclusion(man or {},frame,fps,w,h),(gw,gh),interpolation=cv2.INTER_NEAREST)>0
            if stack:
                _exclude_stack([(frame,None,known)],stack)
            if exterior:
                colors_upper.append((int(frame),image,None,known.copy()))
            valid_depth=np.isfinite(z)&(z>.05)
            if confidences is not None:
                conf=cv2.resize(confidences[di].astype('f4'),(gw,gh))
                valid=np.isfinite(conf)
                valid_depth &= valid
                if valid.any():
                    valid_depth &= conf>=np.percentile(conf[valid],20)
            known &= valid_depth
            quality[int(frame)] = valid_depth
            samples.append((int(frame),image,z,known))
    finally:cap.release()
    if not samples:raise ValueError('没有可用背景观测')
    sky=previs_exterior.upper_palette(colors_upper) if exterior else None
    # Prefer an unobstructed sample; all output objects are static in world space.
    frame,image,z,known=max(samples,key=lambda s:int(s[3].sum()))
    if not np.any(known):
        # The shot decoded successfully, but the actors or invalid depth
        # covered every background pixel. Only place a reference floor.
        points=np.asarray(actor_points,dtype=float)
        if points.size:
            xy=points[:,:2]
            center=(xy.min(axis=0)+xy.max(axis=0))/2
            size=np.maximum(np.ptp(xy,axis=0)+2.,4.)
        else:
            cam=cameras[min(frame,len(cameras)-1)]
            center=cam[:2,3]-2*cam[:2,2]
            size=[4.,4.]
        reference='actor ground' if floor is not None else 'approximate camera height'
        if floor is None:floor=float(np.median(cameras[:,2,3]))-1.6
        ground=primitive('BOX','地面',location=[*center,floor-.06],size=[*size,.12],color=[.52,.53,.54])
        _cover_camera_ground(ground,cameras,K if focal_track is None else focal_track,w,h)
        summary=dict(mode='GROUND_ONLY',sample_frame=frame,known_fraction=0.,grounded=True,
                     semantic_model=False,support_reference=reference,warning='背景无有效观测，仅保留参考地面')
        if sky:summary['world_background_color']=sky
        return [ground],summary
    if mode in {'DOOR','MIRROR'}:
        candidates=[(s,doorway(s[1],s[3])) for s in samples]
        candidates=[(s,b) for s,b in candidates if b]
        if candidates:frame,image,z,known=max(candidates,key=lambda pair:(pair[1][2]-pair[1][0])*(pair[1][3]-pair[1][1]))[0]
    cam=cameras[min(frame,len(cameras)-1)]
    yy,xx=np.mgrid[:gh,:gw];rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(sk).T
    points=(rays*z[:,:,None]*[1,-1,-1])@cam[:3,:3].T+cam[:3,3]
    rgb=image[:,:,::-1]/255.;green=(rgb[:,:,1]>rgb[:,:,0]*1.09)&(rgb[:,:,1]>rgb[:,:,2]*1.04)&(rgb[:,:,1]>.12)&known
    green[:int(gh*.12)]=False
    opening=doorway(image,known)
    if mode=='AUTO':mode='SLOPE' if green.sum()>gw*gh*.045 else 'BOX'
    objs=[];evidence=dict(sample_frame=frame,mode=mode,known_fraction=float(known.mean()),semantic_model=False)
    if sky:evidence['world_background_color']=sky
    p=points[known];lo=np.percentile(p,3,axis=0);hi=np.percentile(p,97,axis=0)
    extent=max(2.,min(80.,float(np.linalg.norm(hi-lo))))
    if floor is None:
        bottom=points[known&(yy>gh*.72)]
        floor=float(np.percentile(bottom[:,2],15)) if len(bottom)>30 else float(lo[2])
    # Flat support proxy referenced to the accepted character floor.
    xy=np.clip((lo[:2]+hi[:2])/2,-1000,1000)
    objs.append(primitive('BOX','地面',location=[*xy,floor-.06],size=[extent*1.5,extent*1.5,.12],color=[.52,.53,.54]))
    def unproject(u,v,d):
        q=np.linalg.inv(sk)@np.array([u,v,1.]);return (q*d*[1,-1,-1])@cam[:3,:3].T+cam[:3,3]
    # Camera right/up axes permit perspective-fit objects without changing cameras.
    right=cam[:3,0];up=cam[:3,1];back=cam[:3,2]
    unverified_panels=set()
    silhouette_colors={}
    wide_green=False
    open_terrain = (mode=='SLOPE' and isinstance(layout,dict)
                    and layout.get('setting')=='outdoor' and layout.get('ceiling')=='open')
    if mode in {'SLOPE','BOX'}:
        try:from .blockout_shapes import silhouettes,extruded_polygon
        except ImportError:from blockout_shapes import silhouettes,extruded_polygon
        roots=np.asarray(actor_points,dtype=float).reshape(-1,3)
        if len(roots):
            distances=-(roots-cam[:3,3])@cam[:3,2]
            visible=distances[np.isfinite(distances)&(distances>0)]
            if len(visible):background_depth=max(background_depth,float(visible.max())+1.5)
        limits=actor_depth_limits
        if limits is None:
            # Direct callers without frame-aligned bodies use all supplied
            # actor positions as a conservative envelope for each camera.
            limits=np.full(len(cameras),-np.inf)
            for ci,camera in enumerate(cameras):
                distances=-(roots-camera[:3,3])@camera[:3,2]
                visible=distances[np.isfinite(distances)&(distances>0)]
                if len(visible):limits[ci]=float(visible.max())+1.5
        limits=np.asarray(limits,dtype=float)
        omitted=0;shifted=0;max_shift=0.
        ridge = None
        if (automatic and enhanced and layout and layout.get('setting')=='outdoor'
                and layout.get('space')=='open_ground' and layout.get('far_boundary')=='continues'
                and {'horizon','mountains','mountain','hills'}.intersection(layout.get('landmarks',()))):
            try:from .blockout_shapes import terrain_backdrop
            except ImportError:from blockout_shapes import terrain_backdrop
            ridge = terrain_backdrop(samples,cameras,K if focal_track is None else focal_track,
                                     (w,h),max(background_depth+2.,float(np.percentile(z[known],75))),floor)
        if ridge:
            center,verts,faces,check = ridge
            objs.append(primitive('HULL','远山轮廓',location=center,vertices=verts,faces=faces,color=[.38,.43,.45]))
            evidence['open_skyline'] = check
        static_known=known
        if stack:
            # Static proxies persist for the whole shot. A now empty space
            # into which the measured prop will move cannot be a solid panel.
            static_known=known.copy()
            _exclude_stack([(len(cameras)-1,None,static_known)],stack)
        for shape in silhouettes(image,static_known,detailed=enhanced):
            if evidence.get('open_skyline') and shape['name'] in {'背景占位','远景轮廓'}:
                continue
            mask=shape['mask']&static_known
            if mask.sum()<20:continue
            has_plane=True
            if open_terrain and shape['name']=='背景占位':
                surface=points[mask]
                surface=surface[::max(1, len(surface)//400)]
                center_plane=np.median(surface,axis=0)
                _, _, axes=np.linalg.svd(surface-center_plane,full_matrices=False)
                normal=axes[-1]
                residual=np.abs((surface-center_plane)@normal)
                range_m=float(np.median(z[mask]))
                has_plane=abs(normal[2])<=.30 and np.percentile(residual,85)<=max(.035,.012*range_m)
            distance=max(float(np.median(z[mask])),float(background_depth))
            if background_depth and shape['name']=='远景轮廓':distance+=1.
            center,verts,faces=extruded_polygon(shape['polygon'],unproject,distance,back,max(.15,extent*.025),floor=floor)
            if max(v[2]+center[2] for v in verts)<=floor+.05:continue
            center,shift=_clear_silhouette(center,verts,cameras,limits,cam)
            if center is None:
                omitted+=1
                continue
            shifted+=shift>1e-7;max_shift=max(max_shift,shift)
            obj=primitive('HULL',shape['name'],location=center.tolist(),vertices=verts,faces=faces,color=shape['color'])
            if shape['name']=='远景轮廓' and np.ptp(np.asarray(shape['polygon'])[:,0])>.72*gw:
                wide_green=True
            if not has_plane:unverified_panels.add(obj['id'])
            elif automatic and enhanced:silhouette_colors[obj['id']]=mask
            objs.append(obj)
        evidence['silhouette_primitives']=len(objs)-1
        evidence.update(background_depth_min=float(background_depth),foreground_silhouettes_omitted=omitted,
                        silhouettes_shifted=int(shifted),maximum_horizontal_shift=float(max_shift),
                        actor_clearance='behind actor depth in every observed camera frame')
    elif mode in {'DOOR','MIRROR'}:
        if opening is None:
            evidence['warning']='未找到可靠门框；请添加门框占位后调整'
        else:
            x1,y1,x2,y2=opening
            d=float(np.median(z[known&(xx>max(0,x1-12))&(xx<min(gw,x2+12))]))
            center=unproject((x1+x2)/2,(y1+y2)/2,d)
            width=(x2-x1)/sk[0,0]*d;height=(y2-y1)/sk[1,1]*d
            # Align local X/right, Z/up, Y/back to the observed image plane.
            from scipy.spatial.transform import Rotation
            rotation=Rotation.from_matrix(np.column_stack([right,-back,up])).as_euler('xyz').tolist()
            size=np.array([width*1.12,.16*max(1,width),height*1.06])
            half_z=float(np.abs(Rotation.from_euler('xyz',rotation).as_matrix()[2])@(size/2));center[2]=floor+half_z
            objs.append(primitive(mode,'镜面占位' if mode=='MIRROR' else '门框',location=center.tolist(),rotation=rotation,size=size.tolist(),opening=[.86,.92],color=[.61,.61,.6]))
            evidence['opening_px']=[float(x*w/gw) for x in [x1,y1,x2,y2]]
    if enhanced and automatic and mode in {'SLOPE','BOX'}:
        try:from .blockout_structure import fit as fit_structure
        except ImportError:from blockout_structure import fit as fit_structure
        scaled=sk if focal_track is None else np.array(focal_track,copy=True)
        if focal_track is not None:
            scaled[...,0,:]*=gw/w
            scaled[...,1,:]*=gh/h
        try:from . import blockout_relief
        except ImportError:import blockout_relief
        structure_samples=blockout_relief.mask_graphics(samples)
        def fit_relief():
            # Confidence of monocular depth and visibility of the original
            # image are different measurements. A clear unoccluded rock edge
            # can have uncertain depth, especially at the sides of a dark shot.
            visible=[(t,img,z,cv2.resize(exclusion(man or {},t,fps,w,h),(gw,gh),
                                         interpolation=cv2.INTER_NEAREST)>0) for t,img,z,_ in samples]
            try:from . import previs_dim_camera,blockout_rock
            except ImportError:import previs_dim_camera,blockout_rock
            dark_samples=sum(np.median(im[::4,::4])<14 for _,im,_,_ in samples)
            cuts=previs_dim_camera.inner_cuts(video,cancel) if dark_samples>=max(2,len(samples)*.5) else []
            fallback=([],{})
            if not cuts:
                masks={t:mask for t,_,_,mask in blockout_relief.mask_graphics(visible)}
                def relief_neighbors():
                    offset=max(2,round(.10*fps));anchors={u[0] for u in samples}
                    choices=sorted({a+v for a in anchors for v in (-offset,offset) if 0<=a+v<len(cameras)}-anchors)
                    capture=cv2.VideoCapture(str(video))
                    try:
                        rows=[]
                        for _,t,image in _sample_frames(capture,choices,cancel):
                            mask=cv2.resize(exclusion(man or {},t,fps,w,h),(gw,gh),interpolation=cv2.INTER_NEAREST)>0
                            rows.append((t,cv2.resize(image,(gw,gh),interpolation=cv2.INTER_AREA),None,mask))
                        return blockout_relief.mask_graphics(rows)
                    finally:capture.release()
                fallback=blockout_relief.fit(structure_samples,cameras,scaled,background_depth,floor,masks,relief_neighbors)
                if fallback[0] or dark_samples<max(2,len(samples)*.55):
                    return fallback
            boundaries=[0,*cuts,len(cameras)]
            structures=[];references=[];segments=[]
            capture=cv2.VideoCapture(str(video))
            try:
                for lo,hi in zip(boundaries,boundaries[1:]):
                    section=blockout_relief.mask_graphics([s for s in samples if lo<=s[0]<hi])
                    masks={t:mask for t,_,_,mask in blockout_relief.mask_graphics([s for s in visible if lo<=s[0]<hi])}
                    seen={row[0] for row in section}
                    delta=max(2,round(fps*.16))
                    neighbors={t+d for t in seen for d in (-delta,delta) if lo<=t+d<hi}-seen
                    extra=[]
                    for _,t,image in _sample_frames(capture,sorted(neighbors),cancel):
                        mask=cv2.resize(exclusion(man or {},t,fps,w,h),(gw,gh),interpolation=cv2.INTER_NEAREST)>0
                        extra.append((int(t),cv2.resize(image,(gw,gh)),None,mask))
                    solids,ev=blockout_rock.fit(section,cameras,scaled,background_depth,masks,blockout_relief.mask_graphics(extra))
                    if not solids:
                        segments.append(dict(first=lo,end=hi,measured_solids=0));continue
                    t=ev['relief_frame'];intrinsics=scaled[t] if scaled.ndim==3 else scaled
                    if not cuts:
                        return solids,ev
                    for item in solids:item['sample_range']=[lo,hi]
                    references.append(dict(frame=t-lo,size=[gw,gh],world=cameras[t].tolist(),
                                           intrinsics=intrinsics.tolist(),objects=[item['id'] for item in solids]))
                    structures.extend(solids);segments.append(dict(first=lo,end=hi,**ev))
            finally:capture.release()
            if not structures:return fallback
            return structures,dict(kind='DARK_ROCK_VOLUMES',inner_cuts=cuts,segments=segments,screen_fits=references,
                                   measured_solids=sum(s['measured_solids'] for s in segments))
        try:from . import blockout_room,blockout_corridor
        except ImportError:import blockout_room,blockout_corridor
        indoor=blockout_room.interior(layout or {})
        structures,observations=[],{}
        if indoor and layout['space']=='hallway':
            # RGB walls can survive low depth confidence. Still exclude people, visible
            # text and logos before using converging wall bases as a metric constraint.
            indoor_views=blockout_relief.mask_graphics([(t,im,z,cv2.resize(exclusion(man or {},t,fps,w,h),(gw,gh),
                              interpolation=cv2.INTER_NEAREST)>0) for t,im,z,_ in samples])
            structures,observations=blockout_corridor.fit(indoor_views,cameras,scaled,floor,background_depth,
                                                          actor_points,layout=layout)
            if structures:
                try:from . import blockout_evidence_fit
                except ImportError:import blockout_evidence_fit
                def room_shell():
                    return blockout_room.complete(objs[:1],structure_samples,cameras,scaled,floor,
                            actor_depth_limits if actor_depth_limits is not None else background_depth,layout)
                measured,proof=blockout_evidence_fit.lane_surface(indoor_views,cameras,scaled,floor,layout,observations,room_shell)
                if measured:
                    structures,observations=measured,proof
        if not structures:
            structures,observations=fit_structure(structure_samples,cameras,scaled,floor,background_depth,video,cancel)
        # Dark nearly-flat depth and visible fixed overlays are insufficient
        # for a facade. Prefer measured low-relief surfaces when a roof or
        # post cannot be corroborated independently of the putative openings.
        if (structure_samples is not samples and 'facade_frame' in observations
                and not observations.get('rafters') and not observations.get('posts')):
            alternate,measure=fit_relief()
            if alternate:
                structures,observations=alternate,measure
        if not structures:
            try:from .blockout_passage import fit as fit_passage
            except ImportError:from blockout_passage import fit as fit_passage
            # Very dark interiors and backlit exits often have low depth
            # confidence. Keep the person exclusion for their RGB edges.
            views=[(t,im,d,cv2.resize(exclusion(man or {},t,fps,w,h),(gw,gh),
                                       interpolation=cv2.INTER_NEAREST)>0) for t,im,d,_ in samples]
            def extra_views(existing):
                frames=np.linspace(0,len(cameras)-1,min(23,len(cameras)),dtype=int)
                additional=[]
                capture=cv2.VideoCapture(str(video))
                try:
                    missing=[t for t in frames if t not in existing]
                    for _,t,image in _sample_frames(capture,missing,cancel):
                        mask=cv2.resize(exclusion(man or {},t,fps,w,h),(gw,gh),interpolation=cv2.INTER_NEAREST)>0
                        additional.append((t,cv2.resize(image,(gw,gh),interpolation=cv2.INTER_AREA),None,mask))
                finally:capture.release()
                return additional
            structures,observations=fit_passage(views,cameras,scaled,floor,background_depth,actor_points,extra_views,actor_tracks)
        if not structures:
            try:from . import blockout_cabin,blockout_corridor
            except ImportError:import blockout_cabin,blockout_corridor
            structures,observations=blockout_corridor.fit(views,cameras,scaled,floor,background_depth,actor_points)
            if not structures and cabin:
                def actor_protection(t):
                    active=cv2.resize(exclusion(man or {},t,fps,w,h),(gw,gh),interpolation=cv2.INTER_NEAREST)==0
                    z=actor_depth_limits[t] if actor_depth_limits is not None else None
                    return active, float(z) if z is not None and np.isfinite(z) else background_depth
                structures,observations=blockout_cabin.fit(samples,cameras,scaled,floor,background_depth,video=video,
                    cancel=cancel,actor_protection=actor_protection if (man or {}).get('tracks') else None)
        # A single static jamb can coexist with an independently observed swinging leaf.
        openings = observations.get('openings', [])
        one_jamb = (isinstance(openings, list) and len(openings) == 1
                    and openings[0].get('tone') == 'dark' and len(openings[0].get('edges', {})) == 1
                    and not observations.get('stack_samples'))
        if man and (not structures or one_jamb):
            try:from . import blockout_dim_opening
            except ImportError:import blockout_dim_opening
            measured, hinge_proof = blockout_dim_opening.fit(samples,video,man,cameras,scaled,floor,fps,cancel)
            if measured:
                structures, observations = measured, hinge_proof
        if not structures:
            try:from . import blockout_lattice
            except ImportError:import blockout_lattice
            structures,observations=blockout_lattice.fit(samples,cameras,scaled,floor,background_depth,video,cancel)
        if not structures:
            structures,observations=fit_relief()
        if structures and indoor and actor_tracks:
            # A semantic hallway can also mean an open hall. Keep the support
            # and complete the room from depth if both fitted sides cut the cast.
            conflict=blockout_corridor.incompatible_cast(observations,actor_tracks,fps)
            if conflict:
                evidence['corridor_cast_conflict_frames']=int(conflict)
                structures,observations=[],{}
        if structures:
            observed_frame=next((observations[k] for k in ('panel_frame','seating_frame','lattice_frame','relief_frame') if k in observations),None)
            if observed_frame is not None:
                effective_k=scaled[observed_frame] if scaled.ndim==3 else scaled
                observations['screen_fit']=dict(frame=int(observed_frame),size=[gw,gh],world=cameras[observed_frame].tolist(),
                                                intrinsics=effective_k.tolist(),objects=[row['id'] for row in structures if row['kind']=='HULL'])
            objs=[objs[0],*structures]
            if observations.get('kind')=='DARK_ROCK_VOLUMES':
                objs[0]['color']=[.011,.012,.013]
            evidence.update(mode='OPEN_STRUCTURE',structures=observations,silhouette_primitives=0)
            if isinstance(observations.get('openings'),list):
                evidence['actor_clearance']='camera rays to observed actor tracks checked against the solid sides'
            elif 'swing_side' in observations:
                evidence['actor_clearance']='measured opening at jamb depth; room recessed behind the opening'
        elif not evidence.get('silhouette_primitives') and len(structure_samples) >= 3:
            try:from .blockout_observed_surface import panels
            except ImportError:from blockout_observed_surface import panels
            try:from .blockout_people_masks import background
            except ImportError:from blockout_people_masks import background
            backgrounds, outlines = background(samples, quality, source_shot, man or {}, [w,h], fps, cancel)
            finite_limits=limits[np.isfinite(limits)]
            clearance=max(background_depth,float(finite_limits.max())) if finite_limits.size else background_depth
            measured, observation = panels(blockout_relief.mask_graphics(backgrounds), cameras, scaled, clearance)
            observation['verified_people_masks'] = outlines
            kept = []
            for panel in measured:
                anchor = cameras[observation['reference_frame']]
                center, shift = _clear_silhouette(panel['location'], panel['vertices'], cameras, limits, anchor)
                if center is not None and shift < .02:
                    kept.append(panel)
            if len(kept) >= 2:
                objs.extend(kept)
                evidence['observed_background'] = dict(observation, installed=len(kept))
                t=observation['reference_frame']
                lens=scaled[t] if scaled.ndim==3 else scaled
                evidence['structures']=dict(kind='OBSERVED_BACKGROUND',screen_fit=dict(frame=t,size=[gw,gh],
                    world=cameras[t].tolist(),intrinsics=lens.tolist(),objects=[item['id'] for item in kept]))
        if evidence.get('structures',{}).get('enclosure'):
            evidence['semantic_model']=True
        if indoor and evidence.get('structures',{}).get('kind') not in ('PERSPECTIVE_CORRIDOR','CONVERGING_FLOOR_SEAMS'):
            added,enclosure=blockout_room.complete(objs,structure_samples,cameras,scaled,floor,
                       actor_depth_limits if actor_depth_limits is not None else background_depth,layout)
            if stack and not structures and {o['name'] for o in added}=={'室内天花','室内远墙'}:
                # With the measured cartons removed from background support,
                # extend the same enclosing surfaces to the edges of this view.
                try:from . import blockout_evidence_fit
                except ImportError:import blockout_evidence_fit
                blockout_evidence_fit.extend_sides(added,cameras,scaled,gw)
            objs.extend(added)
            if added:evidence.update(enclosure=enclosure,semantic_model=True)
            if (opening_context is not None and added and (opening_context['windows']
                    or evidence.get('structures',{}).get('openings'))):
                # An uncertain depth at a thin edge is not necessarily an occlusion.
                opening_context['samples']=[(t,img,z,known,cv2.resize(exclusion(man or {},t,fps,w,h),
                    (gw,gh),interpolation=cv2.INTER_NEAREST)>0) for t,img,z,known in structure_samples]
                opening_context['lenses']=scaled
        if evidence.get('semantic_model'):
            for surface in objs:
                if surface['name'] in ('室内天花','走廊天花'):
                    surface['indoor_light_eye']=cam[:3,3].tolist()
        canopy=None
        if (open_terrain and wide_green and not structures and opening is None and len(objs)==2
                and objs[1]['name']=='远景轮廓' and not cabin):
            canopy=previs_exterior.tree_groups(samples,colors_upper,layout,frame,unproject,floor,background_depth)
        elif (exterior and mode=='BOX' and sky and not structures and opening is None and not cabin and not stack):
            try:from . import blockout_verge_trees
            except ImportError:import blockout_verge_trees
            canopy=blockout_verge_trees.fit(structure_samples,layout,source_shot or {},frame,cameras,
                    scaled,floor,background_depth,cancel,objs[1:],silhouette_colors)
        if canopy:
            volumes,proof=canopy
            trees=[]
            tree_shifts=[]
            for center,verts,faces,color in volumes:
                center,shift=_clear_silhouette(center,verts,cameras,limits,cam)
                if center is None or ('paved_verge' in proof and shift>.02):
                    break
                tree_shifts.append(shift)
                trees.append(primitive('HULL','树冠与树干',location=center.tolist(),vertices=verts,faces=faces,
                                       color=color,source='open_canopy'))
            if len(trees)==len(volumes):
                witnesses=proof.get('tree_exposures') or [r['source_exposures'] for r in proof.get('paved_verge',())]
                for tree,times in zip(trees,witnesses):
                    tree['edit_regions']=[['树干',16,times],['树冠',len(tree['vertices'])-16,times]]
                objs=[objs[0],*trees]
                evidence.update(open_canopy=proof,silhouette_primitives=len(trees),
                                silhouettes_shifted=sum(s>1.e-7 for s in tree_shifts),
                                maximum_horizontal_shift=float(max(tree_shifts)))
                if 'paved_verge' in proof:
                    evidence.pop('observed_background',None)
                    evidence.pop('structures',None)
                    edge=None
                else:
                    edge=previs_exterior.planting_edge(colors_upper,cameras,scaled,floor,actor_points,trees)
                if edge:
                    shape,measured=edge
                    objs.append(primitive('HULL','花坛边缘',source='open_canopy',**shape))
                    objs[-1]['edit_regions']=[['外圈',56,measured['source_exposures']],
                                               ['内圈',56,measured['source_exposures']]]
                    evidence['planting_edge']=measured
                    evidence['actor_clearance']='trees behind actor depths; planting edge outside complete actor path'
    # Cover the actor trajectory as well as every background object's footprint.
    from importlib import import_module
    mesh_parts=import_module((__package__+'.' if __package__ else '')+'blockout_spec').mesh_parts
    from scipy.spatial.transform import Rotation
    all_xy=[np.asarray(objs[0]['location'])[:2]-extent*.75,np.asarray(objs[0]['location'])[:2]+extent*.75]
    all_xy.extend(np.asarray(actor_points,dtype=float)[:,:2] if len(actor_points) else [])
    for obj in objs[1:]:
        R=Rotation.from_euler('xyz',obj.get('rotation',[0,0,0])).as_matrix()
        for _,vertices,_ in mesh_parts({'size':[1,1,1],**obj}):
            world=np.asarray(vertices)@R.T+obj.get('location',[0,0,0]);all_xy.extend(world[:,:2])
    bounds=np.asarray(all_xy);low=bounds.min(0)-.5;high=bounds.max(0)+.5
    objs[0]['location'][:2]=((low+high)/2).tolist();objs[0]['size'][:2]=(high-low).tolist()
    _cover_camera_ground(objs[0],cameras,K if focal_track is None else focal_track,w,h)
    if evidence.get('structures',{}).get('kind')=='PERSPECTIVE_CORRIDOR':
        blockout_corridor.trim_ground(objs[0],evidence['structures'])
    evidence['grounded']=True
    kept=[obj for obj in objs if obj['id'] not in unverified_panels]
    evidence['unsupported_extruded_panels']=len(objs)-len(kept)
    if automatic and enhanced:
        ks = sk if focal_track is None else focal_track.copy()
        if focal_track is not None:
            ks[:,0] *= gw/w
            ks[:,1] *= gh/h
        colors = _surface_colors(kept,samples,cameras,ks,cancel,anchor_frame=frame,silhouettes=silhouette_colors)
        if colors:evidence['source_palette_frames']=colors
        if mode=='BOX' and indoor and not cabin and not structures and not stack:
            try:from . import blockout_evidence_fit
            except ImportError:import blockout_evidence_fit
            plain = blockout_evidence_fit.insert_wall(kept,structure_samples,cameras,scaled,layout,source_shot or {})
            fitted = None
            if not plain and (source_shot or {}).get('actors'):
                fitted = blockout_evidence_fit.wall_regions(kept,structure_samples,cameras,scaled,layout)
            if plain or fitted:
                kept = (plain or fitted)[0]
                ids = {p['id'] for p in kept}
                witnesses = {key:v for key,v in (colors or {}).items() if key in ids}
                if plain:
                    evidence['plain_insert_exposures'] = plain[1]
                else:
                    witnesses.update(fitted[1])
                    evidence['wall_regions'] = len(fitted[1])
                evidence.update(silhouette_primitives=0,source_palette_frames=witnesses)
        if outdoor_detail and open_terrain and not cabin and source_shot and not structures:
            try:from . import blockout_outdoor_fit
            except ImportError:import blockout_outdoor_fit
            observed=blockout_outdoor_fit.fit(structure_samples,layout,source_shot,kept,evidence,
                cameras,scaled,floor,actor_points,limits,cancel)
            if observed:
                kept,evidence['outdoor_observation']=observed
                ids={r['id'] for r in kept}
                if colors:evidence['source_palette_frames']={k:v for k,v in colors.items() if k in ids}
                evidence['silhouette_primitives']=sum(r['name'] in ('远景轮廓','背景占位') for r in kept)
                evidence['semantic_model']=True
        if (outdoor_detail and not cabin and len(kept)==2 and source_shot and source_shot.get('held_props')
                and (layout or {}).get('setting')=='outdoor' and not evidence.get('semantic_model')):
            try:from .previs_prop_framing import overhead_placeholder
            except ImportError:from previs_prop_framing import overhead_placeholder
            if overhead_placeholder(source_shot,kept,evidence,fps) is not None:
                try:from .previs_road_verge import observe
                except ImportError:from previs_road_verge import observe
                measured=observe(samples,source_shot,(w,h))
                if measured:
                    evidence['road_verge']=measured
    return kept,evidence


def generate(previs_path, target, mode='AUTO', cancel=lambda:None, *, enhanced=True, previs_data=None, previous_room=None):
    from time import perf_counter
    start=perf_counter();p=Path(previs_path)
    data=previs_data if previs_data is not None else json.loads(p.read_text('utf8'))
    objects=[];reports=[]
    shared_colors={}
    verified_vehicles={}
    driveway_backdrops={}
    try:from . import blockout_catwalk, blockout_cabin
    except ImportError:import blockout_catwalk, blockout_cabin
    rail_evidence=[]
    if mode=='AUTO':
        for shot in data['shots']:
            cancel()
            rail_evidence.append(blockout_catwalk.evidence(Path(shot.get('unrefined_camera',shot['camera'])).parent.parent/'input.mp4',blockout_cabin.interior_evidence if enhanced else None))
    try:from . import blockout_room,blockout_set_fit,scene_places
    except ImportError:import blockout_room,blockout_set_fit,scene_places
    plan=data.get('scene_continuity') or {}
    semantic_plan=plan.get('performance_candidates') or {}
    current=(semantic_plan.get('state')=='observed' and bool(plan.get('cut_key')) and bool(data.get('source_sha256'))
             and semantic_plan.get('cut_key')==plan.get('cut_key')
             and semantic_plan.get('source_sha256')==data.get('source_sha256'))
    layouts={str(item['shot']):item['layout'] for item in semantic_plan.get('shots',[]) if item.get('layout')} if current else {}
    observations={str(item['shot']):item for item in semantic_plan.get('shots',[])} if current else {}
    try:from .previs_driveway_set import driveway_sets,place_driveway
    except ImportError:from previs_driveway_set import driveway_sets,place_driveway
    driveway_views=driveway_sets(data,observations,cancel) if enhanced and mode=='AUTO' and observations else {}
    exterior = {i for i, shot in enumerate(data['shots'])
                if blockout_cabin.open_exterior(layouts.get(str(shot['id']), {}))}
    cabins = blockout_cabin.compatible_shots(
        [0 if i in exterior else row.get('cabin_hits', 0) for i, row in enumerate(rail_evidence)])
    cabins -= exterior
    views={str(v['shot']):v for v in plan.get('views',[])}
    returns=plan.get('registered_returns')
    if returns is None:returns=scene_places.registered_returns(plan)
    if enhanced and mode=='AUTO':
        try:from .previs_street_context import exterior_layouts
        except ImportError:from previs_street_context import exterior_layouts
        layouts=exterior_layouts(data,layouts)
    donors={v['owner'] for v in returns.values()}
    anchors={}
    catwalk=(sum(r['rail_fraction']>=.4 for r in rail_evidence)>=max(2,len(data['shots'])*.3)
             and sum(r['paired_fraction']>=.4 for r in rail_evidence)>=2)
    if mode=='AUTO' and 'retake_catwalk' in data:
        # A single cut alone cannot satisfy the cross-shot catwalk classifier.
        catwalk=data['retake_catwalk']
    with np.load(Path(__file__).with_name('base-bodies.npz'),allow_pickle=False) as base:
        body_joints=base['joints']
    for i,shot in enumerate(data['shots']):
        cancel();folder=Path(shot.get('unrefined_camera',shot['camera'])).parent.parent
        raw=folder/'da3-raw.npz';video=folder/'input.mp4'
        if not raw.is_file() or not video.is_file():raise ValueError('缺少原镜头深度缓存，请先生成白模预演')
        man=json.loads((folder/'people.json').read_text('utf8')) if (folder/'people.json').exists() else {}
        cabin = i not in exterior and (i in cabins or shot.get('id') in data.get('retake_cabin_shots', []))
        feet=[];actor_depths=[];schematic=False;actor_points=list(shot.get('partial_points',[]))
        person_geometry=[]
        room_layout=layouts.get(str(shot['id']),{})
        room_labels={str(k).lower() for k in (room_layout.get('landmarks') or ())}
        opening_context=({'bodies':[], 'windows':bool({'window','windows'} & room_labels)}
                         if enhanced and mode=='AUTO' and not cabin and len(data['shots'])==1
                         and room_layout.get('setting')=='indoor' and room_layout.get('camera')=='static'
                         and room_layout.get('framing')=='wide'
                         and {'door','doorway','window','windows'} & room_labels
                         else None)
        from importlib import import_module
        geo=import_module((__package__+'.' if __package__ else '')+'previs_geometry')
        with np.load(shot['camera'],allow_pickle=False) as camera:
            camera_track=camera['camera_to_world']
            intrinsics=camera['intrinsics']
            focal_track=camera['intrinsics_frames'] if 'intrinsics_frames' in camera else None
        actor_depth_limits=np.full(len(camera_track),-np.inf)
        actor_tracks=[]
        detail_floor=None
        if shot.get('detail_proxy'):
            # A tightly cropped body can fill the depth map. Its observed
            # surfaces must stay in front of any inferred scenery or floor.
            with np.load(shot['detail_proxy'],allow_pickle=False) as detail:
                indices=detail['indices'];seen=detail['confidence']>0
                anatomy='world' in detail and str(detail.get('schema',''))=='octap.contact_anatomy.v1'
                verts=detail['world'] if anatomy else detail['vertices']
                faces=None if anatomy else detail['faces']
                for k in range(verts.shape[1]):
                    show=seen[:,k]
                    if not show.any():continue
                    if anatomy:
                        points=verts[show,k,None,:]
                    else:
                        topology=faces[k] if faces.ndim==3 else faces
                        used=np.unique(topology[topology>=0])
                        points=verts[show,k][:,used]
                    frames=indices[show]
                    cameras=camera_track[frames]
                    depth=-np.einsum('tvj,tj->tv',points-cameras[:,None,:3,3],cameras[:,:3,2])
                    # Anatomical samples locate skin on the camera-facing side.
                    # Reserve the torso's depth and space below its shoulder.
                    actor_depth_limits[frames]=np.maximum(actor_depth_limits[frames],depth.max(axis=1)+(.60 if anatomy else .25))
                    bottom=float(points[:,:,2].min())-(1.45 if anatomy else .15)
                    detail_floor=bottom if detail_floor is None else min(bottom,detail_floor)
        entrance=None
        if mode=='AUTO' and not catwalk:
            try:from . import blockout_door
            except ImportError:import blockout_door
            entrance=blockout_door.detect(video,man,data['fps'],len(camera_track),cancel)
        entrance_root=None
        entrance_body=None
        entrance_frame_error=np.inf
        wall_bodies=[] if entrance else None
        ground_bodies=[]
        fit_pavement=(mode=='AUTO' and not catwalk and not entrance and not shot.get('detail_proxy')
                      and len(shot['actors'])==2 and all(not a.get('support') for a in shot['actors']))
        for actor in shot['actors']:
            cancel()
            with np.load(actor['data'],allow_pickle=False) as a:
                roots=a['root_positions']
                actor_points.extend(roots.tolist())
                indices=a['indices'].astype(int);cameras=camera_track[indices]
                actor_tracks.append((indices,roots))
                distance=-np.einsum('ti,ti->t',roots-cameras[:,:3,3],cameras[:,:3,2])
                if entrance and entrance['person_id'] in actor.get('source_person_ids',[]):
                    nearby=(abs(indices-entrance['peak'])<=data['fps']*.65)&(distance>.15)&np.isfinite(distance)
                    if nearby.any():
                        offsets=abs(indices[nearby]-entrance['peak'])
                        nearest=np.argmin(offsets)
                        if offsets[nearest]<entrance_frame_error:
                            entrance_frame_error=offsets[nearest]
                            entrance_root=roots[nearby][nearest]
                actor_depths.extend(distance[np.isfinite(distance)&(distance>0)].tolist())
                visible=np.isfinite(distance)&(distance>0)
                np.maximum.at(actor_depth_limits,indices[visible],distance[visible]+1.5)
                if 'schematic' in actor.get('quality',{}).get('mode',''):
                    schematic=True
                    if entrance:wall_bodies=None
                    continue
                kind=0 if actor['kind']=='BASE_1' else 1
                rest=body_joints[kind]@geo.MODEL_TO_BODY
                world_rotations=a['world_rotations']
                positions=np.zeros((len(roots),24,3));positions[:,0]=roots
                for j in range(1,24):
                    parent=geo.PARENTS[j]
                    positions[:,j]=positions[:,parent]+np.einsum('nij,j->ni',world_rotations[:,parent],rest[j]-rest[parent])
                if shot.get('vehicle_observations'):
                    person_geometry.append((actor,indices,positions))
                if opening_context is not None:
                    opening_context['bodies'].append(positions)
                if fit_pavement:
                    ground_bodies.append((actor,indices,positions[:,[10,11]]))
                if wall_bodies is not None:
                    wall_bodies.append((indices,positions))
                    if entrance['person_id'] in actor.get('source_person_ids',[]) and entrance['peak'] in indices:
                        entrance_body=(actor,indices,positions)
                # Use the furthest joint, not the closest joint to the lens.
                distance=np.max(-np.einsum('tji,ti->tj',positions-cameras[:,None,:3,3],cameras[:,:3,2]),axis=1)
                visible=np.isfinite(distance)&(distance>0)
                np.maximum.at(actor_depth_limits,indices[visible],distance[visible]+1.5)
                feet.extend(positions[:,[10,11],2].ravel().tolist())
        platform_depth=None
        wall_depth=None
        with np.load(raw,allow_pickle=False) as depth:
            sid=str(shot['id'])
            place=views.get(sid,{}).get('place')
            sample=None
            if mode=='AUTO' and place and (sid in donors or sid in returns):
                sample=blockout_set_fit.camera_sample(shot,camera_track,intrinsics,focal_track,depth,
                    (data['width'],data['height']),man,data['fps'],exclusion)
            support=shot.get('ground_z',float(np.percentile(feet,8))-.04 if feet else None)
            if detail_floor is not None:
                support=detail_floor if support is None else min(support,detail_floor)
            # Airborne schematic feet are not observations of a support surface.
            # Without a reliable standing body, use an explicitly approximate
            # camera-height reference, independent of the flying trajectory.
            if support is None and schematic:support=float(np.median(camera_track[:,2,3]))-1.6
            if catwalk and actor_points and support is not None:
                rows=blockout_catwalk.geometry(actor_points,camera_track,support,direction=shot.get('borne_turn',{}).get('direction'))
                report=dict(mode='CATWALK',rail_evidence=rail_evidence[i],semantic_model=False,grounded=True,clearance='full actor trajectory plus body margin')
            else:
                # Both fits use the same decoded arrays. Indexing a compressed
                # NPZ member once per pass (or per person) repeats decompression.
                need_platform=mode=='AUTO' and not catwalk and support is not None and len(shot['actors'])>=3
                need_walls=entrance_root is not None and support is not None and bool(wall_bodies)
                if need_platform or need_walls or len(ground_bodies)==2:
                    depth={key:depth[key] for key in ('original_hw','depth','indices','depth_conf') if key in depth.files}
                    if need_platform:platform_depth=depth
                    if need_walls:wall_depth=depth
                def fit_layout():
                    return fit_shot(video,depth,camera_track,intrinsics,shot.get('metric_scale',1),data['fps'],man,mode,
                                     support,cancel,background_depth=max(actor_depths,default=0.)+1.5 if actor_depths else 0.,
                                     actor_points=actor_points,actor_depth_limits=actor_depth_limits,focal_track=focal_track,enhanced=enhanced,
                                     actor_tracks=actor_tracks,source_shot=shot,layout=layouts.get(sid),
                                     cabin=cabin,opening_context=opening_context,
                                     outdoor_detail=len(data["shots"])==1)
                reused=None
                link=returns.get(sid,{})
                if (sample is not None and link.get('owner') in anchors and not entrance and not catwalk
                        and not need_platform and i not in cabins and not any(a.get('support') for a in shot['actors'])):
                    reused=blockout_set_fit.transfer(link,anchors[link['owner']],sample,support,camera_track,
                        actor_depth_limits,_cover_camera_ground,focal_track if focal_track is not None else intrinsics,
                        (data['width'],data['height']))
                    if reused is not None and blockout_room.missing_from_set(reused[0], layouts.get(sid)):
                        fitted, measured = fit_layout()
                        # Prefer the observed enclosure, retaining individually registered props
                        # that have no equivalent in the newly fitted shot.
                        if not blockout_room.missing_from_set(fitted, layouts[sid]):
                            names = {r['name'] for r in fitted}
                            extras = [r for r in reused[0] if r['name'] not in names and r.get('set_asset')
                                      and r['set_asset'] in {v['asset'] for v in views[sid].get('visible', [])}]
                            measured['completed_registered_set'] = link['owner']
                            reused = (fitted + extras, measured)
                rows,report=reused if reused is not None else fit_layout()
                if report.get('registered_from'):
                    source=next((r for r in reports if str(r['shot_id'])==report['registered_from']),{})
                    if source.get('world_background_color') and layouts.get(sid,{}).get('setting')=='outdoor':
                        report['world_background_color']=dict(source['world_background_color'],source_shot=report['registered_from'])
                detail=report.get('structures',{})
                if detail.get('sparse_depth_span'):
                    try:from . import blockout_depth_surface
                    except ImportError:import blockout_depth_surface
                    with blockout_depth_surface.coarse_only():
                        previous_rows,previous=fit_layout()
                    rows,report['structures']=blockout_depth_surface.protect_unseen(
                        rows,detail,previous_rows,previous.get('structures',{}),len(camera_track),shot['id'])

                report['cabin_context']=cabin
                if len(ground_bodies)==2 and support is not None:
                    try:from .blockout_ground import supported_ground
                    except ImportError:from blockout_ground import supported_ground
                    matrices=focal_track if focal_track is not None else np.broadcast_to(intrinsics,(len(camera_track),3,3))
                    result=supported_ground(rows[0],ground_bodies,man,depth,camera_track,matrices,
                                            shot.get('metric_scale',1),data['fps'],exclusion,cancel)
                    if result:
                        rows[0],report['pavement_support']=result
            if schematic and not feet:report['support_reference']='approximate camera height; airborne feet excluded'
        if shot.get('vehicle_observations') and rows and rows[0]['name']=='地面':
            try:from .previs_vehicle_boxes import fit as fit_vehicles
            except ImportError:from previs_vehicle_boxes import fit as fit_vehicles
            ground=rows[0]['location'][2]+rows[0]['size'][2]/2
            vehicles,checks=fit_vehicles(shot['vehicle_observations'],camera_track,
                focal_track if focal_track is not None else intrinsics,ground,(data['width'],data['height']))
            if mode=='AUTO':
                try:from .blockout_library_fit import stock_vehicle,enveloping_vehicle_tracks,returning_vehicle,duplicate_vehicle_panels
                except ImportError:from blockout_library_fit import stock_vehicle,enveloping_vehicle_tracks,returning_vehicle,duplicate_vehicle_panels
                tracks={str(t['id']):t for t in shot['vehicle_observations']}
                landmarks={str(k).lower() for k in layouts.get(sid,{}).get('landmarks',[])}
                merged=enveloping_vehicle_tracks(shot['vehicle_observations'],man,data['fps'])
                if merged:
                    report['merged_vehicle_envelopes']=sorted(merged)
                    vehicles=[v for v in vehicles if v['id'].removeprefix('vehicle-') not in merged]
                try:from .previs_vehicle_framing import shot_vehicle_view,fit_vehicle,vehicle_door,clear_vehicle_view,pickup_trim
                except ImportError:from previs_vehicle_framing import shot_vehicle_view,fit_vehicle,vehicle_door,clear_vehicle_view,pickup_trim
                vehicle_view=shot.get('vehicle_view') or shot_vehicle_view(observations,sid)
                accepted=[]
                for index,proxy in enumerate(vehicles):
                    track=tracks[proxy['id'].removeprefix('vehicle-')]
                    matched=returning_vehicle(sid,track,plan.get('place_links',()),verified_vehicles,
                                              (data['width'],data['height']),registered=returns.get(sid))
                    fitted,detail=stock_vehicle(dict(track,car_landmark=bool(landmarks & {'car','cars','sedan'}),
                                                     matched_part=matched['set_part']['id'] if matched else None,matched_heading=matched),
                                                proxy,camera_track,focal_track if focal_track is not None else intrinsics,
                                                ground,(data['width'],data['height']),video)
                    report.setdefault('library_vehicles',[]).append(dict(track=track['id'],**detail))
                    if fitted:
                        vehicles[index]=fitted
                        accepted.append((track,fitted))
                        if matched:
                            fitted['color']=matched['color']
                            fitted['set_asset']=matched['set_asset']
                        elif place:
                            fitted['set_asset']=f"{place}/{sid}/{proxy['id']}"
                        colors=[v['appearance']['color'] for v in track['views'] if v.get('appearance',{}).get('color')]
                        if colors and fitted.get('set_asset'):
                            boxes=np.asarray([v['box'] for v in track['views']])/np.tile((data['width'],data['height']),2)
                            verified_vehicles.setdefault(sid,[]).append((fitted,boxes,np.median(colors,axis=0)))
                fitted_ids={str(t['id']) for t,_ in accepted}
                candidates=[t for key,t in tracks.items() if key not in merged]
                for track in candidates:
                    cancel()
                    key=str(track['id'])
                    prior=next((r for t,r in accepted if t is track),None)
                    # Descriptions of a single prominent vehicle cannot classify a second car.
                    profile=vehicle_view if len(candidates)==1 else {}
                    if key in fitted_ids and (not profile.get('body') or prior['set_part']['id']=='vehicle.'+profile['body']):
                        continue
                    fitted,detail=fit_vehicle(track,profile,camera_track,
                        focal_track if focal_track is not None else intrinsics,ground,(data['width'],data['height']),man,data['fps'],video=video)
                    report.setdefault('library_vehicles',[]).append(dict(track=track['id'],**detail))
                    if not fitted:continue
                    if place:fitted['set_asset']=f"{place}/{sid}/{fitted['id']}"
                    vehicles=[r for r in vehicles if r['id']!=fitted['id']]
                    vehicles.append(fitted)
                    accepted=[(t,r) for t,r in accepted if t is not track]+[(track,fitted)]
                duplicate=duplicate_vehicle_panels(rows,report,accepted,camera_track,
                                                  focal_track if focal_track is not None else intrinsics,
                                                  (data['width'],data['height']),raw)
                if duplicate:
                    rows=[r for r in rows if r['id'] not in duplicate]
                    fitted_ids=report['structures']['screen_fit']['objects']
                    fitted_ids[:]=[key for key in fitted_ids if key not in duplicate]
                    report['library_vehicle_duplicate_panels']=len(duplicate)
                    panel=report.get('observed_background',{})
                    if 'installed' in panel:panel['installed']-=len(duplicate)
                K=focal_track if focal_track is not None else intrinsics
                for track,body in accepted:
                    if len(candidates)==1 and vehicle_view.get('livery')=='police':
                        body['vehicle_livery']='police'
                    if len(candidates)==1 and not any(
                            r.get('placement')=='observed_side_exit' and r.get('track')==track['id']
                            for r in report['library_vehicles']):
                        try:from .previs_vehicle_framing import refine_cropped_side_exit
                        except ImportError:from previs_vehicle_framing import refine_cropped_side_exit
                        refined,exit_fit=refine_cropped_side_exit(body,track,vehicle_view,camera_track,K,
                            ground,(data['width'],data['height']),data['fps'],video)
                        if exit_fit:
                            body.update(refined)
                            report['library_vehicles'].append(dict(track=track['id'],**exit_fit))
                    if (len(candidates)==1 and not shot['actors'] and not shot.get('detail_proxy')
                            and body.get('set_part',{}).get('id')=='vehicle.'+vehicle_view.get('body','')
                            and vehicle_view.get('door') not in ('opening','closing','open')):
                        # A stationary-camera classifier can call a reversing vehicle parked.
                        # Check the actual change of scale before solving on its four wheels.
                        widths=[v['box'][2]-v['box'][0] for v in track['views']]
                        if widths and max(widths)>1.35*max(1.,min(widths)):
                            try:from .previs_vehicle_framing import fit_moving_vehicle_road
                            except ImportError:from previs_vehicle_framing import fit_moving_vehicle_road
                            solution=fit_moving_vehicle_road(track,vehicle_view,camera_track,K,ground,
                                (data['width'],data['height']),data['fps'])
                            if solution:
                                try:from .set_parts import catalog
                                except ImportError:from set_parts import catalog
                                poses=solution['poses'];ground=solution['ground']
                                rows[0]['location'][2]=ground-rows[0]['size'][2]/2
                                body.update(size=list(catalog()[solution['part']]['dimensions']),location=poses[0][1],
                                    rotation=[0.,0.,poses[0][2]],sample_range=[poses[0][0],poses[-1][0]+1],
                                    sample_vehicle_locations=[[f,p] for f,p,a in poses],
                                    sample_vehicle_headings=[[f,a] for f,p,a in poses])
                                report.setdefault('vehicle_wheel_registration',[]).append(solution)
                    if person_geometry and body.get('source')=='stock_vehicle_mask_fit':
                        try:from .previs_vehicle_clearance import clear_vehicle_people
                        except ImportError:from previs_vehicle_clearance import clear_vehicle_people
                        updated,clearance=clear_vehicle_people(body,track,shot,person_geometry,camera_track,K,
                            ground,(data['width'],data['height']),data['fps'],people=man)
                        if clearance.get('changed'):
                            body.update(updated)
                        if clearance.get('reason') or clearance.get('changed'):
                            report.setdefault('vehicle_cast_clearance',[]).append(dict(track=track['id'],**clearance))
                    if body.get('sample_vehicle_locations'):
                        try:from .previs_vehicle_framing import cover_vehicle_path
                        except ImportError:from previs_vehicle_framing import cover_vehicle_path
                        angles=dict(body.get('sample_vehicle_headings',()))
                        poses=[(f,p,angles.get(f,body['rotation'][2])) for f,p in body['sample_vehicle_locations']]
                        cover_vehicle_path(rows[0],body['size'],poses)
                    vehicles.extend(pickup_trim(body,track))
                    if body.get('source')=='stock_vehicle_mask_fit':
                        clear_vehicle_view(rows,track,body,camera_track,K,(data['width'],data['height']))
                    if len(candidates)==1:
                        door=vehicle_door(track,vehicle_view,body,camera_track,K,(data['width'],data['height']))
                        if door:vehicles.append(door)
            rows.extend(vehicles);report['vehicle_boxes']=checks
        if mode=='AUTO' and rows and rows[0]['name']=='地面':
            for motor in shot.get('object_tracks',()):
                if motor.get('motion')!='moving' or not motor.get('exterior_views') or not motor.get('vehicle_view',{}).get('body'):
                    continue
                try:from .previs_vehicle_framing import fit_vehicle,clear_vehicle_view,fit_moving_vehicle_road
                except ImportError:from previs_vehicle_framing import fit_vehicle,clear_vehicle_view,fit_moving_vehicle_road
                track=dict(id=motor['id'],label=motor['label'],views=motor['exterior_views'])
                K=focal_track if focal_track is not None else intrinsics
                size=(data['width'],data['height'])
                ground=rows[0]['location'][2]+rows[0]['size'][2]/2
                if not shot.get('actors') and not shot.get('detail_proxy'):
                    solution=fit_moving_vehicle_road(track,motor['vehicle_view'],camera_track,K,ground,size,data['fps'])
                    if solution:
                        ground=solution['ground']
                        rows[0]['location'][2]=ground-rows[0]['size'][2]/2
                        try:from .set_parts import catalog
                        except ImportError:from set_parts import catalog
                        try:from .previs_vehicle_framing import cover_vehicle_path
                        except ImportError:from previs_vehicle_framing import cover_vehicle_path
                        cover_vehicle_path(rows[0],np.array(catalog()[solution['part']]['dimensions'])*solution['scale'],solution['poses'])
                        report.setdefault('moving_vehicle_roads',[]).append(solution)
                guide,detail=fit_vehicle(track,motor['vehicle_view'],camera_track,K,ground,size,man,data['fps'])
                if guide:
                    cleared=clear_vehicle_view(rows,track,guide,camera_track,K,size)
                    report.setdefault('moving_vehicle_background',[]).append(dict(track=motor['id'],cleared=cleared,**detail))
        structure = report.get('structures',{})
        if isinstance(structure,dict) and 'swing_side' in structure:
            try:from . import previs_door_observation
            except ImportError:import previs_door_observation
            evidence = previs_door_observation.arrivals(shot,video,data['fps'],(data['width'],data['height']),man,cancel)
            if evidence:structure['face_arrivals'] = evidence
        if entrance and entrance_root is not None:
            K=focal_track if focal_track is not None else intrinsics
            proxy=blockout_door.geometry(entrance,camera_track,K,data['width'],entrance_root,support,data['fps'],shot)
            measured=report.get('structures',{}).get('openings',[])
            if proxy and not proxy.get('swing') and isinstance(measured,list):
                # A static placeholder is redundant where the same opening
                # already has two measured jambs in this part of the shot.
                mid=sum(entrance['bounds'])/2
                for observation in measured:
                    edges=observation['edges']
                    if ('1' in edges and '-1' in edges and
                            observation['interval'][0]<=entrance['peak']<observation['interval'][1] and
                            edges['1']/320-.1<=mid<=edges['-1']/320+.1):
                        proxy=None
                        break
            if proxy:
                if entrance_body is not None and wall_bodies:
                    try:from . import blockout_door_contact
                    except ImportError:import blockout_door_contact
                    contact=blockout_door_contact.fit(video,entrance,proxy,entrance_body,wall_bodies,camera_track,K,
                                                      data['width'],data['height'],entrance_root,support,data['fps'],shot,man,cancel)
                    if contact:
                        proxy,report['door_hand_contact']=contact
                rows.append(proxy)
                report['entrance_door']=entrance
                if wall_depth is not None and proxy.get('swing'):
                    wings=blockout_door.wall_wings(proxy,shot,video,man,wall_depth,camera_track,K,data['fps'],wall_bodies,cancel)
                    rows.extend(wings)
        if platform_depth is not None:
            try:from .blockout_support import raised_platforms
            except ImportError:from blockout_support import raised_platforms
            matrices=focal_track if focal_track is not None else np.broadcast_to(intrinsics,(len(camera_track),3,3))
            platforms,evidence=raised_platforms(shot,man,video,platform_depth,camera_track,matrices,body_joints,support,data['fps'],cancel)
            rows.extend(platforms)
            if evidence:report['raised_supports']=evidence
        for actor in shot['actors']:
            seated=actor.get('support')
            if not seated or seated.get('kind')!='SEATED' or support is None:continue
            root=np.asarray(seated['root']);top=float(root[2]-.07)
            if not .15<top-support<1.2:continue
            # A single support placeholder, not an inferred cooler + stool + base.
            rows.append(primitive('BOX','坐凳占位',
                                  location=[float(root[0]),float(root[1]),(top+support)/2],
                                  size=[.65,.55,top-support],color=[.57,.58,.59]))
            rows[-1]['id']='seat-'+str(actor['id'])
            report.setdefault('seated_supports',[]).append(str(actor['id']))
        if enhanced and mode=='AUTO' and not cabin and sid in observations:
            try:from .blockout_library_fit import room_parts
            except ImportError:from blockout_library_fit import room_parts
            additions=room_parts(shot,views.get(sid,{}),observations[sid],rows,camera_track,
                                 focal_track if focal_track is not None else intrinsics,
                                 (data['width'],data['height']),man,video,data['fps'],cancel)
            if additions:
                rows.extend(additions)
                report['library_fixtures']=[row['set_part']['id'] for row in additions]
            if not report.get('registered_from') and not any(r.get('office_occupant') for r in additions):
                try:from . import blockout_evidence_fit
                except ImportError:import blockout_evidence_fit
                placed,proof=blockout_evidence_fit.fixtures(shot,views.get(sid,{}),observations[sid],
                    rows,camera_track,focal_track if focal_track is not None else intrinsics,
                    (data['width'],data['height']),man,video,data['fps'],cancel)
                if placed:
                    report['observed_fixtures']=proof
                    rows.extend(placed)
                if opening_context and opening_context.get('samples') and not entrance:
                    try:from . import blockout_opening_fit
                    except ImportError:import blockout_opening_fit
                    measured=blockout_opening_fit.fit(shot,views.get(sid,{}),room_layout,rows,report,
                        opening_context['samples'],opening_context['lenses'],camera_track,opening_context['bodies'])
                    if measured:
                        rows,report['measured_room_openings']=measured
        if sid in driveway_views:
            original={r['id']:{k:r[k] for k in ('location','size','vertices') if k in r}
                      for r in rows if r['kind']=='HULL' and r['name'] in ('远景轮廓','背景占位')}
            facade,placement=place_driveway(driveway_views[sid],camera_track,
                focal_track if focal_track is not None else intrinsics,(data['width'],data['height']),rows)
            rows.extend(facade)
            if placement:
                report['residential_driveway']=placement
                for changed in placement['moved_anonymous_background']:
                    driveway_backdrops[f"shot-{shot['id']}-{changed}"]=original[changed]
        # A front-facing silhouette has no reliable height from an oblique
        # overhead view. Retain measured walls, scenery and manual settings.
        if (enhanced and mode=='AUTO' and not cabin and shot.get('held_props')
                and not report.get('semantic_model') and len(rows)==2
                and not any(data.get('cast_signature') or ())):
            try:from .previs_prop_framing import overhead_placeholder
            except ImportError:from previs_prop_framing import overhead_placeholder
            panel=overhead_placeholder(shot,rows,report,data['fps'])
            if panel is not None:
                rows.remove(panel)
                report['unmeasured_overhead_backdrop_omitted']=True
        occurrences={}
        for row in rows:
            if place:
                row['set_place']=place
                if row['name']=='地面' and row['kind']=='BOX' and len([r for r in rows if r['name']=='地面'])==1:
                    # A court is registered against this shot's calibrated lane.
                    # Sharing its ground with a reverse angle destroys visibility bounds.
                    court=shot.get('stage_roles',{}).get('court')
                    row['set_asset']=f"{place}/{sid}/ground" if court else place+'/ground'
                else:
                    name=row['name']
                    occurrences[name]=1+occurrences.get(name,0)
                    # The street installer replaces silhouettes independently for
                    # each camera, only if its local construction succeeds.
                    if name=='背景占位' and shot.get('street_context'):
                        row.pop('set_asset',None)
                    row.setdefault('set_asset',f"{place}/{sid}/{name}/{occurrences[name]}")
            color_witnesses=report.get('source_palette_frames',{}).get(row['id'])
            if (color_witnesses or row.get('source')=='repeated_object_projection') and row.get('set_asset'):
                shared_colors.setdefault(row['set_asset'],[]).append(row['color'])
            structure=report.get('structures',{})
            for screen_fit in structure.get('screen_fits',[structure.get('screen_fit')]):
                if screen_fit and row['id'] in screen_fit['objects']:
                    screen_fit['objects'][screen_fit['objects'].index(row['id'])]=f"shot-{shot['id']}-{row['id']}"
            if row.get('aisle_surface'):
                for component in structure.get('aisle_volume',{}).get('components',()):
                    if component['id']==row['id']:component['id']=f"shot-{shot['id']}-{row['id']}"
            row.update(id=f"shot-{shot['id']}-{row['id']}",shot_id=shot['id'])
            if 'sample_range' in row:
                row['frames']=[shot['first']+1+t for t in row.pop('sample_range')]
            if 'tone_samples' in row:
                row['color_keys']=[[shot['first']+1+t,rgb] for t,rgb in row.pop('tone_samples')]
            if 'sample_swing' in row:
                row['swing']=row.pop('sample_swing')
                row['swing']['keys']=[[shot['first']+1+t,angle] for t,angle in row['swing']['keys']]
            if 'sample_door_angles' in row:
                row['vehicle_door_angles']=[[shot['first']+1+t,a] for t,a in row.pop('sample_door_angles')]
            if 'sample_vehicle_locations' in row:
                row['vehicle_locations']=[[shot['first']+1+t,pos] for t,pos in row.pop('sample_vehicle_locations')]
            if 'sample_vehicle_headings' in row:
                row['vehicle_headings']=[[shot['first']+1+t,yaw] for t,yaw in row.pop('sample_vehicle_headings')]
            row.setdefault('frames',[shot['first']+1,shot['end']+1])
        # Vehicles are fitted from this camera's evidence after registration.
        # A rotated proxy must neither invalidate nor reappear in the static set.
        static=[r for r in rows if not r.get('set_part') and r.get('source')!='multi_view_vehicle_box'
                and not any(k in r for k in ('vehicle_locations','vehicle_headings','vehicle_door_angles','swing'))]
        if (static and sid in donors and sample is not None and report.get('mode') in {'SLOPE','BOX','GROUND_ONLY','REGISTERED_SET'}
                and not report.get('structures') and not report.get('entrance_door') and not report.get('seated_supports')
                and all(r['frames']==[shot['first']+1,shot['end']+1] and not r.get('color_keys') for r in static)):
            anchors[sid]=(static,sample)
        objects.extend(rows);reports.append(dict(shot_id=shot['id'],**report))
    shared_colors={key:np.median(colors,axis=0).tolist() for key,colors in shared_colors.items()}
    for row in objects:
        color=shared_colors.get(row.get('set_asset'))
        if color and not row.get('color_keys') and not row.get('backlit'):
            row['color']=color
    if len(objects)>300 and driveway_views:
        # Both views can give up siding seams together without losing the garage registration.
        objects=[r for r in objects if not (r.get('source')=='paired_residential_facade' and r['name'] in
                 ('住宅 · 挂板下沿','车库门 · 分节','住宅 · 窗侧饰板'))]
        if len(objects)>300:
            # Restore the original scenery if this optional set would displace another shot.
            objects=[r for r in objects if r.get('source')!='paired_residential_facade']
            for row in objects:
                if row['id'] in driveway_backdrops:row.update(driveway_backdrops[row['id']])
            for report in reports:
                if report.pop('residential_driveway',None):
                    report['residential_driveway_fallback']='scene_object_budget'
    if len(objects)>300:
        # Do not sacrifice structure or exceed the contract for optional trees.
        for report in reversed(reports):
            if len(objects)<=300:break
            if report.get('open_canopy'):
                objects=[row for row in objects if not (str(row['shot_id'])==str(report['shot_id'])
                                                        and row.get('source')=='open_canopy')]
                report.pop('open_canopy',None)
                report.pop('planting_edge',None)
                report['silhouette_primitives']=0
                report['canopy_fallback']='scene_object_budget'
    if len(objects)>300:
        # Avoid retaining orphan windows if a measured building has to be omitted.
        for report in reversed(reports):
            if len(objects)<=300:break
            if not report.get('observed_fixtures'):continue
            objects=[r for r in objects if not (str(r['shot_id'])==str(report['shot_id'])
                     and r.get('source') in {'repeated_object_projection','repeated_window_grid'})]
            report.pop('observed_fixtures')
            report['observed_fixture_fallback']='scene_object_budget'
    if len(objects)>300:
        # Keep the actual library bodies and observed doors before cosmetic trim.
        excess=len(objects)-300
        trim=[r['id'] for r in reversed(objects) if r.get('source')=='stock_pickup_trim']
        removed=set(trim[:excess])
        objects=[r for r in objects if r['id'] not in removed]
    if len(objects)>300:
        # Observed fixtures are optional when the rest of the set already consumes the contract budget.
        for shot in reversed(data['shots']):
            if len(objects)<=300:break
            before=len(objects)
            objects=[r for r in objects if not (str(r['shot_id'])==str(shot['id']) and r.get('source') in
                     {'semantic_landmark_and_background_lines','seated_subject_and_verified_chair_and_desk'})]
            if len(objects)<before:
                report=next(r for r in reports if r['shot_id']==shot['id'])
                report.pop('library_fixtures',None)
                report['library_fixture_fallback']='scene_object_budget'
    if len(objects)>300 and any(report.get('structures',{}).get('aisle_volume',{}).get('reconstruction')
                                == 'editable_parallel_vertical_walls_with_true_recesses' for report in reports):
        try:from . import blockout_cabin_long_walls
        except ImportError:import blockout_cabin_long_walls
        if blockout_cabin_long_walls.enabled():
            cancel()
            with blockout_cabin_long_walls.legacy_only():
                return generate(previs_path,target,mode,cancel,enhanced=enhanced,previs_data=data,previous_room=previous_room)
    if len(objects)>300:
        # Keep the original budget for required scenery across all shots.
        for report in reversed(reports):
            measured=report.get('observed_background')
            if not measured or len(objects)<=300:
                continue
            fit=report['structures']['screen_fit']
            drop=set(fit['objects'][-(len(objects)-300):])
            objects=[obj for obj in objects if obj['id'] not in drop]
            fit['objects']=[key for key in fit['objects'] if key not in drop]
            measured['installed']=len(fit['objects'])
    if len(objects)>300:
        try:from . import blockout_depth_surface
        except ImportError:import blockout_depth_surface
        if blockout_depth_surface.used(reports):
            # Only the optional rock detail can take this extra pass. Wait for
            # the full shot list so a late ordinary shot keeps its usual budget.
            with blockout_depth_surface.coarse_only():
                return generate(previs_path,target,mode,cancel,enhanced=enhanced,previs_data=data,previous_room=previous_room)
    if enhanced and mode=='AUTO':
        blockout_room.reconcile(data,objects,reports,cancel,previous_room)
    try:from . import previs_exterior
    except ImportError:import previs_exterior
    by_shot={str(row['shot_id']):row for row in reports}
    for shot in data['shots']:
        sid=str(shot['id'])
        if not previs_exterior.is_open_ground(layouts.get(sid)) or sid not in by_shot:
            continue
        slabs=[row for row in objects if str(row.get('shot_id'))==sid
               and row.get('kind')=='BOX' and row.get('name')=='地面']
        if len(slabs)!=1 or slabs[0].get('rotation') not in (None,[0,0,0]):
            continue
        ridge=by_shot[sid].get('open_skyline',{}).get('radius_m',0.)
        clip=float(np.clip(2.*ridge,previs_exterior.EXTERIOR_CLIP_FAR,previs_exterior.CLIP_FAR))
        with np.load(shot['camera'],allow_pickle=False) as camera:
            covered=previs_exterior.cover(slabs[0],camera['camera_to_world'],
                camera['intrinsics_frames'] if 'intrinsics_frames' in camera else camera['intrinsics'],
                (data['width'],data['height']),clip=clip)
        if covered:by_shot[sid]['ground_edge_coverage']=covered
    if enhanced and mode=='AUTO':
        if __package__:
            from .previs_foreground_support import augment
        else:
            from previs_foreground_support import augment
        augment(data,objects,reports,cancel)
    result=validate(dict(schema=SCHEMA,previs=str(p),source=data['source'],objects=objects,reports=reports,seconds=perf_counter()-start,method='local DA3 primitives with registered set reuse'))
    Path(target).write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8');return result
