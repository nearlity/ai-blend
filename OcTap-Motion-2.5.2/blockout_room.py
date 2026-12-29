"""Complete missing interior surfaces using masked depth, the shot camera and its cast."""
from copy import deepcopy
from pathlib import Path

import numpy as np

try:
    from .blockout_spec import primitive
except ImportError:
    from blockout_spec import primitive


def interior(layout):
    return (layout.get('setting') == 'indoor' and layout.get('space') in ('room','hallway')
            and layout.get('ceiling') in ('visible','implied') and layout.get('framing') not in ('close','detail'))


def missing_from_set(objects, layout):
    if not interior(layout or {}):
        return False
    names = [row['name'] for row in objects]
    has_top = any('天花' in name or '顶棚' in name or ('顶面' in name and '灯' not in name) for name in names)
    has_rear = any('端墙' in name or '远墙' in name for name in names)
    return not has_top or (layout.get('far_boundary') == 'wall' and not has_rear)


def _normal_z(world):
    across = world[2:-2, 4:] - world[2:-2, :-4]
    down = world[4:, 2:-2] - world[:-4, 2:-2]
    normal = np.cross(across, down)
    length = np.linalg.norm(normal, axis=2)
    return np.abs(normal[:, :, 2]) / np.maximum(length, 1e-8), length


def _wall_continues_at_rim(views, corners, cameras, intrinsics, view_count):
    """Count vertical-wall views where the proposed join crosses uninterrupted source colour."""
    confirmed = 0
    for t, image, known in views:
        h, w = known.shape
        cam = cameras[t]
        lens = intrinsics[t] if intrinsics.ndim == 3 else intrinsics
        local = (corners - cam[:3, 3]) @ cam[:3, :3] * [1, -1, -1]
        if np.any(local[:, 2] <= .05):
            continue
        homogeneous = local @ lens.T
        uv = homogeneous[:, :2] / homogeneous[:, 2:]
        uv = uv[np.argsort(uv[:, 0])]
        x = np.arange(max(0, int(np.ceil(uv[0, 0]))), min(w, int(uv[1, 0]) + 1))
        y = np.rint(np.interp(x, uv[:, 0], uv[:, 1])).astype(int)
        in_view = (y >= 2) & (y < h - 2)
        x, y = x[in_view], y[in_view]
        seen = known[y - 2, x] & known[y + 2, x]
        if seen.sum() < max(16, .08 * w) or not np.any(image != image[0, 0]):
            continue
        above = image[y[seen] - 2, x[seen]].astype(float)
        below = image[y[seen] + 2, x[seen]]
        channel_step = np.abs(above - below).max(axis=1)
        if np.quantile(channel_step, .85) <= 8:
            confirmed += 1
    return confirmed if confirmed >= max(3, (2 * view_count + 2) // 3) else 0


def _height_above_frame(cameras, intrinsics, width, forward, far_wall):
    """Fit the upper frame boundary for every exposure, including frames without sampled depth."""
    lenses = np.broadcast_to(intrinsics, (len(cameras), 3, 3))
    if not np.isfinite(lenses).all() or np.any(lenses[:, (0, 1), (0, 1)] <= 0):
        return None
    try:
        inverse = np.linalg.inv(lenses)
    except np.linalg.LinAlgError:
        return None
    pixels = np.array([[0., 0., 1.], [float(width), 0., 1.]])
    local_rays = pixels @ inverse.transpose(0, 2, 1) * [1, -1, -1]
    rays = local_rays @ cameras[:, :3, :3].transpose(0, 2, 1)
    approach = rays[:, :, :2] @ forward
    if not np.isfinite(rays).all() or np.any(approach <= .3):
        return None
    eye = cameras[:, :3, 3]
    distance_to_wall = (far_wall - eye[:, :2] @ forward)[:, None] / approach
    return float(np.max(eye[:, None, 2] + rays[:, :, 2] * distance_to_wall)) + .01


def complete(objects, samples, cameras, intrinsics, floor, clearance, layout):
    if not interior(layout) or len(samples)<2:
        return [], {}
    # Choose a representative optical direction. Turning to the opposite wall requires
    # registration to the set, rather than extruding another room across that camera.
    forward=-cameras[len(cameras)//2,:2,2].copy()
    length=np.linalg.norm(forward)
    if length<.65:return [], {}
    forward/=length
    if np.min(-cameras[:,:2,2]@forward)<.65:return [], {}
    right=np.array([forward[1],-forward[0]])
    support=[]; ceiling=[]; rear=[]
    names = [row['name'] for row in objects]
    has_top = any('天花' in n or '顶棚' in n or ('顶面' in n and '灯' not in n) for n in names)
    has_wall = any('端墙' in n or '远墙' in n for n in names)
    infer_top = layout['ceiling'] == 'implied' and layout.get('far_boundary') == 'wall' and not (has_top or has_wall)
    wall_views = []
    measured_top = False
    for t,image,depth,known in samples:
        if depth is None:continue
        h,w=known.shape
        yy,xx=np.indices((h,w))
        valid=known & np.isfinite(depth) & (depth>.08)
        camera=cameras[min(t,len(cameras)-1)]
        k=intrinsics[t] if intrinsics.ndim==3 else intrinsics
        pixels=np.stack([xx,yy,np.ones_like(xx)],axis=-1)
        world=((pixels@np.linalg.inv(k).T)*[1,-1,-1]*depth[:,:,None])@camera[:3,:3].T+camera[:3,3]
        center=valid & (xx>.13*w) & (xx<.87*w)
        upper=world[center & (yy>.06*h) & (yy<.24*h)]
        back=world[center & (yy>.27*h) & (yy<.68*h)]
        if len(upper)<24 or len(back)<24:continue
        support.append(np.percentile(world[valid,:2]@right,[2,98]))
        ceiling.append(float(np.percentile(upper[:,2],78)))
        rear.append(float(np.percentile(back[:,:2]@forward,88)))
        if (infer_top and not measured_top and min(h, w) >= 32 and isinstance(image, np.ndarray)
                and image.shape == (h, w, 3) and image.dtype == np.uint8):
            import cv2
            # Use the same upper depth band. A measured horizontal patch can be a real low soffit.
            safe = cv2.erode(valid.astype('uint8'), np.ones((5, 5), 'uint8')) > 0
            bottom = round(.24 * h) + 2
            nz, length = _normal_z(world[:bottom])
            usable = safe[2:bottom - 2, 2:-2] & (length > 1e-8)
            horizontal = (usable & (nz >= .70)).astype('uint8')
            _, _, stats, _ = cv2.connectedComponentsWithStats(horizontal)
            measured_top = np.any(stats[1:, cv2.CC_STAT_AREA] >= max(24, .001 * w * h))
            reaches_top = usable[:max(1, round(.05 * h))].any()
            if reaches_top and usable.sum() >= max(30, .005 * w * h) and np.quantile(nz[usable], .85) <= .40:
                wall_views.append((t, image, safe))
    if len(rear)<2:return [], {}
    z=float(np.median(ceiling))
    eye=cameras[:,:3,3]
    z=max(z,float(eye[:,2].max())+.35,floor+2.05)
    if not 1.9<z-floor<15:return [], {}
    limits=np.broadcast_to(clearance,(len(eye),))
    distance=max(float(np.median(rear)),float(np.max(eye[:,:2]@forward+limits))+.25)
    start=float((eye[:,:2]@forward).min()-.4)
    if not 1.<distance-start<160:return [], {}
    lo,hi=np.percentile(np.array(support)[:,0],10),np.percentile(np.array(support)[:,1],90)
    lo=min(lo,float((eye[:,:2]@right).min())-1.)
    hi=max(hi,float((eye[:,:2]@right).max())+1.)
    def point(x,y,height):
        return [*(right*x+forward*y),height]
    def panel(name,corners,color):
        points=np.array(corners);center=points.mean(0)
        return primitive('HULL',name,location=center.tolist(),size=[1.,1.,1.],
                         vertices=(points-center).tolist(),faces=[[0,1,2,3]],color=color)
    verified = 0
    if wall_views and not measured_top:
        join = np.array([point(lo, distance, z), point(hi, distance, z)])
        views = _wall_continues_at_rim(wall_views, join, cameras, intrinsics, len(samples))
        if views:
            upper = _height_above_frame(cameras, intrinsics, samples[0][3].shape[1], forward, distance)
            if upper is not None and z < upper < floor + 15:
                z = upper
                verified = views
    # A repeated, measured picture on a continuous wall can survive masking
    # even when the ceiling rim is entirely outside the clean depth region.
    # Do not let a purely inferred ceiling cut through this wall feature.
    if (infer_top and not measured_top and len(wall_views) >= 3 and layout.get('space') == 'room'
            and set(names) == {'地面', '背景墙', '墙面画框', '画框内板'}):
        frame = next(row for row in objects if row['name'] == '墙面画框')
        points = np.asarray(frame.get('vertices', ()))
        if points.ndim == 2 and points.shape[1] == 3 and len(points):
            crown = np.max(points[:, 2]) + frame['location'][2]
            if z < crown:
                upper = _height_above_frame(cameras, intrinsics, samples[0][3].shape[1], forward, distance)
                if upper is not None and crown <= upper < floor + 15.:
                    z = upper
    result=[]
    if not has_top:
        result.append(panel('室内天花',[point(lo,start,z),point(lo,distance,z),point(hi,distance,z),point(hi,start,z)],[.34,.35,.36]))
    if layout.get('far_boundary')=='wall' and not has_wall:
        result.append(panel('室内远墙',[point(lo,distance,floor),point(hi,distance,floor),
                                      point(hi,distance,z),point(lo,distance,z)],[.32,.34,.35]))
    return result, dict(source='semantic_room_and_masked_depth',depth_views=len(rear),
                        ceiling=layout['ceiling'],far_boundary=layout.get('far_boundary','unknown'),
                        added=[item['name'] for item in result],
                        **({'wall_to_frame_edge_views':verified} if verified else {}))


def _floor_edge(floor, wall):
    """Find the visible floor transition under wall pixels across separated columns."""
    height,width=floor.shape
    points=[]
    for x in range(4,width-4,4):
        for y in np.flatnonzero(floor[:,x]):
            if (height*.40<y<height*.98 and floor[y:y+8,x].mean()>.74
                    and wall[max(0,y-18):y,x].sum()>=3 and not floor[y-13:y-2,x].any()):
                points.append((x,y))
                break
    if len(points)<7:return None
    xy=np.array(points)
    best=np.empty(0,int)
    for a in xy[::2]:
        for b in xy[::2]:
            if b[0]-a[0]<.16*width:continue
            slope=(b[1]-a[1])/(b[0]-a[0])
            if abs(slope)>.6:continue
            agree=np.flatnonzero(abs(xy[:,1]-a[1]-slope*(xy[:,0]-a[0]))<.021*height)
            if len(agree)>len(best):best=agree
    if len(best)<max(6,.58*len(xy)):return None
    x,y=xy[best].T
    return np.polyval(np.polyfit(x,y,1),[0,width])/height


def _depth_planes(depth, camera, intrinsics, source_size, floor, wall):
    """Measure the world-space orientation of independently coloured, unoccluded surfaces."""
    import cv2
    h,w=floor.shape
    xx,yy=np.meshgrid(np.arange(w),np.arange(h))
    k=np.array(intrinsics,copy=True)
    k[0]*=w/source_size[0];k[1]*=h/source_size[1]
    rays=(np.stack([xx,yy,np.ones_like(xx)],axis=-1)@np.linalg.inv(k).T*[1,-1,-1])@camera[:3,:3].T
    valid=np.isfinite(depth)&(depth>.05)
    world=rays*np.where(valid,depth,0)[:,:,None]
    nz, length = _normal_z(world)
    orientations=[]
    for region in (floor,wall):
        safe=region&valid
        inside=cv2.erode(safe.astype('uint8'),np.ones((5,5),np.uint8))[2:-2,2:-2]>0
        values=nz[inside&np.isfinite(nz)&(length>1e-8)]
        if len(values)<max(30,.005*w*h):return None
        orientations.append(float(np.median(values)))
    return orientations if orientations[0]>=.70 and orientations[1]<=.40 else None


def returning_surfaces(shot, fps, wall, ground, ceiling, donor_wall, donor_floor, panels, cancel, *, minimum_depth=None):
    """Fit the existing room shell in this camera gauge using an independently matched wall."""
    import cv2
    import json
    try:from .blockout_fit import exclusion
    except ImportError:from blockout_fit import exclusion
    folder=Path(shot.get('unrefined_camera',shot['camera'])).parent.parent
    man=json.loads((folder/'people.json').read_text('utf8'))
    colors=np.array([donor_floor['color'],donor_wall['color']])
    srgb=np.where(colors<=.0031308,12.92*colors,1.055*colors**(1/2.4)-.055)
    lab=cv2.cvtColor(np.uint8(np.round(srgb*255))[None],cv2.COLOR_RGB2LAB)[0].astype(float)
    if np.linalg.norm(lab[0,1:]-lab[1,1:])<30:return None
    with np.load(shot['camera'],allow_pickle=False) as track:
        cams=track['camera_to_world']
        lens=track['intrinsics_frames'] if 'intrinsics_frames' in track else track['intrinsics']
    cap=cv2.VideoCapture(str(folder/'input.mp4'))
    measurements=[]
    plane_frames={}
    support={p['id']:[] for p in panels}
    depth_steps={p['id']:[] for p in panels}
    try:
        measured_depth={}
        if panels or minimum_depth is not None:
            with np.load(folder/'da3-raw.npz',allow_pickle=False) as raw:
                measured_depth=dict(zip(map(int,raw['indices']),raw['depth']))
        sample_frames=set(np.linspace(0,len(cams)-1,min(12,len(cams))).round().astype(int))
        for t in sorted(sample_frames|measured_depth.keys()):
            cancel()
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(t))
            ok,image=cap.read()
            if not ok:continue
            h,w=image.shape[:2]; size=(320,round(320*h/w)); small=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
            mask=cv2.resize(exclusion(man,int(t),fps,w,h),size,interpolation=cv2.INTER_NEAREST)>0
            mask[:2]=mask[-2:]=False
            chroma=cv2.cvtColor(small,cv2.COLOR_BGR2LAB)[:,:,1:].astype(float)
            fdist,wdist=[np.linalg.norm(chroma-c[1:],axis=2) for c in lab]
            floor_pixels=mask&(fdist<27)&(fdist+8<wdist)
            wall_pixels=mask&(wdist<27)&(wdist+8<fdist)
            if floor_pixels.mean()<.008 or wall_pixels.mean()<.025:continue
            cam=cams[t]; K=lens[t] if lens.ndim==3 else lens
            bounds=_floor_edge(floor_pixels,wall_pixels)
            if bounds is not None:measurements.append((int(t),bounds))
            z=None
            if t in measured_depth:
                z=cv2.resize(measured_depth[t].astype('f4'),size)
                if minimum_depth is not None:
                    orientation=_depth_planes(z,cam,K,(w,h),floor_pixels,wall_pixels)
                    if orientation:plane_frames[int(t)]=orientation
            for panel in panels:
                world=np.asarray(panel['vertices'])+panel['location']
                local=(world-cam[:3,3])@cam[:3,:3]*[1,-1,-1]
                if local[:,2].min()<=.05:continue
                uv=local@K.T
                xy=(uv[:,:2]/uv[:,2,None]*np.asarray(size)/[w,h]).round().astype('int32')
                region=np.zeros(mask.shape,np.uint8)
                cv2.fillConvexPoly(region,cv2.convexHull(xy),1)
                visible=region.astype(bool)&mask
                if visible.sum()>=.007*mask.size:
                    support[panel['id']].append(float((floor_pixels|wall_pixels)[visible].mean()))
                if z is not None:
                    valid=mask&np.isfinite(z)&(z>.05)
                    ring=np.ones((11,11),np.uint8)
                    inner=z[valid&(region>cv2.erode(region,ring))]
                    outer=z[valid&(cv2.dilate(region,ring)>region)]
                    if min(inner.size,outer.size)>=30:
                        depth_steps[panel['id']].append(float(np.median(inner)/np.median(outer)))
    finally:cap.release()
    if len(measurements)<3:return None
    if minimum_depth is not None:
        # A foreground actor can hide the join even when patches of both planes
        # remain visible. Require repeated depths and joins, including two jointly seen.
        if len(plane_frames)<3 or sum(t in plane_frames for t,_ in measurements)<2:return None
    edges=np.array([edge for _,edge in measurements]); center=np.median(edges,axis=0)
    index=int(np.argmin(np.abs(edges-center).sum(axis=1)))
    t,edge=measurements[index]
    cam=cams[t]; K=lens[t] if lens.ndim==3 else lens
    # Keep the physical support plane and the foreground cast. Only the
    # wall-floor intersection and the width of the enclosing surfaces change.
    z=ground['location'][2]+ground['size'][2]/2
    x=np.array([-.055,1.055])
    y=edge[0]+(edge[1]-edge[0])*x
    rays=(np.column_stack([x*w,y*h,np.ones(2)])@np.linalg.inv(K).T*[1,-1,-1])@cam[:3,:3].T
    if np.any(rays[:,2]>=-1e-4):return None
    distance=(z-cam[2,3])/rays[:,2]
    clearance=minimum_depth
    if clearance is None:
        clearance=float(np.min((np.asarray(wall['vertices'])+wall['location']-cam[:3,3])@(-cam[:3,2])))
    if min(distance)<max(1.,clearance) or max(distance)>120:return None
    a,b=cam[:3,3]+distance[:,None]*rays
    top_rays=(np.column_stack([x*w,[-.08*h,-.08*h],np.ones(2)])@np.linalg.inv(K).T*[1,-1,-1])@cam[:3,:3].T
    top=max((cam[:3,3]+distance[:,None]*top_rays)[:,2].max(),z+2.05)
    def set_vertices(row,world):
        mid=world.mean(axis=0)
        row.update(location=mid.tolist(),vertices=(world-mid).tolist())
    wall_points=np.array([a,b,b,a]);wall_points[2:,2]=top
    if minimum_depth is not None:
        depths=np.einsum('tvi,ti->tv',wall_points[None,:,:]-cams[:,None,:3,3],-cams[:,:3,2])
        if np.min(depths)<minimum_depth:return None
    set_vertices(wall,wall_points)
    if ceiling is not None:
        roof=np.array(ceiling['vertices'])+ceiling['location']
        roof[1:3]=wall_points[[3,2]]
        roof[:,2]=top
        set_vertices(ceiling,roof)
    # Center/width of the floor may have been bounded by the old near wall.
    middle=np.array(ground['location'][:2]); half=np.array(ground['size'][:2])/2
    lo=np.minimum(middle-half,np.minimum(a[:2],b[:2])-.1)
    hi=np.maximum(middle+half,np.maximum(a[:2],b[:2])+.1)
    ground['location'][:2]=((lo+hi)/2).tolist();ground['size'][:2]=(hi-lo).tolist()
    wall['color']=list(donor_wall['color']);ground['color']=list(donor_floor['color'])
    rejected=[key for key,values in support.items() if len(values)>=3 and np.median(values)>=.68
              and np.percentile(values,25)>=.50 and len(depth_steps[key])>=3
              and np.percentile(np.abs(np.array(depth_steps[key])-1),80)<.12]
    return dict(sample_frames=[v[0] for v in measurements],reference_frame=t,
                **({'depth_plane_vertical_components':plane_frames} if minimum_depth is not None else {}),
                floor_edge_uv=edge.tolist(),retired_panels=rejected,
                panel_surface_agreement={k:[round(x,3) for x in v] for k,v in support.items()},
                panel_depth_ratios={k:[round(x,3) for x in v] for k,v in depth_steps.items()})


def _measured_wall(rows, ground, measured):
    """Find two separated upright patches of one surface and a measured floor patch."""
    floor_z=ground['location'][2]+ground['size'][2]/2
    walls=[];floor_seen=False
    for row in rows:
        if row['kind']!='HULL' or row['name']!='背景占位' or row['id'] not in measured:continue
        points=np.asarray(row['vertices'])+row['location']
        color=np.asarray(row['color'])
        height=np.ptp(points[:,2])
        if height<.15 and abs(np.median(points[:,2])-floor_z)<.30:
            floor_seen|=np.linalg.norm(color-ground['color'])<.09
            continue
        if height<.70 or abs(points[:,2].min()-floor_z)>.55:continue
        xy=points[:,:2];center=xy.mean(axis=0)
        _,_,axes=np.linalg.svd(xy-center,full_matrices=False)
        span,thickness=np.ptp((xy-center)@axes.T,axis=0)
        if span>=.7 and thickness<.35*span:
            walls.append((row,center,axes,span,color))
    if not floor_seen:return None
    for i,(row,center,axes,span,color) in enumerate(walls):
        for _,other,directions,width,tone in walls[:i]:
            along,across=np.abs(axes@(other-center))
            if (abs(axes[0]@directions[0])>.9 and along>.5*(span+width) and across<.6
                    and np.linalg.norm(color-tone)<.09):
                return row
    return None


def _wall_row(shot,place):
    sid=str(shot['id'])
    row=primitive('HULL','室内远墙',size=[1.,1.,1.],rotation=[0.,0.,0.],faces=[[0,1,2,3]],
                  shot_id=sid,frames=[shot['first']+1,shot['end']+1],set_place=place,set_asset=f'{place}/{sid}/室内远墙/1')
    row['id']=f"shot-{sid}-"+row['id']
    return row


def reconcile(data,objects,reports,cancel,previous_room=None):
    """Carry a measured floor and the same wall across a cut to a closer view."""
    try:from . import blockout_set_fit
    except ImportError:import blockout_set_fit
    plan=data.get('scene_continuity') or {}
    views={str(v['shot']):v for v in plan.get('views',[])}
    shots=data['shots']
    if previous_room:
        previous_shot,previous_rows,previous_report=previous_room
        shots=[previous_shot,*shots]
        reports=[previous_report,*reports]
        all_rows=[*previous_rows,*objects]
    else:all_rows=objects
    features={}
    for i in range(1,len(shots)):
        donor,shot=shots[i-1:i+1]
        before,after=reports[i-1:i+1]
        if after.get('structures'):continue
        first,sid=str(donor['id']),str(shot['id'])
        if first not in views or sid not in views:continue
        previous,current=views[first].get('place'),views[sid].get('place')
        if previous!=current and any(k!=sid and v.get('place')==current for k,v in views.items()):continue
        def surfaces(key):
            return {row['name']:row for row in all_rows if str(row.get('shot_id'))==key
                    and row['name'] in ('地面','室内远墙','室内天花')}
        a,b=surfaces(first),surfaces(sid)
        if not all('地面' in s for s in (a,b)):continue
        visual=not after.get('enclosure')
        def measured(report, key, minimum):
            return {f'shot-{key}-{asset}' for asset,frames in report.get('source_palette_frames',{}).items()
                    if len(frames)>=minimum}
        donor_colors=measured(before,first,3 if visual else 1);local_colors=measured(after,sid,1)
        if a['地面']['id'] not in donor_colors:continue
        panels=[o for o in objects if str(o.get('shot_id'))==sid and o['name']=='背景占位'
                and o['id'] not in local_colors and o['kind']=='HULL']
        if visual:
            if (not panels or not previous or not current
                    or (plan.get('performance_candidates') or {}).get('state')=='observed'
                    or '室内远墙' in b or b['地面']['id'] in local_colors
                    or not all(r.get('grounded') and r.get('background_depth_min',0)>0 and
                               not r.get('cabin_context') for r in (before,after))):continue
            direct_wall=a.get('室内远墙')
            if direct_wall is None:
                direct_wall=_measured_wall([o for o in all_rows if str(o.get('shot_id'))==first],a['地面'],donor_colors)
            if direct_wall is None or direct_wall['id'] not in donor_colors:continue
            # A retake can refer to an older job whose depth cache has been moved.
            if not all((Path(s.get('unrefined_camera',s['camera'])).parent.parent/'da3-raw.npz').is_file()
                       and Path(s['camera']).is_file() for s in (donor,shot)):continue
        elif (not before.get('enclosure') or '室内远墙' not in a or '室内远墙' not in b
              or a['室内远墙']['id'] not in donor_colors or b['室内远墙']['id'] in local_colors):continue
        for key,s in ((first,donor),(sid,shot)):
            if key not in features:features[key]=blockout_set_fit.room_background_views(s,data['fps'],cancel)
        match=blockout_set_fit.shared_wall_patch(features[first],features[sid])
        if not match:continue
        if visual:
            # Keep the generated geometry intact until both source views independently
            # resolve a horizontal support, vertical wall, and the target panel's depth.
            source_ground=deepcopy(a['地面']);source_wall=_wall_row(donor,previous)
            target_ground=deepcopy(b['地面']);target_wall=_wall_row(shot,current)
            source_proof=returning_surfaces(donor,data['fps'],source_wall,source_ground,None,direct_wall,
                a['地面'],[],cancel,minimum_depth=before['background_depth_min'])
            if not source_proof:continue
            evidence=returning_surfaces(shot,data['fps'],target_wall,target_ground,None,direct_wall,
                a['地面'],panels,cancel,minimum_depth=after['background_depth_min'])
            if not evidence or not evidence['retired_panels']:continue
            # A saved neighbouring shot supplies measurements only. A legacy
            # project may have wall fragments without an editable full wall.
            add_donor='室内远墙' not in a and not (previous_room and i==1)
            if len(objects)+int(add_donor)+1-len(evidence['retired_panels'])>300:continue
            enclosure=dict(source='masked_depth_wall_floor',far_boundary='wall',ceiling='unobserved',added=['室内远墙'])
            if add_donor:
                a['地面'].update(source_ground);a['室内远墙']=source_wall;objects.append(source_wall)
                before['enclosure']=dict(enclosure,surface_measurement=source_proof)
                before.setdefault('source_palette_frames',{})[source_wall['id'][len('shot-'+first+'-'):]]=source_proof['sample_frames']
            b['地面'].update(target_ground);b['室内远墙']=target_wall;objects.append(target_wall)
            after['enclosure']=enclosure
        else:
            evidence=returning_surfaces(shot,data['fps'],b['室内远墙'],b['地面'],b.get('室内天花'),
                                        a['室内远墙'],a['地面'],panels,cancel)
        if evidence is None:continue
        if previous and current and previous!=current:
            views[sid]['place']=previous
            for row in objects:
                if str(row.get('shot_id'))==sid and row.get('set_place')==current:
                    row['set_place']=previous
                    if row.get('set_asset','').startswith(current+'/'):
                        row['set_asset']=previous+row['set_asset'][len(current):]
            plan['places']={place:[key for key,v in views.items() if v.get('place')==place]
                            for place in dict.fromkeys(v['place'] for v in views.values() if v.get('place'))}
        for name in ('地面','室内远墙'):
            if name in a and a[name].get('set_asset'):b[name]['set_asset']=a[name]['set_asset']
        objects[:]=[o for o in objects if o['id'] not in evidence['retired_panels']]
        proof=dict(shots=[first,sid],**match)
        if proof not in plan.setdefault('place_links',[]):plan['place_links'].append(proof)
        after['returning_room']=dict(**proof,**evidence)
