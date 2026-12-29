"""Fit stock, editable set pieces to source observations in the current camera gauge."""
import math
from pathlib import Path

import numpy as np

try:
    from .set_parts import catalog
except ImportError:
    from set_parts import catalog


def part_row(key, ident, center, yaw, scale=1., color=(.48,.44,.38)):
    part = catalog().get(key)
    if not part:
        return None
    return dict(id=ident, name=part['title'], kind='BOX', location=np.asarray(center).tolist(),
                rotation=[0.,0.,float(yaw)], size=(np.asarray(part['dimensions'])*scale).tolist(),
                color=list(color), set_part=dict(id=key, quarter_turn=0))


def _room_samples(path, tracks, fps, camera_count, cancel):
    import cv2
    try:
        from .blockout_fit import exclusion
    except ImportError:
        from blockout_fit import exclusion
    capture=cv2.VideoCapture(str(path))
    result=[]
    try:
        for frame in sorted({int((camera_count-1)*t) for t in (.18,.48,.80)}):
            cancel()
            capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,image=capture.read()
            if not ok:continue
            h,w=image.shape[:2]
            mask=exclusion(tracks,frame,fps,w,h)
            gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(320,160))
            valid=cv2.resize(mask,(320,160),interpolation=cv2.INTER_NEAREST).astype(bool)
            result.append((frame,gray,valid))
    finally:
        capture.release()
    return result


def _exclude_stack(samples, plan):
    """A foreground carton edge is neither a jamb nor a shelf on the rear wall."""
    if not isinstance(plan,dict) or plan.get('kind')!='carton_stack':
        return False
    try:
        boxes=np.asarray(plan.get('boxes'),float)
        grid=np.asarray(plan.get('grid'),float)
        track=np.asarray(plan.get('track'),float)
    except (TypeError,ValueError):
        return False
    if (boxes.ndim!=2 or boxes.shape[1]!=4 or len(boxes)<2 or grid.shape!=(2,) or min(grid)<=0
            or track.ndim!=2 or track.shape[1]!=4 or len(track)<2 or min(np.diff(track[:,0]))<=0
            or not all(np.isfinite(a).all() for a in (boxes,grid,track))
            or np.any(boxes[:,2:]<=boxes[:,:2]) or np.any(boxes[:,:2]<0) or np.any(boxes[:,2:]>grid)):
        return False
    width,height=boxes[0,2:]-boxes[0,:2]
    for frame,_,mask in samples:
        regions=list(boxes[1:])
        if frame>=track[-1,0]:
            regions.append(boxes[0])
        elif frame>=track[0,0]:
            x,y,tilt=(np.interp(frame,track[:,0],v) for v in track.T[1:])
            c,s=np.cos(tilt),np.sin(tilt)
            corners=np.array([[x+c*u-s*v,y+s*u+c*v] for u in (-width*.5,width*.5) for v in (-height,0.)])
            regions.append(np.r_[corners.min(axis=0),corners.max(axis=0)])
        for rect in regions:
            lo,hi=rect.reshape(2,2)*mask.shape[::-1]/grid
            x,y=np.maximum(np.floor(lo).astype(int)-3,0)
            u,v=np.maximum(np.ceil(hi).astype(int)+3,0)
            mask[y:v,x:u]=False
    return True


def _fixture_anchor(samples, shelf):
    """Find repeated shelf lines or a pair of upright jambs outside the people."""
    import cv2
    from scipy.ndimage import gaussian_filter1d
    candidates=[]
    for frame,gray,valid in samples:
        edges=cv2.Canny(gray,30,95)
        edges[~valid]=0
        lines=cv2.HoughLinesP(edges,1,np.pi/180,12,minLineLength=12 if shelf else 37,maxLineGap=4)
        if lines is None:continue
        if shelf:
            spans=[]
            for x,y,xx,yy in lines[:,0]:
                if abs(yy-y)<.17*abs(xx-x) and 7<y<143:
                    spans.append((min(x,xx),max(x,xx),y))
            votes=np.zeros((16,320),bool)
            for x,xx,y in spans:votes[y//10,x:xx+1]=True
            support=gaussian_filter1d(votes.sum(axis=0).astype(float),8.)
            if support.max()<1.8:continue
            x=float(np.average(np.arange(320),weights=np.where(support>=.75*support.max(),support,0)))
        else:
            uprights=[((x+xx)*.5,min(y,yy),max(y,yy)) for x,y,xx,yy in lines[:,0]
                      if abs(x-xx)<.12*abs(y-yy)]
            pairs=[(min(hi,hj)-max(lo,lj), (x+y)*.5)
                   for x,lo,hi in uprights for y,lj,hj in uprights if 27<y-x<136]
            if not pairs or max(pairs)[0]<38:continue
            x=max(pairs)[1]
        candidates.append((frame,x/320))
    if len(candidates)<2:return None
    x=float(np.median([v for _,v in candidates]))
    near=[(f,v) for f,v in candidates if abs(v-x)<.13]
    return (near[len(near)//2][0],x) if len(near)>=2 else None


def room_parts(shot, view, observation, rows, cameras, intrinsics, size, people, video, fps, cancel):
    layout=observation.get('layout',{})
    if layout.get('setting')!='indoor' or layout.get('space')!='room' or layout.get('camera') not in ('static','handheld'):
        return []
    landmarks={str(k).strip().lower() for k in layout.get('landmarks',())}
    if not rows or rows[0]['name']!='地面' or rows[0]['kind']!='BOX':return []
    floor=rows[0]['location'][2]+rows[0]['size'][2]/2
    ground_forward=-cameras[len(cameras)//2,:2,2].copy()
    if np.linalg.norm(ground_forward)<.65:return []
    ground_forward/=np.linalg.norm(ground_forward)
    yaw=math.atan2(ground_forward[0],-ground_forward[1])
    lenses=np.broadcast_to(intrinsics,(len(cameras),3,3))
    output=[]
    specs=[]
    if landmarks & {'shelf','bookshelf','bookshelves','shelves','shelving','display rack','video shelf'}:
        specs.append(('furniture.shelf',True))
    if landmarks & {'door','glass door','doorway'} and not any(r['kind']=='DOOR' for r in rows):
        specs.append(('furniture.door',False))
    elif landmarks & {'window','windows'}:
        specs.append(('furniture.window',False))
    if specs:
        samples=_room_samples(video,people,fps,len(cameras),cancel)
        _exclude_stack(samples,shot.get('stack_contact'))
        roots=[]
        for actor in shot.get('actors',[]):
            with np.load(actor['data'],allow_pickle=False) as poses:
                centers=poses['root_positions']
                observed=cameras[poses['indices']]
                roots.extend(-np.einsum('ij,ij->i',centers-observed[:,:3,3],observed[:,:3,2]))
        for key,shelf in specs:
            anchor=_fixture_anchor(samples,shelf)
            if anchor is None:continue
            frame,x=anchor
            cam=cameras[frame];K=lenses[frame]
            # Preserve a working aisle behind the cast. Far-wall gauge can vary wildly with cropped depth.
            depth=max(1.6,float(np.percentile(roots,85))+.80) if roots else 3.
            ray=cam[:3,:3]@np.array([(x*size[0]-K[0,2])/K[0,0],0.,-1.])
            center=cam[:3,3]+depth*ray
            if key not in catalog():continue
            height=catalog()[key]['dimensions'][2]
            center[2]=floor+height*.5+(.8 if key=='furniture.window' else 0.)
            r=part_row(key,'observed-'+key,center,yaw)
            if not r:continue
            # Scene continuity clusters corresponding views by actual background matches.
            # A room can have different shelving on opposite walls.
            if view.get('location'):
                r['set_asset']=view['location']+'/'+key
            r['source']='semantic_landmark_and_background_lines'
            output.append(r)

    seated=observation.get('subjects',[])
    chair_seen=any(sum(str(s.get('kind','')).lower()=='chair' and s.get('confidence',0)>=.35
                       for s in a.get('samples',[]))>=2 for a in view.get('visible',[]))
    if (len(shot.get('actors',[]))==len(seated)==1 and seated[0].get('posture')=='seated'
            and chair_seen and landmarks & {'desk','office desk','writing desk','table'}):
        actor=shot['actors'][0]
        with np.load(actor['data'],allow_pickle=False) as body:
            center=np.median(body['root_positions'],axis=0)
        front=-ground_forward
        for r in office_rows(center,front,floor,actor['id']):
            output.append(r)
    return output


def office_rows(pelvis,front,floor,actor):
    yaw=math.atan2(-front[0],front[1])
    rows=[]
    for key,offset,color in [('furniture.chair',0.,(.18,.20,.21)),('furniture.desk',.62,(.41,.30,.20))]:
        if key not in catalog():continue
        center=np.array([*(pelvis[:2]+offset*front[:2]),floor+catalog()[key]['dimensions'][2]/2])
        # The desk modesty panel is on its local -Y. Its open side must
        # face back toward the chair so the occupant can put knees underneath.
        heading=yaw+math.pi if key=='furniture.desk' else yaw
        row=part_row(key,'office-'+key,center,heading,color=color)
        row.update(office_occupant=str(actor),source='seated_subject_and_verified_chair_and_desk')
        rows.append(row)
    return rows

def vehicle_cues(image, box, outline=None):
    """Compact orientation evidence inside the visible vehicle, in original image pixels."""
    import cv2
    h,w=image.shape[:2]
    x,y,xx,yy=np.rint(box).astype(int)
    x,xx=np.clip([x,xx],0,w)
    y,yy=np.clip([y,yy],0,h)
    if xx-x<28 or yy-y<22:return {}
    crop=image[y:yy,x:xx]
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    inside=np.ones(crop.shape[:2],np.uint8)
    if outline is not None and len(outline)>=3:
        inside.fill(0);cv2.fillPoly(inside,[np.rint(outline-[x,y]).astype(np.int32)],1)
    # Paint, faces and billboards are not tail lights. Seek compact, strongly
    # red islands next to a neutral body or a grey bumper on the lower half.
    hue,sat,val=hsv.transpose(2,0,1)
    red=((hue<9)|(hue>172))&(sat>88)&(val>50)&(inside!=0)
    red[:int(.36*len(red))]=False
    red[int(.92*len(red)):]=False
    count,labels,stats,centers=cv2.connectedComponentsWithStats(red.astype(np.uint8))
    points=[]
    for i in range(1,count):
        l,t,bw,bh,area=stats[i]
        if not 6<=area<=.060*red.size or not .52<=bw/max(bh,1)<=5.:continue
        if bw<.015*(xx-x) or bh<.014*(yy-y) or area<.32*bw*bh:continue
        pigment=labels[t:t+bh,l:l+bw]==i
        hues=hue[t:t+bh,l:l+bw][pigment].astype(int)
        if (np.median(np.minimum(hues,180-hues))>5 or np.median(sat[t:t+bh,l:l+bw][pigment])<113):continue
        ry=max(3,bh);rx=max(4,bw)
        roi=np.s_[max(0,t-ry):min(len(red),t+bh+ry),max(0,l-rx):min(red.shape[1],l+bw+rx)]
        neutral=(sat[roi]<76)&(val[roi]>48)&(inside[roi]!=0)
        if neutral.mean()<.30:continue
        points.append((int(area),*(centers[i]+[x,y])))
    cues={}
    neutral=(sat<70)&(inside!=0)
    bands=[]
    for lo,hi,coverage in ((.09,.32,.43),(.68,.80,.12)):
        window=np.s_[int(len(val)*lo):int(len(val)*hi),:]
        mask=neutral[window]
        if mask.mean()>=coverage:bands.append(float(np.median(val[window][mask])))
    # A foreground shoulder can leave only one headlamp and a narrow strip of
    # bonnet. Either a bright bonnet or a shadowed grille contrasts with glass.
    if len(bands)==2 and bands[0]>60 and abs(bands[0]-bands[1])>16:
        cues['front_profile']=True
    if points:
        _,px,py=max(points)
        cues['rear_light']=[float(px),float(py)]
    sampled=crop[(inside!=0)&(sat<110)&(val>32)]
    if len(sampled)>60:
        cues['color']=(np.median(sampled,axis=0)[::-1]/255).tolist()
    paint=crop[(inside!=0)&(sat<82)&(val>100)]
    if len(paint)>max(50,.04*np.count_nonzero(inside)):
        cues['body_paint']=(np.percentile(paint,70,axis=0)[::-1]/255).tolist()
    blue=(inside!=0)&(hue>=94)&(hue<=120)&(sat>115)&(val>52)
    if np.count_nonzero(blue)>.018*np.count_nonzero(inside):
        cues['blue_paint']=(np.median(crop[blue],axis=0)[::-1]/255).tolist()
    return cues


def stock_vehicle(track, proxy, cameras, intrinsics, floor, size, source_path=None):
    """Fit an isotropically scaled mesh, validating withheld frames against detected edges."""
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial import ConvexHull
    label=track.get('label','').lower()
    key={'car':'vehicle.sedan','motor vehicle':'vehicle.sedan','van':'vehicle.van','bus':'vehicle.bus',
         'truck':'vehicle.truck','pickup truck':'vehicle.pickup','suv':'vehicle.suv'}.get(label)
    if key is None:
        # Older unspecialized observations require a recognized car in the shot's scene landmarks.
        if not track.get('car_landmark') or label not in ('','vehicle'):return None,{'reason':'unconfirmed_vehicle_class'}
        key='vehicle.sedan'
    preferred=track.get('matched_part')
    if key in ('vehicle.sedan','vehicle.suv','vehicle.van') and preferred in ('vehicle.sedan','vehicle.suv','vehicle.van'):
        key=preferred
    asset=catalog().get(key)
    if not asset:return None,{'reason':'missing_stock_mesh'}
    views=track['views']
    boxes=np.asarray([v['box'] for v in views])
    frames=np.array([v['frame'] for v in views])
    valid=(boxes>3)&(boxes<np.tile(size,2)-3)
    if np.max(valid.sum(1))<3:return None,{'reason':'insufficient_visible_edges'}
    held=np.arange(len(views))%3==1
    if not held.any():return None,{'reason':'no_holdout'}
    colors=[];lamps=[];lamp_indices=[];front_views=0
    capture=None
    try:
        for i,v in enumerate(views):
            cues=v.get('appearance')
            if cues is None and source_path:
                if capture is None:capture=cv2.VideoCapture(str(source_path))
                capture.set(cv2.CAP_PROP_POS_FRAMES,int(frames[i]));ok,img=capture.read()
                if ok:cues=vehicle_cues(img,boxes[i])
            if cues:
                front_views+=bool(cues.get('front_profile'))
                if 'color' in cues:colors.append(cues['color'])
                if 'rear_light' in cues:
                    lamps.append(cues['rear_light']);lamp_indices.append(i)
    finally:
        if capture is not None:capture.release()

    # A detector box alone is 180-degree ambiguous. Use a consistent rear-light
    # bearing when available; otherwise retain the axial fit as an editable estimate.
    rear=len(lamps)>=max(3,len(views)*.4)
    if not rear and front_views<max(3,.4*len(views)):
        return None,{'reason':'ambiguous_heading','rear_light_views':len(lamps),'front_profile_views':front_views}
    extents=np.median(boxes[:,2:]-boxes[:,:2],axis=0)
    if extents[0]<.07*size[0] and not rear:return None,{'reason':'too_little_visible_vehicle'}
    if np.any(extents<28):return None,{'reason':'too_little_visible_vehicle'}
    coords=np.unique(np.concatenate([m['vertices'] for m in asset['meshes']]),axis=0)
    shell=coords[ConvexHull(coords).vertices]
    dims=np.array(asset['dimensions'])
    rear_corners=np.array([[-dims[0]*.41,-dims[1]*.495,dims[2]*.42],[dims[0]*.41,-dims[1]*.495,dims[2]*.42]])
    cam=cameras[frames]
    K=np.broadcast_to(intrinsics,(len(cameras),3,3))[frames]
    direction=np.asarray(proxy['location'])[:2]-cam[0,:2,3]
    front_angle=math.atan2(direction[0],-direction[1])
    clip=np.tile(size,2)
    wi=np.maximum(np.mean(boxes[:,2:]-boxes[:,:2],axis=0),40)
    weight=np.tile(wi,2)
    lamps=np.array(lamps);lamp_indices=np.asarray(lamp_indices,int)
    def project(params,points):
        x,y,yaw,scale=params
        c,s=math.cos(yaw),math.sin(yaw)
        R=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        world=points@(R*scale).T+[x,y,floor]
        local=np.einsum('tvj,tjk->tvk',world[None]-cam[:,None,:3,3],cam[:,:3,:3])
        z=np.maximum(.05,-local[:,:,2])
        return np.stack((K[:,0,0,None]*local[:,:,0]/z+K[:,0,2,None],
                         K[:,1,2,None]-K[:,1,1,None]*local[:,:,1]/z),axis=2)
    def bounds(params):
        xy=project(params,shell)
        return np.c_[xy.min(1),xy.max(1)]
    def edge_errors(params):
        projected=bounds(params)
        # An edge observed inside the frame cannot be satisfied by leaving most
        # of the vehicle outside the frame and clipping its projection to zero.
        return np.where(valid,projected,np.clip(projected,0,clip))-boxes
    def residual(params):
        err=edge_errors(params)/weight
        terms=[err[~held].ravel(),[(params[3]-1.)*.23]]
        if rear:
            members=(~held)[lamp_indices]
            p=project(params,rear_corners)[lamp_indices[members]]
            dif=(p-lamps[members,None])/wi
            near=np.argmin(np.linalg.norm(dif,axis=2),axis=1)
            terms.append(dif[np.arange(len(near)),near].ravel()*.55)
        return np.concatenate(terms)
    midpoint=front_angle+math.pi if rear else front_angle
    evidence='rear_light' if rear else 'front_axial_estimate'
    optical_yaw=math.atan2(cam[0,0,2],-cam[0,1,2])
    prior=track.get('matched_heading')
    spread=1.5
    if prior is not None and prior.get('heading_evidence')==evidence and 'view_heading_offset' in prior:
        # This is the same parked car against the same measured background.
        # A cropped return cannot flip it side-on to improve a truncated edge.
        midpoint=optical_yaw+prior['view_heading_offset']
        spread=.18
    fits=[]
    for offset in (0.,-.60*spread,.60*spread):
        yaw=midpoint+offset
        initial=[*proxy['location'][:2],yaw,1.]
        left=[-300,-300,midpoint-spread,.65];right=[300,300,midpoint+spread,1.55]
        result=least_squares(residual,initial,bounds=(left,right),loss='soft_l1',f_scale=.065,max_nfev=65,
                             diff_step=.00004)
        fits.append((result.cost,result.x))
    params=min(fits,key=lambda f:f[0])[1]
    delta=abs(edge_errors(params))[held]
    error=float(np.median(delta[valid[held]])) if valid[held].any() else 1e6
    tail=float(np.quantile((delta/weight)[valid[held]],.90)) if valid[held].any() else 1e6
    report=dict(requested=key,heldout_mesh_error_px=round(error,2),heldout_relative_p90=round(tail,4),
                orientation_evidence=evidence,
                rear_light_views=len(lamps),front_profile_views=front_views,checked_frames=frames[held].tolist())
    if error>max(10,min(36,.095*max(wi))) or tail>.23:
        return None,dict(report,reason='mesh_silhouette_disagrees_with_heldout')
    x,y,yaw,scale=params
    row=part_row(key,proxy['id'],[x,y,floor+.5*scale*dims[2]],yaw,scale,
                 np.median(colors,axis=0).tolist() if colors else proxy['color'])
    row.update(name=proxy['name'],source='multiview_stock_vehicle',heading_evidence=evidence,
               view_heading_offset=math.atan2(math.sin(yaw-optical_yaw),math.cos(yaw-optical_yaw)))
    return row,dict(report,adopted=key)


def enveloping_vehicle_tracks(tracks, people, fps):
    """A single vehicle cannot encompass two separate vehicles with an actor between them."""
    by_frame={str(t['id']):{v['frame']:np.asarray(v['box']) for v in t['views']} for t in tracks}
    rejected=set()
    for ident,views in by_frame.items():
        confirmations=0
        for f,b in views.items():
            width,height=b[2:]-b[:2]
            smaller=[]
            for other,rows in by_frame.items():
                if other==ident or f not in rows:continue
                box=rows[f];extent=box[2:]-box[:2]
                common=np.maximum(0.,np.minimum(box[2:],b[2:])-np.maximum(box[:2],b[:2])).prod()
                if .04*width<extent[0]<.70*width and common>.72*extent.prod():
                    smaller.append(box)
            if len(smaller)<2:continue
            ordered=sorted(smaller,key=lambda box:box[0])
            left,right=ordered[0],ordered[-1]
            if right[0]-left[2]<.13*width:continue
            observed_frame=round(f*people.get('fps',fps)/fps)
            for track in people.get('tracks',[]):
                actor=next((r['boxes'][observed_frame-r['first']] for r in track.get('runs',[])
                            if r['first']<=observed_frame<r['end']),None)
                if actor is None:continue
                ax=(actor[0]+actor[2])*.5
                if left[2]<ax<right[0] and min(b[3],actor[3])-max(b[1],actor[1])>.40*height:
                    confirmations+=1;break
        if confirmations>=3:rejected.add(ident)
    return rejected


def returning_vehicle(shot_id, track, links, verified, size, *, registered=None):
    """Require a matching background, screen track and vehicle colour before reusing a parked car."""
    boxes=np.asarray([v['box'] for v in track['views']])/np.tile(size,2)
    colors=[v['appearance']['color'] for v in track['views'] if v.get('appearance',{}).get('color')]
    if not colors or np.max(np.ptp(boxes,axis=0))>.16:return None
    center=np.median(boxes,axis=0);color=np.median(colors,axis=0)
    matches=[]
    owners=set()
    if registered and registered.get('matches',0)>=30 and registered.get('coverage',0)>=.9:
        owners.add(str(registered['owner']))
    for link in links:
        pair=[str(s) for s in link['shots']]
        scores=link.get('background_cosines',[])
        if str(shot_id) not in pair or len(scores)<2 or min(scores)<.98:continue
        owners.add(pair[1-pair.index(str(shot_id))])
    for previous in owners:
        for row,prior_boxes,prior_color in verified.get(previous,[]):
            delta=np.abs(center-np.median(prior_boxes,axis=0))
            if (np.max(np.ptp(prior_boxes,axis=0))<.16 and delta.max()<.072
                    and abs(color-prior_color).max()<.14):
                matches.append(row)
    return matches[0] if len(matches)==1 else None


def shade_vehicle(mesh, asset_id, owner=None):
    """Keep the stock mesh editable and distinguish tyres, glazing and painted bodywork."""
    if asset_id not in {'vehicle.sedan','vehicle.suv','vehicle.van','vehicle.pickup','vehicle.bus','vehicle.truck'}:
        return
    part=catalog().get(asset_id)
    if not part or sum(len(m['faces']) for m in part['meshes'])!=len(mesh.polygons):return
    from .compat import solid_material
    def slot(role,color,roughness,metallic):
        for i,material in enumerate(mesh.materials):
            if material and material.get('octap_vehicle_surface')==role:return i
        material=solid_material('汽车 · '+role,(*color,1.),roughness=roughness,metallic=metallic)
        material['octap_vehicle_surface']=role
        if owner:material['octap_blockout_owner']=owner
        mesh.materials.append(material)
        return len(mesh.materials)-1
    if not mesh.materials:
        slot('车漆',(.46,.49,.51),.43,.15)
    glass=slot('车窗',(.095,.16,.19),.26,.25)
    rubber=slot('轮胎',(.034,.036,.038),.87,.0)
    count=0
    height=part['dimensions'][2]
    for segment in part['meshes']:
        verts=np.asarray(segment['vertices'])
        low,high=verts[:,2].min(),verts[:,2].max()
        wheel=low<.025*height and high<.63*height and len(verts)>15
        cabin=low>.34*height and high>.94*height and len(segment['faces'])==12
        for j,face in enumerate(segment['faces']):
            if wheel:mesh.polygons[count+j].material_index=rubber
            elif cabin and np.ptp(verts[face,2])>.10*height:
                mesh.polygons[count+j].material_index=glass
        count+=len(segment['faces'])


def duplicate_vehicle_panels(rows, report, accepted, cameras, intrinsics, size, depth_path):
    """Detect small background patches which repeat the pixels of an accepted vehicle mesh."""
    import cv2
    structure=report.get('structures',{})
    if structure.get('kind')!='OBSERVED_BACKGROUND' or not accepted:return set()
    fitted_ids=set(structure.get('screen_fit',{}).get('objects',[]))
    lenses=np.broadcast_to(intrinsics,(len(cameras),3,3))
    factor=min(1.,320./size[0])
    mask_shape=tuple(max(1,round(v*factor)) for v in (size[1],size[0]))
    remove=set()
    depths=None
    for row in rows:
        if row['id'] not in fitted_ids or row['kind']!='HULL':continue
        points=np.asarray(row['vertices'])+row['location']
        for track,vehicle in accepted:
            checked=0;covered=0
            for v in track['views']:
                outline=v.get('outline')
                if not outline:continue
                f=v['frame'];cam=cameras[f]
                local=(points-cam[:3,3])@cam[:3,:3]*[1,-1,-1]
                car_depth=-(np.asarray(vehicle['location'])-cam[:3,3])@cam[:3,2]
                if local[:,2].min()<.08 or np.median(local[:,2])>=car_depth:continue
                uv=local@lenses[f].T
                hull=cv2.convexHull(np.rint(factor*uv[:,:2]/uv[:,2:]).astype(np.int32))
                mask=np.zeros(mask_shape,np.uint8)
                cv2.fillConvexPoly(mask,hull,1)
                measured=np.zeros_like(mask)
                cv2.fillPoly(measured,[np.rint(factor*np.asarray(outline)).astype(np.int32)],1)
                area=mask.sum()
                if area<8:continue
                checked+=1
                if area>.45*measured.sum() or (mask&measured).sum()<.90*area:continue
                if depths is None:
                    if not Path(depth_path).is_file():return set()
                    with np.load(depth_path,allow_pickle=False) as source:
                        stored=source['indices']
                        depths=[cv2.resize(z.astype(np.float32),mask_shape[::-1]) for z in source['depth']]
                nearest=int(np.argmin(abs(stored-f)))
                if abs(stored[nearest]-f)>4:continue
                z=depths[nearest]
                observed=np.isfinite(z)&(z>.02)&(measured!=0)
                inner=z[(mask!=0)&observed]
                rim=(cv2.dilate(mask,np.ones((7,7),np.uint8))!=0)&(mask==0)
                surrounding=z[rim&observed]
                if min(len(inner),len(surrounding))<8:continue
                # Test source depths, before the backdrop and vehicle each
                # acquired their independent monocular placement gauges.
                difference=abs(np.median(inner)-np.median(surrounding))/np.median(surrounding)
                if difference<=.12:covered+=1
            if checked>=3 and covered>=max(3,.70*checked):
                remove.add(row['id']);break
    return remove


def clear_display_cast(context, spec, retake=None):
    """Fit background fixtures behind the final animated cast in each native camera gauge."""
    scene=context.scene
    rows_by_shot={}
    for row in spec.get('objects',()):
        if row.get('source')=='semantic_landmark_and_background_lines' and (not retake or str(retake)==str(row['shot_id'])):
            rows_by_shot.setdefault(str(row['shot_id']),[]).append(row)
    if not rows_by_shot:return
    cast=[o for o in scene.objects if o.type=='MESH' and o.find_armature()]
    original=scene.frame_current
    reports={str(r['shot_id']):r for r in spec.get('reports',())}
    try:
        for sid,rows in rows_by_shot.items():
            first,end=rows[0]['frames']
            scene.frame_set(first)
            if scene.camera is None:continue
            midpoint=np.asarray(scene.camera.matrix_world)[:3,3]
            positions=[]
            for row in rows:
                center=np.array(row['location'])
                radial=center-midpoint;radial[2]=0
                radial/=max(np.linalg.norm(radial),1.e-8)
                c,s=math.cos(row['rotation'][2]),math.sin(row['rotation'][2])
                rotation=np.array([[c,-s,0],[s,c,0],[0,0,1]])
                corners=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])
                offsets=(corners*row['size'])@rotation.T
                positions.append((radial,center+offsets))
            changes=np.zeros(len(rows))
            for f in range(first,end):
                scene.frame_set(f);dg=context.evaluated_depsgraph_get()
                camera=scene.camera.evaluated_get(dg)
                forward=-np.array(camera.matrix_world)[:3,2]
                far=-np.inf
                for obj in cast:
                    if obj.hide_render:continue
                    ev=obj.evaluated_get(dg);matrix=np.asarray(ev.matrix_world)
                    if len(ev.data.vertices)>12000:
                        coords=np.asarray(ev.bound_box)
                    else:
                        coords=np.empty(len(ev.data.vertices)*3,np.float32)
                        if not coords.size:continue
                        ev.data.vertices.foreach_get('co',coords);coords=coords.reshape(-1,3)
                    far=max(far,float(np.max(coords@(matrix[:3,:3].T@forward))+matrix[:3,3]@forward))
                for i,(radial,corners) in enumerate(positions):
                    gain=radial@forward
                    if gain>.35:
                        changes[i]=max(changes[i],(far+.10-np.min(corners@forward))/gain)
            for row,(radial,_),shift in zip(rows,positions,changes):
                if shift>0:
                    row['location']=(np.asarray(row['location'])+shift*radial).tolist()
                    reports.get(sid,{}).setdefault('library_fixture_clearance',{})[row['id']]=round(float(shift),4)
    finally:
        scene.frame_set(original)
