"""Create connected editable aisle side walls. Openings, jambs and inset glass share their wall station."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_enabled=ContextVar('octap_confirmed_aisle_window_walls',default=True)


@contextmanager
def legacy_only():
    token=_enabled.set(False)
    try:
        yield
    finally:
        _enabled.reset(token)


def enabled():
    return _enabled.get()


class _InconsistentOpening(ValueError):
    pass

try:
    from . import blockout_cabin_window_row as window_row
    from .blockout_spec import primitive
    from .blockout_structure import _mesh
except ImportError:
    import blockout_cabin_window_row as window_row
    from blockout_spec import primitive
    from blockout_structure import _mesh


def connected(name,quads,normal,thickness,role,color):
    """Join adjacent strips and extrude only the border edges, including each opening."""
    verts=[];ids={};front=[]
    for polygon in quads:
        ring=[]
        for pt in polygon:
            key=tuple(np.round(pt,7))
            if key not in ids:
                ids[key]=len(verts);verts.append(pt)
            ring.append(ids[key])
        if len(set(ring))!=len(ring):continue
        if np.cross(np.asarray(polygon)[1]-polygon[0],np.asarray(polygon)[-1]-polygon[0])@normal>0:
            ring.reverse()
        front.append(ring)
    xyz=np.array(verts);n=len(xyz)
    if n<4 or 2*n>128:return None
    faces=front+[[i+n for i in reversed(f)] for f in front]
    edges={}
    for face in front:
        for a,b in zip(face,face[1:]+face[:1]):
            key=tuple(sorted((a,b)))
            if key in edges:del edges[key]
            else:edges[key]=(a,b)
    faces.extend([b,a,a+n,b+n] for a,b in edges.values())
    both=np.vstack([xyz,xyz+normal*thickness]);center=both.mean(0)
    return primitive('HULL',name,location=center.tolist(),vertices=(both-center).tolist(),faces=faces,color=color,aisle_surface=role)


def _guard_tops(stations, head, preferred, existing, eye, axis, normal, offset, depth_tolerance):
    """Project fixed lit fixtures onto a longitudinal wall. Use its least necessary trim."""
    from scipy.optimize import linprog
    stations=np.asarray(stations);constraints=[];values=[];side=np.sign(offset)
    protection={'顶棚饰条','行李架饰边','行李架底面'}
    for row in existing:
        if row['name'] not in protection or row['kind']!='HULL':
            continue
        xyz=np.array(row['vertices'])+row['location']
        for face in row['faces']:
            poly=xyz[face];clipped=[];prev=poly[-1]
            pv=side*((prev-eye)@normal-offset)
            for cur in poly:
                cv=side*((cur-eye)@normal-offset)
                if (cv>=0)!=(pv>=0):
                    clipped.append(prev+(cur-prev)*(pv/(pv-cv)))
                if cv>=0:clipped.append(cur)
                prev,pv=cur,cv
            if len(clipped)<3:continue
            d=np.array(clipped)-eye;scale=offset/(d@normal)
            pp=eye+d*scale[:,None];cuts=np.c_[(pp-eye)@axis,pp[:,2]]
            for (s,z),(S,Z) in zip(cuts,np.roll(cuts,-1,axis=0)):
                if S<s:s,z,S,Z=S,Z,s,z
                if S<stations[0] or s>stations[-1]:continue
                for i,(lo,hi) in enumerate(zip(stations,stations[1:])):
                    low=max(s,lo);up=min(S,hi)
                    if low>up:continue
                    for station in (low,up):
                        fraction=(station-lo)/(hi-lo)
                        cap=min(z,Z) if S-s<1e-8 else z+(Z-z)*(station-s)/(S-s)
                        weights=np.zeros(len(stations));weights[i]=1-fraction;weights[i+1]=fraction
                        constraints.append(weights);values.append(cap-depth_tolerance)
    if not constraints:return list(preferred)
    lengths=np.diff(stations);weight=np.r_[lengths,0.]+np.r_[0.,lengths]
    bounds=[(low+.001*max(.1,high-low),high) for low,high in zip(head,preferred)]
    opt=linprog(-weight,A_ub=constraints,b_ub=values,bounds=bounds,method='highs')
    return opt.x.tolist() if opt.success else None


def _near_extent(ref_eye,axis,normal,offset,cameras,lens,frames,size,side):
    w,h=size
    # Near-side aisle wall continues through the side of the image through the observed camera sweep.
    x=1.025*w if side else -.025*w
    limit=[]
    for t in frames:
        directions=window_row.ray([[x,.47*h],[x,.77*h],[x,.97*h]],cameras[t],lens(t))
        xy=directions@normal
        ok=xy*offset>1e-7
        if ok.any():
            v=directions[ok]*(offset/xy[ok])[:,None]
            sta=(v+cameras[t,:3,3]-ref_eye)@axis
            limit.extend(sta[sta>.05].tolist())
    return min(limit) if limit else np.inf




def replacement(existing,measurements,ref,cam,lens,axis,offsets,floor,racks,scale,training_views=None):
    eye=cam[:3,3];normal=np.array([axis[1],-axis[0],0.]);hints=[];windows=[];sides=[]
    cap_detail=[]
    for side in (0,1):
        offset=offsets[side]*scale;outward=normal*np.sign(offset)
        def surface(uv):
            direction=window_row.ray(uv,cam,lens)
            along=direction@normal
            if np.any(along*offset<=1e-7):
                raise _InconsistentOpening('opening_crosses_vanishing_point')
            return eye+direction*(offset/along)[:,None]
        def section(station,z):
            return np.array([*(eye+axis*station+normal*offset)[:2],z])
        def project(points):
            return window_row.project_direction(points-eye,cam,lens)
        bays=[]
        for track in (r for r in measurements if r['side']==side):
            x,y,X,Y=track['box']
            world=surface(window_row.boxpoints([x,y,X,Y]))
            ls=(world[0]-eye)@axis;rs=(world[1]-eye)@axis
            order=[0,1] if ls<rs else [1,0]
            spans=sorted([ls,rs]);top=world[:2,2][order];bottom=world[[3,2],2][order]
            if spans[1]-spans[0]<1e-4:continue
            top=top.tolist();bottom=np.maximum(bottom,floor+.03*max(.1,np.mean(top)-floor)).tolist()
            if min(np.array(top)-bottom)<.09*max(.1,np.mean(top)-floor):continue
            bays.append(dict(stations=spans,top=top,bottom=bottom,obs=track))
        bays.sort(key=lambda b:b['stations'][0])
        if len(bays)<2:return None
        if any(right['stations'][0]<=left['stations'][1] for left,right in zip(bays,bays[1:])):return None
        widths=[b['stations'][1]-b['stations'][0] for b in bays]
        margin=float(np.median(widths))*.60
        start=bays[0]['stations'][0]-margin
        if training_views:
            start=min(start,_near_extent(eye,axis,normal,offset,*training_views,side))
        stations=[start]+[v for b in bays for v in b['stations']]+[bays[-1]['stations'][1]+margin]
        # A real frame with a floor-clipped sill keeps a usable closed reveal at the original floor.
        bottom_z=floor
        tops=[]
        for st in stations:
            px=project(np.array([section(st,eye[2])]))[0,0]
            a,b=racks[side];yr=a*px+b
            lamp=surface([[px,yr]])[0,2]
            nearest=min(bays,key=lambda window:min(abs(np.array(window['stations'])-st)))
            head=max(nearest['top'])
            tops.append(max(head+.055*max(.1,head-floor),lamp-.035*max(.1,head-floor)))
        sill=[bays[0]['bottom'][0]]+[z for b in bays for z in b['bottom']]+[bays[-1]['bottom'][1]]
        head=[bays[0]['top'][0]]+[z for b in bays for z in b['top']]+[bays[-1]['top'][1]]
        initial=np.array(tops)
        clearance=.0025*max(.1,np.median(np.array(head)-floor))
        tops=_guard_tops(stations,head,tops,existing,eye,axis,normal,offset,clearance)
        if tops is None:
            return None
        cap_detail.append(dict(side=side,near_extent=float(stations[0]),first_window_near=float(bays[0]['stations'][0]),
                               maximum_upper_edge_cut=float(np.max(initial-tops))))
        quads=[]
        def slab(i,z0,z1):
            left=stations[i];right=stations[i+1]
            return [section(left,z0[i]),section(right,z0[i+1]),section(right,z1[i+1]),section(left,z1[i])]
        floor_line=[bottom_z]*len(stations)
        for i in range(len(stations)-1):
            quads.append(slab(i,floor_line,sill))
            quads.append(slab(i,head,tops))
            if i%2==0:quads.append(slab(i,sill,head))
        word=('左','右')[side];unit=float(np.median([np.mean(np.array(b['top'])-b['bottom']) for b in bays]))
        thick=max(.002,.025*unit)
        wall=connected('车厢'+word+'侧纵墙',quads,outward,thick,'left_wall' if side==0 else 'right_wall',[.39,.43,.44])
        if wall is None:return None
        sides.append(wall)
        for i,bay in enumerate(bays):
            lo,hi=bay['stations'];aa,bb=bay['top'];cc,dd=bay['bottom']
            p=np.array([section(lo,cc),section(hi,dd),section(hi,bb),section(lo,aa)])
            # Coplanar rim surrounds a true void in the connected wall. The glass has its own recessed face.
            inner=[]
            for j,v in enumerate(p):
                hmate=(1,0,3,2)[j];vmate=(3,2,1,0)[j]
                inner.append(v+.065*(p[hmate]-v)+.035*(p[vmate]-v))
            inner=np.array(inner)
            rim=connected('车厢'+word+'窗框'+str(i+1),[[p[j],p[(j+1)%4],inner[(j+1)%4],inner[j]] for j in range(4)],outward,thick,
                          'window_frame',[.52,.54,.55])
            if rim is None:return None
            recessed=inner+outward*.85*thick
            glass=_mesh('车厢'+word+'车窗'+str(i+1),[(recessed,recessed+outward*.15*thick)],[.21,.27,.30])
            glass['aisle_surface']='glass'
            windows.extend([rim,glass]);hints.append(dict(side=side,opening=i+1,ref_box=bay['obs']['box'],observed_ticks=bay['obs']['ticks'],
                                             center=inner.mean(0).tolist(),depth_interval=[float(v) for v in (lo,hi)],stations=[lo,hi],
                                             floor_limited=bool(min(cc,dd)<=floor+.04*max(.1,min(aa,bb)-floor))))
    removed={'窗间壁板','窗框','车窗'}
    result=[r for r in existing if r['name'] not in removed]
    far=max(v['depth_interval'][1] for v in hints)
    # Retain the old neutral terminal backing, located behind the last confirmed opening.
    for i,r in enumerate(result):
        if r['name']!='舱壁':continue
        xyz=np.array(r['vertices'])+r['location']
        before=(xyz-eye)@axis
        if before.min()<=0:return None
        gain=max(1.,1.04*far/before.min())
        if gain>1:
            r=dict(r);xyz=eye+(xyz-eye)*gain;center=xyz.mean(0);r['vertices']=(xyz-center).tolist();r['location']=center.tolist();result[i]=r
    return result+sides+windows,dict(windows=hints,side_planes=[float(o*scale) for o in offsets],scale=float(scale),
                cross_section_width=float(np.ptp(offsets)*scale),floor_world_z=float(floor),end_backing='existing_behind_farthest_observed_window',ceiling_status='unresolved',
                wall_edge_guard=cap_detail,reconstruction='editable_parallel_vertical_walls_with_true_recesses',
                metric_status='editable_proxy_gauge_pure_rotation_absolute_scale_unobserved',longitudinal_axis=axis.tolist())



def scale_from_floor(tracks,cam,lens,normal,offsets,floor,height):
    eye=cam[:3,3];limits=[1.]
    for win in tracks:
        x,y,X,Y=win['box']; bottom=min(Y,height-1)
        if bottom<=y:continue
        # Crop-edge tails are not measured sills. Keep the interior of the visible pane above the existing floor.
        bound=y+.78*(bottom-y)
        direction=window_row.ray([[x,bound],[X,bound]],cam,lens)
        world=direction*(offsets[win['side']]/(direction@normal))[:,None]
        for dz in world[:,2]:
            if dz<-.001:
                limits.append((eye[2]-floor)*.98/-dz)
    return min(limits)

def fit(source, samples, observed, reference, cameras, matrices, floor, existing, edges, cancel=lambda:None, actor_protection=None):
    import cv2
    if not source or edges is None:
        return None
    ref=reference
    K=lambda t:matrices[t] if matrices.ndim==3 else matrices
    frames=sorted({int(v[0]) for v in observed})
    images={int(t):(im,known) for t,im,_,known in samples}
    h,w=images[ref][1].shape;eye=cameras[ref,:3,3]
    extent=np.ptp(cameras[frames,:3,3],axis=0)
    if np.linalg.norm(extent)>1e-4:
        return None
    racks=[s['rack'] for s in edges['sides']]
    vx=edges['vanishing_x'];a,b=racks[0]
    axis=window_row.ray([[vx,a*vx+b]],cameras[ref],K(ref))[0];axis[2]=0.;axis/=np.linalg.norm(axis)
    normal=np.array([axis[1],-axis[0],0.])
    old_rack=next((r for r in existing if r['name']=='行李架饰边'),None)
    if old_rack is None:return None
    points=(np.array(old_rack['vertices'])+old_rack['location']-eye)@normal
    offsets=[float(points.min()),float(points.max())]
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():return None
    observations=[]
    try:
        for t in frames:
            cancel();cap.set(cv2.CAP_PROP_POS_FRAMES,t);ok,image=cap.read()
            if not ok:return None
            H,W=image.shape[:2];factor=np.array([W/w,H/h]);lines=[]
            for s,i in racks:
                ends=window_row.transfer(np.array([[0,i],[w,w*s+i]]),cameras[ref],K(ref),cameras[t],K(t))*factor
                slope=(ends[1,1]-ends[0,1])/(ends[1,0]-ends[0,0]);lines.append([slope,ends[0,1]-slope*ends[0,0]])
            # The full-resolution visual provides the cap. The independently observed actor/background mask gates it.
            mask=~actor_protection(t)[0] if actor_protection is not None else images[t][1]
            known=cv2.resize(mask.astype('uint8'),(W,H),interpolation=cv2.INTER_NEAREST)>0
            found=window_row.measure(image,known,lines)
            for win in found:
                win['box']=(np.array(win['box'])/np.tile(factor,2)).tolist()
            observations.append((t,found))
    finally:
        cap.release()
    tracks=window_row.tracks(observations,cameras,K,ref,(w,h))
    if min(sum(x['side']==s for x in tracks) for s in (0,1))<2:return None
    scale=scale_from_floor(tracks,cameras[ref],K(ref),normal,offsets,floor,h)
    if not .05<scale<=1.:return None
    try:
        assembled=replacement(existing,tracks,ref,cameras[ref],K(ref),axis,offsets,floor,racks,scale,(cameras,K,frames,(w,h)))
    except _InconsistentOpening:
        return None
    if not assembled:return None
    rows,ev=assembled;ev.update(source_track_windows=tracks,reference_tick=int(ref),fit_ticks=frames,raw_rack_side_offsets=offsets,
                                 camera_translation_span=extent.tolist(),source_size=[w,h]);return rows,ev

