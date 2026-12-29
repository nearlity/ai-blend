"""Build an open-sided interior only where the source shows a measured window aperture."""
import math
import subprocess

import numpy as np


def window_lines(source, shot, sign, *, wall_probe=None):
    from .source_plate import ffmpeg
    from .storage import data_root
    w,h=320,180
    lo,hi=int(shot['first']),int(shot['end'])-1
    indices=np.unique(np.linspace(lo+.13*(hi-lo),lo+.87*(hi-lo),5).astype(int))
    select='+'.join(f'eq(n\\,{i})' for i in indices)
    try:
        cmd=[ffmpeg(data_root()),'-nostdin','-v','error','-threads','1','-i',str(source),'-an','-vf',
             f'select={select},scale={w}:{h},format=gray','-frames:v',str(len(indices)),'-vsync','0','-f','rawvideo','-']
        output=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,check=True,timeout=35,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).stdout
        images=np.frombuffer(output,np.uint8).reshape(len(indices),h,w).astype(float)
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):return None
    if sign<0:images=images[:,:,::-1]
    result=_window_edges(np.median(images,axis=0))
    if result is None:return None
    samples=[_window_edges(im) for im in images]
    def endpoints(r):
        return np.array([r['pillar_top'],r['pillar_top']+.65*r['pillar_slope'],r['sill']])
    matches=[np.max(np.abs(endpoints(r)-endpoints(result))) for r in samples if r]
    result['steady_mount']=bool(len(matches)>=4 and sum(m<.055 for m in matches)>=4)
    result['witnesses']=len(matches)
    if wall_probe is not None and result['steady_mount']:
        from .previs_cabin_wall import observe
        subject, width = wall_probe
        courses = observe(images, result, subject[indices-lo], width, sign)
        if courses:
            result['exterior_courses'] = courses
    return result


def _window_edges(edge):
    h,w=edge.shape
    yy=np.arange(round(.13*h),round(.73*h))
    best=None
    for start in range(round(.44*w),round(.82*w),2):
        for slope in np.arange(.23,1.12,.035):
            xx=np.rint(start+slope*yy).astype(int)
            if xx[-1]>=w-7:continue
            diff=(edge[yy,xx-4]+edge[yy,xx-2]-edge[yy,xx+2]-edge[yy,xx+4])*.5
            score=np.quantile(np.clip(diff,-12,45),.40)+.35*diff.mean()
            if best is None or score>best[0]:best=score,start,slope
    if best is None or best[0]<7:return None
    _,start,slope=best
    xx=np.arange(round(.34*w),round(.65*w))
    best_sill=None
    for y in range(round(.54*h),round(.86*h)):
        for pitch in np.arange(-.10,.11,.0125):
            yy=np.rint(y+(xx-.5*w)*pitch).astype(int)
            diff=(edge[yy-4,xx]+edge[yy-2,xx]-edge[yy+2,xx]-edge[yy+4,xx])*.5
            score=np.quantile(np.clip(diff,-12,45),.44)+.25*diff.mean()
            if best_sill is None or score>best_sill[0]:best_sill=score,y,pitch
    if best_sill[0]<6:return None
    _,sill,pitch=best_sill
    return dict(pillar_top=start/w,pillar_slope=slope*h/w,sill=sill/h,sill_slope=pitch*w/h)


def hand_surfaces(rig,side,positions,rotations,rest,names,basis):
    import bpy
    mesh=next((o for o in bpy.context.scene.objects if o.type=='MESH' and o.find_armature()==rig),None)
    if mesh is None:return None
    limb=('left_' if side==0 else 'right_')
    names_to_indices={g.index:names.index(g.name) for g in mesh.vertex_groups
                      if g.name in (limb+'forearm',limb+'hand',limb+'palm')}
    ids=[];joint=[]
    for v in mesh.data.vertices:
        match=next((names_to_indices[g.group] for g in v.groups if g.group in names_to_indices and g.weight>.5),None)
        if match is not None:ids.append(v.index);joint.append(match)
    if not ids:return None
    slot={v:i for i,v in enumerate(ids)}
    faces=[[slot[j] for j in p.vertices] for p in mesh.data.polygons if all(j in slot for j in p.vertices)]
    if not faces:return None
    ticks=np.unique(np.linspace(0,len(positions)-1,min(61,len(positions))).round().astype(int))
    vertices=np.array([mesh.data.vertices[i].co[:] for i in ids])@basis
    joint=np.array(joint)
    tips=np.argsort(np.linalg.norm(vertices-rest[20+side],axis=1))[:4]
    world=positions[ticks][:,joint]+np.einsum('fvij,vj->fvi',rotations[ticks][:,joint],vertices-rest[joint])
    return world,faces,tips


def wheel_origin(initial,rotation,size,grip):
    if not grip:return initial
    from mathutils import Euler,Vector
    from mathutils.bvhtree import BVHTree
    from .set_parts import geometry
    shape=geometry('env.carInterior.steering_wheel',size,0)
    if shape is None:return initial
    vertices,faces=shape
    world=np.asarray(vertices)@np.asarray(Euler(rotation).to_matrix()).T+initial
    samples,polygons,tips=grip
    shells=[BVHTree.FromPolygons(v.tolist(),polygons) for v in samples]
    distal=[[Vector(xyz.tolist()) for xyz in v[tips]] for v in samples]
    def grade(offset):
        rim=BVHTree.FromPolygons((world+offset).tolist(),faces)
        collisions=sum(bool(shell.overlap(rim)) for shell in shells)
        gaps=[min(rim.find_nearest(p)[3] for p in pose) for pose in distal]
        return collisions,float(np.quantile(gaps,.90)),float(np.median(gaps))
    best=np.zeros(3);score=grade(best)
    for step in (.025,.010,.004):
        start=best.copy()
        for direction in np.ndindex(3,3,3):
            trial=start+(np.array(direction)-1)*step
            candidate=grade(trial)
            if candidate<score:best,score=trial,candidate
    return initial+best


def install(blockout,state,shot,source,size):
    if not blockout or 'chair' not in state:return
    foot=state['chair'];forward=state['forward'];cam=state['cameras'][len(state['cameras'])//2]
    ks=np.median(state['ks'],axis=0);w,h=size;sign=state['sign']
    mid=cam[:3,3];z=-cam[:3,2];right=cam[:3,0];up=cam[:3,1]
    driver_depth=float(np.dot(foot-mid,z))
    depth=driver_depth+.44
    outside=state.get('outside_depth')
    if outside is not None and outside>driver_depth+.22:depth=min(depth, (driver_depth+outside)*.5)
    def pixel(x,y):
        x=(x if sign>0 else 1-x)*w;y=y*h
        return mid+depth*(z+right*(x-ks[0,2])/ks[0,0]-up*(y-ks[1,2])/ks[1,1])
    sid=str(shot['id']);frames=[int(shot['first'])+1,int(shot['end'])+1]
    prefix='shot-'+sid+'-driving-'
    rows=[]
    def box(key,name,loc,size,color,rot=(0,0,0),part=None):
        row=dict(id=prefix+key,shot_id=sid,frames=frames,source='observed_driving_interior',
                 name=name,kind='BOX',location=list(map(float,loc)),size=list(map(float,size)),
                 rotation=list(map(float,rot)),color=color)
        if part:row['set_part']=dict(id='env.carInterior.'+part,quarter_turn=0)
        rows.append(row)
    yaw=math.atan2(-forward[0],forward[1])
    box('seat','驾驶座坐垫',foot-[0,0,.075],(.55,.55,.15),[.13,.15,.17],(0,0,yaw),'seat_base')
    box('back','驾驶座椅背',foot-.25*forward+[0,0,.27],(.54,.11,.58),[.13,.15,.17],(0,0,yaw),'seat_back')
    hand=np.median(state['wrists'][:,state['side']],axis=0)
    # Put the upper, observed grip on the rim; the opposite wrist may be obscured.
    upper=np.array([0,0,1.]);wheel_center=hand-.16*upper+.045*forward
    wheel_size=(.39,.37,.18);wheel_rotation=(math.radians(63),0,yaw)
    wheel_center=wheel_origin(wheel_center,wheel_rotation,wheel_size,state.get('grip_shells'))
    box('wheel','方向盘',wheel_center,wheel_size,[.085,.095,.105],wheel_rotation,'steering_wheel')
    lines=state.get('window')
    if lines:
        start,slope,sill,pitch=[lines[k] for k in ('pillar_top','pillar_slope','sill','sill_slope')]
        bottom=(sill+pitch*(start-.5))/(1-pitch*slope);corner=start+slope*bottom
        def beam(label,title,a,b,width,thick):
            v=b-a;length=np.linalg.norm(v)
            if length<.03:return
            from mathutils import Vector
            rot=Vector(v.tolist()).to_track_quat('Z','Y').to_euler()
            box(label,title,(a+b)*.5,(width,thick,length),[.09,.13,.15],rot)
        beam('pillar','前窗斜柱',pixel(start-.035*slope,-.035),pixel(corner,bottom),.055,.065)
        beam('sill','车门窗下沿',pixel(-.10,sill-.60*pitch),pixel(corner,bottom),.067,.072)
        beam('roof','车窗顶框',pixel(-.10,-.012),pixel(start,-.012),.060,.075)
        # Only the area below the measured window is opaque.
        left=pixel(-.10,sill-.60*pitch);rightpt=pixel(corner,bottom)
        outline=[left,rightpt,rightpt-[0,0,.36],left-[0,0,.36]]
        world=np.array([pt+delta*z for delta in (-.027,.027) for pt in outline])
        centre=world.mean(axis=0)
        rows.append(dict(id=prefix+'door',name='车门下板',shot_id=sid,frames=frames,
                         source='observed_driving_interior',kind='HULL',location=centre.tolist(),
                         size=np.maximum(np.ptp(world,axis=0),.01).tolist(),rotation=[0.,0.,0.],color=[.10,.14,.15],
                         vertices=(world-centre).tolist(),faces=[[0,1,2,3],[7,6,5,4],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]]))
    # The library sedan has a solid passenger-volume proxy. Keep its four real
    # wheel meshes and dimensions, then form an open interior around the camera.
    from .set_parts import catalog
    sedan=catalog()['vehicle.sedan']
    width,length,_=sedan['dimensions']
    lateral=np.array([forward[1],-forward[0],0.])
    toward_window=(z@lateral)*lateral
    toward_window/=max(1.e-8,np.linalg.norm(toward_window))
    body_center=foot-toward_window*(width*.24)+forward*.20
    base=body_center.copy();base[2]=foot[2]-.62
    box('floor','车厢底板',base+[0,0,.16],(width,length,.12),[.10,.12,.14],(0,0,yaw))
    box('hood','引擎盖',base+forward*(.39*length)+[0,0,.72],(width,.20*length,.30),[.11,.15,.17],(0,0,yaw))
    box('rear','车体后围',base-forward*(.42*length)+[0,0,.71],(width,.15*length,.38),[.11,.15,.17],(0,0,yaw))
    for i,part in enumerate(sedan['meshes']):
        vertices=np.asarray(part['vertices'],dtype=float)
        if len(vertices)<=8:continue
        centre=vertices.mean(axis=0)
        at=base+lateral*centre[0]+forward*centre[1]+np.array([0.,0.,centre[2]])
        rows.append(dict(id=prefix+'tire-'+str(i),name='车轮 '+str(i-1),shot_id=sid,frames=frames,
                         source='vehicle.sedan',kind='HULL',location=at.tolist(),
                         size=np.ptp(vertices,axis=0).tolist(),rotation=[0.,0.,yaw],color=[.07,.075,.08],
                         vertices=(vertices-centre).tolist(),faces=part['faces']))
    if lines and lines.get('exterior_courses'):
        from .previs_cabin_wall import wall
        exterior = wall(blockout,state,sid,frames,size,base[2])
        if exterior:
            rows.append(exterior)
    installed,omitted=_install_available(blockout['objects'],sid,state['vehicle'],rows)
    for report in blockout.get('reports',()):
        if str(report.get('shot_id'))==sid:
            report['driving_interior']=dict(driver=state['driver'],outside=state['outside'],removed=state['removed'],
                                            window=lines,parts=installed,omitted_due_to_limit=omitted)


def _install_available(objects,shot_id,vehicle,rows):
    # The worker may already have used the full scene description allowance.
    # Only the enclosing exterior proxy is eligible for replacement.
    vehicle_id='vehicle-'+vehicle
    replace_ids={vehicle_id,'shot-'+shot_id+'-'+vehicle_id}
    keep=[r for r in objects if str(r.get('shot_id'))!=shot_id or r['id'] not in replace_ids]
    slots=max(0,300-len(keep))
    prefix='shot-'+shot_id+'-driving-'
    priority={prefix+key:n for n,key in enumerate(('wheel','seat','pillar','sill','back','floor','door','roof'))}
    ranked=sorted(rows,key=lambda r:priority.get(r['id'],len(priority)))
    accepted=ranked[:slots]
    if accepted:objects[:]=keep+accepted
    return [r['id'] for r in accepted],[r['id'] for r in ranked[slots:]]
