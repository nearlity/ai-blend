"""Local, observation-only tracks of a small coloured ball and an elevated rim."""
import numpy as np


def regions(im,diameter,cv2):
    h,w=im.shape[:2]
    scale=12./diameter
    m=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
    hsv=cv2.cvtColor(m,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(2,98,57),(23,247,186)).astype(np.float32)/255.
    z,y=np.mgrid[-10:11,-10:11]
    s=y*y+z*z
    a=(s<26).astype(np.float32)
    b=((s>=49)&(s<96)).astype(np.float32)
    a/=a.sum()
    b/=b.sum()
    scores=cv2.filter2D(mask,-1,a-.89*b)
    local=(scores>=cv2.dilate(scores,np.ones((13,13),np.uint8)))&(scores>.31)
    yc,xc=np.where(local)
    candidates=[]
    for i in np.argsort(scores[yc,xc])[::-1][:64]:
        x,y=xc[i],yc[i]
        if min(y,x,m.shape[0]-y,m.shape[1]-x)<11:
            continue
        tile=m[y-10:y+11,x-10:x+11]
        v=tile[s<21]
        score=scores[y,x]-.0038*np.std(v.astype(float),axis=0).mean()
        candidates.append([float(x/scale),float(y/scale),float(score)])
    b,g,r=cv2.split(m.astype(np.int16))
    red=((r>87)&(r-g>37)&(r-b>29)).astype(np.float32)
    gray=cv2.cvtColor(m,cv2.COLOR_BGR2GRAY)
    detail=(cv2.absdiff(gray,cv2.blur(gray,(5,5)))>23).astype(np.float32)
    net=((b>76)&(r>90)&(np.abs(b-r)<47)).astype(np.float32)
    def mean(image,w,h,dx=0,dy=0):
        return np.roll(cv2.blur(image,(w,h)),(-dy,-dx),axis=(0,1))
    bar=mean(red,24,8)
    under=mean(net,13,13,0,14)
    mesh=mean(detail,15,11,0,14)
    mast=np.maximum(mean(red,12,9,-17),mean(red,12,9,17))
    value=.48*bar+.54*mesh+.26*under+.31*mast-.43*mean(red,20,9,0,-10)-.31*mean(red,17,11,0,15)
    mask=(value>=cv2.dilate(value,np.ones((21,25),np.uint8)))&(mesh>.17)&(bar>.16)&(under>.11)&(value>.405)
    yy,xx=np.where(mask)
    rims=[[float(x/scale),float(y/scale),round(float(value[y,x]),3)] for y,x in zip(yy,xx)
          if 25<x<m.shape[1]-25 and 12<y<m.shape[0]*.65]
    return sorted(candidates,key=lambda v:-v[2]),sorted(rims,key=lambda v:-v[2])[:5]


def _hoop(frames,d,h):
    good = [(i,x,y,p) for i,(_,spots) in enumerate(frames) for x,y,p in spots if .045*h<y<.51*h and p>.78]
    if not good:
        return
    arr=np.array(good)
    arr=arr[::max(1,len(arr)//300)]
    density=np.linalg.norm((arr[:,None,1:3]-arr[None,:,1:3])/d,axis=2)
    reference=arr[np.argmax(((density<2.7)*arr[:,3]).sum(1))]
    found=[]
    for t,(_,spots) in enumerate(frames):
        ranked = [(p-.052*np.linalg.norm((reference[1:3]-[x,y])/d),x,y,p) for x,y,p in spots]
        if not ranked:
            continue
        score,x,y,p=max(ranked)
        if p>.87 and score>.49 and np.linalg.norm((reference[1:3]-[x,y])/d)<4.6:
            found.append((t,x,y))
    if len(found)<max(6,.43*len(frames)):
        return
    found=np.array(found)
    t=np.arange(len(frames))
    for _ in range(3):
        p=np.polyfit(found[:,0],found[:,1:],min(len(found)-1,2))
        expected=np.column_stack([np.polyval(a,found[:,0])for a in p.T])
        keep=np.linalg.norm(found[:,1:]-expected,axis=1)<d*1.18
        if keep.mean()<.58 or keep.sum()<6:
            break
        found=found[keep]
    found=found[np.r_[True,np.linalg.norm(np.diff(found[:,1:3],axis=0),axis=1)/(np.diff(found[:,0])**.7)<.90*d]]
    center=np.stack([np.interp(t,found[:,0],a)for a in found[:,1:].T],axis=1)
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(center,((3,3),(0,0)),mode='edge'),7,axis=0),axis=2)


def _ball(frames,hoop,d,members,h,fps):
    # Short horizon shortest path in a reference frame stabilized on the hoop.
    candidates=[]
    for i,(spots,_) in enumerate(frames):
        faces=[m['screen'][i,:2] for m in members if m['valid'][i]]
        palms=[pt[:2] for m in members if m['valid'][i] for pt in m['joints'][i,9:11]if pt[2]>.28]
        opts=[]
        for x,y,p in spots:
            if not hoop[i,1]-2.7*d<y<.65*h or p<.28:
                continue
            xy=np.array([x,y])
            face=min((np.linalg.norm(v-xy)for v in faces),default=200)/d
            hand=min((np.linalg.norm(v-xy)for v in palms),default=200)/d
            near=np.linalg.norm(xy-hoop[i])/d
            nearbody=min((np.linalg.norm(v[:2]-xy) for m in members if m['valid'][i] for v in m['joints'][i,5:9] if v[2]>.28),default=200)/d
            if hand>6. and near>17.:
                continue
            if any(np.linalg.norm(z[1:3]-xy)<.45*d for z in opts):
                continue
            rank=p-.56+.18*max(0,1.-hand/3.)-.39*max(0,1.4-face)+.42*max(0,1-near/5.)-.33*max(0,1.15-nearbody)
            if rank<-.25:
                continue
            opts.append(np.array([i,x,y,rank,*(xy-hoop[i])/d,hand]))
        candidates.append(opts)
    paths=[]
    winner=0
    steps=max(3,round(.20*fps))
    for t,options in enumerate(candidates):
        next_set=[]
        for a in options:
            best=(0,None,None)
            for score,b,speed,history in paths:
                dt=t-b[0]
                v=(a[4:6]-b[4:6])/dt
                delta=np.linalg.norm(v)
                if np.linalg.norm(b[4:6])<1.5 and delta<.22:
                    continue
                if delta>1.54*30/fps:
                    continue
                accel=np.linalg.norm(v-speed) if speed is not None else 0.
                gain=score-.31*min(1.55,accel)-.063*(dt-1)-.13*max(0,1.-delta/.19)
                if gain>best[0]:
                    best=(gain,v,history)
            result=best[0]+a[3]+.116
            if result<=0:
                continue
            seq=(best[2] or [])+[a]
            next_set.append((result,a,best[1],seq))
            if result>winner and any(np.linalg.norm(r[4:6])<1.76 for r in seq):
                winner=result
                peak=seq
        paths=[r for r in paths if t-r[1][0]<steps]+next_set
    if winner==0:
        return
    track=np.array(peak)
    if (len(track)<.65*fps or np.ptp(track[:,4])<4. or np.ptp(track[:,5])<4.
            or (track[:,6]<2.3).sum()<.09*fps or (np.linalg.norm(track[:,4:6],axis=1)<2.2).sum()<2):
        return
    return track

def _consistent_paths(candidates, fps):
    """Find a common rim and moving disc at two independent search scales."""
    if len(candidates)<2:
        return
    size,rim,track=candidates[-1]
    for other,centres,path in candidates[:-1]:
        d=.5*(size+other)
        if np.median(np.linalg.norm(centres-rim,axis=1))>1.25*d:
            continue
        _,left,right=np.intersect1d(track[:,0],path[:,0],return_indices=True)
        if len(left)<max(.24*fps,.32*min(len(track),len(path))):
            continue
        if np.median(np.linalg.norm(track[left,1:3]-path[right,1:3],axis=1))<.82*d:
            return (size,rim,track) if len(track)>len(path) else (other,centres,path)


def _catch_tail(ball,members,diameter,n,fps):
    """A short occluded catch requires repeated support by one unambiguous wrist."""
    end=int(ball[-1,0])
    if not 0<n-1-end<=.4*fps:
        return
    seen=ball[ball[:,0]>=end-.24*fps]
    if len(seen)<max(4,.12*fps):
        return
    times=seen[:,0].astype(int)
    options=[]
    for actor in members:
        for side in (9,10):
            wrist=actor['joints'][:,side]
            valid=actor['valid'] & (wrist[:,2]>.35)
            if not valid[end:].all() or not valid[times[-3:]].all():
                continue
            delta=seen[:,1:3]-wrist[times,:2]
            near=(np.linalg.norm(delta,axis=1)<1.05*diameter)&valid[times]
            if near.mean()<.70 or not near[-3:].all():
                continue
            drift=np.max(np.linalg.norm(np.diff(wrist[end:,:2],axis=0),axis=1))
            if drift>.77*diameter*30./fps:
                continue
            # Treat this as an image-space support, never persistent ownership.
            offset=np.median(delta[-3:],axis=0)
            options.append(np.c_[np.arange(end+1,n),wrist[end+1:,:2]+offset])
    if len(options)==1:
        return options[0]


def prepare(data,shot,info,members,cancel):
    facts=info.get('facts') or {}
    context=facts.get('layout',{}).get('landmarks') or ()
    if ('basketball' not in str(context).lower() or len(members)<3
            or shot.get('held_props') or data.get('held_prop_mode')=='OFF'):
        return
    if not any('basketball' in str(a).lower() for a in facts.get('held_items') or ()):
        return
    h,w,fps=data['height'],data['width'],data['fps']
    n=shot['end']-shot['first']
    height=np.median([r['box'][3]-r['box'][1]for r in members])
    # Body scale predicts the search radius; field calibration is not required.
    diameter=round(float(height*.134),1)
    if not .7*fps<=n<=min(540,14*fps) or not max(8.,w/130)<diameter<.09*h:
        return
    import cv2
    if __package__:
        from .previs_prop_observation import _images
    else:
        from previs_prop_observation import _images
    # A cropped defender can bias the player-height estimate. A new
    # non-native scale must have independent support at another scale.
    options=[]
    for ratio in (1.,.94,1.06,.84,1.16):
        d=round(diameter*ratio,1)
        if not max(8.,w/130)<d<.09*h:
            continue
        frames=[([],[])for _ in range(n)]
        for i,image in _images(data,shot['first'],set(range(n)),cancel):
            frames[i]=regions(image,d,cv2)
        rim=_hoop(frames,d,h)
        if rim is None:
            continue
        cancel()
        track=_ball(frames,rim,d,members,h,fps)
        if track is None:
            continue
        options.append((d,rim,track))
        chosen=_consistent_paths(options,fps)
        if chosen is not None:
            break
    else:
        if not options or options[0][0]!=diameter:
            return
        chosen=options[0]
    diameter,hoop,ball=chosen
    tail=_catch_tail(ball,members,diameter,n,fps)
    shot['stage_roles']['ball_trace']=dict(method='moving_disc_rim_and_wrist',
        hoop=hoop.round(2).tolist(),diameter=diameter,
        wrist_continuation=[] if tail is None else [
            [int(t)+shot['first']+1,float(round(x,2)),float(round(y,2))] for t,x,y in tail],
        detections=[[int(t)+shot['first']+1,float(round(x,2)),float(round(y,2))] for t,x,y in ball[:,:3]])

    plans=shot['stage_roles'].get('court',{}).get('plans',[])
    if plans:
        if __package__:
            from .previs_rim_contact import observe
        else:
            from previs_rim_contact import observe
        measured=np.asarray(shot['stage_roles']['ball_trace']['detections'])
        support=observe(data,shot,measured,hoop,diameter,
                        _finisher(plans,measured,hoop,shot['first']+1,diameter,fps),_images,cancel)
        if support:
            shot['stage_roles']['ball_trace']['support']=support


def _finisher(plans,trace,hoop,first,d,fps):
    # Require both an upward path toward the ring and a close observed wrist
    # during the rise. Never infer ownership from kit colour alone.
    distance=np.linalg.norm(trace[:,1:3]-hoop[trace[:,0].astype(int)-first],axis=1)
    near=np.where(distance<1.42*d)[0]
    if not len(near):
        return
    end=int(trace[near[0],0])
    if np.ptp(trace[:near[0]+1,2])<4.*d:
        return
    options=[]
    for p in plans:
        if p['team']=='official':
            continue
        scores=[]
        targets=[]
        for sample in p['samples']:
            t=sample['frame']
            if not end-1.53*fps<=t<=end+1 or t<trace[0,0]:
                continue
            ball=np.array([np.interp(t,trace[:,0],a)for a in trace[:,1:3].T])
            pose=np.array(sample['pose'])
            if pose.shape!=(17,3):
                continue
            if t>=end-.33*fps and (np.linalg.norm(pose[0,:2]-ball)<2.15*d
                    and pose[0,1]<hoop[t-first,1]+d*1.32):
                targets.append(t)
            for hand in (0,1):
                x,y,conf=pose[9+hand]
                dist=np.linalg.norm(ball-[x,y])/d
                if dist>2.78 or conf<.15:
                    continue
                score=(2.78-dist)*(.2+conf)
                scores.append((t,score,hand,dist))
        close=[v for v in scores if end-.34*fps<=v[0] and v[3]<2.5]
        if (close or targets) and len(scores)>=4 and sum(v[3]<1.12 for v in scores)>=2:
            side=max((0,1),key=lambda s:sum(v[1] for v in scores if v[2]==s))
            options.append((sum(v[1]for v in scores),p['segment'],min(v[0]for v in scores),side))
    if not options:
        return
    options.sort(reverse=True)
    if len(options)>1 and options[1][0]>.72*options[0][0]:
        return
    _,segment,start,side=options[0]
    return segment,start,end,('left','right')[side]


def _reach(scene,cam,actors,shot,src,trace,hoop,xyz,fps):
    from mathutils import Vector
    from . import previs_stage_scene as st
    from .previs_stage_support import _delta
    plans=shot['stage_roles']['court']['plans']
    event=_finisher(plans,trace,hoop,shot['first']+1,src['diameter'],fps)
    if event is None:
        return
    segment,start,end,side=event
    rig=next((r for r,row in actors if row['segment']==segment),None)
    if rig is None or rig.get('octap_court_role') not in ('dark','light'):
        return
    bones=rig.pose.bones
    upper,lower,tip=[bones[side+'_'+p] for p in ('upper_arm','forearm','hand')]
    if upper.constraints or lower.constraints:
        return
    def position(t):
        return Vector([float(np.interp(t,trace[:,0],a))for a in xyz.T])
    at=int(np.argmin(np.where((trace[:,0]<=end)&(trace[:,0]>=end-.26*fps),trace[:,2],np.inf)))
    apex=int(trace[at,0])
    scene.frame_set(apex)
    high=position(apex)
    if rig.hide_render:
        return
    shoulder=rig.matrix_world@upper.head
    span=(upper.length+lower.length)*rig.matrix_world.to_scale().x
    move=high-shoulder
    move.z=float(np.clip(move.z-span-.06,0.,1.05))
    if move.z<.22 or move.length>3.65:
        return
    reach=move.copy()
    reach.z=0.
    if reach.length>.20:
        reach.normalize()
        move-=reach*.21
    # Leave a landing lane between the finisher and the other post players.
    # Preserve the projected line by moving the crowded player in depth.
    target=st._hip(rig)+move
    target.z=0.
    for other,_ in actors:
        if other==rig or other.hide_render or not other.get('octap_court_role'):
            continue
        p=st._hip(other)
        p.z=0.
        if (target-p).length<.89:
            move.y-=min(.85,max(.0,.77-(p.y-target.y)))
            break
    before=max(start,apex-round(.40*fps))
    after=min(shot['end'],apex+round(.40*fps))
    if after-before<.43*fps:
        return
    ticks=np.arange(before,after+1)
    weights=1.-((ticks-apex)/np.maximum(1.,np.where(ticks<apex,apex-before,after-apex)))**2
    travel=weights[:,None]*np.array(move)
    # Keep horizontal momentum during descent, easing back to the next
    # confirmed foot contact without cutting across the jumping lane.
    travel[:,1]*=1.+.25*np.clip((ticks-apex)/max(1.,fps*.13),0.,1.)
    # The existing delta curves include the foot solve and collision offsets.
    # Preserve those on every frame, including outside the jump.
    timeline=np.arange(shot['first']+1,shot['end']+1)
    combined=np.tile(np.asarray(rig.delta_location,dtype=float),(len(timeline),1))
    for curve in st._curves(rig):
        if curve.data_path=='delta_location':
            combined[:,curve.array_index]=[curve.evaluate(float(t)) for t in timeline]
    combined[ticks-timeline[0]]+=travel
    _delta(rig,timeline,combined,.003)
    # Depth from the ball's own image ray, limited to the near side of the
    # shooter's head. Do not keep the prop parented after release.
    for i,(t,x,y) in enumerate(trace):
        if t<start-.19*fps or t>end+.18*fps:
            continue
        scene.frame_set(int(t))
        eye=cam.matrix_world.translation
        ray=(Vector(xyz[i])-eye).normalized()
        goal=rig.matrix_world@upper.head
        near=eye+ray*((goal-eye).dot(ray)-.19)
        weight=float(np.clip(min(1.+(t-start)/(.19*fps),1.-(t-end)/(.18*fps)),0.,1.))
        xyz[i]=weight*np.array(near)+(1.-weight)*xyz[i]
    lo=max(shot['first']+1,start-round(.17*fps))
    hi=min(shot['end'],end+round(.21*fps))
    times=sorted(set(range(lo,hi+1,max(1,round(fps/13.))))|{hi,apex,end,start})
    poses=[]
    for t in times:
        scene.frame_set(t)
        amount=float(np.clip(min(1.+(t-start)/(.17*fps),1.-(t-end)/(.21*fps)),0.,1.))
        goal=rig.matrix_world.inverted()@position(max(start,min(t,end)))
        origin=upper.head
        axis=goal-origin
        d=axis.length
        if d<.02:
            continue
        axis.normalize()
        a,b=upper.length,lower.length
        dist=float(np.clip(d-.105,abs(a-b)+.045,.983*(a+b)))
        elbow_d=(dist*dist+a*a-b*b)/(2.*dist)
        pole=Vector((-.25,-.7,-1.))
        pole=(pole-axis*axis.dot(pole)).normalized()
        elbow=origin+axis*elbow_d+pole*max(0.,a*a-elbow_d*elbow_d)**.5
        parent=upper.parent.matrix
        values=[]
        for bone,child,desired in ((upper,lower,elbow-origin),(lower,tip,origin+axis*dist-elbow)):
            q=(child.head-bone.head).rotation_difference(desired)
            target=(q@bone.matrix.to_quaternion()).to_matrix().to_4x4()
            target.translation=bone.head
            local=bone.bone.convert_local_to_pose(target,bone.bone.matrix_local,invert=True,
                                    parent_matrix=parent,parent_matrix_local=bone.parent.bone.matrix_local)
            rotation=bone.rotation_quaternion.slerp(local.to_quaternion(),amount)
            if poses:
                rotation.make_compatible(poses[-1][1][len(values)])
            values.append(rotation)
            parent=target
        poses.append((t,values))
    for i,bone in enumerate((upper,lower)):
        path=bone.path_from_id('rotation_quaternion')
        for c in st._curves(rig):
            if c.data_path==path:
                for k in list(c.keyframe_points)[::-1]:
                    if lo-.01<=k.co.x<=hi+.01:
                        c.keyframe_points.remove(k,fast=True)
                c.update()
        for t,values in poses:
            bone.rotation_quaternion=values[i]
            bone.keyframe_insert('rotation_quaternion',frame=t,group=bone.name)
    from .previs_court_stage import _stabilize
    _stabilize(rig,(upper.name,lower.name),shot['first']+1,shot['end'],fps,arm=True)
    return dict(segment=segment,side=side,first=start,release=end,apex=apex)



def _rim(scene,shot,pos,turn):
    from . import previs_stage_scene as st
    from .compat import solid_material
    from mathutils import Vector
    from math import cos,sin,tau
    steel=solid_material('场地 · 框架',(.25,.29,.34,1.))
    rim=solid_material('场地 · 篮圈',(.91,.16,.032,1.))
    net=solid_material('场地 · 球网',(.82,.86,.89,1.))
    items=[]
    def pipe(a,b,r,mat,kind,title):
        p,q=pos+Vector(a),pos+Vector(b)
        ob=st._new_piece(scene,shot,title,kind,(p+q)*.5,(r,r,(q-p).length),mat,round_edge=True)
        ob.rotation_mode='QUATERNION'
        ob.rotation_quaternion=(q-p).to_track_quat('Z','Y')
        items.append(ob)
    wall=Vector((turn*.90,.44,0.)).normalized()
    trans=Vector((wall.y,-wall.x,0.))
    origin=wall*.39
    for z in (-.15,.87):
        c=origin+Vector((0.,0.,z))
        pipe(c-.86*trans,c+.86*trans,.044,steel,'backboard','篮板框')
    for x in (-.86,.86):
        c=origin+trans*x
        pipe(c+Vector((0.,0.,-.15)),c+Vector((0.,0.,.87)),.044,steel,'backboard','篮板框')
    pipe(origin,wall*.23,.069,rim,'basket','篮圈连接')
    pipe(origin+Vector((0.,0.,.19)),wall*1.43+Vector((0.,0.,.34)),.105,steel,'basket','篮架横杆')
    pipe(wall*1.43+Vector((0.,0.,.34)),wall*1.43-Vector((0.,0.,3.05)),.12,steel,'basket','篮架立柱')
    support=shot.get('stage_roles',{}).get('ball_trace',{}).get('support')
    def ring(i,r=.232,z=0.):
        if not support:
            return Vector((r*cos(tau*i/16),r*sin(tau*i/16),z))
        # Attach the net in backboard coordinates. Leave the two grip arcs
        # between knots; the cords descend inward from below the rim.
        return -wall*(r*cos(tau*i/16))+trans*(r*sin(tau*i/16))+Vector((0.,0.,z))
    for i in range(16):
        pipe(ring(i),ring(i+1),.033,rim,'basket','篮圈')
        if not i%2:
            if not support:
                for step in (-2,2):
                    pipe(ring(i),ring(i+step,.135,-.36),.012,net,'net','球网')
                continue
            knot={2:1,14:15}.get(i,i)
            for step in (-1,1):
                pipe(ring(knot,.223,-.009),ring(i+step,.135,-.36),.012,net,'net','球网')
    return len(items)


def install(scene,shot,actors,cam,w,h,fps):
    from . import previs_stage_scene as st
    from .compat import solid_material
    from .previs_scene import _visibility
    from bpy_extras.object_utils import world_to_camera_view as project
    from mathutils import Vector
    import bpy,bmesh
    src=shot['stage_roles'].get('ball_trace')
    hoop_data=src.get('hoop') if src else shot['stage_roles'].get('court',{}).get('rim')
    if not hoop_data:
        return
    first=shot['first']+1
    scene.frame_set(first)
    _,floor=st._ground(scene,str(shot['id']))
    if floor is None:
        return
    hoop=np.asarray(hoop_data)
    rim=[]
    for i,(x,y) in enumerate(hoop):
        scene.frame_set(first+i)
        loc=cam.matrix_world.translation
        ray=st._ray(scene,cam,x/w,y/h)
        if abs(ray.z)<.02:
            continue
        depth=(floor+3.05-loc.z)/ray.z
        if 2.<depth<95.:
            rim.append(tuple(loc+ray*depth))
    if len(rim)<.5*len(hoop):
        return
    pos=Vector(np.median(rim,axis=0))
    turn=1 if np.median(hoop[:,0])>w*.5 else -1
    count=_rim(scene,shot,pos,turn)
    if not src:
        return dict(parts=count,samples=0,ownership='unresolved',reach=None)
    trace=np.array(src['detections']+src.get('wrist_continuation',[]))
    sizes=src['diameter']
    records=[]
    for t,x,y in trace:
        scene.frame_set(int(t))
        eye=cam.matrix_world.translation
        ray=st._ray(scene,cam,x/w,y/h)
        rim_z=project(scene,cam,pos).z
        if rim_z<.1:
            return
        horiz=np.linalg.norm(np.array([x,y])-hoop[int(t)-first])/sizes
        anchor=min(1.,max(0.,(horiz-1.)/4.))
        nearby=[]
        for rig,row in actors:
            if rig.hide_render:
                continue
            for side in ('left','right'):
                joint=rig.pose.bones.get(side+'_forearm')
                if joint is None:
                    continue
                hand=rig.matrix_world@joint.tail
                u,v,depth=project(scene,cam,hand)
                if depth>0.:
                    nearby.append((np.hypot(x-u*w,y-h*(1.-v))/sizes,depth,hand.z-floor))
        dist,depth,z=min(nearby,default=(1e4,rim_z,0.))
        # Individual hand ownership is uncertain on remote, blurred courts.
        # Treat a nearby wrist as a depth hint only, never an IK constraint.
        base=st._pixel_focal(scene,cam,w)*.236/sizes
        delta=min(.74,max(.0,(2.5-dist)*.37))
        candidate=depth*delta+(1.-delta)*np.clip(base,.78*rim_z,1.08*rim_z)
        records.append([t,*eye,*ray,rim_z,candidate,anchor])
    records=np.asarray(records)
    filt=np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(records[:,8],(4,4),mode='edge'),9),axis=1)
    depth=records[:,7]+records[:,9]*(filt-records[:,7])
    xyz=records[:,1:4]+records[:,4:7]*depth[:,None]
    action=_reach(scene,cam,actors,shot,src,trace,hoop,xyz,fps)
    if action and src.get('support'):
        from . import previs_rim_contact
        rig=next(r for r,row in actors if row['segment']==action['segment'])
        action['support']=previs_rim_contact.apply(scene,rig,shot,src,action,pos,turn,fps,trace,xyz)
    xyz[:,2]=np.clip(xyz[:,2],floor+.119,floor+6.)
    values=np.c_[trace[:,0],xyz]
    material=solid_material('场地 · 篮球',(.87,.222,.033,1.))
    geo=bpy.data.meshes.new('篮球')
    bm=bmesh.new()
    try:
        bmesh.ops.create_uvsphere(bm,u_segments=20,v_segments=12,radius=.119)
        bm.to_mesh(geo)
    finally:
        bm.free()
    obj=bpy.data.objects.new('篮球 · 位置估计',geo)
    scene.collection.objects.link(obj)
    obj.data.materials.append(material)
    obj['octap_previs_shot_id']=str(shot['id'])
    obj['octap_blockout_shot']=str(shot['id'])
    obj['octap_stage_part']='ball'
    obj['octap_scene_part_kind']='ball'
    obj['octap_ball_ownership']='unresolved'
    _visibility([obj],int(trace[0,0]),int(trace[-1,0])+1)
    for ix in st._simple_keys(values,.035):
        t,*v=values[ix]
        obj.location=v
        obj.keyframe_insert('location',frame=int(t),group='球路')
    for c in st._curves(obj):
        if c.data_path=='location':
            for k in c.keyframe_points:
                k.interpolation='LINEAR'
    return dict(parts=count+1,first=int(trace[0,0]),last=int(trace[-1,0]),samples=len(src['detections']),
                wrist_continuation=len(src.get('wrist_continuation',())),
                ownership='unresolved',reach=action)
