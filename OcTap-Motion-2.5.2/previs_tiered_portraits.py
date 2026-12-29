"""Use persistent head scale and reaching wrists to retain depth in a seated close-up."""
from pathlib import Path
import numpy as np


def _smooth(x,fps):
    n=max(1,round(.08*fps))
    t=np.arange(-n,n+1)
    weights=np.exp(-.5*(t/max(.75,.042*fps))**2)
    return np.convolve(np.pad(x,n,mode='edge'),weights/weights.sum(),'valid')


def _head(body,height,fps):
    if np.any(np.mean(body[:,15:17,2]>.55,axis=0)>.08):
        return
    ears=body[:,3:5]
    width=np.linalg.norm(ears[:,0,:2]-ears[:,1,:2],axis=1)
    center=ears[:,:,:2].mean(axis=1)
    usable=((ears[:,:,2].min(1)>.36)&(width>.135*height)&(width<.53*height)
            &(abs(ears[:,0,1]-ears[:,1,1])<.63*width)
            &(center[:,1]>0)&(center[:,1]<height)&np.isfinite(center).all(1))
    good=np.flatnonzero(usable)
    n=len(body)
    if len(good)<.78*n or np.max(np.diff(np.r_[-1,good,n]))>1+.45*fps:
        return
    q=np.percentile(width[good],[10,50,90])
    if q[2]>1.48*q[0]:
        return
    xy=np.column_stack([_smooth(np.interp(np.arange(n),good,c[good]),fps) for c in center.T])
    xy[:,1]-=.04*q[1]
    return np.column_stack([xy,np.full(n,q[1]*1.08)])


def _ordered(rows,height,fps):
    pair=[]
    for row in rows:
        if not np.array_equal(row['ids'],np.arange(len(row['body']))):
            continue
        head=_head(row['body'],height,fps)
        if head is not None:
            pair.append((row,head))
    if len(pair)!=2:
        return {}
    (a,near),(b,far)=sorted(pair,key=lambda item:-item[1][0,2])
    if (near[0,2]<.236*height or near[0,2]<1.30*far[0,2] or near[0,2]>2.25*far[0,2]
            or np.median(near[:,1])<.46*height or np.median(far[:,1])>.40*height
            or np.mean(near[:,1]-far[:,1]>.18*height)<.82
            or np.mean((a['body'][:,11:15,2]>.5).any(1))>.15
            or np.mean((b['body'][:,11:13,2]>.5).any(1))<.40):
        return {}
    # A vertically stacked pair alone is ambiguous (stairs, acrobatics).
    # Look for repeated reaches around the foreground head.
    hand=b['body'][:,9:11]
    dist=np.linalg.norm(hand[:,:,:2]-near[:,None,:2],axis=2)
    reaches=(hand[:,:,2]>.5)&(dist<1.05*near[0,2])
    if np.mean(reaches.any(1))<.28:
        return {}
    return {a['actor']['id']:near,b['actor']['id']:far}


def targets(shot,data):
    actors=shot.get('actors',())
    fps=data['fps']
    n=shot['end']-shot['first']
    if (n<1.5*fps or not 2<=len(actors)<=7 or data.get('block_model')!='REFERENCE'
            or any(data.get('cast_signature') or ()) or shot.get('vehicle_view')
            or shot.get('contact_groups') or shot.get('paired_head_framing')
            or shot.get('continuity_fragments') or not shot.get('camera')
            or len({a['id'] for a in actors})!=len(actors)):
        return {}
    from . import previs_frame_continuity
    try:
        rows=previs_frame_continuity._observations(Path(shot['camera']).parent.parent,actors,n,fps)
        pair=_ordered(rows,data['height'],fps)
        if pair:
            for rec in actors:
                if rec['id'] not in pair:
                    continue
                if (rec.get('support') or rec.get('continuity_subject') or rec.get('complete_partial')
                        or rec.get('schematic') or rec.get('role_type') or rec.get('presence')
                        or any(prop.get('actor')==rec['id'] for prop in shot.get('held_props',()))):
                    return {}
                with np.load(rec['data'],allow_pickle=False) as pose:
                    if 'portrait_framing' in pose:
                        return {}
        return pair
    except (KeyError,IndexError,OSError,TypeError,ValueError):
        return {}


def _root(cam,xy,depth,focal,w,h):
    local=np.array([(xy[0]-w/2)*depth/focal,(h/2-xy[1])*depth/focal,-depth])
    return cam[:3,:3]@local+cam[:3,3]


def _ordered_solve(scene,data,shot,cam,rigs,pair,rows):
    from . import previs_acro_support as ac
    from .previs_finish_ground import _GroundActionTrials
    from contextlib import ExitStack
    near,far=pair
    fps,w,h=data['fps'],data['width'],data['height']
    frames=range(shot['first']+1,shot['end']+1)
    geo=[ac._geometry(rig) for rig in rigs]
    if not all(geo):
        return
    bodies=[g[0] for g in geo]
    keys=[[],[]]
    front,rear=[b['body'] for b in rows]
    # Do not replace an observed gesture of the nearer actor.
    if np.mean((front[:,9:11,2]>.52).any(1))>.18:
        return
    wrists={}
    for j in (9,10):
        points=rear[:,j]
        ids=np.flatnonzero(points[:,2]>.46)
        if len(ids)>.20*len(frames):
            center=np.column_stack([_smooth(np.interp(np.arange(len(frames)),ids,c[ids]),fps)
                                   for c in points[:,:2].T])
            at=np.searchsorted(ids,np.arange(len(frames)))
            dist=np.minimum(abs(np.arange(len(frames))-ids[at.clip(max=len(ids)-1)]),
                            abs(np.arange(len(frames))-ids[(at-1).clip(min=0)]))
            wrists[j]=(center,np.clip(1.-dist/(.23*fps),0.,1.))
    if not wrists:
        return
    angles=[]
    for body,head in zip((front,rear),pair.values()):
        nose=body[:,0]
        shift=(nose[:,0]-head[:,0])/head[:,2]
        angles.append(_smooth(np.where(nose[:,2]>.5,shift,0).clip(-.49,.49),fps))
    sizes=[np.ptp(b.skin['head'][:,0]) for b in bodies]
    centers=[(b.skin['head'].max(0)+b.skin['head'].min(0))*.5 for b in bodies]
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        view=np.asarray(cam.matrix_world)
        focal=w*cam.data.lens/cam.data.sensor_width
        depth=focal*sizes[0]/pair[near][i,2]
        if not .38<depth<5:
            return
        gap=np.clip(focal*sizes[1]/pair[far][i,2]-depth,.49,.53)
        right=ac._unit(view[:3,0]*[1.,1.,0.])
        up=np.array([0.,0.,1.])
        away=np.cross(up,right)
        targets=[_root(view,xy[i],depth+k*gap,focal,w,h) for k,xy in enumerate(pair.values())]
        for k,(body,rig,center,goal) in enumerate(zip(bodies,rigs,centers,targets)):
            if rig.hide_render:
                return
            # Keep the head animation and solve the torso around its observed center.
            bone=rig.pose.bones['head']
            head=np.asarray((rig.matrix_world@bone.matrix@bone.bone.matrix_local.inverted()).to_3x3())
            yaw=angles[k][i]*.72
            r=right*np.cos(yaw)+away*np.sin(yaw)
            d=away*np.cos(yaw)-right*np.sin(yaw)
            basis=np.stack([r,d,up],axis=1)
            offset=basis@(body.rest['head']-body.pivot)+head@(center-body.rest['head'])
            body.place(goal-offset,basis)
            body.parts['head']=head
            for sign,side,num in ((1.,'left_',9),(-1.,'right_',10)):
                start=body.point(side+'upper_arm')
                if k:
                    grip=start-.36*away-.30*up+r*sign*.04
                    if num in wrists:
                        xy,weight=wrists[num]
                        pt=_root(view,xy[i],depth+sizes[0]*.86,focal,w,h)
                        grip+=weight[i]*(pt-grip)
                    grip+=max(0.,sizes[0]*.79-(grip-targets[0])@away)*away
                    # A wrist projected over the chest still needs space in front.
                    grip-=max(0.,.32+(grip-start)@d)*d
                    grip+=max(0.,-.085-sign*((grip-body.root)@r))*sign*r
                    elbow=start+.24*r*sign-.38*up-.18*d
                else:
                    grip=start-.49*up-.22*d+.045*r*sign
                    elbow=start+.18*r*sign-.24*up+.08*d
                if k:
                    reach=grip-start
                    grip=start+reach*min(1.,.508/max(1.e-6,np.linalg.norm(reach)))
                body.limb(side,False,grip,elbow)
                hip=body.point(side+'thigh')
                if not k:
                    body.limb(side,True,hip-.36*d-.54*up+r*sign*.04,hip-.40*d)
                else:
                    body.limb(side,True,hip-.94*up+.04*r*sign,hip-.25*d)
            keys[k].append(body.result())
    with ExitStack() as stack:
        trials=[]
        for rig,poses in zip(rigs,keys):
            trial=stack.enter_context(_GroundActionTrials(scene,rig,list(rig.pose.bones)))
            action=trial.copy(trial.original)
            trial.bind(action)
            if not ac._bind(scene,rig,poses,frames,group='前后景接触'):
                return
            trials.append((trial,action))
        for trial,action in trials:
            trial.commit(action)
    return dict(shot=shot['id'],front=near,behind=far,frames=len(frames))


def _edge_evidence(row,w,h,fps):
    ids=row['ids']
    if len(ids)<.65*fps or np.any(np.diff(ids)!=1):
        return
    b=row['body'][ids]
    box=row['boxes'][ids]
    side=1 if np.median(box[:,2]+box[:,0])>w else -1
    edge=w-box[:,2] if side>0 else box[:,0]
    if (np.mean(edge<=.012*w)<.80 or np.median(box[:,2]-box[:,0])>.19*w
            or np.mean((b[:,11:,2]>.50).any(1))>.08 or np.median(b[:,0,2])>.30
            or np.median(np.linalg.norm(b[:,3,:2]-b[:,4,:2],axis=1))>.055*h):
        return
    hands=b[:,9:11]
    reliable=(hands[:,:,2].min(1)>.47)&(np.abs(hands[:,:,0]-(w if side>0 else 0)).max(1)<w*.19)
    if reliable.mean()<.72:
        return
    if np.mean(abs(hands[:,0,1]-hands[:,1,1])>.15*h)<.30:
        return
    q=np.flatnonzero(reliable)
    if np.max(np.diff(np.r_[-1,q,len(b)]))>.4*fps:
        return
    result=[]
    for j in (0,1):
        result.append(np.column_stack([_smooth(np.interp(np.arange(len(b)),q,c[q]),fps)
                                       for c in hands[:,j,:2].T]))
    return side,np.stack(result,axis=1)


def _edge_arms(scene,data,shot,cam,rig,row,proof):
    from . import previs_acro_support as ac
    from .previs_finish_ground import _GroundActionTrials
    geometry=ac._geometry(rig)
    if not geometry:
        return
    body,_=geometry
    sign,hands=proof
    frames=(shot['first']+1+row['ids']).tolist()
    poses=[]
    w,h=data['width'],data['height']
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        view=np.asarray(cam.matrix_world)
        focal=w*cam.data.lens/cam.data.sensor_width
        depth=1.62*focal/w
        right=ac._unit(view[:3,0]*[1.,1.,0.])
        up=np.array([0.,0.,1.])
        away=np.cross(up,right)
        basis=np.stack([-sign*away,sign*right,up],axis=1)
        center=_root(view,(w if sign>0 else 0,h*.5),depth,focal,w,h)
        # Both upper arms remain outside the composition until their wrists
        # enter. A clipped pair of hands is not evidence for a visible torso.
        body.place(center+sign*.32*right-.47*up,basis)
        for j,side in enumerate(('left_','right_')):
            arm=body.point(side+'upper_arm')
            xy=hands[i,j]
            z=depth+(.052 if j else -.052)*sign
            wrist=_root(view,xy,z,focal,w,h)
            bend=arm-.23*up+(.27 if j else -.27)*sign*away
            body.limb(side,False,wrist,bend)
            hip=body.point(side+'thigh')
            body.limb(side,True,hip-.96*up,hip-.28*sign*right)
        poses.append(body.result())
    with _GroundActionTrials(scene,rig,list(rig.pose.bones)) as trial:
        candidate=trial.copy(trial.original)
        trial.bind(candidate)
        if ac._bind(scene,rig,poses,frames,group='画外手臂'):
            trial.commit(candidate)
            return row['actor']['id']


def _peripheral_carrier(scene,data,shot,cam,rig,row):
    from . import previs_acro_support as ac
    from .previs_finish_ground import _GroundActionTrials
    ids=row['ids']
    b=row['body'][ids]
    w,h,fps=data['width'],data['height'],data['fps']
    if (len(b)<.8*fps or np.any(np.diff(ids)!=1)
            or np.median(np.linalg.norm(b[:,3,:2]-b[:,4,:2],axis=1))>.14*h
            or np.mean((b[:,5:7,2]>.55).all(1))<.65):
        return
    wrists=[]
    for j in (9,10):
        shoulder=b[:,j-4]
        arm=b[:,j]
        valid=(arm[:,2]>.52)&(shoulder[:,2]>.42)
        visible=np.flatnonzero(valid)
        if (valid.mean()<.72 or np.mean(arm[valid,1]>shoulder[valid,1])<.88
                or np.max(np.diff(visible))>.32*fps):
            return
        wrists.append(np.column_stack([_smooth(np.interp(np.arange(len(b)),visible,col[visible]),fps)
                                       for col in (arm[:,:2]-shoulder[:,:2]).T]))
    geom=ac._geometry(rig)
    if not geom:
        return
    body,_=geom
    poses=[]
    frames=(shot['first']+1+ids).tolist()
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        if rig.hide_render:
            return
        bones=rig.pose.bones
        chest=bones['upper_chest']
        basis=np.asarray((rig.matrix_world@chest.matrix@chest.bone.matrix_local.inverted()).to_3x3())
        center=np.asarray(rig.matrix_world@chest.head)
        body.place(center-basis@(body.rest['upper_chest']-body.pivot),basis)
        anchor=np.asarray(rig.matrix_world@bones['hips'].head)
        view=np.asarray(cam.matrix_world)
        depth=(view[:3,3]-center)@view[:3,2]
        scale=depth*cam.data.sensor_width/(cam.data.lens*w)
        if depth<=0:
            return
        for j,(side,sign) in enumerate((('left_',1.),('right_',-1.))):
            arm=body.point(side+'upper_arm')
            lat=sign*basis[:,0]
            dx,dy=wrists[j][i]*scale
            goal=np.clip(dx*sign,-.14,.17)*lat-np.clip(dy,.07,.44)*basis[:,2]-.33*basis[:,1]
            goal*=min(1.,.50/max(.01,np.linalg.norm(goal)))
            pole=arm+.37*lat-.34*basis[:,2]-.05*basis[:,1]
            body.limb(side,False,arm+goal,pole)
        poses.append((anchor,{k:m for k,m in body.parts.items() if k.startswith(('left_','right_'))}))
    with _GroundActionTrials(scene,rig,list(rig.pose.bones)) as trial:
        candidate=trial.copy(trial.original)
        trial.bind(candidate)
        if ac._bind(scene,rig,poses,frames,group='背景持物'):
            trial.commit(candidate)
            return True


def install(scene,data,retake=None):
    from .previs_acceptance import current_cast
    from .previs_prop_scene import _locked
    from . import previs_frame_continuity
    changed=[]
    previous,sub=scene.frame_current,scene.frame_subframe
    try:
        actors={}
        for cam,rig,shot,actor in current_cast(scene,data):
            actors.setdefault(shot['id'],{})[actor['id']]=(cam,rig)
        for shot in data['shots']:
            if retake is not None and str(shot['id'])!=str(retake):
                continue
            pair=targets(shot,data)
            live=actors.get(shot['id'],{})
            if not pair or not pair.keys()<=live.keys():
                continue
            rigs=[live[k][1] for k in pair]
            if any(_locked(r) or r.parent or r.constraints or not r.animation_data or not r.animation_data.action
                   or r.get('octap_block_preset')!='REFERENCE' or r.get('octap_custom_character')
                   or r.get('octap_previs_actor_segments') for r in rigs):
                continue
            rows=previs_frame_continuity._observations(Path(shot['camera']).parent.parent,shot['actors'],
                                                      shot['end']-shot['first'],data['fps'])
            by_id={row['actor']['id']:row for row in rows}
            result=_ordered_solve(scene,data,shot,live[next(iter(pair))][0],rigs,pair,[by_id[k] for k in pair])
            if result:
                changed.append(result)
                for row in rows:
                    key=row['actor']['id']
                    if key in pair or key not in live:
                        continue
                    cam,rig=live[key]
                    if (_locked(rig) or rig.parent or rig.constraints or not rig.animation_data
                            or not rig.animation_data.action or rig.get('octap_custom_character')
                            or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_previs_actor_segments')):
                        continue
                    props=[p for p in shot.get('held_props',()) if p.get('actor')==key]
                    if props:
                        if (len(props)==1 and props[0].get('kind') in ('cup','bottle')
                                and len(props[0].get('hands',[]))==1 and _peripheral_carrier(scene,data,shot,cam,rig,row)):
                            result.setdefault('background_holds',[]).append(key)
                        continue
                    edge=_edge_evidence(row,data['width'],data['height'],data['fps'])
                    if edge and _edge_arms(scene,data,shot,cam,rig,row,edge):
                        result.setdefault('partial_arms',[]).append(key)
    finally:
        scene.frame_set(previous,subframe=sub)
    return changed


def clear_holds(context,data,plans):
    """Keep one IK pole angle for a continuous secondary grip, without moving the prop."""
    from . import previs_finish_collision as collision
    from .previs_acceptance import current_cast
    scene=context.scene
    old=scene.frame_current,scene.frame_subframe
    try:
        cast=list(current_cast(scene,data))
        work={str(p['shot']):p.get('background_holds',()) for p in plans}
        for _,rig,shot,actor in cast:
            key=str(shot['id'])
            if actor['id'] not in work.get(key,()):
                continue
            matches=[p for p in shot.get('held_props',()) if p['actor']==actor['id']]
            if len(matches)!=1:
                continue
            row=matches[0]
            side=row['hands'][0]
            fore=rig.pose.bones[side+'_forearm']
            links=[c for c in fore.constraints if c.type=='IK' and c.target and c.pole_target]
            if len(links)!=1:
                continue
            link=links[0]
            frames=range(row['first'],row['last']+1)
            if len(frames)<4:
                continue
            sample=np.unique(np.linspace(frames[0],frames[-1],min(9,len(frames)),dtype=int))
            def hits(times):
                stats=collision.scan(context,cast,data,frames_by_shot={key:times})[key]
                if stats.get('unmeasured'):
                    return None
                return {c['frame'] for c in stats['contacts'] if rig.name in c['objects']}
            def grip(times):
                result=[]
                for frame in times:
                    scene.frame_set(int(frame))
                    result.append(list(rig.matrix_world@fore.tail))
                return np.array(result)
            before=hits(sample)
            if not before or len(before)<.5*len(sample):
                continue
            start=keep=link.pole_angle
            original=grip(frames)
            try:
                for offset in (15,-15,30,-30,45,-45,60,-60,75,-75):
                    link.pole_angle=float((start+np.deg2rad(offset)+np.pi)%(2*np.pi)-np.pi)
                    if hits(sample)!=set() or hits(frames)!=set():
                        continue
                    delta=np.linalg.norm(grip(frames)-original,axis=1)
                    if np.isfinite(delta).all() and delta.max()<.005:
                        keep=link.pole_angle
                        break
            finally:
                link.pole_angle=keep
    finally:
        scene.frame_set(old[0],subframe=old[1])
