"""Test a measured shoulder continuation before the last stable back hold."""
import numpy as np
from . import previs_exchange_grip as work, previs_exchange_hold as h
from .previs_exchange_shoulder import _norm, _unit, _pixels, _shells

from . import previs_exchange_clearance as clearance
def move(mesh,joints,template,view,active,first,fps):
    ticks=np.arange(len(mesh))
    w=work._ease((ticks-active+1.24*fps)/(.84*fps))*work._ease((first+.2*fps-ticks)/(.63*fps))
    shift=(joints[:,1,0]-joints[:,0,0])
    depth=(shift*view[:,2]).sum(1)-.48
    move=np.clip(depth,0.,.34)[:,None]*view[:,2]
    move=-work._smooth(move[:,:2]*w[:,None],.14*fps)
    move[0]=0.
    mesh[:,1,:,:2]+=move[:,None]
    joints[:,1,:,:2]+=move[:,None]
    return move



def _lower(mesh,joints,template,view,weight):
    anchor=joints[:,0,14]
    before=_unit(joints[:,0,17]-anchor)
    after=_unit(before+weight[:,None]*(.4*view[:,1]+.48*view[:,0]+.42*view[:,2]))
    axis=np.cross(before,after)
    angle=np.arccos(np.clip(np.sum(before*after,1),-1.,1.))
    idle=_norm(axis)<1.e-7
    axis[idle]=view[idle,1]
    R=clearance._rotation(axis,np.where(idle,0.,angle))
    mask=np.isin(template['weights'].argmax(1),(17,19))
    for arr,ix in ((mesh,mask),(joints,[17,19,21])):
        arr[:,0,ix]=(arr[:,0,ix]-anchor[:,None])@R.transpose(0,2,1)+anchor[:,None]
    return R

def _outgoing(mesh,joints,template,view,projection,active,first,fps,height):
    ticks=np.arange(len(mesh))
    weight=work._ease((ticks-active+1.11*fps)/(.8*fps))*work._ease((first+.25*fps-ticks)/(.56*fps))
    collar=_lower(mesh,joints,template,view,weight)
    lateral,lower,depth=view.transpose(1,0,2)
    wrist=joints[:,1,6]+.090*lateral+.075*depth+.065*lower
    elbow=joints[:,0,17]+.174*lateral+.197*lower+.168*depth
    goal,pole=work._blend(mesh,template,0,1,joints,weight,wrist,elbow)
    turns,_=work._fit_arm(mesh,joints,template,view,projection,0,1,goal,pole,weight,'return',fps,height,(16,18))
    return np.concatenate([collar[:,None],turns@collar[:,None]],1)


def _track(raw, targets, active, first, side, fps, height):
    sign=1.-2.*side
    frames=np.arange(len(raw))
    bridge=work._ease((frames-active+1.16*fps)/(.73*fps))*work._ease((first+.15*fps-frames)/(.35*fps))
    e,w=raw[:,1,7+side], raw[:,1,9+side]
    good=(e[:,2]>.7)&(w[:,2]>.7)&((e[:,0]-w[:,0])*sign>height*.038)
    valid=frames[good & (frames<active) & (frames>active-1.75*fps)]
    later=frames[(frames>=active)&(targets[:,10]>.3)]
    observed=np.concatenate((np.stack((e[valid,:2],w[valid,:2]),axis=1),targets[later,5:9].reshape(-1,2,2)))
    xy=np.stack([np.interp(frames,np.r_[valid,later],v)for v in observed.reshape(-1,4).T],1)
    return work._smooth(xy,.13*fps).reshape(-1,2,2),bridge


def _fit(mesh,joints,template,view,camera,projection,xy,w,active,first,fps,height,hands):
    cams=np.tile(np.eye(4),(len(camera),1,1));cams[:,:3,:3]=view.transpose(0,2,1)*[1.,-1.,-1.]
    cams[:,:3,3]=camera
    shell=_shells(mesh,template,0)
    arm=joints[:,1,[13,16,18,20]]
    start=int(np.flatnonzero(w>0.)[0])
    frame=np.arange(start,len(mesh))
    base=np.stack([np.r_[h._old(cam,pose),0.]for cam,pose in zip(cams,arm)])
    _,_,half,centers,axes,ext,trunk,head=shell
    def assess(i,q,fine=False):
        pts,R,C,A,G,attach=h.solve_boxes(q,cams[i],arm[i],shell,i)
        tip=C+A[:,0]*half[1,0]
        screen=_pixels(projection[i],np.stack((pts[:,1],tip),1))
        error=_norm(screen-xy[i])*256./height
        near=G[:,1,0]
        headgap=G[:,:,head].min(1)
        angle=_unit(np.diff(pts,axis=1))
        bend=(angle[:,0]*angle[:,1]).sum(1)
        orig=((q-base[i])/[20.,16.,22.,20.,22.,20.,28.])**2
        clearance=G.min((1,2))
        lift=(screen[:,0,1]-screen[:,1,1])*256./height
        span=(screen[:,0,0]-screen[:,1,0])*256./height
        cost=w[i]**2*((error[:,0]/8.)**2+(error[:,1]/7.)**2+
                ((near-.004)/.0065)**2+np.maximum(0.,.66*(xy[i,0,0]-xy[i,1,0])*256./height-span)**2/24.+
                np.maximum(0.,3.-lift)**2/16.+np.maximum(0.,lift-25.)**2/25.)
        behind=(tip-centers[i,0])@axes[i,0,1]
        depth=(tip-centers[i,0])@view[i,2]
        lip=_pixels(projection[i],centers[i,0]+axes[i,0,2]*ext[0,2])
        inside=screen[:,1]-lip
        cost+=w[i]**2*(np.maximum(0.,.05-behind)**2/.028**2+np.maximum(0.,depth+.127)**2/.016**2+
              np.maximum(0.,.024*height-inside[:,1])**2/(.01*height)**2+
              np.maximum(0.,inside[:,0]-.06*height)**2/(.018*height)**2)
        cost+=orig.sum(1)*(.18+35.*(1.-w[i])**4)
        cost+=np.maximum(0.,abs(bend)-.84)**2/.04**2
        cost+=np.maximum(0.,.0017-clearance)**2/.0006**2+np.maximum(0.,attach+.003)**2/.0015**2
        cost+=np.maximum(0.,.006-headgap)**2/.00055**2
        cost+=(clearance<.0003)*2500.+(attach>.009)*1000.
        if fine and hands[i,7]>0:
            d=h.edge_gap(C,A,half[1],centers[i,0],axes[i,0],ext[0])
            observed=_norm(screen[:,1]-hands[i,:2])*256./height
            blend=work._ease((i-first+.44*fps)/(.44*fps))
            cost+=blend*(np.minimum(((d-.003)/.0016)**2,45.+abs(d)*70.)+(observed/3.5)**2)
        return cost,R,pts,tip,G,attach
    grid=np.stack(np.meshgrid([-25.,-8.,8.,25.],[-6.,12.],[-13.,2.,16.,29.,44.],[-14.,-4.,7.],[-94.,-75.,-55.,-35.,-15.],[-1.,14.,28.],[0.]),-1).reshape(-1,7)
    beam=[];links=[];prior=None
    for i in frame:
        if w[i]>.01:
            seeds=base[i]+max(.45,w[i])*(grid-base[i])
            q=np.vstack((base[i],seeds))
        else:
            q=base[i:i+1]
        if prior is not None and w[i]>0.:
            q=np.vstack((q,prior,.5*(base[i]+prior)))
        loss=assess(i,q)[0]
        keep=np.argsort(loss)[:60];state=q[keep]
        local=loss[keep]
        if prior is not None:
            d=((prior[:,None]-state)/[4.,4.,6.,6.,6.,6.,6.])**2
            dist=d.sum(2)*(fps/30.)**2
            cost=total[:,None]+dist*11.+np.maximum(0.,dist-1.)*120.
            links.append(cost.argmin(0))
            local=local+cost.min(0)
        total=local;prior=state;beam.append(state)
    k=total.argmin();seq=[beam[-1][k]]
    for i,link in reversed(list(enumerate(links))):
        k=link[k];seq.append(beam[i][k])
    path=base.copy()
    path[frame]=seq[::-1]
    rng=np.random.default_rng(821)
    local=np.vstack((np.eye(7),-np.eye(7),rng.uniform(-1.,1.,(20,7))))
    for sweep in range(8):
        for i in (frame if sweep%2==0 else frame[::-1]):
            prev=path[i-1];nxt=path[min(len(path)-1,i+1)]
            avg=.5*(prev+nxt)
            scale=(.7**sweep)*np.array([3.,3.,5.,5.,5.,5.,4.])
            if not w[i]:scale*=.24
            q=np.vstack((base[i],path[i],avg,avg+scale*local,path[i]+scale*local))
            loss=assess(i,q,True)[0]
            opt=loss+np.sum(((q-avg)/[1.1,1.1,.92,.92,.92,.92,1.1])**2,1)
            path[i]=q[opt.argmin()]
    turns=np.tile(np.eye(3),(len(mesh),3,1,1));labels=template['weights'].argmax(1)
    diagnostic=[]
    for i in frame:
        cost,R,pts,tip,G,attach=assess(i,path[i:i+1])
        for j,g in enumerate((16,18)):
            mask=labels==g
            mesh[i,1,mask]=(mesh[i,1,mask]-arm[i,j+1])@R[0,j+1].T+pts[0,j]
        turns[i]=R[0]
        diagnostic.append([i+1,G.min(),G[0,1,0],G[0,1,head],attach[0],cost[0],*(_pixels(projection[i],tip)[0]-xy[i,1])])
    return turns,np.array(diagnostic)



def _window(target, hands, raw, actor, size, fps, repeats):
    """A measured contact before a contiguous inferred shoulder hold, on its supported side."""
    from .previs_exchange_shoulder import _window as tracked
    n=len(target)
    if (np.shape(raw)!=(n,2,17,3) or np.shape(hands)!=(n,8)
            or not all(np.isfinite(x).all() for x in (raw,hands,target))
            or not 20.<=fps<=60.):
        return
    tail=tracked(actor,target,np.asarray(size),fps,repeats)
    if not tail or tail[1:]!=(0,1.):
        return
    first=tail[0]
    rows=np.flatnonzero(target[:,11]>.1)
    if not len(rows) or rows[-1]!=n-1:
        return
    active=int(rows[0])
    if (active<1.5*fps or not .42*fps<first-active<1.65*fps
            or np.any(np.diff(rows)!=1) or np.any(target[active:,9]!=0)):
        return
    clock=np.arange(n); unique=~np.isin(clock,repeats)
    seen=(hands[:,7]>0.)
    if not (seen[first:].all() and seen[active:first].sum()>.18*fps):
        return
    # Reject same-side swaps or a lifted hand seen only after the occlusion.
    elbow,wrist=raw[:,1,7],raw[:,1,9]
    shoulders=raw[:,0,5:7]
    near=_norm(wrist[:,:2]-shoulders[:,:,:2].mean(1))
    well=(elbow[:,2]>.7)&(wrist[:,2]>.7)&unique
    linked=well & ((elbow[:,0]-wrist[:,0])>size[1]*.038)
    linked&=(shoulders[:,:,2].min(1)>.54)&(near<.2*size[1])
    pre=(clock>=active-1.45*fps)&(clock<active)
    post=(clock>=active)&(clock<first)
    good=(target[:,10]>.7)&(_norm(wrist[:,:2]-target[:,7:9])<.04*size[1])
    if (np.sum(linked&pre)<.4*fps or np.sum(linked&post&good)<.28*fps or
            np.any(target[first:,10]<.95)):
        return
    return active, first


def _check(before,after,labels,projection,xy,hands,active,first,height,fps,diag):
    def tips(surface,who,label):
        ends=surface[:,who,labels==label][:,::2].mean(1)
        return np.stack([_pixels(p,t)for p,t in zip(projection,ends)])
    if (not np.isfinite(after).all() or not np.isfinite(diag).all()
            or np.min(diag[:,1])<.0001 or np.min(diag[:,3])<.003
            or np.max(diag[:,4])>.004 or np.median(diag[:,2])>.016):
        return False
    guide=xy[:,1].copy()
    measured=hands[:,7]>0.
    guide[measured]=hands[measured,:2]
    old,new=[tips(s,1,18) for s in (before,after)]
    prev,now=[_norm(p-guide)/height for p in (old,new)]
    if (np.median(now[active:first])>.066 or
            np.median(now[active:first])>=.65*np.median(prev[active:first]) or
            np.median(now[first:])>np.median(prev[first:])+.006):
        return False
    start=int(diag[0,0])-2
    for trace in (new,tips(after,0,19)):
        if np.max(_norm(np.diff(trace[start:],axis=0)))*fps>1.62*height:
            return False
    return True

def _keys(scene,frames,pair,front,rear):
    from .previs_sole_guard import _local_quaternions
    from .base_bodies import NAMES
    edits={}
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        for rig,indices,turns in zip(pair,((14,17,19),(13,16,18)),(front[i],rear[i])):
            if np.max(np.abs(turns-np.eye(3)))<1.e-7:
                continue
            bones=[rig.pose.bones[NAMES[k]]for k in indices]
            for bone,q in zip(bones,_local_quaternions(rig,bones,turns)):
                values=edits.setdefault(rig,{}).setdefault(bone.name,{})
                if frame-1 in values:
                    q.make_compatible(values[frame-1][1])
                values[frame]=None,q
    return edits


def _prepare(context,cast,data,cut,evidence,clasp):
    from pathlib import Path
    from . import previs_frame_continuity as continuity, previs_contact_gap as resources
    from .previs_exchange_install import _ready
    members=[(cam,r,sh,a)for cam,r,sh,a in cast if str(sh['id'])==cut and
             (a.get('continuity_subject') or {}).get('overlap_pair')]
    if (len(members)!=3 or not all(_ready(t[1])for t in members) or
            set(clasp.get('objects',()))!={r.name for _,r,_,_ in members}):
        return
    cam,_,shot,_=members[0]
    actors=[t[3]for t in members]
    n=shot['end']-shot['first']
    fps,w,h=data['fps'],data['width'],data['height']
    roles=clearance._roles(actors,n)
    if not roles or roles[1]!=0:
        return
    hands,_=evidence
    start=clasp['last']-shot['first']
    if not (0<start<n-1):
        return
    pair=[None,None]; subjects=[None,None]
    raw=np.zeros((n,2,17,3))
    traces=continuity._observations(Path(shot['camera']).parent.parent,actors,n,fps)
    for sub in traces:
        camera,rig,_,actor=members[sub['index']]
        if camera!=cam:
            return
        k=roles[0].index(str(actor['id']))
        ids=sub['ids']
        raw[ids,k]=sub['body'][ids]
        if np.any(np.asarray(ids)>=start):
            if pair[k] is not None:
                return
            pair[k]=rig;subjects[k]=actor
    if None in pair or len(traces)!=3:
        return
    with np.load(subjects[1]['continuity_subject']['path'],allow_pickle=False) as archive:
        target=archive['targets']
    window=_window(target,hands,raw,subjects[1],(w,h),fps,shot.get('repeated_exposures',()))
    if not window:
        return
    active,first=window
    if active-start<1.23*fps or not np.all(roles[2][active:] > 0.):
        return
    template=resources._resources(Path(resources.__file__).parent)[1]
    labels=template['weights'].argmax(1)
    objects={}
    for r in pair:
        blocks=[t for t in r.children_recursive if t.type=='MESH' and t.find_armature()==r]
        if len(blocks)!=1 or len(blocks[0].data.vertices)!=len(labels):
            return
        objects[r]=blocks[0]
    frames=range(shot['first']+1+start,shot['end']+1)
    mesh,joints,view,camera,projection=work._sample(context,frames,[pair]*len(frames),objects,cam,w,h,len(labels))
    active-=start;first-=start
    for i in range(min(len(mesh),first+round(.38*fps))):
        if any(_pixels(projection[i],mesh[i,1,labels==key])[:,1].max()<1.045*h for key in (4,5)):
            return
    old=mesh.copy()
    xy,weight=_track(raw[start:],target[start:],active,first,0,fps,h)
    shift=move(mesh,joints,template,view,active,first,fps)
    front=_outgoing(mesh,joints,template,view,projection,active,first,fps,h)
    rear,diag=_fit(mesh,joints,template,view,camera,projection,xy,weight,active,first,fps,h,hands[start:])
    if not _check(old,mesh,labels,projection,xy,hands[start:],active,first,h,fps,diag):
        return
    edits=_keys(context.scene,frames,pair,front,rear)
    if len(edits)!=2:
        return
    return frames,pair,objects,mesh,edits,shift


def attempt(context,cast,data,cut,before,evidence,clasp):
    """Run separately so a rejected continuation keeps the accepted early pair."""
    if (not clasp or clasp.get('rollback') or clasp.get('method')!='observed_exchange_grip'
            or clasp.get('shot')!=cut or evidence is None):
        return before,None
    from . import previs_finish_collision as finish
    from .previs_pose_constraints import _save_curve_samples, _restore
    note=dict(shot=cut,method='observed_exchange_bridge')
    scene=context.scene
    old=scene.frame_current,scene.frame_subframe
    backups=[]
    try:
        proposal=_prepare(context,cast,data,cut,evidence,clasp)
        if proposal is None:
            return before,None
        frames,pair,objects,mesh,edits,shift=proposal
        for rig,values in edits.items():
            backups.append((rig,*_save_curve_samples(rig,values)))
        finish._position_keys(scene,pair[1],frames[0],shift)
        for i,frame in enumerate(frames):
            scene.frame_set(frame)
            graph=context.evaluated_depsgraph_get()
            actual=np.stack([clearance._read_surface(objects[r],graph,mesh.shape[2])for r in pair])
            if not np.isfinite(actual).all() or np.max(_norm(actual-mesh[i]))>.0002:
                return before,dict(note,rollback='unexpected_transform')
        span={cut:set(frames)}
        after=finish.scan(context,cast,data,frames_by_shot=span)
        prior=finish._contacts_at(before,span)
        if (any(k not in prior or v>prior[k]+.0001 for k,v in finish._contacts_at(after,span).items())
                or not finish._missing_at(after,span)<=finish._missing_at(before,span)):
            return before,dict(note,rollback='clearance')
        result=finish._replace_checked(before,after,span)
        backups.clear()
        return result,dict(note,objects=[r.name for r in pair],first=frames[0],last=frames[-1])
    except (KeyError,ValueError,RuntimeError,IndexError,TypeError,OSError,np.linalg.LinAlgError) as exc:
        return before,dict(note,rollback=type(exc).__name__)
    finally:
        for item in reversed(backups):
            _restore(*item)
        scene.frame_set(old[0],subframe=old[1])
