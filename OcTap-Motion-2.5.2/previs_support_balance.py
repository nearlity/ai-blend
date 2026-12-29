"""Coordinate observed knee and ankle motion at a measured sitting transition."""
import numpy as np
from .previs_support_reversals import _score


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _unit(v):
    return v / np.maximum(_norm(v)[...,None],1.e-9)


def _align(old,new):
    """Minimum rotation between two short, nearly aligned links."""
    a,b=_unit(old),_unit(new)
    axis=np.cross(a,b)
    skew=np.cross(np.eye(3),axis[...,None,:])
    return np.eye(3)+skew+(skew@skew)/(1.+np.sum(a*b,axis=-1))[...,None,None]


def _energy(R, turns, i):
    """Change of squared high-pass angular velocity along the two rigid links."""
    from .previs_assembly_motion import _rotvec
    base=np.degrees(_rotvec(R[:-1].swapaxes(-1,-2)@R[1:]))
    hi=base-np.lib.stride_tricks.sliding_window_view(
        np.pad(base,((2,2),(0,0),(0,0)),mode='edge'),5,axis=0).mean(-1)
    posed=turns@R[i]
    left=np.degrees(_rotvec(R[i-1].swapaxes(-1,-2)@posed))-base[i-1]
    right=np.degrees(_rotvec(posed.swapaxes(-1,-2)@R[i+1]))-base[i]
    total=np.zeros(left.shape[:2])
    for j in range(max(0,i-3),min(len(base),i+3)):
        change=((j==i-1)-.2*(abs(j-i+1)<=2))*left+((j==i)-.2*(abs(j-i)<=2))*right
        total+=np.sum((2.*hi[j]+change)*change,axis=-1)
    return total


def _swing(sample,source,i,side,height):
    """Recognize one false support switch surrounded by continuous opposite support."""
    if not sample['seen'][i-2:i+3].all():
        return False
    other=1-side
    rows=slice(i-1,i+2)
    original=sample['original_support'][rows]
    if (not sample['gait'][rows].all() or not original[1,side] or original[0,side] or original[2,side]
            or not sample['support'][rows,other].all() or sample['support'][i,side]
            or sample['foot_gap'][i,other]>.004 or sample['foot_gap'][rows,other].max()>.012):
        return False
    gaps=sample['foot_gap'][rows,side]
    track=sample['legs'][rows,side,2]
    if (gaps[1]>.006 or gaps[[0,2]].min()<=gaps[1]+.004 or gaps[[0,2]].max()<.015
            or _norm(track[1]-(track[0]+track[2])*.5)<.06):
        return False
    separation=source[i-2:i+3,15+side,:2]-source[i-2:i+3,15+other,:2]
    advance=np.diff(separation[:,0])
    return bool((np.all(advance>0.) or np.all(advance<0.))
                and abs(advance.sum())>.008*height
                and separation[2,1]<min(separation[0,1],separation[-1,1])-.0007*height)

def _options(sample,i,side,cam,verts,target,obs,old,height):
    """A bounded family of rigid chains, measured against the full shin shell."""
    hip,knee,ankle=chain=sample['legs'][i,side]
    links=np.diff(chain,axis=0)
    size=_norm(links)
    swing=_swing(sample,sample['source'][0],i,side,height)
    transition=swing or any(2<=j<len(sample['frames'])-2 and _swing(sample,sample['source'][0],j,side,height) for j in (i-2,i-1,i+1,i+2))
    depth=chain[1:]@cam[2,:3]+cam[2,3]
    if np.any(depth<=.10) or not np.isfinite(old).all() or np.min(size)<.20:
        return []
    jac=(cam[None,:2,:3]-old[:,:,None]*cam[None,None,2,:3])/depth[:,None,None]
    across=_unit(np.mean(jac[:,0],axis=0)*[1.,1.,0.])
    away=np.cross([0.,0.,1.],across)
    scale=np.sum(jac[:,0]*across,axis=-1)
    if np.min(scale)<1.e-6:
        return []
    step=.069 if transition else .044
    dx=np.clip((target-old)[:,0]/scale,-step,step)
    # Independently admit a fixed knee or ankle under the horizontal motion.
    u=np.array([0.,.125,.25,.375,.5,.625,.75,.875,1.,1.25,1.5])
    v=np.arange(-8,9)*.005 if not swing else np.arange(-6,17)*.004
    witness=np.clip((obs-old)[:,0]/scale,-step,step)
    axes=[np.unique(np.round(np.clip(np.r_[u*estimate,evidence*np.array([.25,.5,.75,1.])],-step,step),4))
          for estimate,evidence in zip(dx,witness)]
    if swing:
        axes[0]=np.linspace(-.005,.045,13)
        axes[0]*=np.sign(witness[0])
        axes[1]=np.linspace(0.,.052,14)*np.sign(witness[1])
    a,b,h,k=np.meshgrid(*axes,v,v,indexing='ij')
    delta=np.column_stack((a.ravel(),b.ravel()))
    change=delta[...,None]*across+np.column_stack((h.ravel(),k.ravel()))[...,None]*away
    joint=hip+size[0]*_unit(links[0]+change[:,0])
    foot=joint+size[1]*_unit(ankle+change[:,1]-joint)
    points=np.stack((joint,foot),axis=1)
    shift=_norm(points-chain[1:])
    project=points@cam[:,:3].T+cam[:,3]
    px=project[...,:2]/project[...,2:3]
    error=_norm(px-obs)
    valid=(shift.max(1)<(.070 if transition else .045))&((error-_norm(old-obs)).max(1)<.004*height)
    # Protect actual rapid bend and the measured flexion side.
    new=np.stack((joint-hip,foot-joint),axis=1)
    cosine=np.sum(new[:,0]*new[:,1],axis=1)/np.prod(size)
    bend=np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
    original=sample['angles'][i,side]
    lim=14.8 if sample['gait'][i] and sample['original_gait'][i] else 9.8
    if sample['support'][i,side] or sample['original_support'][i,side]:
        valid &= bend<=max(lim,original+.00001)
    old_plane=np.cross(links[0],links[1])
    new_plane=np.cross(new[:,0],new[:,1])
    if original>5.:
        valid &= (bend<5.)|((new_plane@_unit(old_plane))>.45*_norm(new_plane))
    valid &= abs(bend-original)<12.
    rotate=_align(links,new)
    floor=sample['soles'][i,side,2]-sample['foot_gap'][i,side]
    gap=sample['foot_gap'][i,side]
    shell=(verts-knee)@rotate[:,1,2,:].T
    bottom=shell.min(0)+joint[:,2]-floor
    valid &= (bottom>=min(.00005,gap-.000001))&(bottom<=gap+.0004)&(abs(bottom-gap)<.0028)
    valid &= (error**2).sum(1)<=(np.sum((old-obs)**2)+.4)
    indices=np.flatnonzero(valid)
    cost=(_norm(px-target)**2).sum(1)+.07*np.sum(error**2,axis=1)+1.6e3*(shift**2).sum(1)
    R=sample['leg_rotations'][:,3*side:3*side+2]
    energy=_energy(R,rotate[indices],i)
    if transition:
        cost+=1.4*np.sum(error**2,axis=1)
    if swing:
        cost+=3.*error[:,1]**2
    residual=_norm(px[indices]-sample['path'])
    cost[indices]+=.75*(residual**2).sum(1)
    if sample.get('isolated'):
        cost[indices]+=.3*energy.sum(1)
        # Keep enough angular improvement that the isolated correction
        # can also pass the full clip's high-frequency guard.
        from .previs_assembly_motion import jitter
        prior=jitter(R,sample['joints'][:,0],sample['frames'])[0]
        gain=np.sum(prior-np.sqrt(np.maximum(0.,prior**2+energy/(len(R)-1))),axis=-1)
        indices=indices[(energy<=.0001).all(1)&(gain>.01)]
    elif transition:
        indices=indices[(energy.sum(1)<=.0001)]
    else:
        indices=indices[(energy<=.0001).all(1)]
    ranked=indices[np.argsort(cost[indices],kind='stable')]
    frozen=ranked[shift[ranked,0]<1.e-6]
    varied=[]
    for offset in axes[0]:
        group=ranked[np.isclose(a.ravel()[ranked],offset)]
        varied.extend(group[:4])
        if len(group)>4:
            varied.extend([group[h.ravel()[group].argmin()],group[h.ravel()[group].argmax()]])
    varied.extend([j for j in ranked[::7][:24]])
    chosen=sorted(set(ranked[:18])|set(frozen[:8])|set(varied),key=lambda j:cost[j])
    return [(points[j],px[j],rotate[j])for j in chosen if shift[j].max()>.0001]


def _choose(screen,pts,choices):
    """Fit one continuous residual path across both legs and the two joins."""
    if not choices:
        return {}
    selected={}
    for run in np.split(np.array(sorted(choices)),np.flatnonzero(np.diff(sorted(choices))>2)+1):
        rows=list(range(int(run[0])-2,int(run[-1])+3))
        options=[choices.get(i,[(None,None)]) for i in rows]
        paths=[]
        costs=[]
        for i,poses in zip(rows,options):
            sample=np.repeat(screen[i,None,13:],len(poses),axis=0)
            for j,pair in enumerate(poses):
                for side,item in enumerate(pair):
                    if item is not None:
                        sample[j,side::2]=item[1]
            residual=sample-pts[i,13:]
            displacement=sample-screen[i,13:]
            paths.append(residual.reshape(len(poses),8))
            costs.append(np.sum(.70*residual**2+.05*displacement**2,axis=(1,2)))
        links=[]
        cost=np.zeros((1,1))
        for k in range(2,len(rows)):
            a,b,c=paths[k-2:k+1]
            surface=cost+costs[k-1][None,:]
            # The finite difference of reprojection residuals leaves
            # nonuniform movement observed in the source intact.
            centre=2.*b[None,:,:]-a[:,None,:]
            turn=(np.sum(centre**2,axis=2)[:,:,None]+np.sum(c**2,axis=1)[None,None,:]
                  -2.*(centre@c.T))
            energy=surface[:,:,None]+turn
            links.append(energy.argmin(axis=0))
            cost=energy.min(axis=0)
        j=k=0
        for i,back in enumerate(reversed(links)):
            row=len(rows)-3-i
            j,k=back[j,k],j
            if rows[row] in choices:
                selected[rows[row]]=options[row][j]
    return selected

def plan(sample,shot,data,source,screen,proj,shin,rapid,filter_pair):
    frames=sample['frames']
    size=data['width'],data['height']
    pts,exc,limit=_score(source,screen,frames,size,data['fps'])
    flagged=np.max(exc,axis=1)>limit
    active=np.flatnonzero(np.convolve(flagged,np.ones(5),mode='same')>0)
    visible=np.isfinite(pts[:,13:17]).all((1,2)) & np.isfinite(screen[:,13:17]).all((1,2))
    valid=(visible & sample['present'] & sample['ground_editable'] & sample['seen'].all(1)
           & ~sample['constructed'] & ~sample['posture_exempt'] & ~rapid.any(1))
    lo,hi=sample['transition']
    active=active[(active>=lo-.45*data['fps'])&(active<=hi)]
    expected=sample['legs'].copy()
    options_by_frame={}
    changes={}
    for i in active:
        if i<2 or i+2>=len(frames) or not valid[i-2:i+3].all():
            continue
        candidates=[]
        for side in (0,1):
            keys=[13+side,15+side]
            residual=screen[i-2:i+3,keys]-pts[i-2:i+3,keys]
            target=pts[i,keys]+np.mean(residual[[0,1,3,4]],axis=0)
            options=[]
            if np.max(exc[i-2:i+3,keys])>limit:
                isolated=np.count_nonzero(np.max(exc[i-2:i+3,keys],axis=1)>limit)==1
                options=_options(dict(sample,isolated=isolated,path=pts[i,keys]+.5*(residual[1]+residual[3])),i,side,proj[i],shin[i,side],target,pts[i,keys],screen[i,keys],size[1])
            candidates.append(options)
        options_by_frame[i]=filter_pair(i,candidates)
    selected=_choose(screen,pts,options_by_frame)
    for i,pose in selected.items():
        for side,option in enumerate(pose):
            if option is None:
                continue
            new,_,turn=option
            if _norm(new-expected[i,side,1:]).max()<.0002:
                continue
            expected[i,side,1:]=new
            changes[i,side]=turn
    return expected,changes

def _surface_filter(context,mesh,sample):
    from . import previs_contact_shells as shells, previs_finish_collision as collision
    from .agent_restore_animation import _ContactExposure
    cache={}
    def contacts(left,right):
        result={}
        for a,b in collision._shell_candidates(left,right):
            depth=shells.deepest(a,b)
            if depth>1.e-6:
                result[a['part'],b['part']]=depth
        return result

    def safe(left,right,baseline):
        return all(k in baseline and v<=baseline[k]+1.e-7
                   for k,v in contacts(left,right).items())

    def posed(piece,origin,rotation,new):
        vertices=(piece['vertices']-origin)@rotation.T+new
        return dict(part=piece['part'],vertices=vertices,topology=piece['topology'],
                    bounds=np.stack((vertices.min(0),vertices.max(0))),
                    edges=piece['edges'],closed=piece['closed'])

    def select(i,candidates):
        context.scene.frame_set(int(sample['frames'][i]))
        exp=_ContactExposure(context)
        surface=exp.evaluated_surface(mesh)
        if surface is None:
            return [(None,None)]
        parts=collision._closed_parts(mesh,surface,exp.graph,cache)
        by_name={p['part']:p for p in parts}
        legs=[[by_name.get(side+'_'+name)for name in ('thigh','shin')]for side in ('left','right')]
        if any(not p or not p['closed'] for leg in legs for p in leg):
            return [(None,None)]
        others=[p for p in parts if collision._arm_side(p['part']) or p['part'] in ('head','upper_chest')]
        limits=contacts(legs[0],legs[1])
        def usable(side):
            chain=sample['legs'][i,side]
            reference=contacts(legs[side],others)
            options=[]
            for item in candidates[side]:
                points,px,turns=item
                moved=[posed(part,origin,rot,new) for part,origin,rot,new in
                       zip(legs[side],chain,turns,(chain[0],points[0]))]
                if safe(moved,others,reference) and all(np.max(np.abs(existing[0][1]-px))>.3 for existing in options):
                    options.append((item,moved))
                    if len(options)>=8:
                        break
            return options+[(None,legs[side])]
        left,right=usable(0),usable(1)
        result=[]
        for a,b in sorted(np.ndindex(len(left),len(right)),key=sum):
            if safe(left[a][1],right[b][1],limits):
                result.append((left[a][0],right[b][0]))
        return result or [(None,None)]
    return select
