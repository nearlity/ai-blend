"""Propose a held arm on an intact reference forearm box, in world coordinates.

Projection and 2D evidence are rescaled by height to a common image space.
The grid and optimizer sizes are numerical parameters, not input frame counts.
"""
import numpy as np
from .previs_exchange_clearance import _clearance
from .previs_exchange_shoulder import _norm, _basis, _unit, _pixels, _shells

def _collar(yaw, lift, cam):
    y,x=np.deg2rad(yaw),np.deg2rad(lift)
    s,c,v,w=np.sin(y),np.cos(y),np.sin(x),np.cos(x)
    z=0.*s
    local=np.stack((c*w,-c*v,-s,v,w,z,s*w,-s*v,c),axis=-1)
    return cam@local.reshape(-1,3,3)@cam.T


def _dir(x,y):
    a,b=np.deg2rad(x),np.deg2rad(y)
    return np.stack((np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)),axis=-1)


def _rotate(camera, joints, states):
    # Shoulder translates by rotation of its own clavicle. The original bend axes determine twist.
    world=camera[:3,:3]
    collar=_collar(states[:,0],states[:,1],world)
    shoulder=joints[0]+(collar@(joints[1]-joints[0])[None,:,None])[:,:,0]
    u,v=np.diff(joints[1:],axis=0)
    du=_dir(states[:,2],states[:,3])@world.T
    dv=_dir(states[:,4],states[:,5])@world.T
    elbow=shoulder+_norm(u)*du
    wrist=elbow+_norm(v)*dv
    turns=np.stack([_basis(du,dv)@_basis(u,v).T,_basis(dv,du)@_basis(v,u).T],axis=1)
    return np.stack((shoulder,elbow,wrist),axis=1),np.concatenate((collar[:,None],turns),axis=1)


def _old(camera,joints):
    u,v=_unit(np.diff(joints[1:],axis=0)@camera[:3,:3])
    return np.array([0.,0.,*np.rad2deg([np.arctan2(u[0],u[2]),np.arcsin(u[1]),
                                          np.arctan2(v[0],v[2]),np.arcsin(v[1])])])


def _evaluate(shell, i, joints, points, turns):
    c,a,b,y,r,h,trunk,head=shell
    centers=points[:,:2]+np.einsum('njab,jb->nja',turns[:,1:],c[i]-joints[1:3])
    axes=a[i]@turns[:,1:].transpose(0,1,3,2)
    gap=_clearance(centers,axes,b,y[i],r[i],h)
    reach=_norm(c[i,0]-joints[1])
    cutoff=min(.115,.40*_norm(joints[1]-joints[2]))
    fraction=np.clip((cutoff-(reach-b[0,0]))/(2*b[0,0]),0.,.42)
    clipped=centers[:,:1]+fraction*b[0,0]*_unit(centers[:,:1]-points[:,:1])
    partial=b[:1].copy(); partial[0,0]*=1.-fraction
    gap[:,0,trunk]=_clearance(clipped,axes[:,:1],partial,y[i,trunk:trunk+1],
                               r[i,trunk:trunk+1],h[trunk:trunk+1])[:,0,0]
    for k in (head,trunk+1):
        local=np.einsum('ijab,ijb->ija',axes,y[i,k]-centers)
        gap[:,:,k]=_norm(np.maximum(abs(local)-b,0.))-h[k,0]
    return centers[:,1],axes[:,1],gap


def rotation(a,theta):
    a=_unit(a)
    z=np.zeros(len(a))
    x,y,b=a.T
    K=np.stack((z,-b,y,b,z,-x,-y,x,z),axis=1).reshape(-1,3,3)
    t=np.deg2rad(theta[:,None,None])
    return np.eye(3)+np.sin(t)*K+(1.-np.cos(t))*(K@K)


def cross_gap(P,A,S,x,B,h):
    # normalised separation along all nine cross-products of the box axes
    # A @ B.T columns are B vectors in A coordinates
    R=A@B.T
    T=np.einsum('nij,nj->ni',A,P-x)
    a,b=np.array([1,2,0]),np.array([2,0,1])
    numerator=abs(T[:,b,None]*R[:,a,:]-T[:,a,None]*R[:,b,:])
    numerator-=S[a,None]*abs(R[:,b,:])+S[b,None]*abs(R[:,a,:])
    numerator-=h[a]*abs(R[:,:,b])+h[b]*abs(R[:,:,a])
    denom=np.sqrt(np.maximum(1.e-12,1.-R*R))
    return np.max(np.where(denom>.002,numerator/denom,-1.),axis=(1,2))


def solve_boxes(knobs,cam,joints,shell,i):
    points,R=_rotate(cam,joints,knobs)
    R[:,2]=rotation(points[:,2]-points[:,1],knobs[:,6])@R[:,2]
    c,a,b,y,r,h,trunk,head=shell
    centers,axes,gap=_evaluate(shell,i,joints,points,R)
    upp=points[:,0]+(R[:,1]@(c[i,0]-joints[1]))
    upa=a[i,0]@R[:,1].transpose(0,2,1)
    for j,pos,q in ((0,upp,upa),(1,centers,axes)):
        for k in (0,6,7,8,9):
            gap[:,j,k]=np.maximum(gap[:,j,k],cross_gap(pos,q,b[j],y[i,k],r[i,k],h[k]))
    # If a detached shoulder is needed, this is not a valid hold.
    attach=_clearance(upp[:,None,:],upa[:,None],b[:1],y[i,trunk:trunk+1],r[i,trunk:trunk+1],h[trunk:trunk+1])[:,0,0]
    attach=np.maximum(attach,cross_gap(upp,upa,b[0],y[i,trunk],r[i,trunk],h[trunk]))
    return points,R,centers,axes,gap,attach


def contacts(pos,axes,shell,cam,P,i):
    c,a,b,y,r,h,trunk,head=shell
    grid=np.array([[u,v,w] for u in (1.,.80,.55) for v,w in ((-1.,-1.),(1.,-1.),(-1.,1.),(1.,1.),(0.,0.),(-1.,0.),(1.,0.),(0.,1.),(0.,-1.))])
    pts=(grid*b[1])@axes+pos[:,None]
    coords=(pts-y[i,0])@r[i,0].T
    eye=(cam[:3,3]-y[i,0])@r[i,0].T
    origin=eye[1]
    ray=coords-eye
    factor=(h[0,1]-origin)/ray[:,:,1]
    foot=eye[[0,2]]+factor[:,:,None]*ray[:,:,[0,2]]
    room=h[0,[0,2]]-np.abs(foot)
    ahead=coords[:,:,1]-h[0,1]
    margin=np.minimum(np.min(room,axis=2),ahead)
    # choose a true terminal point reaching the visible part of the partner back
    inside=h[0,[0,2]]-np.abs(coords[:,:,[0,2]])
    residual=_norm(np.minimum(0.,inside))+abs(ahead)
    signed=np.min(residual,axis=1)
    coverage=np.clip((margin+.001)/.012,0,1).sum(1)
    score=np.minimum(inside.min(2),ahead)
    return signed,coverage,margin,pts,inside,ahead


# order fixed: corners along the long axis first
CUBE=np.stack(np.meshgrid([-1,1],[-1,1],[-1,1],indexing='ij'),axis=-1).reshape(-1,3)
EDGES=np.argwhere(np.sum(abs(CUBE[:,None]-CUBE),axis=-1)==2)
EDGES=EDGES[EDGES[:,0]<EDGES[:,1]]


def edge_gap(center,axes,half,target,basis,length,terminal=.119,inset=.0):
    """Distance to face measured along the partner's back normal, from distal faces only."""
    h=length[[0,2]]-inset
    ext=half.copy();ext[0]=.5*terminal
    offset=center+axes[:,0]*(half[0]-ext[0])-target
    local_axes=axes@basis.T
    local_center=offset@basis.T
    points=(ext*CUBE)@local_axes+local_center[:,None]
    one=points[:,EDGES[:,0]]
    delta=points[:,EDGES[:,1]]-one
    uv=one[:,:,[0,2]]
    ds=delta[:,:,[0,2]]
    reciprocal=1./np.where(abs(ds)>1.e-10,ds,1.e-10)
    a=(-h-uv)*reciprocal
    b=(h-uv)*reciprocal
    lower=np.maximum(0.,np.minimum(a,b).max(2))
    upper=np.minimum(1.,np.maximum(a,b).min(2))
    values=one[:,:,1]+np.minimum(lower*delta[:,:,1],upper*delta[:,:,1])-length[1]
    dist=np.min(np.where(lower<upper,values,1.),axis=1)
    # The partner's four vertical rays can enter the middle of a face.
    poles=np.array([[u,0.,v]for u in (-h[0],h[0])for v in (-h[1],h[1])])
    start=(poles[None]-local_center[:,None])@local_axes.transpose(0,2,1)
    dy=local_axes[:,None,:,1]
    inverse=1./np.where(abs(dy)>1.e-10,dy,1.e-10)
    a=(-ext-start)*inverse; b=(ext-start)*inverse
    enter=np.minimum(a,b).max(2);exit=np.maximum(a,b).min(2)
    distance=np.minimum(dist,np.min(np.where(enter<exit,enter-length[1],1.),1))
    return distance


def selected(opt,i,args):
    cam,p,joints,shell,track,hand=args
    pts,T,centers,axes,gap,attach=solve_boxes(opt,cam,joints,shell,i)
    distance,count,margin,samples,xy,front=contacts(centers,axes,shell,cam,p,i)
    c,a,b,y,r,h,trunk,head=shell
    touch=edge_gap(centers,axes,b[1],y[i,0],r[i,0],h[0])
    inner=edge_gap(centers,axes,b[1],y[i,0],r[i,0],h[0],inset=.004)
    arm=_pixels(p,pts[:,1:])
    tip=_pixels(p,samples[:,4])
    outer=_pixels(p,samples[:,13])
    wanted=track[5:9].reshape(2,2)
    elbow,wrist=_norm(arm-wanted).T
    end=_norm(tip-hand[:2])
    cued=_norm(outer-hand[2:4])
    lift=arm[:,0,1]-tip[:,1]
    span=arm[:,0,0]-tip[:,0]
    u,v=_unit(np.diff(pts,axis=1)).transpose(1,0,2)
    bend=np.rad2deg(np.arccos((u*v).sum(1).clip(-1,1)))
    deficit=np.maximum(0.,.0017-gap.min((1,2)))
    connection=np.maximum(0.,attach-.0015)
    fit=np.square(elbow/6.)+np.square(wrist/8.)+np.square(end/6.)
    fit+=np.square(np.maximum(0.,.70*(wanted[0,0]-hand[0])-span)/6.)+np.square(np.maximum(0.,2.-lift)/4.)
    fit+=np.sum((opt[:,[0,1,6]]/[34.,17.,50.])**2,1)
    fit+=np.square(np.maximum(0.,25.-bend)/4.)+np.square(np.maximum(0.,bend-115.)/6.)
    near=np.minimum(np.square((touch-.003)/.003),50.+abs(touch)*200.)
    near+=np.minimum(np.square(np.maximum(0.,inner-.006)/.006),25.+abs(inner)*40.)
    near+=np.maximum(0.,6.-count)**2*.6
    near+=np.maximum(0.,.018-margin.max(1))**2/.008**2
    safe=(deficit/.0007)**2+(connection/.0015)**2
    good=(gap.min((1,2))>.00095)&(attach<.005)&(bend>18.)&(bend<125.)
    stat=np.stack([elbow,wrist,end,touch*1000.,count,margin.max(1)*1000.,gap.min((1,2))*1000.,attach*1000.,lift,span,bend,inner*1000.,distance*1000.],1)
    return fit+near+safe,good,stat,T,pts,np.concatenate((arm.reshape(len(pts),-1),tip),axis=1),fit,near,safe

def sequence(i,q,xy,z,states,pixels,rotation):
    c=0.
    for j in (i-1,i+1):
        if j>=len(states):continue
        diff=_norm(q[:,:2]-states[j,:2])
        c=c+np.maximum(0.,diff-5.4)**2*4.
        dist=_norm(xy-pixels[j])
        vel=_norm(z-rotation[j])
        c+=np.sum((dist/[5.,6.,6.])**2+np.maximum(0.,dist-[5.2,7.5,8.2])**2*2.5,axis=1)
        c+=(vel/.14)**2+np.maximum(0.,vel-.156)**2/.012**2
        k=2*j-i
        if k>=len(states):continue
        dd=_norm(xy-2.*pixels[j]+pixels[k])
        dz=_norm(z-2.*rotation[j]+rotation[k])
        c+=np.sum((dd/[2.2,2.5,3.])**2,axis=1)+(dz/.054)**2
    if i+1<len(states):
        dd=_norm(2.*xy-pixels[i-1]-pixels[i+1])
        dz=_norm(2.*z-rotation[i-1]-rotation[i+1])
        c+=np.sum((dd/[2.2,2.5,3.])**2,axis=1)+(dz/.054)**2
    return c




def solve_arm(mesh,pose,template,cams,projs,tails,width,first_i,start,repeats,fps,cancel):
    n=len(mesh)
    passes=35
    s=_shells(mesh,template,0)
    contact_height=min(10.,float(np.median(tails[first_i:,6]-width[first_i:,1])))
    old=np.array([np.r_[_old(cams[i],pose[i]),0.]for i in range(n)])
    box=np.array([[-4.,-12.,-26.,-47.,-88.,-26.,-55.],[43.,20.,90.,38.,8.,31.,17.]])
    ticks=np.arange(first_i,n)
    target_pose=old.copy()
    params=lambda i:(cams[i],projs[i],pose[i],s,tails[i],width[i])
    for i in ticks:
        rot=s[4][i,0,1]@cams[i,:3,:3]
        target_pose[i]=[36.,9.,35.-46.*rot[0],2.-6.*rot[0],-40.,5.,-24.]
    def score(options,i):
        cost,good,detail,T,points,proj,fit,near,safe=selected(options,i,params(i))
        elbow,wrist,end,distance,count,margin,gap,attach,lift,span,bend,inset,shortest=detail.T
        alpha=np.clip((i-first_i+1)/round(.53*fps),0.,1.)
        loss=fit*1.25
        loss+=np.maximum(0.,.68-gap)**2/.14**2+np.maximum(0.,attach-1.8)**2/.9**2
        good=(gap>.45)&(attach<4.)&(bend>22.)&(bend<120.)
        pinch=np.minimum(40.+abs(distance)*.20,((distance-1.5)/1.15)**2)
        pinch+=np.minimum(280.,(np.maximum(0.,distance-4.)/1.45)**2)
        pinch+=np.minimum(24.,np.maximum(0.,inset-7.)**2/36.)
        pinch+=np.maximum(0.,4.5-count)**2*.45
        loss+=pinch*alpha**8+np.minimum(40.,(np.maximum(0.,end-6.)/4.)**2)
        loss+=alpha**3*np.minimum(45.,np.square((lift-contact_height)/2.15))+np.square(np.maximum(0.,tails[i,6]-13.-proj[:,1])/4.)
        loss+=np.minimum(35.,(np.maximum(0.,shortest-15.-430.*(1.-alpha)**1.4)/9.)**2)
        loss+=np.maximum(0.,.5*alpha-count)*4.
        # world orientation across exposures
        a=s[1][i]@T[:,1:].transpose(0,1,3,2)
        rotation=np.concatenate((np.deg2rad(options[:,:2]),(a*.60).reshape(len(a),-1)),1)
        return loss,good,detail,T,points,proj.reshape(-1,3,2),rotation

    rng=np.random.default_rng(23)
    dates=np.r_[first_i-2,first_i-1,ticks[~np.isin(ticks+start,repeats)]]
    q=old[dates].copy()
    for j,i in enumerate(dates[2:]):
        t=min(1.,max(0.,(j+1-round(.1*fps))/round(.37*fps)))
        q[j+2]=old[i]*(1.-t)+target_pose[i]*t
    scores=[score(q[k:k+1],i) for k,i in enumerate(dates)]
    xy=np.stack([v[-2][0]for v in scores])
    z=np.stack([v[-1][0]for v in scores])
    rows=np.arange(2,len(dates))
    for sweep in range(passes):
        cancel()
        rate=1.-.984*sweep/passes
        for k in (rows if sweep%2==0 else rows[::-1]):
            i=dates[k]
            prev=q[k-1]
            follow=q[k+1]if k+1<len(q)else prev
            cur=q[k]
            basis=np.vstack((np.eye(7),-np.eye(7),rng.uniform(-1.,1.,(48,7))))
            size=np.array([5.5,5.,6.,4.,5.,4.,7.])
            adj=(prev+follow)*.5
            options=np.vstack((cur,.5*(cur+adj),prev,follow,adj,cur+basis*size*rate,cur+basis*.12,
                     cur+basis*size*max(.03,rate*.20),adj+basis*size*rate*.38))
            clip=np.all((options>=box[0])&(options<=box[1]),axis=1)
            options=options[clip]
            if not len(options):return
            cost,good,stat,T,points,pix,rot=score(options,i)
            j=i+1
            while j<n and j+start in repeats:
                rep=score(options,j)
                # A repeated image shares the same driven parameters. Validate its moving carrier as well.
                cost=.5*(cost+rep[0])
                good&=rep[1]
                j+=1
            cost+=sequence(k,options,pix,rot,q,xy,z)
            origin=q[k-1]
            if k<round(.4*fps):
                step=_norm(options[:,2:6]-origin[2:6])
                cost+=np.maximum(0.,step-10.)**2*1.5
            # Measured exposure and its held neighbour share shape and angles.
            if k>2 and dates[k]-dates[k-1]>1:
                previous=score(q[k-1:k],i-1)[-2][0]
                cost+=np.sum(np.maximum(0.,_norm(pix-previous)-[4.4,6.1,7.1])**2*2.,1)
            # Avoid paying a repeated exposure out of the swing duration.
            if k>=3 and dates[k-1]-dates[k-2]>1:
                dxy=_norm(pix-xy[k-1])
                cost+=np.sum(np.maximum(0.,dxy-[5.3,6.6,8.])**2*2.,axis=1)
            for sign in (-1,1):
                if not 0<=k+2*sign<len(q):continue
                acc=_norm(pix-2.*xy[k+sign]+xy[k+2*sign])
                cost+=np.sum(np.maximum(0.,acc-[4.5,5.6,7.])**2*6.,axis=1)
            if k+1<len(q):
                acc=_norm(2.*pix-xy[k-1]-xy[k+1])
                cost+=np.sum(np.maximum(0.,acc-[4.5,5.6,7.])**2*6.,axis=1)
            if good.any():cost=np.where(good,cost,1.e20)
            best=cost.argmin()
            q[k],xy[k],z[k]=options[best],pix[best],rot[best]
    controls=q[np.searchsorted(dates,ticks,side='right')-1]
    results=[score(state[None],i)for state,i in zip(controls,ticks)]
    valid=np.array([v[1][0] for v in results])
    stats=np.stack([v[2][0] for v in results])
    turns=np.stack([v[3][0] for v in results])
    if not valid.all() or not np.isfinite(stats).all():
        return
    return turns,controls,stats,np.stack([v[-2][0]for v in results])
