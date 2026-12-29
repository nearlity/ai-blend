"""Lower-frame evidence for repeated jumps with partly cropped soles."""
import numpy as np


def _sole(gray,pair,*,airborne=False):
    if pair[1][0]-pair[0][0] < .78*(pair[0][2]+pair[1][2]):
        return
    h,w = gray.shape
    b = gray[round(.44*h):]
    edges = np.hstack((b[:,:w//8],b[:,-w//8:]))
    cut = np.percentile(edges,12)
    if cut<84.:
        return
    dark = gray<min(54.,.5*cut)
    found = []
    for x,y,size in pair:
        if not .15<x<.85 or not .075<size<.23:
            return
        half = (.96 if airborne else .77)*size*w
        left = round(w*x-half)
        right = round(w*x+half)
        if left<0 or right>w:
            return
        patch = dark[:,left:right]
        rows = np.flatnonzero(patch.sum(1)>.23*size*w)
        if not len(rows) or rows[-1]<.44*h:
            return
        end = rows[-1]+1
        # Reject isolated shadows, neighbouring legs and broad occluders.
        part = patch[end-round(.28*size*w):end]
        yy,xx = np.nonzero(part)
        if (part.size==0 or part.mean()<.14 or len(xx)<10
                or abs(xx.mean()-half)>(.67 if airborne else .52)*half or np.ptp(xx)>1.9*half):
            return
        found.append(end/h)
    return found


def _delayed(gray,ticks,pair,a,b):
    # Both dark feet still occupy the same contrasted patches. A changing cuff
    # alone often starts a clipped flight one optical-flow interval too early.
    i = int(np.searchsorted(ticks,a))
    if i+3>=len(ticks) or ticks[i]!=a or b-a<7*(ticks[i+1]-a):
        return a
    h,w = gray[i].shape
    for x,_,width in pair:
        lo,hi = round((x-.74*width)*w),round((x+.74*width)*w)
        if lo<0 or hi>w or lo>=hi:
            return a
        blocks = np.array([v[round(.7*h):,lo:hi] for v in gray[i:i+4]],float)
        motion = np.mean(np.abs(np.diff(blocks,axis=0))>28.,axis=(1,2))
        if (not .48<np.mean(blocks[0]<55.)<.90 or motion[0]>.10
                or motion[1]<.14 or motion[2]<.23 or motion[2]<2.5*motion[0]):
            return a
    return int(ticks[i+1])


def observe(gray,ticks,plan):
    samples = np.asarray(plan['contacts'],float)
    flights = plan['flights']
    if (len(samples)<4 or len(samples)>32 or plan.get('verified',0)<2
            or np.sum(np.min(samples[:,:,1],1)>.90)<2):
        return
    contact = []
    anchors = 0
    for j,(a,b) in enumerate(zip([0]+[q[1] for q in flights],[q[0] for q in flights]+[ticks[-1]])):
        pair = samples[j]
        y = [_sole(gray[i],pair) for i in np.flatnonzero((ticks>=a)&(ticks<=b))]
        y = [v for v in y if v is not None]
        clipped = False
        if len(y)>=2:
            base = np.median(y,axis=0)
            if np.max(pair[:,1])<.96 and np.max(np.abs(base-pair[:,1]))<.038:
                anchors += 1
            clipped = np.min(base)>.98 and np.min(pair[:,1])>.90
        contact.append(bool(clipped))
    if anchors<2 or sum(contact)<2 or contact[0]:
        return
    evidence = []
    starts = [a for a,b in flights]
    for j,(a,b) in enumerate(flights):
        if not (contact[j] or contact[j+1]):
            continue
        if contact[j] and contact[j+1]:
            starts[j] = a = _delayed(gray,ticks,samples[j],a,b)
        phase = (ticks-a)/(b-a)
        for i in np.flatnonzero((phase>=.25)&(phase<=.75)):
            t = phase[i]
            pair = (1.-t)*samples[j]+t*samples[j+1]
            both = _sole(gray[i],pair)
            if both is not None:
                evidence.append([j,int(ticks[i]),*np.round(both,5).tolist()])
    if len(evidence)>=4:
        return dict(clipped=contact,samples=evidence,starts=starts)


def fit(plan,feet,rays,rate,toe_extent):
    """Fit one shared translation per planted pair from measured near-apex toes.

    Keep gravity and all landings. A cut silhouette
    supplies a one-sided inequality, not a fictitious contact on the border.
    """
    seen = plan.get('jump_edge')
    if not seen or not 15<=rate<=90 or not .03<toe_extent<.13:
        return feet
    steps = plan['flights']
    starts = seen.get('starts',())
    if len(starts)!=len(steps) or any(not 0<=t-a<=.075*rate for t,(a,b) in zip(starts,steps)):
        return feet
    steps = [(t,b) for t,(_,b) in zip(starts,steps)]
    clipped = np.asarray(seen.get('clipped',()),bool)
    obs = np.asarray(seen.get('samples',()),float)
    if (clipped.shape!=(len(feet),) or not len(feet) or clipped[0] or clipped.sum()<2
            or not np.isfinite(feet).all() or len(steps)+1!=len(feet) or obs.ndim!=2
            or obs.shape[1]!=4 or not np.isfinite(obs).all() or len(obs)<4):
        return feet
    grid = np.linspace(0.,min(.14,1.7*toe_extent),33)
    restrict = np.where(clipped[:,None]|(grid==0.),0.,np.inf)
    prior = .055*grid**2
    loss = prior+restrict[0]
    back = []
    costs = []
    active = 0
    for j,(a,b) in enumerate(steps):
        rows = obs[obs[:,0]==j]
        local = np.zeros((len(grid),len(grid)))
        if clipped[j] or clipped[j+1]:
            if len(rows)<2 or b<=a:
                return feet
            t = (rows[:,1]-a)/(b-a)
            if np.min(np.abs(t-.5))>.14 or np.max(np.abs(t-.5))>.31:
                return feet
            both = rows[:,2:4][:,::-1]
            if np.max(both)>1. or np.min(both)<.45:
                return feet
            v = rays(np.stack((np.full_like(both,.5),both),axis=-1))
            if np.max(v[:,:,1])>-.10:
                return feet
            p = (t*t*(3.-2.*t))[:,None]
            height = feet[j,:,1]+(.5*9.81*((b-a)/rate)**2*t*(1.-t))[:,None]
            z = feet[j,:,2]*(1.-p)+feet[j+1,:,2]*p+toe_extent
            desired = height*v[:,:,2]/v[:,:,1]-z
            if np.max(np.abs(desired[:,0]-desired[:,1]))>.135:
                return feet
            trial = grid[:,None]*(1.-p[:,:,None])+grid*p[:,:,None]
            error = desired[:,:,None,None]-trial[:,None]
            error = np.where(both[:,:,None,None]>=.98,np.maximum(0.,error),error)
            local = np.mean(error**2,axis=(0,1))
            # No single measured shoe may absorb an arbitrarily large
            # error in order to fit its partner or an adjacent jump.
            local[np.max(np.abs(error)-np.abs(error[:,:,:1,:1]),axis=(0,1))>.018] = np.inf
            if np.sqrt(local[0,0])>.065:
                active += 1
            local[local>(np.sqrt(local[0,0])+.012)**2] = np.inf
        costs.append(local)
        score = loss[:,None]+local+.04*(grid[:,None]-grid)**2
        back.append(score.argmin(0))
        loss = score.min(0)+prior+restrict[j+1]
    if not active or not np.isfinite(np.min(loss)):
        return feet
    indices = [loss.argmin()]
    for row in reversed(back):
        indices.insert(0,row[indices[0]])
    before = sum(c[0,0] for c in costs)
    after = sum(c[x,y] for c,x,y in zip(costs,indices,indices[1:]))
    if after>.52*before:
        return feet
    delta = grid[indices]
    new = feet.copy()
    new[:,:,2] += delta[:,None]
    center = rays(np.array([[.5,.5]]))[0]
    new[:,:,0] += center[2]*delta[:,None]*rays(np.asarray(plan['contacts'])[:,::-1])[:,:,0]
    if (not np.isfinite(new).all() or np.min(new[:,0,0]-new[:,1,0])<.155 or np.max(new[:,:,2])>-.28
            or np.max(np.linalg.norm(np.diff(new,axis=0),axis=2))>.27):
        return feet
    return new


def observe_lift(gray,ticks,plan):
    """Independent airborne silhouettes, bracketed by two unclipped contacts."""
    if plan.get('kind')!='paired_jump' or plan.get('verified',0)<2:
        return
    pairs = np.asarray(plan['contacts'],float)
    flights = plan['flights']
    if pairs.shape!=(len(flights)+1,2,3) or not 3<=len(flights)<=32 or not np.isfinite(pairs).all():
        return
    rows = []
    for j,(a,b) in enumerate(flights):
        land = pairs[j:j+2]
        if (b<=a or land[:,:,1].min()<.50 or land[:,:,1].max()>.95
                or np.min(land[:,1,0]-land[:,0,0]-.96*land[:,:,2].sum(1))<0):
            continue
        phase = (ticks-a)/(b-a)
        local = []
        for i in np.flatnonzero((phase>.10)&(phase<.90)):
            pair = land[0]+phase[i]*(land[1]-land[0])
            both = _sole(gray[i],pair,airborne=True)
            if both is not None and max(both)<.98:
                local.append([j,int(ticks[i]),*np.round(both,5).tolist()])
        if len(local)<4:
            continue
        support = np.array(local)[:,2:]
        apex = np.argmin(support,axis=0)
        if (np.min(apex)>0 and np.max(apex)<len(local)-1
                and np.ptp(apex)<=1 and np.min(land[:,:,1].min(0)-support.min(0))>.07):
            rows.extend(local)
    return rows or None


def tuck(plan,ticks,rate,rays,goals,bend,toe_extent):
    """Add knee flexion only where both soles rise above the ballistic solution.

    The flight clock, floor, horizontal motion and planted frames are fixed.
    Use a single smooth excursion with zero slope at takeoff and landing.
    """
    rows = np.asarray(plan.get('airborne_soles',()),float)
    if (rows.ndim!=2 or rows.shape[1]!=4 or not np.isfinite(rows).all()
            or plan.get('verified',0)<2 or not 15<=rate<=90 or not .03<toe_extent<.13):
        return goals,bend
    extra = np.zeros(goals.shape[:2])
    for j,(a,b) in enumerate(plan['flights']):
        obs = rows[rows[:,0]==j]
        if (len(obs)<4 or a<0 or b>=len(ticks) or not .23*rate<=b-a<=.48*rate
                or np.max(np.asarray(plan['contacts'][j:j+2])[:,:,1])>.95
                or np.any(obs[:,1]%1.) or np.any(np.diff(obs[:,1])<=0.)):
            continue
        u = (obs[:,1]-a)/(b-a)
        if u.min()<=.10 or u.max()>=.90 or u.min()>.35 or u.max()<.65 or np.diff(u).max()>.3:
            continue
        y = obs[:,2:4][:,::-1]
        view = rays(np.stack((np.full_like(y,.5),y),axis=-1))
        if np.min(y)<.44 or np.max(y)>=.98 or np.max(view[:,:,2])>-.18:
            continue
        old = goals[obs[:,1].astype(int)]
        error = (old[:,:,2]+toe_extent)*view[:,:,1]/view[:,:,2]-old[:,:,1]
        if (not np.isfinite(error).all() or np.min(np.median(error,axis=0))<.035
                or abs(error).max()>.135 or abs(error[:,0]-error[:,1]).max()>.055):
            continue
        def shape(t):
            return 16.*(t*(1.-t))**2
        skew = np.linspace(-1.,1.,9)
        curves = shape(u)*(1.+skew[:,None]*(2.*u-1.))
        gain = (curves@error)/(np.sum(curves**2,axis=1,keepdims=True)+.42)
        limit = min(.085,.94*toe_extent,.95*9.81*((b-a)/rate)**2/8.)
        gain = np.clip(gain,0.,limit)
        residual = error-curves[:,:,None]*gain[:,None,:]
        pick = np.sum(residual**2,axis=(1,2)).argmin()
        if (np.ptp(gain[pick])>.030 or
                np.any(np.sum(residual[pick]**2,axis=0)>.35*np.sum(error**2,axis=0))):
            continue
        t = np.clip((ticks-a)/(b-a),0.,1.)
        lift = (shape(t)*(1.+skew[pick]*(2.*t-1.)))[:,None]*gain[pick]
        if abs(np.diff(lift,axis=0)).max()*rate<=1.35:
            extra += lift
    if not np.any(extra):
        return goals,bend
    updated = goals.copy()
    updated[:,:,1] += extra
    # Absorb the shared lift at the knees, not with a taller body arc.
    return updated,bend+extra.min(1)
