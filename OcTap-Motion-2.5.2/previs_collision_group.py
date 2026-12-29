"""Screen-depth constraints shared by all people intersecting in one run."""
import json
from pathlib import Path

import numpy as np

from .people_contact_groups import source_clock


def source_boxes(shot, actors, fps):
    from .previs_source_joints import inferred_partner_slice

    path = Path(shot.get('camera', '')).parent.parent/'people.json'
    try:
        manifest = json.loads(path.read_bytes())
        clock = source_clock(manifest, shot['end']-shot['first'], fps)
        width, height = manifest['width'], manifest['height']
    except (OSError, KeyError, ValueError, TypeError):
        return {}
    result = {}
    for name, actor in actors.items():
        ids = set(map(str, actor.get('source_person_ids', ())))
        rows = np.full((len(clock), 5), np.nan)
        for person in manifest.get('tracks', ()):
            if str(person['id']) not in ids:
                continue
            for run in person.get('runs', ()):
                begin, end = run['first'], run['end']
                ticks = np.flatnonzero((clock >= begin) & (clock < end))
                boxes = np.asarray(run.get('boxes', ()), float)
                observed = np.asarray(run.get('observed', ()), bool)
                if boxes.shape != (end-begin, 4) or observed.shape != (end-begin,):
                    continue
                ix = clock[ticks]-begin
                prefer = observed[ix] | ~np.isfinite(rows[ticks, 4])
                rows[ticks[prefer], :4] = boxes[ix[prefer]]/[width,height,width,height]
                rows[ticks[prefer], 4] = observed[ix[prefer]]
        rows[inferred_partner_slice(actor, len(clock))] = np.nan
        result[name] = rows
    return result


def source_front(a, b):
    """A larger unoccluded outline in a shared image region owns the crossing."""
    if a is None or b is None or not np.isfinite((a, b)).all():
        return 0.
    sizes = np.maximum(.001, np.array([a[2:4]-a[:2], b[2:4]-b[:2]]))
    shared = np.maximum(0., np.minimum(a[2:4], b[2:4])-np.maximum(a[:2], b[:2]))
    if np.prod(shared) < .12*np.prod(sizes, axis=1).min():
        return 0.
    # At the image boundary the detector can only report the visible part.
    # One actor disappearing behind another has better evidence just before
    # the disappearance than on the fully occluded exposure.
    readable_a = a[0] > .012 and a[2] < .988
    readable_b = b[0] > .012 and b[2] < .988
    size = np.log(sizes[0]/sizes[1])
    width = size[0] if readable_a and readable_b else .45*size[0]
    if a[4] != b[4] and abs(width) > .12:
        observed = 1. if a[4] else -1.
        if width*observed >= -.12:
            return observed*min(1., .55+abs(width))
    if not a[4] or not b[4]:
        return 0.
    if a[3] < .975 and b[3] < .975 and abs(a[3]-b[3]) > .044:
        return float(np.clip((a[3]-b[3])*8., -1., 1.))
    score = width*.78 + size[1]*.22
    return float(np.clip(score*1.6, -1., 1.)) if abs(score) >= .13 else 0.


def _reaches(forward, start, target):
    seen, pending = set(), [start]
    while pending:
        name = pending.pop()
        if name == target:
            return True
        if name not in seen:
            seen.add(name)
            pending.extend(forward.get(name, ()))
    return False


def ordered_edges(pairs):
    """Prefer source evidence over inferred depth when crossing orders disagree."""
    ranked = []
    for names, rows in pairs.items():
        source = np.array([row['source_front'] for row in rows])
        optical = np.array([row['view_depth_difference_m'] for row in rows])
        vote = float(np.sum(source))
        if abs(vote) >= .15:
            front = int(vote < 0.)
            priority = 1.+abs(vote)/len(rows)
            witness = 'source_overlap'
        else:
            front = int(np.median(optical) < 0.)
            priority = min(.99, abs(float(np.median(optical))))
            witness = 'native_depth'
        clearance = np.max([row['view_clearances_m'] for row in rows], axis=0)
        ranked.append((priority, names, front, clearance, witness))
    forward, result = {}, []
    for _, names, front, clearance, witness in sorted(ranked, key=lambda item: (-item[0], item[1])):
        if _reaches(forward, names[1-front], names[front]):
            front = 1-front
            witness = 'consistent_with_stronger_order'
        front_name, back_name = names[front], names[1-front]
        forward.setdefault(front_name, []).append(back_name)
        result.append((front_name, back_name, float(clearance[front]), witness))
    return result


def approach_locks(shot, actor, fps):
    """A sustained contact constrains both participants before they touch."""
    locks=set()
    for group in shot.get('contact_groups', ()):
        if str(actor['id']) not in map(str,group['members']):
            continue
        for first, end in group.get('construction_ranges', ()):
            start=max(0,first-int(np.ceil(fps)))
            locks.update(range(shot['first']+start+1,shot['first']+end+1))
    return locks


def bound_corrections(previous, proposal, fps, *, limit=.6):
    """Cap accumulated cast separation and its speed, preserving pinned zeroes.

    Each row is the offset from the original cast, never an absolute root.
    Include a stationary origin for fixed actors. Bound the relative motion,
    so the two sides cannot spend the same clearance budget independently.
    """
    values=np.asarray(previous)+np.asarray(proposal)
    if not values.size:
        return values
    # Scale only offending regions. Each frame uses one common factor for
    # the cast, keeping the relative front/back order of the proposed solve.
    def diameter(v):
        span=np.linalg.norm(v,axis=-1).max(axis=0)
        for i,a in enumerate(v[:-1]):
            span=np.maximum(span,np.linalg.norm(v[i+1:]-a,axis=-1).max(axis=0))
        return span
    extent=diameter(values)
    values*=np.minimum(1.,limit/np.maximum(extent,1.e-12))[None,:,None]
    # The lower envelope of cones around each sample is Lipschitz.
    # Zero samples at the edges of a contact group remain pinned.
    rate=1./max(float(fps),1.)
    extent=diameter(values)
    envelope=extent.copy()
    for v in (envelope,envelope[::-1]):
        for i in range(1,len(v)):
            v[i]=min(v[i],v[i-1]+rate)
    values*=np.divide(envelope,extent,out=np.ones_like(extent),where=extent>0)[None,:,None]
    # Relative vectors can rotate while keeping the same length. Replace
    # only the local infeasible step by the shortest feasible bridge.
    # Scaling an entire run here used to erase distant valid clearances.
    pinned=np.linalg.norm(values,axis=2)<1.e-10
    while values.shape[1]>1:
        bad=np.flatnonzero(diameter(np.diff(values,axis=1))>rate+1.e-10)
        if not len(bad):break
        edge=int(bad[0])
        lo,hi=edge,edge+1
        endpoints=None
        while diameter(values[:,hi]-values[:,lo])>rate*(hi-lo)+1.e-10:
            if lo==0 and hi==values.shape[1]-1:
                # The entire shot is shorter than the move. Preserve its
                # centre and reduce only the endpoint difference.
                mid=.5*(values[:,lo]+values[:,hi])
                half=.5*(values[:,hi]-values[:,lo])
                half*=rate*(hi-lo)/diameter(2.*half)
                endpoints=mid-half,mid+half
                break
            lo,hi=max(0,lo-1),min(values.shape[1]-1,hi+1)
        ends=endpoints or (values[:,lo],values[:,hi])
        bridge=np.linspace(*ends,hi-lo+1,axis=1)
        if np.any(np.linalg.norm(bridge,axis=2)[pinned[:,lo:hi+1]]>1.e-9):
            # Different performers can be pinned on adjacent frames.
            # A taper through zero respects all their individual locks.
            cap=rate*np.abs(np.arange(values.shape[1])-edge)
            span=diameter(values)
            values*=np.minimum(1.,cap/np.maximum(span,1.e-12))[None,:,None]
        else:
            values[:,lo:hi+1]=bridge
    return values


def depth_offsets(edges, *, fixed=(), weights=None):
    """Apply all separation inequalities in the same coordinate system."""
    names = sorted({name for a,b,_,_ in edges for name in (a,b)})
    weights = weights or {}
    solution = dict.fromkeys(names, 0.)
    inverse = {name: 0. if name in fixed else 1./max(1.,weights.get(name, 1.))
               for name in names}
    # Weighted projections move both actors together. Inputs are directed in
    # an acyclic front-to-back order, so a single cast can make room for every
    # neighbouring actor regardless of which pair was detected first.
    for _ in range(64):
        largest = 0.
        for a,b,gap,_ in edges:
            missing = gap-(solution[b]-solution[a])
            availability = inverse[a]+inverse[b]
            if missing <= 1.e-5 or not availability:
                continue
            largest = max(largest, missing)
            unit = missing/availability
            solution[a] -= unit*inverse[a]
            solution[b] += unit*inverse[b]
        if largest <= 1.e-5:
            break
    unresolved = [(a,b,gap,witness) for a,b,gap,witness in edges
                  if solution[b]-solution[a] < gap-.0005]
    if unresolved and not fixed:
        # The topological placement is deliberately the full thickness
        # fallback. It guarantees separation even for a densely packed cast.
        direct = dict.fromkeys(names, 0.)
        for _ in names:
            for a,b,gap,_ in edges:
                direct[b] = max(direct[b], direct[a]+gap)
        midpoint = np.average(list(direct.values()), weights=[weights.get(k, 1.) for k in names])
        solution = {name: value-midpoint for name,value in direct.items()}
        unresolved = []
    return solution, unresolved

# Horizontal separating axes with sloped supports. A projected silhouette
# alone would push apart a wrist and a hip even when their heights differ.
_ANGLE = (np.arange(16)+.5)*(2.*np.pi/16)
_XY = np.stack((np.cos(_ANGLE),np.sin(_ANGLE)),axis=1)
_SLOPE = np.array([-2.,-1.,-.5,0.,.5,1.,2.])
_NORMALS = np.column_stack((np.repeat(_XY,len(_SLOPE),axis=0),
                            np.tile(_SLOPE,len(_XY))))


def shell_constraints(left, right, limit=.6):
    """Configuration-space obstacles for shifting right relative to left.

    Retain the separate, evaluated components. Each row gives supporting
    distances of one forbidden polygon. Dropping a face normal can make
    the polygon bigger but cannot declare a penetration clear.
    """
    def project(parts,sign):
        vertices = np.concatenate(parts)
        starts = np.r_[0,np.cumsum([len(p) for p in parts[:-1]],dtype=np.intp)]
        lo = np.minimum.reduceat(vertices[:,2],starts)
        hi = np.maximum.reduceat(vertices[:,2],starts)
        support = np.maximum.reduceat((vertices*sign)@_NORMALS.T,starts,axis=0)
        return lo,hi,support
    a,b,u = project(left,1.)
    c,d,v = project(right,-1.)
    i,j = np.nonzero((a[:,None]<d)&(b[:,None]>c))
    bounds = (u[i]+v[j]).reshape(len(i),len(_XY),len(_SLOPE)).min(axis=2)
    return bounds[(bounds>=-limit-.03).all(axis=1)]


def _overlap_grid(bounds, axis, margin):
    # Rasterize convex obstacles by row spans, not a full shell × grid
    # tensor. Multiple components at one point remain one blocked sample.
    n = len(axis)
    if not len(bounds):
        return np.zeros((n,n),bool)
    x,y = _XY.T
    caps = (bounds[:,None,:]+margin-axis[None,:,None]*y)/x
    lo = np.searchsorted(axis, caps[:,:,x<0].max(axis=2))
    hi = np.searchsorted(axis, caps[:,:,x>0].min(axis=2),side='right')
    i,j = np.nonzero(hi>lo)
    changes = np.zeros((n,n+1),np.int32)
    np.add.at(changes,(j,lo[i,j]),1)
    np.add.at(changes,(j,hi[i,j]),-1)
    return np.cumsum(changes[:,:n],axis=1)>0


def pair_path(samples, count, fps, *, locked=(), limit=.6):
    """Least costly continuous path for one isolated crossing.

    A state is the total world-XY displacement of the second actor relative
    to the first, including lateral clearance. The same frame cannot spend
    two depth budgets. With eight possible moves the longest step is 1/fps.
    """
    step = 1./(max(1.,fps)*np.sqrt(2.))
    radius = min(int(limit/step), 40)
    axis = np.arange(-radius,radius+1)*step
    grid = np.stack(np.meshgrid(axis,axis),axis=-1)
    norm2 = np.square(grid).sum(axis=2)
    size = len(axis)
    invalid = norm2>limit**2
    # The initial shot pose may already be in overlap. Do not force one
    # extra transition from the other side of a cut.
    cost = np.zeros_like(norm2)
    directions = [(dy,dx) for dy in (0,1,-1) for dx in (0,1,-1)]
    history = []
    for t in range(count):
        padded = np.pad(cost,1,constant_values=np.inf)
        options = np.stack([padded[1+y:1+y+size,1+x:1+x+size]+.025*(x*x+y*y)
                            for y,x in directions])
        history.append(np.argmin(options,axis=0).astype(np.uint8))
        cost = options.min(axis=0)+norm2
        cost[invalid] = np.inf
        if t in locked:
            hold = cost[radius,radius]
            cost.fill(np.inf)
            cost[radius,radius] = hold
            continue
        if t not in samples:
            continue
        bounds,view,delta,vote = samples[t]
        lateral = grid[:,:,0]*view[1]-grid[:,:,1]*view[0]
        depth = (grid+delta)@view
        cost += 3.*lateral**2
        if len(bounds):
            if (bounds>=0).all(axis=1).any():
                cost += 2.*np.maximum(0.,-vote*depth)
            cost += 12.*_overlap_grid(bounds,axis,.018)
            cost += 120.*_overlap_grid(bounds,axis,.002)
            cost += 800.*_overlap_grid(bounds,axis,-.018)
    j,i = np.unravel_index(cost.argmin(),cost.shape)
    path = np.empty((count,2))
    for t in range(count-1,-1,-1):
        path[t] = grid[j,i]
        dy,dx = directions[history[t][j,i]]
        j,i = j+dy,i+dx
    # Convex smoothing keeps the vector rate and distance bounds. Keep
    # exact zero holds at both sides of each protected contact interval.
    for _ in range(2):
        smooth = path.copy()
        smooth[1:-1] = .6*path[1:-1]+.2*(path[:-2]+path[2:])
        if len(locked):
            smooth[list(locked)] = 0.
        path = smooth
    return reserve_speed(path,fps,locked)


def reserve_speed(path,fps,locked):
    # Project only neighboring positions that consume our small post-bake
    # safety margin. The midpoint of each free pair is unchanged.
    movable=np.ones(len(path),float)
    movable[list(locked)]=0.
    for iteration in range(64):
        velocity=np.diff(path,axis=0)
        speed=np.linalg.norm(velocity,axis=1)*fps
        if speed.max(initial=0.)<.981:
            break
        rows=np.flatnonzero(speed>.98)
        rows=rows[rows%2==iteration%2]
        room=movable[rows]+movable[rows+1]
        gap=velocity[rows]*((1.-.98/speed[rows])/room)[:,None]
        path[rows]+=gap*movable[rows,None]
        path[rows+1]-=gap*movable[rows+1,None]
    return path

