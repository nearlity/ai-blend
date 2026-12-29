"""Surface contact for two fixed grips viewed from the front, in bar space."""
import numpy as np

if __package__:
    from .previs_prop_fit import smooth
else:
    from previs_prop_fit import smooth


def _unit(x):
    return x/np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-10)


def _basis(axis, hint):
    """Right handed frame with a known swing axis and a roll witness."""
    u = _unit(axis)
    w = _unit(np.cross(u, hint))
    return np.stack((u, np.cross(w, u), w), axis=-1)


def _shift(points, rays, slope, radius):
    """Translation opposite the specified ray to clear a static cylinder.

    Project each convex block into the cross-section of the cylinder. In
    coordinates along/across the view ray the contact displacement equals
    max(y+sqrt(r^2-z^2)) on the hull. Every boundary segment joins two
    projected corners. Include interior chords too, which cannot increase
    the bound. This also works when a corner misses the cylinder entirely.
    """
    plane = np.array([[0., 1., 0.], [slope, 0., 1.]])/np.array([[1.], [np.hypot(1., slope)]])
    view = rays@plane.T
    along = _unit(view)
    basis = np.stack((along, along[..., ::-1]*[-1., 1.]), axis=-1)
    yz = points@plane.T@basis
    i, j = np.triu_indices(yz.shape[-2], 1)
    a, b = yz[..., i, :], yz[..., j, :]
    y, z = a[..., 0], a[..., 1]
    dy, dz = b[..., 0]-y, b[..., 1]-z
    extremum = radius*dy*np.sign(dz)/np.maximum(np.hypot(dy, dz), 1.e-12)
    t = np.divide(extremum-z, dz, out=(dy > 0).astype(float), where=abs(dz) > 1.e-10)
    t = np.clip(t, 0., 1.)
    gap = radius**2-(z+dz*t)**2
    bound = np.where(gap >= 0., y+dy*t+np.sqrt(np.maximum(gap, 0.)), -np.inf)
    return np.max(bound, axis=-1)/np.linalg.norm(view, axis=-1)


def _swing(sh, caps, target, lengths, center, fps):
    a, b = lengths.T
    axis = _unit(caps-sh)
    gap = np.linalg.norm(caps-sh, axis=-1)
    if np.min(gap-abs(a-b)) <= .001:
        return
    height = (a*a-b*b+gap*gap)/(2.*gap)
    pivot = sh+axis*height[..., None]
    radius = np.sqrt(np.maximum(a*a-height**2, 0.))[..., None]
    x = np.array([[1., 0., 0.], [-1., 0., 0.]])
    pole = _unit(x-(axis*x).sum(-1, keepdims=True)*axis)
    other = np.cross(axis, pole)*x[:, :1]
    # Gauss-Newton step on the arc keeping the actual two bone lengths.
    angle = np.zeros_like(radius)
    def plane(p):
        return p-p[..., 1:2]*target
    for _ in range(6):
        radial = np.cos(angle)*pole+np.sin(angle)*other
        tangent = np.cos(angle)*other-np.sin(angle)*pole
        diff = plane(center[:, None]+pivot+radial*radius)
        deriv = plane(tangent*radius)
        step = (diff*deriv).sum(-1, keepdims=True)/((deriv**2).sum(-1, keepdims=True)+.024**2)
        angle = np.clip(angle-step.clip(-.36, .36), -1.15, 1.15)
        padded = np.pad(angle, ((1, 1), (0, 0), (0, 0)), mode='edge')
        angle = .5*angle+.25*(padded[2:]+padded[:-2])
    # Near extension only the outward bend is reliable.
    angle = smooth(angle, .08*fps)*np.clip((radius-.04)/.09, .0, 1.)
    return pivot+radius*(np.cos(angle)*pole+np.sin(angle)*other)


def _clear(block, start, end, skull, radius):
    """The supporting plane of the block towards the head must clear it."""
    axis = end-start
    t = ((skull-start)*axis).sum(-1, keepdims=True)/(axis*axis).sum(-1, keepdims=True)
    normal = _unit(start+t.clip(0., 1.)*axis-skull)
    return np.min(np.sum((block-skull[..., None, :])*normal[..., None, :], axis=-1)) > radius+.003


def fit(row, values, center, grips, body, rest, density, upper, lower, blocks,
        sleeves, head, head_radius, fps):
    """Fit the reference hand blocks for a previously observed bilateral hold.

    Work entirely in the original camera/bar frame. Keep the old fit for
    unsupported geometry, short reach, head contact or lack of convergence.
    """
    if (row.get('kind') != 'crossbar' or blocks.shape != (2, 8, 3)
            or sleeves.shape != blocks.shape or head_radius <= 0. or density <= 0.
            or fps <= 0. or len(values) < 3 or np.min(center[:, 1]) <= 0.
            or not all(np.isfinite(a).all() for a in (values, center, grips, body, rest,
                                                        upper, lower, blocks, sleeves, head))):
        return
    slope = row['slope']
    radius = .5*row['diameter']/density
    bar = np.array([1., 0., -slope])
    lengths = np.stack([np.linalg.norm(t, axis=-1) for t in (upper, lower)], axis=-1)
    if np.min(lengths) < .15 or not 0. < radius < .12*min(lengths[:, 1]):
        return
    # In a hanging overhand grip the wrists sit behind the bar. The end
    # of the same block should extend a little above the projected axis.
    rays = (center[:, None]+grips)/center[:, None, 1:2]
    mid, level = values[:, :2].T
    hints = values[:, 4:].reshape(-1, 2, 2)
    target = np.ones_like(rays)
    target[..., 0] = ((hints[..., 0]-mid[:, None])/density+center[:, None, 0])/center[:, None, 1]
    target[..., 2] = ((level[:, None]-hints[..., 1])/density+center[:, None, 2])/center[:, None, 1]
    from_up = _basis(upper, [0., -1., 0.])
    from_low = _basis(lower, [1., 0., 0.])
    lengths[:, 1] -= .72*radius
    offset = np.full(hints.shape[:2], radius+.055)
    base = smooth(body, .027*fps)
    for _ in range(20):
        tips = grips+offset[..., None]*rays
        moved = base.copy()
        gap = moved[:, None, :2]+rest[:, :2]-tips[..., :2]
        avail = (.993*lengths.sum(1))**2-np.sum(gap*gap, axis=-1)
        if np.min(avail) <= 0.:
            return
        # A soft extension limit for both arms avoids a snap through
        # the straight geometry. Never scale the bones to reach the bar.
        z = np.max(tips[..., 2]-np.sqrt(avail)-rest[:, 2], axis=1)
        moved[:, 2] += .008*np.logaddexp(0., (z-moved[:, 2])/.008)
        shoulders = moved[:, None]+rest
        elbows = _swing(shoulders, tips, target, lengths, center, fps)
        if elbows is None:
            return
        up, low = elbows-shoulders, tips-elbows
        rolls = _basis(low, bar)@from_low.swapaxes(-2, -1)
        points = blocks@rolls.swapaxes(-2, -1)+elbows[..., None, :]
        # A submillimetre clearance covers interpolation and roundoff.
        change = _shift(points, -rays, slope, radius+.00055)
        if not np.isfinite(change).all():
            return
        if np.max(abs(change)) < .00008:
            hinges = _basis(up, low)@from_up.swapaxes(-2, -1)
            skull = moved[:, None]+head
            tops = sleeves@hinges.swapaxes(-2, -1)+shoulders[..., None, :]
            if (np.max(offset) > .45*min(lengths[:, 1]) or np.min(offset) <= 0.
                    or np.max(abs(moved-body)) > .045
                    or np.min(np.linalg.det(hinges)) < .999 or np.min(np.linalg.det(rolls)) < .999
                    or not _clear(tops, shoulders, elbows, skull, head_radius)
                    or not _clear(points, elbows, tips, skull, head_radius)):
                return
            return moved, np.stack([hinges, rolls], axis=2)
        offset += .74*change
