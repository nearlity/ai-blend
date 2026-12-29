"""Camera-space placement for an isolated patterned canopy with a measured shaft."""
import numpy as np

from . import previs_prop_fit as fit


def active(shot, row):
    ev = row.get('evidence') or {}
    return (row.get('kind') == 'umbrella' and len(shot.get('actors', ())) == 1
            and len(row.get('hands', ())) == 1 and ev.get('method') == 'reflective_shaft_and_pattern'
            and len((ev.get('pattern_fit') or {}).get('shaft', ())) >= 5)


def _ease(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def _lower(evidence, frames, grip, axis, lens, height, rate, tip, side):
    """Project the upper edge of the open rim onto its measured image row."""
    edge = np.asarray(evidence.get('exit_edge', ()), float)
    if (evidence.get('exit') != 'bottom' or len(edge) < 5 or edge.ndim != 2
            or edge.shape[1] < 2 or not np.isfinite(edge).all()
            or np.any(np.diff(edge[:,0]) <= 0) or edge[-1,1] < .94*height):
        return axis
    t = np.asarray(frames)
    top = fit.smooth(np.maximum.accumulate(np.interp(t,edge[:,0],edge[:,1])), rate*.089)
    # Allow the outer seam and rib tips to clear the crop before visibility ends.
    top += .018*height*_ease((top/height-.90)/.085)
    # A plane through the optical centre projects to the observed image row.
    # Its normal is 'up' perpendicular to that row, including the lens shift.
    up = fit.unit(np.column_stack([np.zeros(len(t)),np.ones(len(t)),(lens[:,2]-top)/lens[:,0]]))
    gap = -fit._dot(grip,up)
    # The walking umbrella's rim, scaled in local Z only, has support
    # h*sin(pitch) + r*cos(pitch) along up. Choose the descending solution.
    h, r = .507*tip/.74, .545
    pitch = np.arcsin(np.clip(gap/np.hypot(h,r),-.97,.97))-np.arctan2(r,h)
    first = edge[0,0]
    drop = max(first+.5*rate,evidence['grip_last'])
    turn = _ease((t-first)/(drop-first))[:,None]
    # During the loss of the shaft, turn behind the carrier toward the
    # observed wrist side. Blend continuously through the optical axis.
    yaw = side*.145
    back = np.cross(up,np.array([1.,0.,0.]))
    horizontal = np.array([1.,0.,0.])*np.sin(yaw)+back*np.cos(yaw)
    lowered = np.sin(pitch)*up+np.cos(pitch)*horizontal
    return fit.unit(axis+(lowered-axis)*turn)


def solve(row, frames, points, elbow, index, lengths, core, rate, tip, height, views, lens, obs):
    evidence = row['evidence']['pattern_fit']
    angles = fit.smooth(fit.observe(evidence['shaft'],frames)[:,0],rate*.16)
    side = 1.-2.*index
    shoulder = points[:,index]
    lateral = fit.unit(points[:,0]-points[:,1])
    upright = fit.unit(points[:,5]-points[:,6])
    forward = fit.unit(np.cross(lateral,upright))
    far = _ease((fit.smooth(forward[:,0:1]*side,rate*.21)-.32)/.56)
    # A projected wrist constrains a ray, not a unique depth. Keep the wrist
    # in front on entry, then roll it to the far shoulder in a profile turn.
    reach = lengths.sum(axis=2)*.944
    depth = -shoulder[:,2:3]-.285+.423*far
    wrist = fit.ray(fit.smooth(obs[:,:2],rate*.105),lens)*depth
    head = points[:,4]
    overhead = np.clip(views[:,2,2:3],0.,.78)
    oblique = np.clip(np.abs(angles[:,None])/50.,0.,1.)
    z = (1.-oblique)*.69*overhead/np.sqrt(1.-overhead**2)-oblique*.47
    slope = np.tan(np.deg2rad(np.clip(angles,-74.,74.)))

    def aim(g):
        # Keep the measured image slope when the grip moves along its ray.
        xy = g[:,:2]*z/np.maximum(.1,-g[:,2:3])
        return fit.unit(np.column_stack([slope-xy[:,0],1.-xy[:,1],z]))

    def limit(g):
        return fit._reach(g,aim(g),shoulder[:,None],np.zeros(1),reach)

    grip = limit(shoulder+fit.smooth(wrist-shoulder,rate*.098))
    # Pass outside the shoulder through a turn. Prefer the same separating
    # plane on adjacent exposures and filter its residual relative to the arm.
    prior = fit.unit(np.column_stack([np.full(len(grip),side*.66),np.zeros(len(grip)),1.-2.*far]))
    if core is not None:
        for _ in range(8):
            push, skull = fit._clearance(grip,aim(grip),core,head,.04,(prior,prior))
            grip = limit(grip+fit.smooth(.74*push+.88*skull,rate*.07))
    grip = limit(shoulder+fit.smooth(grip-shoulder,rate*.12))

    # For a side-on carry, leave a visible length of the measured shaft
    # beyond the projected torso. Fade the correction as the pole drops.
    if core is not None:
        screen_side = side*fit.project(grip,lens)[:,0]
        torso_side = np.max(side*np.stack([fit.project(c,lens)[:,0] for c in core.transpose(1,0,2)],1),axis=1)
        scale = lens[:,0]/np.maximum(.1,-grip[:,2])
        sideways = _ease((np.abs(angles)-16.)/27.)
        likely = sideways*far[:,0]
        required = (.29*reach[:,0]*sideways + (torso_side-screen_side)/scale)
        shift = fit.smooth(likely*np.clip(required,0.,.34),rate*.21)
        grip[:,0] += side*shift
        lift = np.clip(shoulder[:,1]-grip[:,1]-.145,0.,.2)
        last = evidence['shaft'][-1][0]
        seen = 1.-_ease((np.asarray(frames)-last)/max(.93*rate,1.))
        grip[:,1] += fit.smooth(likely*lift*seen,rate*.135)
        grip[:,0] -= side*fit.smooth((1.-seen)*shift,rate*.14)
        grip = limit(grip)

    vec = np.linspace(-1.,1.,64)
    theta = np.arange(len(vec))*2.399963
    radius = np.sqrt(1.-vec**2)
    cloud = head[:,None,:]+.162*np.stack([radius*np.cos(theta),radius*np.sin(theta),vec],1)[None]
    grip,axis = fit.clear_head(grip,aim(grip),cloud,shoulder[:,None],np.zeros(1),reach,rate)
    pole = fit.unit(fit.smooth(.73*side*lateral-upright-.15*forward,rate*.12))
    pole = fit.unit(pole+(np.array([-.08*side,-1.,.08])-pole)*.73*far)
    if evidence.get('exit') == 'bottom':
        # Once both solutions are below the crop, return to the underlying
        # wrist smoothly, so releasing the IK constraint does not snap the arm.
        fk = points[:,index+2]
        floor = np.minimum(fit.project(fk,lens)[:,1],fit.project(grip,lens)[:,1])
        hidden = fit.smooth(_ease((floor/height-1.)/.085),rate*.125)
        release = _ease(1.+(np.asarray(frames)-frames[-1])/rate)
        blend = (hidden*release)[:,None]
        grip += .99*blend*(fk-grip)
        arm = fit.unit(fk-shoulder)
        bend = elbow-shoulder-arm*fit._dot(elbow-shoulder,arm)
        # The pole becomes indeterminate at full extension.
        weight = blend*_ease(np.linalg.norm(bend,axis=1,keepdims=True)/.025)
        pole = fit.unit(pole+weight*(fit.unit(bend)-pole))
    lowered = _lower(evidence,frames,grip,axis,lens,height,rate,tip,side)
    tip = fit._canopy_length(grip,lowered,cloud,tip)
    axis = _lower(evidence,frames,grip,axis,lens,height,rate,tip,side)
    return grip,axis,(shoulder+.56*pole)[:,None],tip
