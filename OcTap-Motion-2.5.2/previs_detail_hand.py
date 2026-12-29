"""Fit the two observed hands of one complete preview character to a close-up."""
import numpy as np

from .base_bodies import MODEL_TO_BODY, NAMES


def _unit(v):
    return v / max(1e-9, np.linalg.norm(v))


def _axes(primary, secondary):
    axis = _unit(primary)
    up = secondary - axis * (axis @ secondary)
    if np.linalg.norm(up) < 1e-5:
        v = np.eye(3)[np.argmin(abs(axis))]
        up = v - axis * (axis @ v)
    up = _unit(up)
    return np.stack((axis, up, np.cross(axis, up)), axis=1)


def _align(current, target, reference):
    return _axes(target, reference) @ _axes(current, reference).T


def _thumb_roll(hand, wrist, shape, target_uv, camera, K, last):
    """Choose the depth of the thumb around a fixed, observed finger axis."""
    axis = _unit(hand @ shape['index'])
    thumb = hand @ shape['thumb']
    angles = np.linspace(-1.45,1.45,59)
    co,si = np.cos(angles),np.sin(angles)
    points = (wrist + co[:,None]*thumb + si[:,None]*np.cross(axis,thumb)
              + (1.-co[:,None])*axis*(axis@thumb))
    cam = ((points-camera[:3,3]) @ camera[:3,:3])*[1.,-1.,-1.]
    uv = cam[:,:2]/np.maximum(.02,cam[:,2:])*K[[0,1],[0,1]]+K[:2,2]
    score = np.sum((uv-target_uv)**2,axis=1)+(angles*7.)**2
    if last is not None:
        score += ((angles-last)*60.)**2
    best = int(np.argmin(score))
    skew = np.array([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
    return (np.eye(3)+si[best]*skew+(1.-co[best])*(skew@skew))@hand, angles[best]


def _rig_points(created):
    rig = created['armature']
    rest = np.array([rig.data.bones[n].head_local[:] for n in NAMES]) @ MODEL_TO_BODY
    xyz, weights = [], []
    for mesh in created['objects']:
        if mesh.type != 'MESH':
            continue
        # Rest meshes on the BASE, Bot and BLOCK rigs use armature space.
        points = np.array([v.co[:] for v in mesh.data.vertices]) @ MODEL_TO_BODY
        w = np.zeros((len(points), 24), dtype='f4')
        groups = {g.index: NAMES.index(g.name) for g in mesh.vertex_groups if g.name in NAMES}
        for v in mesh.data.vertices:
            for g in v.groups:
                if g.group in groups:
                    w[v.index, groups[g.group]] = g.weight
        xyz.append(points)
        weights.append(w)
    return rest, np.concatenate(xyz), np.concatenate(weights)


def _hand_shape(rest, v, weights, side):
    el, wr, kn = 18+side, 20+side, 22+side
    surface = v[weights[:, [wr,kn]].sum(1) > .52]
    if len(surface) < 12:
        # The block character's hand is the distal face of its forearm.
        arm = v[weights[:, el] > .85]
        axis = _unit(rest[wr] - rest[el])
        end = arm[np.argsort((arm-rest[el]) @ axis)[-4:]].mean(0)
        return dict(end=end, rigid=True)
    fingers = surface - rest[wr]
    direction = _unit(rest[kn] - rest[wr])
    along = fingers @ direction
    forward = np.array([0.,0.,1.])
    across = fingers @ forward
    # The webbing ends before the knuckles. Select each fingertip from
    # the actual mesh, including the naturally lower, forward-facing thumb.
    def distal(region):
        chosen = fingers[region]
        distance = chosen @ direction
        return chosen[distance >= np.quantile(distance, .96)].mean(0)
    extended = along > np.quantile(along, .53)
    index = distal(extended & (across > np.quantile(across[extended], .67)))
    middle_vertices = v[weights[:,kn] > .7]
    middle = (distal(extended) if len(middle_vertices)<8 else
              middle_vertices[np.argsort((middle_vertices-rest[wr]) @ direction)[-12:]].mean(0)-rest[wr])
    thumb = distal(across > np.quantile(across,.95))
    return dict(index=index, middle=middle, thumb=thumb, rigid=False)


def _shoulder_mid(elbows, offsets, lengths, toward):
    a,b = elbows - offsets
    delta = b-a
    axis = _unit(delta)
    length = max(.0001,np.linalg.norm(delta))
    along = np.clip((length*length+lengths[0]**2-lengths[1]**2)/(2*length), 0.,length)
    radius = np.sqrt(max(0., lengths[0]**2-along**2))
    outward = _unit(toward-axis*(toward@axis))
    return a+axis*along+outward*radius


def _elbow(shoulder, goal, prior, upper_length, lower_length):
    line = goal-shoulder
    axis = _unit(line)
    d = np.clip(np.linalg.norm(line),abs(upper_length-lower_length)+1e-5,upper_length+lower_length-1e-5)
    along = (upper_length**2-lower_length**2+d*d)/(2*d)
    toward = prior-shoulder
    bend = _unit(toward-axis*(toward@axis))
    return shoulder+axis*along+bend*np.sqrt(max(0., upper_length**2-along**2)), shoulder+axis*d


def fit(rest, vertices, weights, data, cameras, intrinsics):
    names = [str(x) for x in data['names']]
    valid = np.asarray(data['confidence'])
    world = np.asarray(data['world'])
    if not np.isfinite(world).all() or world.shape != (len(cameras),len(names),3):
        raise ValueError('近景手部坐标无效')
    def pt(t,name):
        return world[t,names.index(name)]
    def seen(t,name):
        return name in names and valid[t,names.index(name)] > .4
    sides = [0,1] if int(data.get('hand_side',0)) >= 0 else [1,0]
    shapes = [_hand_shape(rest,vertices,weights,side) for side in sides]
    rotations = np.empty((len(cameras),24,3,3)); roots = np.empty((len(cameras),3))
    shoulders = rest[[16+sides[0],16+sides[1]]]
    lengths = np.linalg.norm(rest[[18+sides[0],18+sides[1]]]-shoulders,axis=1)
    chest = vertices[weights[:,[0,3,6,9,12,13,14,15]].sum(1) > .7] - shoulders.mean(0)
    width = float(data['size'][0])
    previous_roll = [None,None]
    for t,cam in enumerate(cameras):
        K = intrinsics[t] if np.ndim(intrinsics) == 3 else intrinsics
        right, up, back = cam[:3,:3].T
        look = -back
        # Side-on reaching posture. Both elbows extend from the border on
        # the same side as the upstream forearms. Shoulder depth provides
        # space for the second full arm without placing the chest in shot.
        toward = pt(t,'upper_palm')-pt(t,'upper_forearm')
        screen = np.sign(toward@right) or 1.
        forward = _unit(screen*right-.10*up+look*.07)
        lateral = _unit(np.cross(up,forward))
        upper_axis = _unit(np.cross(forward,lateral))
        body = np.stack((lateral,upper_axis,forward),axis=1)
        rotations[t] = body
        offsets = (shoulders-shoulders.mean(0)) @ body.T
        priors, goals, hand_rots, aims = [],[],[],[]
        for i,side in enumerate(sides):
            shape = shapes[i];prefix = 'lower' if i else 'upper'
            wrist,palm,entry = [pt(t,prefix+'_'+key) for key in ('wrist','palm','forearm')]
            e,wr = 18+side,20+side
            index = (pt(t,'lower_finger_tip') if i and seen(t,'lower_finger_tip') else
                     (palm+.64*(palm-wrist)) if i else pt(t,'index_tip'))
            palm_axis = _unit(index-wrist)
            if shape['rigid']:
                # The single block spans wrist and palm. Its actual end face
                # follows the observed palm/contact instead of an empty bone.
                goal = .065*palm+.935*index if not i else .75*palm+.25*index
                direction = _unit(entry-goal)
                anchor = shape['end']
                hand_rot = body
            else:
                thumb_name = 'lower_thumb_tip' if i else 'thumb_tip'
                roll_hint = pt(t,thumb_name)-wrist if seen(t,thumb_name) else (-up+.25*look)
                hand_rot = _axes(palm_axis,roll_hint) @ _axes(shape['index'],shape['thumb']).T
                # Fingers touching another body are stronger depth anchors
                # than a wrist estimated inside a sleeve.
                goal = (.32*wrist+.68*(index-hand_rot@shape['index']) if not i else wrist)
                if seen(t,thumb_name):
                    hand_rot,previous_roll[i] = _thumb_roll(
                        hand_rot,goal,shape,data['uv'][t,names.index(thumb_name)],cam,K,previous_roll[i])
                direction = _unit(entry-wrist)
                anchor = rest[wr]
            reach = np.linalg.norm(anchor-rest[e])
            priors.append(goal+direction*reach)
            goals.append(goal);hand_rots.append(hand_rot);aims.append(anchor)
        priors=np.array(priors)
        center = _shoulder_mid(priors,offsets,lengths,-screen*right+.08*up)
        # The upstream arm is cropped: move the shoulders just outside the
        # same image edge, but keep both observed hands within physical reach.
        half = (K[0,2] if screen > 0 else width-K[0,2])/K[0,0]
        inward = screen*right + half*look
        required = (center-cam[:3,3]) @ inward + (chest@(body.T@inward)).max() + .02
        available = []
        for i,side in enumerate(sides):
            delta = goals[i]-center-offsets[i]
            x = delta @ (screen*right)
            radius = lengths[i]+np.linalg.norm(aims[i]-rest[18+side])-.002
            available.append(np.sqrt(max(0.,radius*radius-(delta@delta-x*x)))-x)
        center -= screen*right*max(0.,min(required,*available))
        roots[t] = center-body@(shoulders.mean(0)-rest[0])
        for i,side in enumerate(sides):
            sh,el,wr,kn=16+side,18+side,20+side,22+side
            shoulder=center+offsets[i];target=goals[i]
            ref=up if abs(_unit(target-shoulder)@up)<.9 else look
            elbow,effector=_elbow(shoulder,target,priors[i],lengths[i],np.linalg.norm(aims[i]-rest[el]))
            Rupper=_align(body@(rest[el]-rest[sh]),elbow-shoulder,ref)@body
            Rlower=_align(Rupper@(aims[i]-rest[el]),effector-elbow,ref)@Rupper
            rotations[t,sh],rotations[t,el]=Rupper,Rlower
            rotations[t,wr]=rotations[t,kn]=Rlower if shapes[i]['rigid'] else hand_rots[i]
            if not i and not shapes[i]['rigid'] and seen(t,'middle_tip'):
                # The stock Bot transfers middle-phalanx weights to the
                # palm bone. It can open toward the second observed fingertip.
                h=hand_rots[i];base=effector+h@(rest[kn]-rest[wr])
                finger=h@(shapes[i]['middle']+rest[wr]-rest[kn])
                rot=_align(finger,pt(t,'middle_tip')-base,h@np.array([0.,1.,0.]))
                angle=np.arccos(np.clip((np.trace(rot)-1)*.5,-1,1))
                if angle < np.radians(62):
                    rotations[t,kn]=rot@h
    return rotations, roots


def solve(created, data, cameras, K, fps):
    """Return Blender-world FK and pelvis for the complete editable reaching rig."""
    rest, vertices, weights = _rig_points(created)
    return fit(rest, vertices, weights, data, cameras, K)

