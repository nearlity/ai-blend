"""Place a disappearing hand behind the waist when the visible gesture supports it."""
import numpy as np

from .anthro_intent import _unit
from .previs_deck_contact import _positions, _rotate


def _spans(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)


def support(points, side, fps, width, height):
    """Require a visible departure toward the flank followed by sustained occlusion."""
    result = np.zeros(len(points))
    if not len(points):
        return result
    sk, ek, wk, other = 5+side, 7+side, 9+side, 10-side
    sign = 1 if side == 0 else -1
    sh = points[:, [5,6], :2].mean(1)
    hip = points[:, [11,12], :2].mean(1)
    down = _unit(hip-sh)
    horizontal = np.stack((down[:,1],-down[:,0]),axis=1)
    span = ((points[:,5,:2]-points[:,6,:2])*horizontal).sum(1)
    torso = np.linalg.norm(hip-sh,axis=1)
    x = ((points[:,:,:2]-sh[:,None])*horizontal[:,None]).sum(2)*sign/np.maximum(span[:,None],1.)
    y = ((points[:,:,:2]-sh[:,None])*down[:,None]).sum(2)/np.maximum(torso[:,None],1.)
    elbow = points[:,ek,:2]
    # A wrist disappearing beyond the side of the image is not evidence that
    # it moved behind the actor. Both sides of this gesture must fit in shot.
    margin = .16*np.maximum(span,0)
    framed = ((elbow[:,0]>margin) & (elbow[:,0]<width-margin)
              & (elbow[:,1]>margin) & (elbow[:,1]<height-margin))
    frontal = ((span>.43*torso) & (torso>height*.09) & framed
               & (points[:,[5,6],2].min(1)>.18))
    near_face = (np.linalg.norm(points[:,other,:2]-points[:,0,:2],axis=1)<.78*span)
    near_face &= ((y[:,other]<.26) & (points[:,other,2]>.35) & (points[:,0,2]>.43))
    lateral_elbow = ((x[:,ek]>.48) & (y[:,ek]>.18) & (y[:,ek]<1.) & (points[:,ek,2]>.26))
    lost = (points[:,wk,2]<.30) & (points[:,other,2]-points[:,wk,2]>.13)
    strong = frontal & near_face & lateral_elbow & lost
    for first,end in _spans(~strong):
        if first and end<len(points) and end-first<=round(.09*fps) and frontal[first:end].all():
            strong[first:end] = True
    for first,end in _spans(strong):
        if end-first<max(4,round(.20*fps)):
            continue
        begin = max(0,first-round(.68*fps))
        prev = np.arange(begin,first)
        seen = prev[(points[prev,wk,2]>.47) & (x[prev,wk]<.48) & frontal[prev]]
        if not len(seen):
            continue
        # The visible wrist first travels out and down to the actor's flank.
        route = np.arange(seen[-1]+1,first+1)
        flank = route[(x[route,wk]>.50) & (y[route,wk]>.52) & (points[route,wk,2]>.27)]
        if len(flank)<max(2,round(.04*fps)):
            continue
        start = flank[0]
        fade = max(2,round(.19*fps))
        extension = end
        while extension < min(len(points), end+fade) and frontal[extension]:
            if points[extension,wk,2]>.52:
                break
            extension += 1
        ticks = np.arange(start,extension)
        ramp = np.clip((ticks-start)/fade,0,1)
        if extension<len(points):
            ramp = np.minimum(ramp,np.clip((extension-ticks-1)/fade,0,1))
        result[ticks] = np.maximum(result[ticks],ramp*ramp*(3-2*ramp))
    return result


def block_geometry(created, rest):
    """Leave room for the rendered cuboid forearm against the block torso."""
    rig = created.get('armature')
    if rig is None or rig.get('octap_previs_character_family') != 'BLOCK':
        return None
    from .base_bodies import MODEL_TO_BODY
    torso, forearms = [], [[],[]]
    for obj in created.get('objects', ()):
        if obj.type != 'MESH' or obj.parent != rig:
            continue
        groups = {group.index:group.name for group in obj.vertex_groups}
        for vertex in obj.data.vertices:
            for group in vertex.groups:
                if group.weight <= .5:
                    continue
                name = groups.get(group.group)
                if name in {'hips','spine','chest','upper_chest'}:
                    torso.append(tuple(vertex.co))
                elif name in {'left_forearm','right_forearm'}:
                    forearms[int(name=='right_forearm')].append(tuple(vertex.co))
    if len(torso)<4 or sum(map(len,forearms))<4:
        return None
    shoulder = rest[[16,17]].mean(0)
    front = _unit(np.cross(rest[16]-rest[17],shoulder-rest[[1,2]].mean(0)))
    torso = np.asarray(torso)@MODEL_TO_BODY
    torso_z = (torso-shoulder)@front
    arm_z = np.asarray(forearms[0]+forearms[1])@MODEL_TO_BODY@front
    back = -np.percentile(torso_z,5)
    thickness = np.percentile(arm_z,95)-np.percentile(arm_z,5)
    if back<=0 or thickness<=0:
        return None
    rear = torso[torso_z<=np.percentile(torso_z,45)]
    point = rear.mean(0)
    _,singular,basis = np.linalg.svd(rear-point,full_matrices=False)
    plane = None
    if len(singular)==3 and singular[1]>1e-4 and singular[2]<.05*singular[1]:
        normal = basis[-1]*np.sign(basis[-1]@front)
        plane = (point-rest[0],normal)
    tips = []
    for side,vertices in enumerate(forearms):
        offsets = np.asarray(vertices).reshape(-1,3)@MODEL_TO_BODY-rest[18+side]
        line = _unit(rest[20+side]-rest[18+side])
        tips.append(offsets[np.argsort(offsets@line)[-4:]])
    return back + .42*thickness, plane, tips


def _solve(sh,el,wr,desired,pole,lateral,w,l1,l2):
    axis = _unit(desired-sh)
    distance = np.clip(np.linalg.norm(desired-sh),abs(l1-l2)+1e-4,.995*(l1+l2))
    bend = el-sh+w*(pole-el)
    bend -= axis*(axis@bend)
    if np.linalg.norm(bend)<1e-5:
        return None
    if lateral is not None:
        # Keep part of the bent elbow outside the rigid torso silhouette.
        visible = _unit(lateral-axis*(lateral@axis))
        bend = _unit(bend)*(1.-.55*w)+visible*(.55*w)
    along = (l1*l1-l2*l2+distance*distance)/(2*distance)
    upper = along*axis+np.sqrt(max(0.,l1*l1-along*along))*_unit(bend)
    return upper, _rotate(wr-el,axis*distance-upper,np.pi)


def fit(rotations, roots, rest, points, fps, width, height, created=None, cameras=None):
    weights = [support(points, side, fps, width, height) for side in (0,1)]
    if not any(np.any(w) for w in weights):
        return rotations
    block = block_geometry(created or {}, rest)
    joints = _positions(rotations, roots, rest)
    center = joints[:,[16,17]].mean(1)
    sideways = joints[:,16]-joints[:,17]
    down = joints[:,[1,2]].mean(1)-center
    front = _unit(np.cross(sideways,-down))
    across = _unit(sideways)
    out = rotations.copy()
    for side, weight in enumerate(weights):
        sign = 1 if side == 0 else -1
        shoulder, elbow, wrist, palm = 16+side,18+side,20+side,22+side
        l1,l2 = np.linalg.norm(rest[elbow]-rest[shoulder]),np.linalg.norm(rest[wrist]-rest[elbow])
        reach = l1+l2
        target = center + .74*down + sign*.21*sideways - (block[0] if block else .37*reach)*front
        pole = center + .43*down + sign*.68*sideways - .23*reach*front
        hand_axis = _unit(-sign*.85*across - .15*_unit(down) - .12*front)
        for i in np.flatnonzero(weight>0):
            sh,el,wr,pa = joints[i,[shoulder,elbow,wrist,palm]]
            w = weight[i]
            desired = wr+w*(target[i]-wr)
            lateral = sign*cameras[i,:3,0] if block and cameras is not None else None
            solved = _solve(sh,el,wr,desired,pole[i],lateral,w,l1,l2)
            if solved is None:
                continue
            upper,b = solved
            if block and block[1] is not None and len(block[2][side])>=4:
                back_point,normal = block[1]
                surface = roots[i]+rotations[i,0]@back_point
                normal = rotations[i,0]@normal
                for _ in range(3):
                    corners = sh+upper+block[2][side]@(b@rotations[i,elbow]).T
                    gap = np.min((surface-corners)@normal)
                    step = w*w*np.clip(.72*(gap-.022*reach),-.08*reach,.08*reach)
                    if abs(step)<.001*reach:
                        break
                    desired = desired+step*normal
                    corrected = _solve(sh,el,wr,desired,pole[i],lateral,w,l1,l2)
                    if corrected is None:
                        break
                    upper,b = corrected
            a = _rotate(el-sh,upper,np.pi)
            c = _rotate(b@(pa-wr),hand_axis[i],w*np.pi)@b
            out[i,shoulder] = a@rotations[i,shoulder]
            out[i,elbow] = b@rotations[i,elbow]
            out[i,wrist] = c@rotations[i,wrist]
            out[i,palm] = c@rotations[i,palm]
    return out
