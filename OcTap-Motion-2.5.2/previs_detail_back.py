"""Frame a complete native FK character from visible posterior shoulder landmarks."""
import numpy as np

from .base_bodies import MODEL_TO_BODY, NAMES
from .previs_geometry import PARENTS


def _rotation(axis, angle):
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    if axis == 0:
        return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    if axis == 1:
        return np.array([[c,0,s],[0,1,0],[-s,0,c]])
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def _aim(vector, direction):
    a, b = vector/np.linalg.norm(vector), direction/np.linalg.norm(direction)
    x,y,z = np.cross(a,b)
    skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+skew+skew@skew/max(.001,1+a@b)


def _posture(joints):
    # Rotations here are absolute, in the native Blender rest coordinates.
    # The seated subject's own hands rest low and forward of their torso.
    rot = np.tile(np.eye(3),(24,1,1))
    for j, tilt in ((3,4),(6,9),(9,13),(12,16),(15,19)):
        rot[j] = _rotation(0,tilt)
    for side in (0,1):
        sign = 1 if side == 0 else -1
        rot[1+side] = _rotation(0,-73)
        rot[4+side] = _rotation(0,6)
        rot[13+side] = rot[9]
        # Bots start in a T pose, blocks in an A pose. Aim the actual bone
        # directions so the block's arm does not fold back through its chest.
        arm, elbow, wrist = 16+side,18+side,20+side
        rot[arm] = _aim(joints[elbow]-joints[arm],np.array([sign*.14,-.14,-.9]))
        rot[elbow] = _aim(joints[wrist]-joints[elbow],np.array([-sign*.10,-.72,-.51]))
        rot[20+side] = rot[22+side] = rot[18+side]
    posed = np.zeros((24,3))
    for j in range(1,24):
        parent = PARENTS[j]
        posed[j] = posed[parent] + rot[parent] @ (joints[j]-joints[parent])
    return rot, posed


def _skin(created):
    rig = created['armature']
    joints = np.array([rig.data.bones[n].head_local[:] for n in NAMES])
    rot, posed = _posture(joints)
    vertices, surfaces = [], []
    for obj in created['objects']:
        if obj.type != 'MESH':
            continue
        groups = {g.index:NAMES.index(g.name) for g in obj.vertex_groups if g.name in NAMES}
        M = np.array(rig.matrix_world.inverted() @ obj.matrix_world)
        coords = np.empty((len(obj.data.vertices),3),np.float32)
        obj.data.vertices.foreach_get('co',coords.ravel())
        coords = coords @ M[:3,:3].T + M[:3,3]
        weights = np.zeros((len(coords),24),np.float32)
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group in groups:
                    weights[v.index,groups[g.group]] = g.weight
        # The original rigid block character assigns its entire chest box
        # to hips. Keep complete chest faces, including their lower corners.
        keep = weights[:,[0,3,6,9,12,13,15,16]].sum(1) > .45
        remap = np.cumsum(keep)-1
        coords, weights = coords[keep], weights[keep]
        if len(coords):
            skin = np.zeros_like(coords)
            for j in np.flatnonzero(weights.sum(0)):
                skin += ((coords-joints[j]) @ rot[j].T + posed[j]) * weights[:,j,None]
            vertices.append(skin)
            # Block torsos have only four corners on the back. Sample the
            # actual faces as well so a skin anchor can land between them.
            obj.data.calc_loop_triangles()
            faces = np.empty((len(obj.data.loop_triangles),3),np.int32)
            obj.data.loop_triangles.foreach_get('vertices',faces.ravel())
            tris = skin[remap[faces[keep[faces].all(1)]]]
            surfaces.append(tris)
            sides = np.linalg.norm(tris-np.roll(tris,1,axis=1),axis=2).max(1)
            for tri in tris[sides>.055]:
                n = min(28,int(np.ceil(np.max(np.linalg.norm(tri-np.roll(tri,1,axis=0),axis=1))/.012)))
                bary = np.array([(i/n,j/n) for i in range(1,n) for j in range(1,n-i)])
                if len(bary):
                    vertices.append(tri[0]+bary@(tri[1:]-tri[0]))
    if not vertices:
        raise ValueError('角色缺少肩颈蒙皮')
    return rot, posed, np.concatenate(vertices), np.concatenate(surfaces)


def _surface_marks(joints, skin):
    shoulder, spine, neck = joints[16], joints[9], joints[12]
    width = max(.08,abs(shoulder[0]-neck[0]))
    # Landmarks refer to skin, whereas the named shoulder/neck pivots lie
    # several centimetres inside both the Bot and the block character.
    targets = [shoulder + [width*.24,width*.3,-width*.22],
               neck + [width*.36,width*.37,width*.18],
               spine + [-width*.48,width*.55,-width*.21]]
    marks = []
    for xyz in targets:
        dt = (skin-xyz) / [1.,.9,1.]
        near = np.argsort((dt*dt).sum(1))[:min(24,len(skin))]
        marks.append(np.mean(skin[near],axis=0))
    return np.array(marks)


def _frame(par):
    # Use camera coordinates (X right, Y down, Z away from the camera).
    # A posterior view has the subject's left shoulder on the left.
    posterior = np.array([[-1,0,0],[0,0,-1],[0,-1,0.]])
    return _rotation(2,par[2]) @ posterior @ _rotation(2,par[0]) @ _rotation(0,par[1])


def _fit(marks, uv, camz, K):
    # Solve one orientation for the entire insert. The close-up witnesses
    # the back surface, not enough independent motion to rotate the torso
    # every time the covering fingers move.
    width = max(1.,2*K[0,2])
    norm = np.stack(((uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1]),axis=1)
    guess = np.clip(np.linalg.norm(marks[0]-marks[1]) /
                    max(.025,np.linalg.norm(norm[0]-norm[1])),.19,2.5)
    prior = np.array([-12.,4.,2.])
    center = uv[1]
    def residual(par):
        R = _frame(par)
        delta = (marks-marks[1]) @ R.T
        xyz = delta + par[3:6]
        pred = xyz[:,:2] / np.maximum(.04,xyz[:,2,None]) * [K[0,0],K[1,1]] + K[:2,2]
        return np.r_[((pred-uv)*np.array([[1.],[1.],[.48]])/width).ravel(),
                     (par[:3]-prior)*[.0014,.0018,.0015],
                     (np.log(par[5]/camz))*.16]
    start = np.r_[prior,((center-K[:2,2])/[K[0,0],K[1,1]])*guess,guess]
    par = start.copy()
    steps = np.array([.05,.05,.05,.0001,.0001,.0001])
    for _ in range(38):
        r = residual(par)
        jac = np.stack([(residual(par+step)-r)/steps[i] for i,step in enumerate(np.diag(steps))],axis=1)
        delta = np.linalg.lstsq(jac,-r,rcond=1e-7)[0]
        accepted = False
        for weight in (1.,.5,.25,.125,.0625):
            cand = par+delta*weight
            cand[:3] = np.clip(cand[:3],[-45.,-24.,-30.],[32.,28.,31.])
            cand[5] = np.clip(cand[5],max(.13,camz*.86),min(5.,camz*1.15))
            if np.linalg.norm(residual(cand)) < np.linalg.norm(r)-1e-7:
                par = cand
                accepted = True
                break
        if not accepted:
            break
    return _frame(par), float(par[5])


def _contact_depth(triangles, frame, nape, neck_rays, observed, contacts, depth):
    """Measure the first actual skin surface on contact rays, not a bone pivot."""
    from mathutils.bvhtree import BVHTree
    coords = triangles.reshape(-1,3)
    tree = BVHTree.FromPolygons(coords.tolist(),np.arange(len(coords)).reshape(-1,3).tolist(),all_triangles=True)
    frames = np.flatnonzero(observed)
    frames = frames[::max(1,len(frames)//16)]
    result = depth
    for _ in range(3):
        errors = []
        for i in frames:
            origin = neck_rays[i]*result - frame @ nape
            target = contacts[i]
            ray = target/np.linalg.norm(target)
            hit, _, _, length = tree.ray_cast(tuple(-origin@frame),tuple(ray@frame))
            if hit is not None:
                errors.append((np.linalg.norm(target)-length)*ray[2])
        if len(errors)<max(3,.55*len(frames)):
            break
        correction = float(np.median(errors))
        result = float(np.clip(result+correction,depth-.105,depth+.105))
        if abs(correction)<.001:
            break
    return result


def solve(created, data, cameras, K, fps):
    """Return absolute world rotations and root positions for previs_scene.bake."""
    names = list(map(str,data['names']))
    cols = [names.index(n) for n in ('shoulder_outer','neck_base','back_center')]
    uv = np.asarray(data['uv'],float)[:,cols]
    world = np.asarray(data['world'],float)[:,cols]
    conf = np.asarray(data['confidence'])[:,cols]
    indices = np.asarray(data['indices'],int)
    cameras, K = np.asarray(cameras), np.asarray(K)
    if len(cameras)!=len(indices):
        cameras = cameras[indices]
    if K.ndim==3 and len(K)!=len(indices):
        K = K[indices]
    if K.ndim==2:
        K = np.broadcast_to(K,(len(cameras),3,3))
    valid = (conf>0).all(1) & np.isfinite(uv).all((1,2)) & np.isfinite(world).all((1,2))
    if not valid.any():
        raise ValueError('缺少可见肩颈参考点')
    rot, posed, skin, surfaces = _skin(created)
    marks = _surface_marks(posed,skin)
    depth = -np.einsum('ti,ti->t',world[:,1]-cameras[:,:3,3],cameras[:,:3,2])
    valid &= depth>.06
    if not valid.any():
        raise ValueError('肩颈不在镜头内')
    frame, distance = _fit(marks,np.median(uv[valid],axis=0),np.median(depth[valid]),np.median(K[valid],axis=0))
    # Track the observed nape in the camera plane while preserving the
    # fitted metric distance and actual rig proportions throughout the cut.
    neck = np.stack([np.interp(indices,indices[valid],uv[valid,1,j]) for j in range(2)],axis=1)
    radius = min(4,max(1,round(float(fps)*.08)))
    kernel = np.r_[np.arange(1,radius+2),np.arange(radius,0,-1)].astype(float)
    neck = np.stack([np.convolve(np.pad(line,(radius,radius),mode='edge'),kernel/kernel.sum(),mode='valid')
                     for line in neck.T],axis=1)
    cv_world = cameras[:,:3,:3]*[1,-1,-1]
    oriented = cv_world @ frame
    rotations = oriented[:,None] @ rot[None] @ MODEL_TO_BODY
    rays = np.c_[(neck[:,0]-K[:,0,2])/K[:,0,0],(neck[:,1]-K[:,1,2])/K[:,1,1],np.ones(len(neck))]
    if 'contact' in names:
        col = names.index('contact')
        contacts = np.einsum('tji,tj->ti',cv_world,np.asarray(data['world'])[:,col]-cameras[:,:3,3])
        observed = valid & (np.asarray(data['confidence'])[:,col]>.25) & np.isfinite(contacts).all(1) & (contacts[:,2]>.06)
        distance = _contact_depth(surfaces,frame,marks[1],rays,observed,contacts,distance)
    roots = cameras[:,:3,3] + np.einsum('tij,tj->ti',cv_world,rays*distance) - oriented @ marks[1]
    created['armature']['octap_detail_back_depth'] = distance
    return rotations, roots
