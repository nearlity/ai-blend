"""Fit a fixed, editable segment to a grasp confirmed across original exposures."""
import numpy as np


def _fixed_axis(rays, priors):
    """Triangulate each observed point, retaining wrist depth when parallax is weak."""
    origins, directions = np.asarray(rays).transpose(1, 0, 2, 3)
    planes = np.eye(3)-directions[...,None]*directions[...,None,:]
    matrix = planes.mean(axis=0)
    rhs = np.einsum('tpij,tpj->pi', planes, origins)/len(rays)
    prior = np.median(priors, axis=0)
    weight = .0005
    return np.linalg.solve(matrix+weight*np.eye(3), (rhs+weight*prior)[...,None])[...,0]


def _matches_axis(predicted, observed, width, height):
    """Compare the actual visible stroke, including its two exposed ends."""
    observed = np.asarray(observed)
    def distance(a, b):
        segments = np.diff(b, axis=0)
        offset = a[:,None]-b[:-1]
        along = np.sum(offset*segments,axis=2)/np.maximum(1e-6,np.sum(segments**2,axis=1))
        nearest = offset-np.clip(along,0.,1.)[...,None]*segments
        return np.percentile(np.linalg.norm(nearest,axis=2).min(axis=1),85)
    lateral = max(distance(predicted,observed),distance(observed,predicted))
    ends = np.linalg.norm(predicted[[0,-1]]-observed[[0,-1]],axis=1)
    return (lateral <= max(2., min(.28*width, .009*height))
            and ends.max() <= max(3., min(.68*width, .02*height)))


def _fit(scene, camera, rig, shot, section, size):
    from mathutils import Vector
    from .agent_screen_pose import Projection
    hand = rig.pose.bones.get('left_hand' if section['joint'] == 9 else 'right_hand')
    if hand is None:
        return None
    priors, radii, views, observed, rays = {}, [], [], [], []
    for i, row in enumerate(section['views']):
        scene.frame_set(shot['first']+row['frame']+1)
        if rig.hide_render or scene.camera != camera:
            return None
        view = Projection(scene, camera)
        try:
            wrist, depth = view.project(rig.matrix_world @ hand.head)
        except ValueError:
            return None
        palm = np.asarray(row['palm'])
        axis = np.asarray(row['axis'])
        near = np.array([view.unproject(xy/size, view.near) for xy in axis])
        away = np.array([view.unproject(xy/size, view.near+1.) for xy in axis])-near
        rays.append((near, away/np.linalg.norm(away,axis=1,keepdims=True)))
        views.append(view)
        observed.append(axis)
        # A missed arm pose cannot set the object's depth. Its separate original
        # silhouette still tests the object fitted from other observed exposures.
        if np.linalg.norm(wrist*size-palm[0]) > 1.35*np.linalg.norm(palm[0]-palm[9]):
            continue
        relative = row['relative_depth']
        curve = [view.unproject(xy/size, depth*z) for xy, z in zip(axis, relative)]
        mid = len(curve)//2
        side = view.unproject((axis[mid]+[row['width']/2, 0])/size, depth*relative[mid])
        radii.append((side-curve[mid]).length)
        priors[i] = np.asarray(curve)
    if len(priors) < 3 or len(observed) < 4 or min(radii) <= 0 or max(radii) > 1.65*min(radii):
        return None
    # Each exposure must be predicted by other exposures in the shot. A moving
    # prop, a camera mismatch, or an uncertain second depth surface fails here.
    for index, view in enumerate(views):
        world = _fixed_axis(rays[:index]+rays[index+1:], [v for i,v in priors.items() if i!=index])
        try:
            uv = np.array([view.project(Vector(point))[0]*size for point in world])
        except ValueError:
            return None
        if not _matches_axis(uv,observed[index],section['views'][index]['width'],size[1]):
            return None
    return _fixed_axis(rays, list(priors.values())), float(np.median(radii))


def _surface(axis, radius):
    # Parallel-transport the cross section along the measured centreline.
    tangent = np.gradient(axis, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    if length.min() < 1e-6:
        return None
    tangent /= length[:, None]
    normal = np.eye(3)[np.abs(tangent[0]).argmin()]
    phase = np.arange(10)*2*np.pi/10
    vertices = []
    for t in tangent:
        normal = normal-t*(normal @ t)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            return None
        normal /= norm
        cross = np.cross(t, normal)
        vertices.append(radius*(np.cos(phase)[:, None]*normal+np.sin(phase)[:, None]*cross))
    verts = (np.asarray(vertices)+axis[:, None]).reshape(-1, 3)
    ring = len(phase)
    faces = [tuple(reversed(range(ring)))]
    for i in range(len(axis)-1):
        start = i*ring
        for j in range(ring):
            a, b = start+j, start+(j+1)%ring
            faces.append((a, b, b+ring, a+ring))
    faces.append(tuple(range(len(verts)-ring, len(verts))))
    return verts.tolist(), faces


def _sections(shot):
    by_hand = {}
    for part in shot.get('grasp_segments', ()):
        key = (part['track'], part['run'], part['joint'])
        by_hand.setdefault(key, {}).update({v['frame']: v for v in part['views']})
    for path in shot.get('grasp_paths', ()):
        if len(path['anchors']) >= 4:
            key = (path['track'], path['run'], path['joint'])
            yield dict(track=key[0], run=key[1], joint=key[2], views=[by_hand[key][f] for f in path['anchors']]), path
    for section in shot.get('grasp_segments', ()):
        yield section, None


def _path_visible(scene, camera, rig, shot, path, axis, size):
    from mathutils import Vector
    from .agent_screen_pose import Projection
    for offset, observed in enumerate(path['axis']):
        scene.frame_set(shot['first']+path['first']+offset+1)
        if scene.camera != camera or rig.hide_render:
            return False
        projection = Projection(scene, camera)
        try:
            xy = np.array([projection.project(Vector(p))[0]*size for p in axis])
        except ValueError:
            return False
        if np.percentile(np.linalg.norm(xy-observed, axis=1), 85) > max(4., .011*size[1]):
            return False
    return True


def install(scene, cast, data, visibility):
    from .compat import solid_material
    import bpy
    original, sub = scene.frame_current, scene.frame_subframe
    size = np.array([data['width'], data['height']])
    try:
        for shot in data['shots']:
            occupied = set()
            for section, path in _sections(shot):
                hand = (section['track'], section['run'], section['joint'])
                views = [v for v in section['views'] if (*hand, v['frame']) not in occupied]
                if len(views) < 4:
                    continue
                if any((*hand, f) in occupied for f in range(views[0]['frame'],views[-1]['frame']+1)):
                    continue
                section = dict(section, views=views)
                group = [(c, r) for c, r, owner, a in cast if owner is shot
                         and str(section['track']) in {str(v) for v in a.get('source_person_ids', ())}]
                fitted = []
                for camera, rig in group:
                    if path is not None and 'fixed_axis' in path and len(group)==1:
                        fit = np.asarray(path['fixed_axis']), path['fixed_radius']
                    else:
                        fit = _fit(scene, camera, rig, shot, section, size)
                    if fit is not None and (path is None or _path_visible(scene,camera,rig,shot,path,fit[0],size)):
                        fitted.append(fit)
                if len(fitted) != 1:
                    continue
                surface = _surface(*fitted[0])
                if surface is None:
                    continue
                name = '可见握持物'
                mesh = bpy.data.meshes.new(name)
                mesh.from_pydata(surface[0], [], surface[1])
                mesh.update()
                obj = bpy.data.objects.new(name, mesh)
                scene.collection.objects.link(obj)
                mat = solid_material(name, (.12, .135, .15, 1.))
                mesh.materials.append(mat)
                for face in list(mesh.polygons)[1:-1]:
                    face.use_smooth = True
                obj['octap_previs_shot_id'] = str(shot['id'])
                obj['octap_blockout_shot'] = str(shot['id'])
                obj['octap_blockout_kind'] = 'grasped_segment'
                obj['octap_grasp_track'] = section['track']
                obj['octap_grasp_joint'] = section['joint']
                frames = [shot['first']+1+v['frame'] for v in section['views']]
                obj['octap_grasp_source_frames'] = frames
                visibility([obj], min(frames), max(frames)+1)
                occupied.update((*hand,f) for f in range(views[0]['frame'],views[-1]['frame']+1))
    finally:
        scene.frame_set(original, subframe=sub)
